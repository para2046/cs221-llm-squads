"""E6 experience phase (docs/memory_design.md section 6, docs/study_design.md RQ5).

Plays games with a frozen model on the experience maps (100128-100191), batch by batch. After each batch:
  1. code writes one factual `game_record` per game (schema mem.v1): lineups, outcome, timeline, per-unit stats;
  2. the SAME model acts as coach and rewrites
       - the team playbook (<= 200 words), from all records so far (latest batch in detail),
       - one first-person note per role (zealot / stalker / colossus, <= 100 words), from that role's trajectories;
     the coach must reply with a fixed-field JSON object; an invalid reply keeps the previous note and is counted;
  3. a deterministic factual recap (length-matched to the notes) is rebuilt for the control arm;
  4. memory.json (read by the env server at every reset) and memory.jsonl (full log) are updated.
The env server must run with --memory-file <out>/memory.json --memory-level team_role, so later batches play WITH the
memory built so far (learning curve). Deviation from "update after every game": updates after every batch of
n_envs games (games run in parallel); 64 games = 8 updates.

usage: python -m smac_llm.memory_build --env-url URL --adapter ADP --out runs/mem_<name> [--games 64 --start 100128]
"""
import argparse, json, os, re
from collections import Counter, defaultdict
from pathlib import Path

import torch

from .mappo import SysPrompt, ep_stats, generate_ids, rollout
from .text_env import SYSTEM_PROMPT
from .train import SYSTEM, EnvClient, load_model

ACT = re.compile(r'"action"\s*:\s*"(\w+)"')
MSG = re.compile(r'"msg"\s*:\s*"([^"]*)"')
COACH_SYSTEM = ("You coach your own squad in a StarCraft II battle: your 5 units against 5 enemy units controlled by "
                "the game's built-in AI. Your notes are read by your units before their next games. Use only what the game "
                "records show. Reply with ONLY the requested JSON object.")


def _hpsum(u):
    return (u["hp"] + u["sh"]) if u["hp"] > 0 else 0.0


def game_record(e, idx):
    """Factual record of one game from a mappo episode dump (needs e['units'])."""
    U = e["units"]
    al0, en0 = U[0]["allies"], U[0]["enemies"]
    emax = sum(u["hp_max"] + u["sh_max"] for u in en0) or 1.0
    by_t = defaultdict(dict)
    for d in e["decisions"]:
        by_t[int(d["t"])][str(d["agent"])] = d
    units = {str(u["id"]): dict(slot=f"a{u['id']}", type=u["type"], survived=True, death_t=None, damage_dealt=0.0,
                                damage_taken=0.0, actions=Counter(), msgs_sent=0, msgs_named=0, msgs_followed=0)
             for u in al0}
    timeline, contact = [], None
    for t in range(len(U)):
        decs = by_t.get(t, {})
        if contact is None and any("Visible enemies:" in (d.get("prompt") or "") and "Visible enemies: none" not in d["prompt"]
                                   for d in decs.values()):
            contact = t
            timeline.append({"t": t, "event": "first_contact"})
        att = defaultdict(list)
        for a, d in decs.items():
            m = ACT.search(d.get("reply") or "")
            act = m[1] if m and str(d.get("valid", True)) == "True" else "invalid"
            units[a]["actions"][act.split("_")[0]] += 1
            if act.startswith("attack_e"):
                att[int(act[8:])].append(a)
            msg = (MSG.search(d.get("reply") or "") or [None, ""])[1].strip()
            if msg:
                units[a]["msgs_sent"] += 1
                ids = re.findall(r"\be(\d+)\b", msg)
                if ids:
                    units[a]["msgs_named"] += 1
                    nxt = by_t.get(t + 1, {})
                    units[a]["msgs_followed"] += any((ACT.search(x.get("reply") or "") or [None, ""])[1] == f"attack_e{ids[0]}"
                                                     for b, x in nxt.items() if b != a)
        if t + 1 < len(U):
            cur_e = {u["id"]: _hpsum(u) for u in U[t]["enemies"]}
            nxt_e = {u["id"]: _hpsum(u) for u in U[t + 1]["enemies"]}
            for k, h in cur_e.items():
                lost = max(h - nxt_e.get(k, h), 0.0)
                for a in att.get(k, []):
                    units[a]["damage_dealt"] += lost / emax / len(att[k])
                if h > 0 and nxt_e.get(k, h) <= 0:
                    timeline.append({"t": t + 1, "event": "kill", "by": [f"a{a}" for a in att.get(k, [])],
                                     "target": f"e{k}:{next(u['type'] for u in U[t]['enemies'] if u['id'] == k)}"})
            for u in U[t]["allies"]:
                nu = next(v for v in U[t + 1]["allies"] if v["id"] == u["id"])
                a = str(u["id"])
                units[a]["damage_taken"] += max(_hpsum(u) - _hpsum(nu), 0.0) / ((u["hp_max"] + u["sh_max"]) or 1.0)
                if u["hp"] > 0 and nu["hp"] <= 0:
                    units[a].update(survived=False, death_t=t + 1)
                    timeline.append({"t": t + 1, "event": "death", "unit": f"a{a}:{u['type']}"})
    won = bool(e["info"].get("battle_won"))
    if not won:   # units alive at the last snapshot of a lost game
        for a, u in units.items():
            if u["survived"] and e["info"].get("dead_allies", 0) >= len(units):
                u.update(survived=False, death_t=len(U))
    out_units = []
    for u in units.values():
        out_units.append(dict(slot=u["slot"], type=u["type"], survived=u["survived"], death_t=u["death_t"],
                              damage_dealt=round(u["damage_dealt"], 3), damage_taken=round(u["damage_taken"], 3),
                              actions=dict(u["actions"]), msgs_sent=u["msgs_sent"],
                              msgs_followed=round(u["msgs_followed"] / u["msgs_named"], 2) if u["msgs_named"] else None))
    return {"schema": "mem.v1", "kind": "game_record", "game": idx, "map_seed": e["scenario"],
            "lineup": {"allies": [u["type"] for u in al0], "enemies": [u["type"] for u in en0]},
            "outcome": {"won": won, "steps": len(U), "units_lost": e["info"].get("dead_allies", 0),
                        "units_killed": e["info"].get("dead_enemies", 0)},
            "timeline": timeline[:16], "units": out_units}


def _compact(r, role=None):
    base = {"game": r["game"], "lineup": r["lineup"], "outcome": r["outcome"]}
    if role is None:
        base["timeline"] = r["timeline"]
        base["units"] = [{k: u[k] for k in ("slot", "type", "survived", "death_t", "damage_dealt", "damage_taken")}
                         for u in r["units"]]
    else:
        base["me"] = [u for u in r["units"] if u["type"] == role]
    return json.dumps(base, separators=(",", ":"))


def coach(model, tok, prompts, max_new_tokens):
    outs = generate_ids(model, tok, [SysPrompt(p, COACH_SYSTEM) for p in prompts], 0.3, max_new_tokens, eval_sampling=True)
    return [o[2] for o in outs]


def parse_note(text, field, max_words):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        v = json.loads(m[0])[field] if m else None
    except Exception:
        v = None
    if not isinstance(v, str) or not v.strip():
        return None
    return " ".join(v.split()[:max_words])


def recap(records, role, n_words):
    """Deterministic factual recap (control arm), padded/truncated to n_words."""
    if role is None:
        won = sum(r["outcome"]["won"] for r in records)
        lines = [f"{len(records)} games, {won} won."]
        for r in reversed(records):
            lines.append(f"Game {r['game']}: {'won' if r['outcome']['won'] else 'lost'} in {r['outcome']['steps']} steps, "
                         f"lost {r['outcome']['units_lost']}, killed {r['outcome']['units_killed']}; allies "
                         f"{'/'.join(r['lineup']['allies'])} vs {'/'.join(r['lineup']['enemies'])}.")
    else:
        mine = [(r, u) for r in records for u in r["units"] if u["type"] == role]
        if not mine:
            return ""
        surv = sum(u["survived"] for _, u in mine) / len(mine)
        lines = [f"{len(mine)} {role} units in {len({r['game'] for r, _ in mine})} games: survived {surv:.0%}, mean damage dealt {sum(u['damage_dealt'] for _, u in mine) / len(mine):.2f}, "
                 f"mean damage taken {sum(u['damage_taken'] for _, u in mine) / len(mine):.2f}."]
        for r, u in reversed(mine):
            lines.append(f"Game {r['game']} ({'won' if r['outcome']['won'] else 'lost'}): {'survived' if u['survived'] else 'died at step ' + str(u['death_t'])}, "
                         f"dealt {u['damage_dealt']:.2f}, took {u['damage_taken']:.2f}, actions {u['actions']}.")
    words = " ".join(lines).split()
    return " ".join(words[:max(n_words, 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-url", required=True)
    ap.add_argument("--env-token-file", default="data/env_token")
    ap.add_argument("--model", default="google/gemma-4-E4B-it")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--start", type=int, default=100128)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    tok, model = load_model(a.model, a.adapter, 16, train=False)
    model.eval(); model.config.use_cache = True
    client = EnvClient(a.env_url, open(a.env_token_file).read().strip())
    info = client.post("/info", {})
    SYSTEM.update(text=info.get("system", SYSTEM_PROMPT), channel=info.get("channel", "none"))
    bs = client.n
    mem = {"schema": "mem.v1", "games": 0, "team": "", "roles": {}, "recap_team": "", "recap_roles": {}}
    records, fails = [], Counter()
    log = open(out / "memory.jsonl", "a")
    curve = open(out / "curve.jsonl", "a")
    for b in range(a.games // bs):
        scen = list(range(a.start + b * bs, a.start + (b + 1) * bs))
        eps = rollout(client, model, tok, bs, 0.7, a.max_new_tokens, scen, eval_sampling=True)
        recs = [game_record(e, len(records) + i) for i, e in enumerate(eps)]
        records += recs
        for r in recs:
            log.write(json.dumps(r) + "\n")
        seen = [any("TEAM NOTES" in (d.get("prompt") or "") or "TEAM RECORD" in (d.get("prompt") or "") for d in e["decisions"][:5])
                for e in eps]   # did the env actually show the memory to the units?
        st = {"batch": b, "games": len(records), "maps": [scen[0], scen[-1]], "memory_shown": sum(seen) / len(seen), **ep_stats(eps)}
        curve.write(json.dumps(st) + "\n"); curve.flush()
        print("batch", json.dumps(st), flush=True)
        # coach calls: team (latest batch in detail + running summary) and one per role present in the batch
        team_prompt = (f"Your current team notes (after {mem['games']} games):\n{mem['team'] or '(none yet)'}\n\n"
                       f"Records of your latest {len(recs)} games (JSON, one per line):\n" + "\n".join(_compact(r) for r in recs) +
                       f"\n\nOverall so far: {len(records)} games, {sum(r['outcome']['won'] for r in records)} won.\n\n"
                       "Rewrite the team notes: what decided these games, and what your team should keep doing or change. "
                       'At most 200 words. Reply with ONLY {"playbook": "..."}')
        roles = sorted({u["type"] for r in recs for u in r["units"]})
        role_prompts = [(f"You are a {role} in this squad. Your current notes as a {role}:\n{mem['roles'].get(role) or '(none yet)'}\n\n"
                         f"Your {role} units in your latest games (JSON, one per game; 'me' lists your {role}s):\n" +
                         "\n".join(_compact(r, role) for r in recs if any(u['type'] == role for u in r['units'])) +
                         f"\n\nRewrite your notes in the first person (\"As a {role}, I ...\"): what worked for you and what you "
                         'should change. At most 100 words. Reply with ONLY {"notes": "..."}') for role in roles]
        replies = coach(model, tok, [team_prompt] + role_prompts, 400)
        t_note = parse_note(replies[0], "playbook", 200)
        if t_note: mem["team"] = t_note
        else: fails["team"] += 1
        for role, rep in zip(roles, replies[1:]):
            n = parse_note(rep, "notes", 100)
            if n: mem["roles"][role] = n
            else: fails[role] += 1
        mem["games"] = len(records)
        mem["recap_team"] = recap(records, None, len(mem["team"].split()))
        mem["recap_roles"] = {r: recap(records, r, len(mem["roles"].get(r, "").split())) for r in mem["roles"]}
        mem["coach_failures"] = dict(fails)
        for kind, body in [("team_note", {"playbook": mem["team"]})] + [("role_note", {"role": r, "notes": v}) for r, v in mem["roles"].items()]:
            log.write(json.dumps({"schema": "mem.v1", "kind": kind, "after_game": len(records), **body}) + "\n")
        log.flush()
        tmp = out / "memory.json.tmp"
        json.dump(mem, open(tmp, "w"), indent=1); os.replace(tmp, out / "memory.json")   # atomic: env re-reads at reset
        print(f"memory after {len(records)} games: team {len(mem['team'].split())} words, roles "
              f"{ {r: len(v.split()) for r, v in mem['roles'].items()} }, coach failures {dict(fails)}", flush=True)
    json.dump(mem, open(out / "memory_frozen.json", "w"), indent=1)
    print("frozen ->", out / "memory_frozen.json")


if __name__ == "__main__":
    main()
