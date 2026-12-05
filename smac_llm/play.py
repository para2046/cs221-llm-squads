"""Play logged games with smac_llm.game.Game: team A is any policy, team B is the built-in AI or any
policy (self-play = the same spec on both sides). All prompt/comm options of Game are available.

usage:
  python -m smac_llm.play --a llm:https://.../v1:openai/gpt-oss-120b --api-key-env CS221_API_KEY \
      --opponent builtin --brief facts --channel struct --episodes 4 --out runs/X/w0.jsonl
  python -m smac_llm.play --a <spec> --opponent <same spec> ...      # self-play
Log lines: {"episode","step","units","team_a":[...],"team_b":[...]} and one summary per episode.
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

from .game import Game, make_opponent
from .text_env import snapshot


COMMENTATOR = ("You are the live commentator of a StarCraft II squad (5 of our units) fighting the game's built-in AI. "
               "You see what the whole squad can see right now. In at most 3 short sentences, say what is happening and "
               "what the squad should pay attention to next. Reply with plain text only.")


def live_comment(pol, g, units, step):
    """Team-vision summary (our units + enemies seen by at least one living unit) -> 31B commentary (or None)."""
    import math as _m
    al = [u for u in units["allies"] if u["hp"] > 0]
    seen = []
    for e in units["enemies"]:
        if e["hp"] <= 0:
            continue
        if any(_m.dist((u["x"], u["y"]), (e["x"], e["y"])) < g.env.unit_sight_range(u["id"]) for u in al):
            seen.append(e)
    fmt = lambda u, p: f"{p}{u['id']} {u['type']} at ({u['x']:.0f},{u['y']:.0f}) hp {u['hp']:.0f}/{u['hp_max']:.0f} shield {u['sh']:.0f}/{u['sh_max']:.0f}"
    txt = (f"Step {step}. Our units: " + "; ".join(fmt(u, "a") for u in al) + ". Enemies in sight: "
           + ("; ".join(fmt(e, "e") for e in seen) or "none") + f". Alive: ours {len(al)}, enemy {sum(e['hp'] > 0 for e in units['enemies'])}.")
    try:
        r = pol.client.chat.completions.create(model=pol.model, temperature=0.3, max_tokens=160, extra_body=pol.extra,
                                               messages=[{"role": "system", "content": pol.system + "\n\n" + COMMENTATOR},
                                                         {"role": "user", "content": txt}])
        u_ = getattr(r, "usage", None)
        if u_:
            pol.tokens[0] += u_.prompt_tokens or 0; pol.tokens[1] += u_.completion_tokens or 0
        return " ".join((r.choices[0].message.content or "").split())[:400] or None
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True, help="team A policy spec (see game.make_opponent)")
    p.add_argument("--opponent", default="builtin", help="builtin | policy spec for team B")
    p.add_argument("--api-key-env", default=None, help="env var with the API key (both teams)")
    p.add_argument("--brief", choices=["none", "rules", "facts", "tactics", "unified"], default="none")
    p.add_argument("--channel", choices=["none", "team", "struct", "info", "vision"], default="none")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=1536)
    p.add_argument("--reasoning-effort", default=None, help="e.g. low (for reasoning models)")
    p.add_argument("--commentator-every", type=int, default=0,
                   help="Dec 1: live commentator (same model, separate call) every K steps; its text is shown to all units")
    p.add_argument("--think", action="store_true",
                   help="Dec 1 reason+act test: the model first writes a short analysis line, then the JSON action")
    p.add_argument("--map", default="10gen_protoss")
    p.add_argument("--n-units", type=int, default=5)
    p.add_argument("--difficulty", default="7")
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--replay-dir", default=None)
    p.add_argument("--scenario-start", type=int, default=None,
                   help="play fixed scenarios start, start+1, ... (same maps as mappo.py --eval-scenarios)")
    a = p.parse_args()

    random.seed(a.seed)
    env_args = dict(map=a.map, n_units=a.n_units, n_enemies=None, difficulty=a.difficulty, replay_dir=a.replay_dir)
    g = Game(env_args, a.seed, opponent=a.opponent, channel=a.channel, brief=a.brief, opponent_key_env=a.api_key_env,
             opponent_kwargs={"temperature": a.temperature, "max_tokens": a.max_tokens,
                                     "reasoning_effort": a.reasoning_effort})
    if os.environ.get("SMAC_SPAWN_SEED") is not None:
        # Dec 4 (demo): Game._seed_scenario reseeds only the top-level SMACv2 distributions, so the nested start-position
        # generators stay random. Reseed them too (as scripts/play_scenario.py does) so a scenario gives identical spawns.
        from numpy.random import default_rng
        _spawn, _orig_seed = int(os.environ["SMAC_SPAWN_SEED"]), g._seed_scenario

        def _seed_all(sc):
            _orig_seed(sc)
            for k, d in enumerate(getattr(g.runner, "env_key_to_distribution_map", {}).values()):
                for j, attr in enumerate(("surrounded_distribution", "reflect_distribution")):
                    sub = getattr(d, attr, None)
                    if sub is None:
                        continue
                    if hasattr(sub, "rng"):
                        sub.rng = default_rng([_spawn, int(sc), 100 + 10 * k + j])
                    for gname in ("pos_generator", "enemy_pos_generator"):
                        gen = getattr(sub, gname, None)
                        if gen is not None and hasattr(gen, "rng"):
                            gen.rng = default_rng([_spawn, int(sc), 500 + 10 * k + j])
        g._seed_scenario = _seed_all
    THINK = ("\n\nREPLY FORMAT FOR THIS GAME: before the JSON object, write ONE line that starts with \"Analysis:\" "
             "and briefly analyses your situation in at most 3 short sentences (no curly braces in it). "
             "Then write the JSON object on the next line.")
    # the instruction goes at the END of every step's message (in the system prompt the model ignored it: 0/233 replies)
    pol = make_opponent(a.a, a.channel, None, a.api_key_env, a.temperature, a.max_tokens, brief=a.brief,
                        reasoning_effort=a.reasoning_effort)
    if hasattr(pol, "system"):
        pol.system = g.system_a
    if a.think:
        pol.user_suffix = THINK
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    reflect = os.environ.get("SMAC_PAR_REFLECT") == "1"   # Dec 2: a0 reflects after each game; lessons feed the next plan
    evolve = os.environ.get("SMAC_EVOLVE_GUIDE") == "1"   # Dec 2 (user): the team rewrites its OWN strategy guide after every game
    guide, base_system = "", getattr(pol, "system", "")
    frozen = os.environ.get("SMAC_GUIDE_FILE")   # Dec 2 (user): generalisation test, a self-written guide FROZEN on new maps
    if frozen:
        evolve, guide = True, open(frozen).read().strip()
    comms = os.environ.get("SMAC_EVOLVE_COMMS") == "1"
    ingame = int(os.environ.get("SMAC_INGAME_EVERY", "0"))   # Dec 3 (user): also revise the guide every N steps inside a game   # Dec 2 (user): communication rules evolve too
    lessons, units_ep = [], []
    with open(a.out, "a") as log:
        for ep in range(a.episodes):
            units_ep = []; team_msgs = []
            if evolve:
                pol.system = base_system + ("\nTEAM STRATEGY GUIDE (written and revised by your own team after each game; "
                                            "follow it)\n" + (guide or "(empty: this is the first game)"))
            t0 = time.time()
            scen = None if a.scenario_start is None else a.scenario_start + ep
            st = g.reset(scen)
            n = bad = n_b = bad_b = 0
            ret = 0.0
            comment = None
            while not st["done"]:
                units = snapshot(g.env, g.tx_a)
                if a.commentator_every and (st["step"] % a.commentator_every == 0):
                    comment = live_comment(pol, g, units, st["step"])
                    pol.user_suffix = (THINK if a.think else "") + (f"\n\nLIVE COMMENTARY (step {st['step']}): {comment}" if comment else "")
                prompts = {int(k): v for k, v in st["prompts"].items()}
                units_ep.append(units)
                if reflect and os.environ.get("SMAC_PAR_LESSONS", "1") == "1" and st["step"] == 0 and 0 in prompts:
                    from .par_data import add_lessons
                    prompts[0] = add_lessons(prompts[0], lessons)
                mid_note = None
                if os.environ.get("SMAC_PLAN_START") == "1" and st["step"] == 0:
                    # Dec 3 (user): the student writes its OWN team strategy guide at the start of every game (no teacher,
                    # no carried-over guide), then plays the whole game with it in its system prompt.
                    import re as _re4
                    from .par_data import plan_prompt, PLAN_HDR
                    pol.system = base_system
                    gp, _ = pol._one(plan_prompt(units))
                    mm4 = _re4.search(r'"guide"\s*:\s*"((?:[^"\\]|\\.)*)"', gp or "", _re4.S)
                    plan_guide = " ".join(mm4.group(1).replace("\\n", " ").split()[:140]) if mm4 else ""
                    pol.system = base_system + PLAN_HDR + (plan_guide or "(none)")
                    mid_note = None
                if evolve and ingame and not frozen and st["step"] > 0 and st["step"] % ingame == 0:
                    # Dec 3 (user): revise the guide INSIDE the game, every `ingame` steps, from the record so far
                    import re as _re3
                    from .par_data import game_record, start_situation, alive as _al
                    lines_m, _ = game_record(units_ep)
                    st0m = start_situation(units_ep[0])
                    rpm = (f"You are your team's strategist. The game is IN PROGRESS (step {st['step']}): we have "
                           f"{len(_al(units['allies']))} units alive, the enemy {len(_al(units['enemies']))}. Our lineup: {st0m['lineup']}; "
                           f"we started {'scattered' if st0m['spread'] > 4 else 'together'} (spread {st0m['spread']:.1f}).\nRecord so far:\n"
                           + "\n".join("  " + l for l in lines_m[:40])
                           + "\n\nCurrent team strategy guide:\n" + (guide or "(empty)")
                           + "\n\nRevise the guide for the REST of this game (and later games) using what is happening now: keep rules "
                             "that work, fix or drop rules that are failing, add what is missing. At most 5 short, concrete rules every "
                             "unit can apply each step (at most 120 words). Reply only as JSON: {\"guide\": \"1. ... 2. ...\"}")
                    gtm, _ = pol._one(rpm)
                    mm3 = _re3.search(r'"guide"\s*:\s*"((?:[^"\\]|\\.)*)"', gtm or "", _re3.S)
                    if mm3:
                        guide = " ".join(mm3.group(1).replace("\\n", " ").split()[:140]); mid_note = guide
                        pol.system = base_system + ("\nTEAM STRATEGY GUIDE (written and revised by your own team, also during "
                                                    "this game; follow it)\n" + guide)
                rep = pol.act(g.tx_a, list(prompts), prompts)
                if evolve and comms:
                    import re as _re2
                    for k in prompts:
                        mm = _re2.search(r'"msg"\s*:\s*"((?:[^"\\]|\\.)*)"', rep[k][0] or "")
                        if mm and mm.group(1).strip(): team_msgs.append(f"step {st['step']} a{k}: {mm.group(1)[:80]}")
                st = g.step({k: rep[k][0] for k in prompts})
                ret += st["reward"]
                recs = []
                for k in prompts:
                    ok = st["valid"].get(str(k), True)
                    n += 1; bad += not ok
                    r = {"agent": k, "prompt": prompts[k], "reply": rep[k][0], "latency": rep[k][1],
                         "action": st["actions_a"][str(k)], "valid": ok}
                    if a.channel == "struct":
                        r.update((st["info"].get("intents") or {}).get("A", {}).get(str(k), {}))
                    recs.append(r)
                tb = st.get("team_b") or []
                n_b += len(tb); bad_b += sum(not r["valid"] for r in tb)
                log.write(json.dumps({"episode": ep, "step": st["step"] - 1, "reward": st["reward"], "units": units,
                                      "team_a": recs, "team_b": tb, **({"guide_mid": mid_note} if mid_note else {}), **({"commentary": comment} if a.commentator_every else {})}) + "\n")
                log.flush()
            info = st["info"]
            won = bool(info.get("battle_won"))
            winner = info.get("winner") or ("A" if won else ("B" if info.get("dead_allies") == a.n_units else "draw"))
            s = {"episode": ep, "scenario": scen, "summary": True, "won": won, "winner": winner, "return": round(ret, 3),
                 "return_b": info.get("return_b"), "steps": st["step"], "dead_allies": info.get("dead_allies"),
                 "dead_enemies": info.get("dead_enemies"), "invalid_rate": round(bad / max(n, 1), 3),
                 "invalid_rate_b": round(bad_b / max(n_b, 1), 3) if n_b else None,
                 "tokens_a": getattr(pol, "tokens", None), "seconds": round(time.time() - t0, 1)}
            if os.environ.get("SMAC_PLAN_START") == "1":
                s["plan_guide"] = plan_guide
            if evolve and units_ep and not frozen:
                import re as _re
                from .par_data import game_record, start_situation, side_of, alive as _alive
                lines, _ = game_record(units_ep)
                st0 = start_situation(units_ep[0]); E0 = _alive(units_ep[0]["enemies"])
                ec = (sum(e["x"] for e in E0) / len(E0), sum(e["y"] for e in E0) / len(E0)) if E0 else st0["centre"]
                rp = ("You are your team's strategist. The game is over: your team " + ("WON" if won else "LOST")
                      + f". Our lineup: {st0['lineup']}; we started {'scattered' if st0['spread'] > 4 else 'together'} "
                      f"(spread {st0['spread']:.1f}); the enemy came from the {side_of(st0['centre'], ec)}.\nGame record:\n"
                      + "\n".join("  " + l for l in lines[:40])
                      + (("\nSome of our team's messages this game:\n" + "\n".join("  " + q for q in team_msgs[::max(1, len(team_msgs) // 12)][:12])) if comms and team_msgs else "")
                      + "\n\nCurrent team strategy guide:\n" + (guide or "(empty)")
                      + "\n\nRevise the guide using what this game shows: keep rules that worked, fix or drop rules that "
                        "failed, add what was missing. At most 5 short, concrete rules that every unit can apply each step "
                        + ("(at most 120 words). Reply only as JSON: {\"guide\": \"1. ... 2. ...\"}" if not comms else
                           "(at most 120 words), PLUS 1-2 COMMUNICATION rules: what units should write in their \"msg\" so "
                           "teammates can coordinate (who says what, when). Also judge whether the team's messages this game "
                           "helped. Reply only as JSON: {\"guide\": \"1. ... 5. ... C1. ... C2. ...\"}"))
                gt, _ = pol._one(rp)
                m = _re.search(r'"guide"\s*:\s*"((?:[^"\\]|\\.)*)"', gt or "", _re.S)
                s["guide_before"] = guide
                if m:
                    guide = " ".join(m.group(1).replace("\\n", " ").split()[:140])
                s["guide_after"] = guide
            if reflect and hasattr(pol, "_one") and units_ep:
                import re as _re
                from .par_data import reflect_prompt
                rp = reflect_prompt(units_ep, won)
                rt, _ = pol._one(rp)
                m = _re.search(r'"reflection"\s*:\s*"([^"]*)', rt or "")
                if m:
                    lessons.append(" ".join(m.group(1).split()[:60]))
                s["reflection"] = {"prompt": rp, "reply": rt}
            log.write(json.dumps(s) + "\n"); log.flush()
            print(json.dumps(s), flush=True)
            if a.replay_dir:
                g.env.save_replay()
    g.close()


if __name__ == "__main__":
    main()
