"""Dec 2 plan-act (PAR) data: fill the team-plan slot of recorded teacher games (SMAC_PAR=1, SMAC_PAR_PLACEHOLDER=1)
with a HINDSIGHT plan written from what the team actually did in that game, and make it a0's step-0 reply.
Plan facts (all from the game log): start formation (mean distance to the centroid), which of our units are nearest
the enemy, where/when the squad was gathered (spread <= 4), and the order in which enemies were killed.
Only WON games are kept (a plan is a target only if it worked).
usage: python -m smac_llm.par_data --src runs/par_raw --out runs/par_train"""
import argparse, glob, json, math, os, re
from collections import defaultdict


def alive(us):
    return [u for u in us if u["hp"] > 0]


def spread(us):
    if not us:
        return 0.0, (0.0, 0.0)
    cx = sum(u["x"] for u in us) / len(us); cy = sum(u["y"] for u in us) / len(us)
    return sum(math.dist((u["x"], u["y"]), (cx, cy)) for u in us) / len(us), (cx, cy)


def lineup(us):
    from collections import Counter
    c = Counter(u["type"] for u in us)
    return " + ".join(f"{n} {t}{'s' if n > 1 else ''}" for t, n in sorted(c.items()))


def side_of(p, q):
    """Compass direction of point q seen from p."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    return ("east" if dx > 0 else "west") if abs(dx) >= abs(dy) else ("north" if dy > 0 else "south")


def start_situation(U0):
    """What a0 can know at step 0: our lineup and positions (team reports), enemies seen by any unit."""
    A = alive(U0["allies"]); sp, c = spread(A)
    return dict(lineup=lineup(A), spread=sp, centre=c)


def plan_text(steps):
    """Hindsight plan, restricted to what a0 can know at step 0 and to what the team then actually did:
    lineup, formation, the gather point (team centroid when the squad was gathered), and the team's targeting rule
    (the teacher always shoots the weakest enemy in range; hurt units step back while reloading)."""
    U0 = steps[0]["units"]
    st = start_situation(U0)
    parts = [f"We have {st['lineup']}, {'scattered' if st['spread'] > 4 else 'together'} (spread {st['spread']:.1f})."]
    if st["spread"] > 4:
        for s in steps:
            sp, (cx, cy) = spread(alive(s["units"]["allies"]))
            if sp <= 4:
                parts.append(f"Everyone gather at ({cx:.0f}, {cy:.0f}) before engaging.")
                break
        else:
            parts.append(f"Everyone gather at the team centre ({st['centre'][0]:.0f}, {st['centre'][1]:.0f}) before engaging.")
    else:
        parts.append("Stay together and engage as one group.")
    parts.append("Then all attack the weakest enemy in range; hurt units step back while reloading.")
    return " ".join(" ".join(parts).split()[:40])


# ---------------------------------------------------------------- team reflection (Dec 2, user: add it)
# After every game a0 writes a short reflection from a factual game record; the last 3 reflections are shown to a0 at
# the next game's step 0 ("Lessons") before it writes the plan. Record and reference reflection are computed from the
# logged unit states only (same function at training and at test).
def _hp(u):
    return u["hp"] + u["sh"]


def game_record(units):
    """units: per-step {"allies": [...], "enemies": [...]} (before each step)."""
    A0 = units[0]["allies"]; E0 = units[0]["enemies"]
    mA = sum(u["hp_max"] + u["sh_max"] for u in A0) or 1; mE = sum(u["hp_max"] + u["sh_max"] for u in E0) or 1
    lines, dead = [], set()
    first = None
    for t, U in enumerate(units):
        A, E = alive(U["allies"]), alive(U["enemies"])
        if first is None and t > 0 and (sum(_hp(u) for u in A) < sum(_hp(u) for u in alive(units[t - 1]["allies"])) - 1
                                        or sum(_hp(u) for u in E) < sum(_hp(u) for u in alive(units[t - 1]["enemies"])) - 1):
            first = t
            P = units[t - 1]
            eng = lambda X, Y: sum(any(math.dist((u["x"], u["y"]), (v["x"], v["y"])) <= RANGE[u["type"]] + 3 for v in alive(Y)) for u in alive(X))
            lines.append(f"step {t}: first contact, {eng(P['allies'], P['enemies'])} of ours vs {eng(P['enemies'], P['allies'])} enemies engaged, "
                         f"our spread {spread(alive(P['allies']))[0]:.1f}")
        for u in U["allies"]:
            if u["hp"] <= 0 and ("a", u["id"]) not in dead:
                dead.add(("a", u["id"]))
                mates = [w for w in A if w["id"] != u["id"]]
                d = min((math.dist((u["x"], u["y"]), (w["x"], w["y"])) for w in mates), default=0)
                lines.append(f"step {t}: our a{u['id']} ({u['type']}) died, nearest teammate {d:.0f} away")
        for u in U["enemies"]:
            if u["hp"] <= 0 and ("e", u["id"]) not in dead:
                dead.add(("e", u["id"])); lines.append(f"step {t}: enemy e{u['id']} ({u['type']}) killed")
        if t % 5 == 0:
            sp, _ = spread(A)
            lines.append(f"step {t}: us {len(A)} alive {100 * sum(_hp(u) for u in A) / mA:.0f}% hp, enemy {len(E)} alive "
                         f"{100 * sum(_hp(u) for u in E) / mE:.0f}% hp, our spread {sp:.1f}")
    return lines, first


RANGE = {"zealot": 1, "stalker": 6, "colossus": 7}


def game_facts(units, won, dead=None):
    lines, first = game_record(units)
    A0 = alive(units[0]["allies"])
    sp0, _ = spread(A0)
    gathered = next((t for t, U in enumerate(units) if spread(alive(U["allies"]))[0] <= 4), None)
    eng = None
    for l in lines:
        if "first contact" in l:
            x = l.split(": first contact, ")[1].split()
            eng = (int(x[0]), int(x[4]), int(l.split()[1].rstrip(":")))   # "<o> of ours vs <e> enemies engaged, ..."
            break
    fl = next((l for l in lines if "our a" in l), None)
    iso = None
    if fl:
        uid = fl.split("our ")[1].split()[0]; d = float(fl.rsplit("teammate ", 1)[1].split()[0])
        iso = (uid, d, int(fl.split()[1].rstrip(":")))
    end = units[-1]
    mA = sum(u["hp_max"] + u["sh_max"] for u in units[0]["allies"]) or 1
    mE = sum(u["hp_max"] + u["sh_max"] for u in units[0]["enemies"]) or 1
    behind = None   # first step from which our hp share stays >= 10 points below theirs
    for t in range(len(units)):
        if all(sum(_hp(u) for u in alive(U["allies"])) / mA < sum(_hp(u) for u in alive(U["enemies"])) / mE - 0.10
               for U in units[t:]):
            behind = t; break
    la, le = dead if dead else (sum(u["hp"] <= 0 for u in end["allies"]), sum(u["hp"] <= 0 for u in end["enemies"]))
    return dict(sp0=sp0, gathered=gathered, eng=eng, iso=iso, behind=behind, lost_a=la, lost_e=le)


def reflection_text(units, won, dead=None):
    """Reasoned reflection: WHY the game was won/lost (facts of this game) and WHAT to do next game.
    Dec 2 (user): 'write reasons for the loss or win and what else we could do next run', not a mere recording."""
    f = game_facts(units, won, dead)
    why, nxt = [], []
    scattered = f["sp0"] > 4
    if f["eng"]:
        o, e, t = f["eng"]
        if o < e:
            why.append(f"we met the enemy outnumbered ({o} vs {e} at step {t})")
            nxt.append("gather every unit before engaging")
        elif o > e:
            why.append(f"we hit first with more units ({o} vs {e} at step {t})")
    if scattered:
        if f["gathered"] is None:
            why.append(f"we started scattered (spread {f['sp0']:.0f}) and never regrouped")
            nxt.append("regroup at the team centre first")
        elif won:
            why.append(f"we regrouped by step {f['gathered']} despite a scattered start")
    if f["iso"] and f["iso"][1] > 5:
        why.append(f"{f['iso'][0]} died alone, {f['iso'][1]:.0f} from the team")
        nxt.append("keep units within 5 of each other")
    if not won and not nxt:   # no positional cause: we lost the damage race
        b = f["behind"]
        why.append(f"we fell behind on hp from step {b} and lost the damage race" if b is not None
                   else "we lost the damage race at the end")
        nxt.append("focus fire one target at a time and pull back badly hurt units")
    if not why:
        why.append("we stayed together and traded well")
    st = start_situation(units[0])
    E = alive(units[0]["enemies"])
    ec = (sum(e["x"] for e in E) / len(E), sum(e["y"] for e in E) / len(E)) if E else st["centre"]
    sit = (f"{st['lineup']}, started {'scattered' if st['spread'] > 4 else 'together'} (spread {st['spread']:.0f}), "
           f"enemy came from the {side_of(st['centre'], ec)}.")
    head = f"{'Won' if won else 'Lost'} ({f['lost_e']} kills, {f['lost_a']} losses) with {sit} Why: " + "; ".join(why[:2]) + "."
    tail = (" Next game: " + ", ".join(dict.fromkeys(nxt[:2])) + ".") if nxt else " Next game: keep this approach: gather, then focus fire together."
    return " ".join((head + tail).split()[:60])


def reflect_prompt(units, won):
    lines, _ = game_record(units)
    st = start_situation(units[0]); E = alive(units[0]["enemies"])
    ec = (sum(e["x"] for e in E) / len(E), sum(e["y"] for e in E) / len(E)) if E else st["centre"]
    sit = (f"Our lineup: {st['lineup']}; we started {'scattered' if st['spread'] > 4 else 'together'} "
           f"(spread {st['spread']:.1f}); the enemy came from the {side_of(st['centre'], ec)}.")
    return ("GAME OVER: your team " + ("WON" if won else "LOST") + ". You are a0, the team leader. " + sit + "\nGame record:\n"
            + "\n".join("  " + l for l in lines[:40])
            + "\nWrite a short team reflection (at most 60 words): our lineup and formation, why we won or lost, and what "
              "the team should do differently (or repeat) in the next game? "
              "Reply as JSON: {\"action\": \"reflect\", \"reflection\": \"...\"}")


def lessons_block(lessons):
    if not lessons:
        return ""
    return "Lessons from your team's recent games (your own reflections):\n" + "\n".join("  - " + x for x in lessons[-3:]) + "\n"


def add_lessons(prompt, lessons):
    blk = lessons_block(lessons)
    key = "You are the team leader:"
    return prompt.replace(key, blk + key, 1) if blk and key in prompt else prompt


# ---------------------------------------------------------------- team messages (Dec 2, user: keep communication)
# Rule bots send no "msg"; we give each teacher decision a short INTENT message describing its own action (what it is
# doing, never advice), and patch the next step's teammate reports so the data matches what the env shows at test.
MOVES = {"move_north": (0, 1), "move_south": (0, -1), "move_east": (1, 0), "move_west": (-1, 0)}


def intent_msg(action, me, U):
    if action.startswith("attack_e"):
        return f"attacking {action[7:]}"
    if action not in MOVES or me is None:
        return None
    A, E = alive(U["allies"]), alive(U["enemies"])
    sp, (cx, cy) = spread(A)
    if sp > 4 and math.dist((me["x"], me["y"]), (cx, cy)) > 3:
        return "regrouping to team centre"
    if E:
        dx, dy = MOVES[action]
        n = min(E, key=lambda e: math.dist((me["x"], me["y"]), (e["x"], e["y"])))
        closer = math.dist((me["x"] + dx, me["y"] + dy), (n["x"], n["y"])) < math.dist((me["x"], me["y"]), (n["x"], n["y"]))
        return f"advancing on e{n['id']}" if closer else "stepping back"
    return "moving to find enemy"


def add_msgs(steps):
    prev = {}
    for s in steps:
        U = s["units"]; by_id = {u["id"]: u for u in U["allies"]}
        for r in s["team_a"]:   # patch teammates' reports with the messages sent last step
            out = []
            for ln in r["prompt"].split("\n"):
                st = ln.strip()
                if st.startswith('{"from":"a'):
                    try:
                        d = json.loads(st)
                        m = prev.get(int(d["from"][1:]))
                        if m:
                            d["msg"] = m
                            ln = ln[:len(ln) - len(ln.lstrip())] + json.dumps(d, separators=(",", ":"))
                    except (json.JSONDecodeError, ValueError, KeyError):
                        pass
                out.append(ln)
            r["prompt"] = "\n".join(out)
        cur = {}
        for r in s["team_a"]:
            try:
                rep = json.loads(r["reply"])
            except json.JSONDecodeError:
                continue
            m = intent_msg(rep.get("action", ""), by_id.get(r["agent"]), U)
            if m:
                rep["msg"] = m; r["reply"] = json.dumps(rep); cur[r["agent"]] = m
        prev = cur


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--llm", action="store_true", help="31B-played games: keep its own plans/messages/lessons; reflection "
                    "from the summary line")
    ap.add_argument("--msgs", action="store_true", help="add intent messages to the teacher's replies and reports")
    ap.add_argument("--reflect", action="store_true", help="add lessons to a0's step-0 prompt and reflection targets")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    n_g = n_w = 0
    for f in sorted(glob.glob(f"{a.src}/*.jsonl")):
        eps = defaultdict(list); summ = {}
        for line in open(f):
            d = json.loads(line)
            (summ.__setitem__(d["episode"], d) if d.get("summary") else eps[d["episode"]].append(d))
        out = open(os.path.join(a.out, os.path.basename(f)), "w")
        lessons, pseudo = [], 10 ** 6
        for k in sorted(eps):
            steps = sorted(eps[k], key=lambda s: s["step"])
            n_g += 1
            if k not in summ:
                continue
            won = bool(summ[k].get("won"))
            prev = list(lessons)
            if a.llm:   # the 31B already wrote plan, messages, reflection and saw its lessons while playing
                rf = summ[k].get("reflection") or {}
                m = re.search(r'"reflection"\s*:\s*"([^"]*)', rf.get("reply") or "")
                if m:
                    pseudo += 1
                    rec = {"agent": 0, "prompt": rf["prompt"], "valid": True,
                           "reply": json.dumps({"action": "reflect", "reflection": " ".join(m.group(1).split()[:60])})}
                    out.write(json.dumps({"episode": pseudo, "step": 0, "reward": 0.0, "units": steps[-1]["units"], "team_a": [rec]}) + "\n")
                    out.write(json.dumps({"episode": pseudo, "summary": True, "won": True, "winner": "A", "return": 20.0,
                                          "scenario": summ[k].get("scenario"), "dead_allies": 0, "dead_enemies": 5}) + "\n")
                if won:
                    n_w += 1
                    for st_ in steps:
                        out.write(json.dumps(st_) + "\n")
                    out.write(json.dumps({kk: vv for kk, vv in summ[k].items() if kk != "reflection"}) + "\n")
                continue
            if a.reflect:   # reflection of EVERY game (won or lost) as its own one-decision pseudo-episode
                units = [s["units"] for s in steps]
                ref = reflection_text(units, won, (summ[k].get("dead_allies") or 0, summ[k].get("dead_enemies") or 0))
                lessons.append(ref)
                rec = {"agent": 0, "prompt": reflect_prompt(units, won), "valid": True,  # reasoned (why + next)
                       "reply": json.dumps({"action": "reflect", "reflection": ref})}
                pseudo += 1
                out.write(json.dumps({"episode": pseudo, "step": 0, "reward": 0.0, "units": steps[-1]["units"], "team_a": [rec]}) + "\n")
                out.write(json.dumps({"episode": pseudo, "summary": True, "won": True, "winner": "A", "return": 20.0,
                                      "scenario": summ[k].get("scenario"), "dead_allies": 0, "dead_enemies": 5}) + "\n")
            if not won:
                continue
            if a.msgs:
                add_msgs(steps)
            if a.reflect:
                for r in steps[0]["team_a"]:
                    if r["agent"] == 0:
                        r["prompt"] = add_lessons(r["prompt"], prev)
            n_w += 1
            plan = plan_text(steps)
            for s in steps:
                for r in s["team_a"]:
                    r["prompt"] = r["prompt"].replace("<<PLAN>>", plan)
                    if s["step"] == 0 and r["agent"] == 0:
                        rep = json.loads(r["reply"]); rep["plan"] = plan; r["reply"] = json.dumps(rep)
                out.write(json.dumps(s) + "\n")
            out.write(json.dumps(summ[k]) + "\n")
    print(f"games {n_g}, won (kept) {n_w}")


if __name__ == "__main__":
    main()


# Dec 3 (user): the student writes its OWN team strategy guide at the start of a game, then plays with it in its
# system prompt. The same header and planner prompt are used for training (from the 31B's self-improvement games)
# and at test time (play.py, SMAC_PLAN_START=1).
PLAN_HDR = "\nTEAM STRATEGY GUIDE (written by your own team at the start of this game; follow it)\n"


def plan_prompt(U0):
    st = start_situation(U0)
    return (f"You are your team's strategist. A new game is starting. Our lineup: {st['lineup']}; we start "
            f"{'scattered' if st['spread'] > 4 else 'together'} (spread {st['spread']:.1f}). The enemy is a team of five "
            "protoss units controlled by the built-in AI; their position is not known yet.\n\n"
            "Write the team strategy guide for this game: at most 5 short, concrete rules that every unit can apply "
            "each step (at most 120 words). Reply only as JSON: {\"guide\": \"1. ... 2. ...\"}")
