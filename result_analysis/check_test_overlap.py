"""Are the fresh test maps (seeds 400000-400255) disjoint from every game used for TRAINING?
A map is identified by its starting ally composition: sorted (unit type, x, y) at step 0. Scenario ids alone are not
enough: the teacher games and many RL rollouts were played on random maps without a recorded scenario id.
Training sources checked: the 31B teacher games used for SFT/AWR (runs/d31b_c2, runs/e1u_31b_struct) and every
RL / expert-iteration rollout dump (runs/*/episodes.jsonl, runs/ei_v1/gen*/eval_episodes.jsonl)."""
import json, glob, re
SELF = re.compile(r"You are agent a(\d), an? (\w+) at \(([-\d.]+), ([-\d.]+)\)")
def fp_units(units):
    return tuple(sorted((u["type"], round(u["x"], 1), round(u["y"], 1)) for u in units["allies"]))
def fp_prompts(decs):
    seen = {}
    for d in decs:
        if str(d.get("t")) not in ("0",):
            continue
        m = SELF.search(d["prompt"])
        if m: seen[m[1]] = (m[2], round(float(m[3]), 1), round(float(m[4]), 1))
    return tuple(sorted(seen.values())) if seen else None
def play_games(pat):
    out = []
    for f in glob.glob(pat):
        first, scen = None, None
        for l in open(f):
            r = json.loads(l)
            if r.get("summary"):
                if first: out.append((r.get("scenario"), fp_units(first["units"])))
                first = None
            elif first is None and "units" in r:
                first = r
    return out
test = {fp: s for s, fp in play_games("runs/teacher31b_fresh256/*.jsonl")}
print(f"fresh test maps: {len(test)} distinct starting compositions (from {len(set(test.values()))} scenario ids)")
hits, n = [], 0
for src in ["runs/d31b_c2/*.jsonl", "runs/e1u_31b_struct/*.jsonl"]:
    for s, fp in play_games(src):
        n += 1
        if fp in test: hits.append((src, s, test[fp]))
m = 0; nid = 0
for f in glob.glob("runs/*/episodes.jsonl") + glob.glob("runs/ei_v1/gen*/eval_episodes.jsonl"):
    for l in open(f):
        e = json.loads(l)
        if e.get("team", "A") != "A": continue
        m += 1
        sc = e.get("scenario")
        if sc is not None and 400000 <= int(sc) < 400256: hits.append((f, sc, "scenario id"))
        fp = fp_prompts(e.get("decisions", []))
        if fp is None: nid += 1; continue
        # prompts give unit type + position for each agent; compare with the test fingerprints
        if fp in test: hits.append((f, sc, test[fp]))
print(f"checked {n} teacher training games and {m} RL/EI rollout games ({nid} without step-0 prompts)")
print("overlaps:", len(hits)); [print("  ", h) for h in hits[:10]]
