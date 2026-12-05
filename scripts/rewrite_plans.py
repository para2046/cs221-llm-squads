"""Dec 3 (user: "把教训的话用 plan 的语言改写下"). For every selected self-improvement game, the 31B itself rewrites the
guide it played with into a PLAN FOR THIS GAME, written as if before the game (only start information), keeping what
worked in this game and fixing what failed. Teacher-written content only; no human tactics. Output: a copy of
runs/selfimprove_train in runs/selfimprove_train_plan with summary["guide_before"] = the rewritten plan
(original kept as guide_orig) and guide_mid removed, so actions are conditioned on the same plan all game."""
import glob, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
from smac_llm.par_data import game_record, start_situation, alive, side_of
SRC, DST = "runs/selfimprove_train", "runs/selfimprove_train_plan"
os.makedirs(DST, exist_ok=True)
cli = OpenAI(base_url=os.environ.get("REWRITE_URL", "https://openrouter.ai/api/v1"), api_key=os.environ.get("REWRITE_KEY") or os.environ["OPENROUTER_API_KEY"])
MODEL = os.environ.get("REWRITE_MODEL", "google/gemma-4-31b-it")

def one(f):
    out = os.path.join(DST, os.path.basename(f))
    if os.path.exists(out):
        return "skip"
    lines = [json.loads(l) for l in open(f)]
    steps = [x for x in lines if not x.get("summary")]; sm = [x for x in lines if x.get("summary")][0]
    g = sm.get("guide_before") or ""
    new = None
    if steps and g:
        U = [s["units"] for s in steps]
        rec, _ = game_record(U); st0 = start_situation(U[0])
        p = ("You are your team's strategist. Below is a game your team just played; it " + ("WON" if sm["won"] else "LOST")
             + f". Our lineup: {st0['lineup']}; we started {'scattered' if st0['spread'] > 4 else 'together'} (spread {st0['spread']:.1f}).\n"
             "Strategy guide the team played with:\n" + g + "\nGame record:\n" + "\n".join("  " + l for l in rec[:40])
             + "\n\nRewrite the guide as the PLAN FOR THIS GAME, written as it should have been written BEFORE the game started: "
               "use only what was known at the start (our lineup and whether we start scattered or together; the enemy "
               "position was unknown), keep what worked in this game and fix what failed. At most 5 short, concrete rules "
               "that every unit can apply each step (at most 120 words). Reply only as JSON: {\"guide\": \"1. ... 2. ...\"}")
        for _ in range(4):
            try:
                r = cli.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": p}],
                                                temperature=0.3, max_tokens=600)
                m = re.search(r'"guide"\s*:\s*"((?:[^"\\]|\\.)*)"', r.choices[0].message.content or "", re.S)
                if m:
                    new = " ".join(m.group(1).replace("\\n", " ").split()[:140]); break
            except Exception as e:
                print("err", e, file=sys.stderr)
    sm2 = dict(sm, guide_orig=g, guide_before=new or g, plan_rewritten=bool(new))
    with open(out, "w") as o:
        for x in lines:
            if x.get("summary"):
                o.write(json.dumps(sm2) + "\n")
            else:
                x.pop("guide_mid", None); o.write(json.dumps(x) + "\n")
    return "ok" if new else "kept"

fs = sorted(glob.glob(f"{SRC}/*.jsonl"))
fs = [f for f in fs if not f.endswith("manifest.jsonl")]
with ThreadPoolExecutor(12) as ex:
    res = list(ex.map(one, fs))
print({k: res.count(k) for k in set(res)})
