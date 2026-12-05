"""Commentator dataset (Dec 1, user idea: "a game commentator explains the play so a model can learn from it").

For KEY MOMENTS in recorded TRAINING games (kite rule bot: runs/kite_train; Gemma 31B teacher: runs/d31b_c2,
runs/e1u_31b_struct; never DEV or TEST maps), the 31B writes a short commentary on one unit's decision. It is shown
  - the unit's own observation (exactly what the unit saw), its action and message,
  - what actually happened over the next 3 steps (its HP, damage it dealt, kills, its death) and the game result,
and asked why the move was good or bad. The commentator is told only the game rules (system prompt of the game); no
tactics are written by us (docs: no injected tactics). Grounding on the actual outcome limits invented reasons.

Key moments (per unit decision): a kill by this unit in the next step, this unit's death within 3 steps, a move while
at < 30% HP+shield with an enemy visible (retreat), or a change of attack target. Sampled evenly by source and kind.

usage: python -m smac_llm.commentary --out runs/commentary/annotations.jsonl --n 3000 [--workers 8] [--dry-run 5]
"""
import argparse, glob, json, os, random, re, threading
from concurrent.futures import ThreadPoolExecutor

ACT = re.compile(r'"action"\s*:\s*"(\w+)"')
MSG = re.compile(r'"msg"\s*:\s*"([^"]*)"')
SOURCES = {"kite_bot": ["runs/kite_train"], "teacher31b": ["runs/d31b_c2", "runs/e1u_31b_struct"]}
SYSTEM = ("You are a StarCraft II commentator analysing a recorded 5-vs-5 Protoss battle between a squad of 5 units "
          "(ours, each unit decides independently from its own local view and can send teammates a short message) and the "
          "game's built-in AI. You are shown what ONE of our units saw, what it decided, and what actually happened next. "
          "Explain in 2-3 sentences why this decision was good or bad in this situation, referring only to facts in the "
          "observation and the outcome. Reply with ONLY {\"commentary\": \"...\", \"verdict\": \"good\"|\"bad\"|\"unclear\"}.")


def hp(u):
    return (u["hp"] + u["sh"]) if u["hp"] > 0 else 0.0


def games(paths):
    for pat in paths:
        for f in sorted(glob.glob(f"{pat}/*.jsonl")):
            steps = []
            for line in open(f):
                r = json.loads(line)
                if r.get("summary"):
                    if steps and all("units" in s for s in steps):
                        yield f, r, steps
                    steps = []
                else:
                    steps.append(r)


def key_moments(src, paths):
    out = []
    for f, sm, steps in games(paths):
        last_target = {}
        for i, st in enumerate(steps):
            for r in (st.get("team_a") or st.get("agents") or []):
                a = str(r.get("agent"))
                m = ACT.search(r.get("reply") or "")
                if not m or str(r.get("valid")) != "True":
                    continue
                act = m[1]
                me = next((u for u in st["units"]["allies"] if str(u["id"]) == a), None)
                if not me or me["hp"] <= 0:
                    continue
                fut = steps[i + 1:i + 4]
                nxt = fut[0]["units"] if fut else None
                kinds = []
                if act.startswith("attack_e") and nxt:
                    k = int(act[8:])
                    e0 = next((e for e in st["units"]["enemies"] if e["id"] == k), None)
                    e1 = next((e for e in nxt["enemies"] if e["id"] == k), None)
                    if e0 and e1 and e0["hp"] > 0 and e1["hp"] <= 0:
                        kinds.append("kill")
                    if last_target.get(a) not in (None, act):
                        kinds.append("switch")
                    last_target[a] = act
                frac = hp(me) / ((me["hp_max"] + me["sh_max"]) or 1)
                if act.startswith("move") and frac < 0.3 and "Visible enemies: none" not in (r.get("prompt") or ""):
                    kinds.append("retreat")
                if any(next((u for u in s["units"]["allies"] if str(u["id"]) == a), {"hp": 1})["hp"] <= 0 for s in fut):
                    kinds.append("death")
                if not kinds:
                    continue
                # factual outcome over the next 3 steps
                mine = [next((u for u in s["units"]["allies"] if str(u["id"]) == a), None) for s in fut]
                hp_after = [round(hp(u)) for u in mine if u]
                dead_at = next((j + 1 for j, u in enumerate(mine) if u and u["hp"] <= 0), None)
                kills = sum(1 for e in st["units"]["enemies"] if e["hp"] > 0 and fut and
                            next((x for x in fut[-1]["units"]["enemies"] if x["id"] == e["id"]), {"hp": 1})["hp"] <= 0)
                outcome = (f"Over the next {len(fut)} steps: this unit's HP+shield went {round(hp(me))} -> "
                           f"{' -> '.join(map(str, hp_after)) or 'n/a'}" + (f" (it died {dead_at} step(s) later)" if dead_at else "") +
                           f"; enemy units killed by the team: {kills}. "
                           f"The game was {'WON' if sm.get('won') else 'LOST'} by our squad in {len(steps)} steps.")
                msg = (MSG.search(r.get("reply") or "") or [None, ""])[1]
                out.append(dict(source=src, file=f, episode=sm.get("episode"), scenario=sm.get("scenario"), step=st["step"],
                                agent=a, kinds=kinds, action=act, msg=msg, prompt=r["prompt"], outcome=outcome,
                                won=bool(sm.get("won"))))
    return out


def ask(client, model, item):
    user = (f"WHAT THE UNIT SAW:\n{item['prompt']}\n\nITS DECISION: action {item['action']}"
            + (f', message "{item["msg"]}"' if item["msg"] else ", no message") + f"\n\nWHAT HAPPENED NEXT: {item['outcome']}")
    for _ in range(3):
        try:
            r = client.chat.completions.create(model=model, temperature=0.3, max_tokens=200,
                                               messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
            txt = r.choices[0].message.content or ""
            m = re.search(r"\{.*\}", txt, re.S)
            d = json.loads(m[0]) if m else None
            if d and isinstance(d.get("commentary"), str) and d["commentary"].strip():
                return d, (r.usage.prompt_tokens, r.usage.completion_tokens) if r.usage else (0, 0)
        except Exception as ex:   # retry on API / parse errors
            err = str(ex)[:200]
    return None, (0, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", type=int, default=0)
    ap.add_argument("--model", default="google/gemma-4-31b-it")
    a = ap.parse_args()
    rnd = random.Random(0)
    pool = []
    for src, paths in SOURCES.items():
        km = key_moments(src, paths)
        by_kind = {}
        for x in km:
            by_kind.setdefault(x["kinds"][0], []).append(x)
        print(src, {k: len(v) for k, v in by_kind.items()}, flush=True)
        per = a.n // (2 * len(by_kind))
        for v in by_kind.values():
            pool += rnd.sample(v, min(per, len(v)))
    rnd.shuffle(pool)
    if a.dry_run:
        pool = pool[:a.dry_run]
    from openai import OpenAI
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"], timeout=60, max_retries=0)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        done = {(d["file"], d["episode"], d["step"], d["agent"]) for d in map(json.loads, open(a.out))}
    lock, tok, n_ok = threading.Lock(), [0, 0], [0]
    f = open(a.out, "a")

    def work(item):
        if (item["file"], item["episode"], item["step"], item["agent"]) in done:
            return
        d, (pi, co) = ask(client, a.model, item)
        with lock:
            tok[0] += pi; tok[1] += co
            if d:
                f.write(json.dumps({**item, "commentary": d["commentary"], "verdict": d.get("verdict")}) + "\n"); f.flush()
                n_ok[0] += 1
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, pool))
    print(f"annotated {n_ok[0]} of {len(pool)}; tokens in {tok[0]}, out {tok[1]}", flush=True)


if __name__ == "__main__":
    main()
