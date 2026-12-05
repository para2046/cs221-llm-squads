"""Dec 2: Gemma 31B writes the LANGUAGE of the regroup-bot games (actions stay the bot's):
  plan        a0's step-0 team plan, from a0's step-0 observation (+ lessons) and a hindsight summary of what the team
              then actually did; only information visible at step 0, so plan and actions agree.
  reflection  after every game (won or lost), from the factual game record (lineup, formation, first contact, deaths).
Lessons = the last 3 reflections of the games before it in the same file (a sequence of 8 maps).
Messages = intent messages (par_data.add_msgs). Output in the same format as par_data (won games + reflection
pseudo-episodes). usage: python -m smac_llm.par_annotate --src runs/par_raw2 --out runs/par_ann"""
import argparse, glob, json, os, re, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from .par_data import add_lessons, add_msgs, alive, reflect_prompt, spread

MODEL = "google/gemma-4-31b-it"


def call(client, prompt, tokens=[0, 0]):
    for k in range(8):
        try:
            r = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}],
                                               temperature=0.7, max_tokens=300)
            u = r.usage; tokens[0] += u.prompt_tokens or 0; tokens[1] += u.completion_tokens or 0
            return r.choices[0].message.content or ""
        except Exception as e:
            time.sleep(2 + 2 * k)
    return ""


def field(text, key):
    m = re.search(r'"%s"\s*:\s*"([^"]*)' % key, text or "")
    return " ".join(m.group(1).split()) if m else None


def did(steps):
    U0 = steps[0]["units"]; sp0, _ = spread(alive(U0["allies"]))
    if sp0 > 4:
        g = next(((s["step"], spread(alive(s["units"]["allies"]))[1]) for s in steps
                  if spread(alive(s["units"]["allies"]))[0] <= 4), None)
        first = (f"the scattered units first walked to the team centre and gathered at ({g[1][0]:.0f}, {g[1][1]:.0f}) "
                 f"by step {g[0]}, and only then fought" if g else "the units walked toward the team centre while fighting")
    else:
        first = "the units stayed together and engaged as one group"
    return (first + "; in the fight every unit attacked the weakest enemy in its range (focus fire), and a unit that "
            "had just been hit stepped back while its weapon reloaded.")


PLAN_ASK = ("\n\n---\nYou are a0, the team leader, at step 0 (observation above). In this game your team then did the "
            "following: {did}\nWrite the team plan (at most 40 words) that you, a0, would write NOW at step 0 so that the "
            "team does exactly this. Use only information visible above (do not name enemies nobody can see); you may "
            "use the lessons if any. Reply only as JSON: {{\"plan\": \"...\"}}")


def do_file(f, out_dir, client):
    eps = defaultdict(list); summ = {}
    for line in open(f):
        d = json.loads(line)
        (summ.__setitem__(d["episode"], d) if d.get("summary") else eps[d["episode"]].append(d))
    out = open(os.path.join(out_dir, os.path.basename(f)), "w")
    lessons, pseudo, n = [], 10 ** 6, 0
    import random; rnd = random.Random(os.path.basename(f))
    for k in sorted(eps):
        if k not in summ:
            continue
        steps = sorted(eps[k], key=lambda s: s["step"]); won = bool(summ[k].get("won"))
        prev = list(lessons)
        units = [s["units"] for s in steps]
        rp = reflect_prompt(units, won)
        rt = call(client, rp)
        ref = field(rt, "reflection")
        if ref:
            ref = " ".join(ref.split()[:60]); lessons.append(ref)
            pseudo += 1
            rec = {"agent": 0, "prompt": rp, "valid": True, "reply": json.dumps({"action": "reflect", "reflection": ref})}
            out.write(json.dumps({"episode": pseudo, "step": 0, "reward": 0.0, "units": steps[-1]["units"], "team_a": [rec]}) + "\n")
            out.write(json.dumps({"episode": pseudo, "summary": True, "won": True, "winner": "A", "return": 20.0,
                                  "scenario": summ[k].get("scenario"), "dead_allies": 0, "dead_enemies": 5}) + "\n")
        if not won:
            continue
        a0 = next(r for r in steps[0]["team_a"] if r["agent"] == 0)
        # Dec 2 (user): mix plans written WITH lessons and WITHOUT (start of a series / no experience yet):
        # the first game of each 8-game series has none; drop them in another 25% -> about 1/3 of plans without lessons
        if rnd.random() < 0.25:
            prev = []
        a0["prompt"] = add_lessons(a0["prompt"], prev)
        plan = field(call(client, a0["prompt"] + PLAN_ASK.format(did=did(steps))), "plan")
        if not plan:
            continue
        plan = " ".join(plan.split()[:40])
        for s in steps:
            for r in s["team_a"]:
                r["prompt"] = r["prompt"].replace("<<PLAN>>", plan)
        rep = json.loads(a0["reply"]); rep["plan"] = plan; a0["reply"] = json.dumps(rep)
        add_msgs(steps)
        for s in steps:
            out.write(json.dumps(s) + "\n")
        out.write(json.dumps(summ[k]) + "\n"); n += 1
    return n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    from openai import OpenAI
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    files = sorted(glob.glob(f"{a.src}/*.jsonl"))[: a.limit or None]
    with ThreadPoolExecutor(16) as ex:
        n = sum(ex.map(lambda f: do_file(f, a.out, client), files))
    print(f"won games annotated: {n}; tokens {call.__defaults__[0]}")


if __name__ == "__main__":
    main()
