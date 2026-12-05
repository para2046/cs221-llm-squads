"""Train a SEPARATE 4B commentator (Dec 1, user: "train a commentator model on its own first").

Data: runs/commentary/annotations.jsonl (31B commentary on key moments of training games; smac_llm/commentary.py).
Input  = the commentator system prompt + what the unit saw + its decision + what happened next (same as the 31B got).
Target = the 31B's JSON {"commentary": ..., "verdict": ...}.
Split by GAME (10% of games held out). Evaluation on the held-out moments, for the untrained E4B and the trained
commentator: verdict agreement with the 31B (good / bad / unclear) and JSON validity; sample commentaries are saved.

usage: python -m smac_llm.commentator_sft --data runs/commentary/annotations.jsonl --out runs/commentator
"""
import argparse, json, random, re
from pathlib import Path

import torch

from .commentary import SYSTEM
from .train import load_model, seq_logprobs


RESULT = __import__("re").compile(r"\b(victor\w*|won|win\w*|lost the|loss|eventual\w*|the game|overall|final)\b", __import__("re").I)


def to_live(data):
    """LIVE version of the data (Dec 1): the commentator only sees the NEXT 1 STEP (recomputed from the game log) and no
    game result -- exactly what it sees during play; target sentences about the game result are removed."""
    import collections, re
    games = collections.defaultdict(dict)
    for d in data:
        games[d["file"]].setdefault(d["episode"], None)
    steps_of = {}
    for f, eps in games.items():
        cur, ep_steps = [], {}
        for line in open(f):
            r = json.loads(line)
            if r.get("summary"):
                ep_steps[r.get("episode")] = cur; cur = []
            else:
                cur.append(r)
        for e in eps:
            steps_of[(f, e)] = {s_["step"]: s_ for s_ in ep_steps.get(e, [])}
    hp = lambda u: (u["hp"] + u["sh"]) if u["hp"] > 0 else 0.0
    out = []
    for d in data:
        S = steps_of.get((d["file"], d["episode"]), {})
        s0, s1 = S.get(d["step"]), S.get(d["step"] + 1)
        if not s0 or not s1 or "units" not in s0 or "units" not in s1:
            continue
        u0 = next((u for u in s0["units"]["allies"] if str(u["id"]) == str(d["agent"])), None)
        u1 = next((u for u in s1["units"]["allies"] if str(u["id"]) == str(d["agent"])), None)
        if not u0 or not u1:
            continue
        e1 = {e["id"]: e for e in s1["units"]["enemies"]}
        kills = sum(1 for e in s0["units"]["enemies"] if e["hp"] > 0 and e["id"] in e1 and e1[e["id"]]["hp"] <= 0)
        outcome = (f"Over the next 1 step: this unit's HP+shield went {round(hp(u0))} -> {round(hp(u1))}"
                   + (" (it died)" if u1["hp"] <= 0 else "") + f"; enemy units killed by the team: {kills}. The game is still in progress.")
        com = " ".join(x for x in re.split(r"(?<=[.!?])\s+", d["commentary"].strip()) if x and not RESULT.search(x))
        if com:
            out.append(dict(d, outcome=outcome, commentary=com))
    return out


def user_text(d):
    return (f"WHAT THE UNIT SAW:\n{d['prompt']}\n\nITS DECISION: action {d['action']}"
            + (f', message "{d["msg"]}"' if d["msg"] else ", no message") + f"\n\nWHAT HAPPENED NEXT: {d['outcome']}")


def prefix(tok, d):
    return tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text(d)}],
                                   tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def evaluate(model, tok, items, tag, out):
    model.eval(); model.config.use_cache = True
    agree = valid = 0; rows = []
    for i in range(0, len(items), 8):
        b = items[i:i + 8]
        enc = tok([prefix(tok, d) for d in b], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        g = model.generate(**enc, max_new_tokens=160, do_sample=False)
        for d, seq in zip(b, g):
            txt = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True)
            m = re.search(r"\{.*\}", txt, re.S)
            try:
                p = json.loads(m[0]) if m else None
            except Exception:
                p = None
            ok = isinstance(p, dict) and isinstance(p.get("commentary"), str)
            valid += ok
            agree += ok and p.get("verdict") == d.get("verdict")
            rows.append({"source": d["source"], "kinds": d["kinds"], "action": d["action"], "outcome": d["outcome"],
                         "teacher_31b": d["commentary"], "teacher_verdict": d.get("verdict"),
                         "model": p.get("commentary") if ok else txt[:300], "model_verdict": p.get("verdict") if ok else None})
    res = {"tag": tag, "n": len(items), "json_valid": round(valid / len(items), 3), "verdict_agree": round(agree / len(items), 3)}
    print("eval", json.dumps(res), flush=True)
    with open(out / f"eval_{tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="runs/commentary/annotations.jsonl")
    ap.add_argument("--out", default="runs/commentator")
    ap.add_argument("--model", default="google/gemma-4-E4B-it")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--live", action="store_true", help="train the LIVE commentator (1-step outcome, no game result)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = [json.loads(l) for l in open(a.data)]
    if a.live:
        data = to_live(data)
        print(f"live data: {len(data)} moments (1-step outcome, no game result)", flush=True)
    gids = sorted({(d["file"], d["episode"]) for d in data}); random.Random(0).shuffle(gids)
    held = set(gids[: max(1, len(gids) // 10)])
    test = [d for d in data if (d["file"], d["episode"]) in held]; train = [d for d in data if (d["file"], d["episode"]) not in held]
    print(f"train {len(train)} moments, held-out {len(test)} moments ({len(held)} games)", flush=True)
    tok, model = load_model(a.model, None, 16, train=True)
    tok.padding_side = "left"
    res = [evaluate(model, tok, test, "untrained", out)]
    model.train(); model.config.use_cache = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    log = open(out / "train_log.jsonl", "a"); step = 0
    for ep in range(a.epochs):
        random.Random(ep).shuffle(train)
        for d in train:
            tgt = json.dumps({"commentary": d["commentary"], "verdict": d.get("verdict")})
            lp = seq_logprobs(model, tok, [prefix(tok, d)], [tgt])
            (-(lp.sum()) / a.grad_accum).backward(); step += 1
            if step % a.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); opt.zero_grad()
            if step % 200 == 0:
                log.write(json.dumps({"epoch": ep, "step": step, "nll": round(-lp.item(), 3)}) + "\n"); log.flush()
    model.save_pretrained(out / "adapter")
    res.append(evaluate(model, tok, test, "trained", out))
    json.dump(res, open(out / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
