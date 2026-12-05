"""Player that READS feedback (Dec 1, user: commentary as part of the observation, trained with TEACHER FORCING).

For each commented moment (unit u, step t) in the TRAINING games (runs/commentary/annotations.jsonl), take u's own
decision at step t+1 from the game log. Its observation gets the line
    FEEDBACK ON YOUR LAST MOVE: <gold 31B commentary on move t, game-result sentences removed>
inserted before "Legal actions:" (exactly where mappo.py --feedback-adapter puts the live 4B commentator's text at test
time). Target = the logged reply at t+1. Kite-bot replies (no message) use the action-only prefix target, as in train.py.
Starts from a trained player (default awr_unit); 2 epochs.

usage: python -m smac_llm.feedback_sft --adapter runs/awr_unit/adapter --out runs/awr_fb
"""
import argparse, json, random, re
from pathlib import Path

import torch

from .commentator_sft import RESULT
from .game import system_prompt
from .mappo import SysPrompt, _prefix
from .train import canonical_reply, load_model, seq_logprobs


def build(path):
    ann = [json.loads(l) for l in open(path)]
    logs = {}
    for f in {d["file"] for d in ann}:
        cur, eps = [], {}
        for line in open(f):
            r = json.loads(line)
            if r.get("summary"):
                eps[r.get("episode")] = {s["step"]: s for s in cur}; cur = []
            else:
                cur.append(r)
        logs[f] = eps
    out = []
    for d in ann:
        nxt = logs[d["file"]].get(d["episode"], {}).get(d["step"] + 1)
        if not nxt:
            continue
        r = next((x for x in (nxt.get("team_a") or nxt.get("agents") or []) if str(x.get("agent")) == str(d["agent"])), None)
        if not r or str(r.get("valid")) != "True":
            continue
        tgt = canonical_reply(r["reply"], True)
        if not tgt:
            continue
        no_end = d["source"] == "kite_bot"
        if no_end:
            tgt = tgt[:-1] + ', "'
        com = " ".join(x for x in re.split(r"(?<=[.!?])\s+", d["commentary"].strip()) if x and not RESULT.search(x))
        if not com:
            continue
        head, sep, tail = r["prompt"].rpartition("Legal actions:")
        prompt = (head + f"FEEDBACK ON YOUR LAST MOVE: {com}\n" + sep + tail) if sep else r["prompt"] + f"\nFEEDBACK ON YOUR LAST MOVE: {com}"
        out.append({"prompt": prompt, "target": tgt, "no_end": no_end, "verdict": d.get("verdict")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="runs/commentary/annotations.jsonl")
    ap.add_argument("--adapter", default="runs/awr_unit/adapter")
    ap.add_argument("--out", default="runs/awr_fb")
    ap.add_argument("--model", default="google/gemma-4-E4B-it")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--self-commentary", action="store_true",
                    help="Dec 1 (user): ALSO learn to write the feedback itself (live commentator task, teacher = 31B gold "
                         "commentary). At test the SAME model comments on its own key moves (--feedback-adapter = itself)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = build(a.data)
    sysp = system_prompt("struct", None, "unified", builtin_enemy=True, history=True)
    if a.self_commentary:
        from .commentary import SYSTEM as CSYS
        from .commentator_sft import to_live, user_text
        live = to_live([json.loads(l) for l in open(a.data)])
        for d in live:
            data.append({"chat": [{"role": "system", "content": CSYS}, {"role": "user", "content": user_text(d)}],
                         "target": json.dumps({"commentary": d["commentary"], "verdict": d.get("verdict")}), "no_end": False,
                         "verdict": None})
        print(f"+ self-commentary task: {len(live)} examples", flush=True)
    print(f"{sum('prompt' in d for d in data)} teacher-forced feedback examples (verdicts {sum(d['verdict']=='good' for d in data)} good / "
          f"{sum(d['verdict']=='bad' for d in data)} bad)", flush=True)
    json.dump([d for d in data if "prompt" in d][:10], open(out / "examples.json", "w"), indent=1)
    tok, model = load_model(a.model, a.adapter, 16, train=True)
    model.train(); model.config.use_cache = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    step = 0
    for ep in range(a.epochs):
        random.Random(ep).shuffle(data)
        for d in data:
            pre = (tok.apply_chat_template(d["chat"], tokenize=False, add_generation_prompt=True) if "chat" in d
                   else _prefix(tok, SysPrompt(d["prompt"], sysp)))
            lp = seq_logprobs(model, tok, [pre], [d["target"]], no_end=[d["no_end"]])
            (-(lp.sum()) / a.grad_accum).backward(); step += 1
            if step % a.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); opt.zero_grad()
    model.save_pretrained(out / "adapter")
    print("saved", out / "adapter", flush=True)


if __name__ == "__main__":
    main()
