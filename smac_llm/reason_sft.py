"""4B "reason, then act" in ONE reply (Dec 1, user: one model with reasoning and acting; priority over other work).

Data: the 31B's hindsight commentary on key moments of TRAINING games (runs/commentary/annotations.jsonl), only moments
it judged GOOD. Sentences that reveal the future (victory, died, killed, later, outcome, "without taking damage", ...)
are removed, so the remaining text only describes the situation and the reason for the move (foresight).
Target = "Analysis: <that text>\\n<JSON action[, msg]>". Kite-bot moments have no message: their target stops after the
action and the opening quote of the next key, without end-of-turn (same "no forgetting messages" rule as train.py).
Starts from a trained player (default awr_unit) and fine-tunes 2 epochs. At test time the model is used unchanged in the
normal game (the parser takes the JSON after the analysis line); generation needs ~160 new tokens.

usage: python -m smac_llm.reason_sft --adapter runs/awr_unit/adapter --out runs/awr_reason
"""
import argparse, json, random, re
from pathlib import Path

import torch

from .game import system_prompt
from .mappo import SysPrompt, _prefix
from .train import load_model, seq_logprobs

FUT = re.compile(r"\b(victor\w*|won|win\w*|lost|loss\w*|died|die[sd]?|death|dead|killed|kill\w*|eliminat\w*|result\w*|"
                 r"contribut\w*|later|subsequent\w*|ended|end of|surviv\w*|outcome|eventual\w*|next \d|following steps|"
                 r"over the next|without (?:the unit )?taking|took|taking (?:no|any) damage|succeed\w*|success\w*)\b", re.I)


def rationale(text):
    return " ".join(s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s and not FUT.search(s))


def build(path):
    out = []
    for d in map(json.loads, open(path)):
        if d.get("verdict") != "good":
            continue
        r = rationale(d["commentary"])
        if not r:
            continue
        act = {"action": d["action"]}
        if d["source"] == "kite_bot":
            tgt, no_end = f"Analysis: {r}\n" + json.dumps(act)[:-1] + ', "', True
        else:
            if d["msg"]:
                act["msg"] = d["msg"]
            tgt, no_end = f"Analysis: {r}\n" + json.dumps(act), False
        out.append({"prompt": d["prompt"], "target": tgt, "no_end": no_end, "file": d["file"], "episode": d["episode"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="runs/commentary/annotations.jsonl")
    ap.add_argument("--adapter", default="runs/awr_unit/adapter")
    ap.add_argument("--out", default="runs/awr_reason")
    ap.add_argument("--model", default="google/gemma-4-E4B-it")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--no-analysis", action="store_true",
                    help="CONTROL (Dec 1): same moments, action-only targets (isolates the reasoning text from the selection)")
    ap.add_argument("--with-commentary", action="store_true",
                    help="Dec 1 (user): ALSO train the commentator task (obs + action + outcome -> commentary) in the same "
                         "LoRA, mixed in each epoch. Test time is unchanged: the model only reasons and acts.")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = build(a.data)
    if a.no_analysis:   # strip the "Analysis: ...\n" line, keep the action target (and its no-end rule) unchanged
        data = [dict(d, target=d["target"].split("\n", 1)[1]) for d in data]
    sysp = system_prompt("struct", None, "unified", builtin_enemy=True, history=True)
    if a.with_commentary:   # task B: the commentator task on all 3,000 annotated moments (training games only)
        from .commentary import SYSTEM as CSYS
        from .commentator_sft import user_text
        for d in map(json.loads, open(a.data)):
            data.append({"chat": [{"role": "system", "content": CSYS}, {"role": "user", "content": user_text(d)}],
                         "target": json.dumps({"commentary": d["commentary"], "verdict": d.get("verdict")}), "no_end": False})
        print(f"+ commentator task: {sum('chat' in d for d in data)} examples", flush=True)
    print(f"{len(data)} reason+act examples; e.g. {data[0]['target'][:200]!r}", flush=True)
    json.dump([d for d in data if "prompt" in d][:20], open(out / "examples.json", "w"), indent=1)
    tok, model = load_model(a.model, a.adapter, 16, train=True)
    model.train(); model.config.use_cache = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    log = open(out / "train_log.jsonl", "a"); step = 0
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
            if step % 100 == 0:
                log.write(json.dumps({"epoch": ep, "step": step, "nll": round(-lp.item(), 3)}) + "\n"); log.flush()
    model.save_pretrained(out / "adapter")
    print("saved", out / "adapter", flush=True)


if __name__ == "__main__":
    main()
