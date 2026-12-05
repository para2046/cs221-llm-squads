"""KTO post-training with good / bad decisions (Dec 1, user: "use positive AND negative samples; DPO?").

True DPO needs two answers to the SAME prompt; our games diverge after step 0 and SC2 cannot be rewound, so we use KTO
(Ethayarajh et al. 2024), which learns from UNPAIRED desirable / undesirable examples with the same reference-model
formulation as DPO.

Data: the player's OWN games on TRAINING maps (default: runs/awr_iter/data = awr_unit, 64 maps x 4 plays, seeds 600000+).
Label of a decision = sign of its advantage: return (reward v2 + per-unit damage credit, coef 3) minus the SAME-MAP
baseline (mean return at that step over the plays of that map). Top/bottom `--frac` of decisions = desirable/undesirable.
Policy and frozen reference both start from `--adapter` (awr_unit).
Loss: r = log pi(y|x) - log pi_ref(y|x) (sum over the reply tokens); z = running mean of r (detached, >= 0);
  desirable: 1 - sigmoid(beta * (r - z));  undesirable: 1 - sigmoid(beta * (z - r)).

usage: python -m smac_llm.kto --data runs/awr_iter/data --adapter runs/awr_unit/adapter --out runs/awr_kto
"""
import argparse, json, random
from pathlib import Path

import torch

from . import train as T
from .train import chat_prefix, load_model, seq_logprobs


def labelled(data_dirs, coef, frac):
    T.TEACHER_REWARD[0] = "v2"
    data = T.load_teacher(data_dirs, 0.99, keep_say=True)
    ret = [d["rtg"] + coef * d["rtg_dmg"] for d in data]
    grp = {}
    for d, r in zip(data, ret):
        grp.setdefault((d["scen"], d["t"]), {}).setdefault(d["ep"], []).append(r)
    base = {k: sum(sum(v) / len(v) for v in eps.values()) / len(eps) for k, eps in grp.items() if len(eps) >= 2}
    rows = [(r - base[(d["scen"], d["t"])], d) for d, r in zip(data, ret) if (d["scen"], d["t"]) in base]
    rows.sort(key=lambda x: x[0])
    n = int(len(rows) * frac)
    bad = [dict(d, good=False, adv=a) for a, d in rows[:n]]
    good = [dict(d, good=True, adv=a) for a, d in rows[-n:]]
    return good, bad, len(data), len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["runs/awr_iter/data"])
    ap.add_argument("--adapter", default="runs/awr_unit/adapter")
    ap.add_argument("--out", default="runs/awr_kto")
    ap.add_argument("--model", default="google/gemma-4-E4B-it")
    ap.add_argument("--frac", type=float, default=0.3)
    ap.add_argument("--max-examples", type=int, default=12000)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--dmg-coef", type=float, default=3.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--save-every", type=int, default=0, help="also save the adapter every N optimizer steps")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    good, bad, n_all, n_cov = labelled(a.data, a.dmg_coef, a.frac)
    rnd = random.Random(0)
    k = a.max_examples // 2
    ex = rnd.sample(good, min(k, len(good))) + rnd.sample(bad, min(k, len(bad)))
    rnd.shuffle(ex)
    stats = {"decisions": n_all, "with_same_map_baseline": n_cov, "desirable": len(good), "undesirable": len(bad),
             "train_examples": len(ex), "adv_good_min": round(min(d["adv"] for d in good), 3),
             "adv_bad_max": round(max(d["adv"] for d in bad), 3)}
    print("kto data", json.dumps(stats), flush=True)
    json.dump(stats, open(out / "data_stats.json", "w"), indent=1)
    if a.dry_run:
        return
    from .game import system_prompt   # same system prompt and channel as the env server used for these games
    T.SYSTEM.update(text=system_prompt("struct", None, "unified", builtin_enemy=True, history=True), channel="struct")
    tok, model = load_model(a.model, a.adapter, 16, train=True)
    model.load_adapter(a.adapter, adapter_name="ref", is_trainable=False)
    model.set_adapter("default")
    model.train(); model.config.use_cache = False
    params = [p for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr)
    z, log, step = 0.0, open(out / "train_log.jsonl", "a"), 0
    for i in range(0, len(ex), a.batch):
        b = ex[i:i + a.batch]
        pre = [chat_prefix(tok, d["prompt"]) for d in b]; tgt = [d["target"] for d in b]
        nd = [d.get("prefix_only", False) for d in b]
        with torch.no_grad():
            model.set_adapter("ref"); lr_ = seq_logprobs(model, tok, pre, tgt, no_end=nd); model.set_adapter("default")
        lp = seq_logprobs(model, tok, pre, tgt, no_end=nd)
        r = lp - lr_
        z = 0.95 * z + 0.05 * max(float(r.detach().mean()), 0.0)
        g = torch.tensor([d["good"] for d in b], device=r.device)
        loss = torch.where(g, 1 - torch.sigmoid(a.beta * (r - z)), 1 - torch.sigmoid(a.beta * (z - r))).mean()
        (loss / a.grad_accum).backward(); step += 1
        if step % a.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad()
            if a.save_every and (step // a.grad_accum) % a.save_every == 0:
                model.save_pretrained(out / "adapter_partial", selected_adapters=["default"])
                json.dump({"examples_seen": i + len(b)}, open(out / "adapter_partial" / "progress.json", "w"))
        if step % 50 == 0:
            log.write(json.dumps({"step": step, "loss": round(loss.item(), 4), "z": round(z, 4),
                                  "r_good": round(float(r[g].mean()), 3) if g.any() else None,
                                  "r_bad": round(float(r[~g].mean()), 3) if (~g).any() else None}) + "\n"); log.flush()
    model.save_pretrained(out / "adapter", selected_adapters=["default"])
    print("saved", out / "adapter", flush=True)


if __name__ == "__main__":
    main()
