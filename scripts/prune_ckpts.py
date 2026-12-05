"""Delete model checkpoints we do not need (user request 2026-11-20: keep only reported experiments, keep every
few rounds, stay under 50% of the 50 GB home quota). Only adapter_* dirs and critic_*.pt files are touched;
logs and episode files stay.
KEEP rules:
  runs/awr_c2                          SFT model (reported; also the KL reference)
  runs/mappo_full                      reported MAPPO: every 4th round + it23 (final)
  runs/mappo_v2, runs/grpo_v2, runs/ei_v1   live campaign: every 4th round + latest + any in dev64.txt
  runs/grpo_ai_full                    campaign base only: it23
Everything else under runs/ is unreported: all its checkpoints are deleted.
usage: python scripts/prune_ckpts.py [--yes]   (dry run without --yes)
"""
import os, re, shutil, sys
from pathlib import Path
R = Path("runs"); EVERY = 4
# best dev-scored checkpoint per arm (dev128 preferred over the older, noisier dev64)
best = {}
for f in ("runs/campaign/dev64.txt", "runs/campaign/dev128.txt"):
    if Path(f).exists():
        for l in open(f):
            x = l.split()
            if len(x) == 4:
                sc = float(x[2]) + (1.0 if "dev128" in f else 0.0)
                if x[0] not in best or sc >= best[x[0]][0]: best[x[0]] = (sc, Path(x[3]).resolve())
dev = {v[1] for v in best.values()}
# never delete an adapter that a queued/finished evaluation task refers to (runs/campaign/tasks/*)
for t in Path("runs/campaign/tasks").glob("*") if Path("runs/campaign/tasks").exists() else []:
    x = t.read_text().split()
    if x and x[0] != "none": dev.add(Path(x[0]).resolve())
def it(p): m = re.search(r"_it(\d+)", p.name); return int(m[1]) if m else None
def last_round(root):  # expert-iteration dirs: runs/ei_v1/roundK/adapter
    ks = [int(d.name[5:]) for d in (R / root.parts[1]).glob("round*") if d.name[5:].isdigit()]
    return max(ks) if ks else None
plan, keep = [], []
for root, dirs, files in os.walk(R):
    root = Path(root)
    cks = [root / d for d in dirs if d.startswith("adapter")] + [root / f for f in files if f.endswith(".pt")]
    dirs[:] = [d for d in dirs if not d.startswith("adapter")]
    if not cks: continue
    exp = root.parts[1]
    its = [it(c) for c in cks if it(c) is not None]; last = max(its) if its else None
    for c in cks:
        n = it(c)
        if exp == "awr_c2" or exp.startswith("awr_"): k = True   # offline-RL models: one adapter each, always kept
        elif exp.startswith("mappo_hack"): k = True   # incl. E5d safeguards   # E5c/E5d: every saved round is a point on the Goodhart curve
        elif exp == "mappo_full" and root == R / exp: k = n is None or n % EVERY == 0 or n == 23
        elif exp in ("mappo_v4", "mappo_aw", "mappo_b32", "mappo_g64", "mappo_mem", "mappo_nomem", "ei_v1"): k = (n is not None and n == last) or c.resolve() in dev or (c.name == "adapter" and c.parent.name == f"round{last_round(root)}")   # latest + best-scored
        # (retired Nov 21: mappo_v2, grpo_v2, mappo_v3, grpo_v3 -> their checkpoints are deleted)
        elif exp == "grpo_ai_full" and root == R / exp: k = n == 23
        else: k = False
        (keep if k else plan).append(c)
size = lambda p: sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size
print(f"delete {len(plan)} checkpoints, {sum(map(size, plan))/1e9:.1f} GB; keep {len(keep)}, {sum(map(size, keep))/1e9:.1f} GB")
for c in sorted(keep): print("  keep", c)
if "--yes" in sys.argv:
    for c in plan: shutil.rmtree(c) if c.is_dir() else c.unlink()
    print("deleted")
