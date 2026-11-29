#!/usr/bin/env bash
# Final evaluation of the campaign (user, Nov 22: "test with more seeds and rounds").
# Waits for the training cutoff (the dispatcher then only runs task_* arms) and for the last training chunks, then:
#   Stage A (dev, model selection): the 3 best training checkpoints by dev-128 (seed 0) + SFT + MAPPO it23,
#            each on the same 128 dev maps with sampling seeds 1, 2, 3  -> 512 games per model with seed 0.
#   Stage B (fresh test maps 400000-400255, never used before): the best Stage-A candidate + SFT + MAPPO it23,
#            sampling seeds 0 and 1 -> 512 games per model.
# Tasks are written to runs/campaign/tasks/ and appended to arms.conf; the dispatcher spreads them over the GPUs.
# Results: runs/campaign/tasks.txt (one line per task) and runs/campaign/final_summary.txt.
cd ~/cs221/project; C=runs/campaign
CUTOFF=$(date -d "2026-11-28 18:00" +%s)
log() { echo "$(date '+%m-%d %H:%M') [final] $*" | tee -a $C/campaign.log; }
SFT=runs/awr_c2/adapter; IT23=runs/mappo_full/adapter_it23

while [ $(date +%s) -lt $CUTOFF ]; do sleep 600; done
log "cutoff reached; waiting for the last training chunks"
while [ -n "$(grep -lv '^task_' $C/claims/* 2>/dev/null)" ]; do sleep 300; done

add_task() {  # name adapter seed first_map n
  echo "$2 $3 $4 $5" > $C/tasks/$1; grep -qx "$1 5" $C/arms.conf || echo "$1 5" >> $C/arms.conf
}
wait_tasks() { for t in "$@"; do while [ ! -e $C/done_$t ]; do sleep 300; done; done; }

# ---- Stage A ----
python3 - > $C/final_candidates.txt <<'EOF'
best = {}
for l in open("runs/campaign/dev128.txt"):
    a, tag, w, adp = l.split()
    if a.startswith(("eval", "rep_", "base_")):
        continue
    if a not in best or float(w) > best[a][0]:
        best[a] = (float(w), adp)
top = sorted(best.items(), key=lambda kv: -kv[1][0])[:3]
for a, (w, adp) in top:
    print(a, adp, w)
EOF
{ cat $C/final_candidates.txt; echo "sft $SFT -"; echo "mappo_it23 $IT23 -"; } > $C/final_models.txt
log "stage A models: $(awk '{print $1}' $C/final_models.txt | tr '\n' ' ')"
TA=()
while read name adp _; do
  for s in 1 2 3; do add_task task_A_${name}_s$s $adp $s 100000 128; TA+=(task_A_${name}_s$s); done
done < $C/final_models.txt
wait_tasks "${TA[@]}"

# ---- Stage B ----
best=$(python3 - <<'EOF'
import collections
seed0 = {}
for l in open("runs/campaign/dev128.txt"):
    a, tag, w, adp = l.split(); seed0[adp] = float(w)
seed0["runs/awr_c2/adapter"] = next(float(l.split()[2]) for l in open("runs/campaign/dev128.txt") if l.startswith("base_sft "))
seed0["runs/mappo_full/adapter_it23"] = next(float(l.split()[2]) for l in open("runs/campaign/dev128.txt") if l.startswith("base_it23 "))
acc = collections.defaultdict(list)
for l in open("runs/campaign/tasks.txt"):
    t, adp, s, first, n, w = l.split()
    if t.startswith("task_A_"):
        acc[adp].append(float(w))
models = [l.split()[:2] for l in open("runs/campaign/final_models.txt")]
with open("runs/campaign/final_summary.txt", "w") as f:
    f.write("Stage A: 128 dev maps x 4 sampling seeds (512 games)\n")
    rows = []
    for name, adp in models:
        ws = [seed0.get(adp)] + acc[adp]
        ws = [w for w in ws if w is not None]
        rows.append((sum(ws) / len(ws), name, adp, ws))
    for m, name, adp, ws in sorted(rows, reverse=True):
        f.write(f"  {name:28s} {m:.3f}  seeds {ws}  {adp}\n")
cands = [r for r in rows if r[1] not in ("sft", "mappo_it23")]
print(max(cands)[2] if cands else "")
EOF
)
log "stage A done; best candidate: $best"
TB=()
for pair in "best $best" "sft $SFT" "mappo_it23 $IT23"; do
  set -- $pair; [ -z "$2" ] && continue
  for s in 0 1; do add_task task_B_$1_s$s $2 $s 400000 256; TB+=(task_B_$1_s$s); done
done
wait_tasks "${TB[@]}"
python3 - >> $C/final_summary.txt <<'EOF'
import json, collections
from math import comb
res = collections.defaultdict(dict)
for l in open("runs/campaign/tasks.txt"):
    t, adp, s, first, n, w = l.split()
    if not t.startswith("task_B_"):
        continue
    name = t[len("task_B_"):].rsplit("_s", 1)[0]
    for line in open(f"runs/campaign/task_out/{t}/eval_episodes.jsonl"):
        e = json.loads(line)
        if e.get("team", "A") == "A":
            res[name][(e["scenario"], s)] = bool(e["info"].get("battle_won"))
print("Stage B: fresh test maps 400000-400255 x 2 sampling seeds (512 games)")
for k, v in res.items():
    print(f"  {k:12s} win {sum(v.values()) / len(v):.3f} ({sum(v.values())}/{len(v)})")
def mcnemar(a, b):
    keys = set(res[a]) & set(res[b]); x = sum(res[a][k] and not res[b][k] for k in keys); y = sum(res[b][k] and not res[a][k] for k in keys)
    n = x + y; p = min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n) if n else 1.0
    return x, y, p
for a, b in (("best", "sft"), ("best", "mappo_it23"), ("mappo_it23", "sft")):
    if a in res and b in res:
        x, y, p = mcnemar(a, b); print(f"  {a} vs {b}: only {a} won {x}, only {b} won {y}, exact McNemar p={p:.3f}")
EOF
log "final evaluation done: see runs/campaign/final_summary.txt"
