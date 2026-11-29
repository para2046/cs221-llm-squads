#!/usr/bin/env bash
# Recovery for the mappo_v2 chunk orphaned when login node rice-03 died (2026-11-20 ~09:30): its training step
# 1992889.17 kept running on oat-01. Wait for it to end, then do what the chunk would have done: dev-64 eval of the
# newest checkpoint (reusing env server step 1992889.16), record GPU time, release the claim.
cd ~/cs221/project; C=runs/campaign; J=1992889; ARM=mappo_v2
log() { echo "$(date '+%m-%d %H:%M') [$ARM@$J recover] $*" | tee -a $C/campaign.log; }
while squeue -h -s -j $J -o %i | grep -qx $J.17; do sleep 120; done
N=$(ls -d runs/$ARM/adapter_it* | sed 's/.*_it//' | sort -n | tail -1)
log "training step ended; latest it$N; dev-64 eval"
URL=http://oat-01:$((9000 + J % 900)); tag=it$N
srun --jobid $J --overlap --ntasks 1 scripts/cluster_mappo.sh campaign_${ARM}_dev64 $URL --algo mappo \
  --adapter runs/$ARM/adapter_it$N --out $C/dev64_${ARM}_$tag --iters 0 --eval-first --eval-episodes 64 \
  --eval-scenarios 100000 --save-episodes >> logs/campaign_${ARM}.out 2>&1
w=$(python3 -c "import json;r=[json.loads(l) for l in open('$C/dev64_${ARM}_$tag/train_log.jsonl')];print(r[-1]['win_rate'])" 2>/dev/null)
log "dev-64 $tag: win $w"; echo "$ARM $tag $w runs/$ARM/adapter_it$N" >> $C/dev64.txt
scancel $J.16
echo "$ARM $(( $(date +%s) - $(date -d '2026-11-20 02:51' +%s) ))" >> $C/usage.txt
rm -f $C/claims/$J; log "released"
