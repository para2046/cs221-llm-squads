#!/usr/bin/env bash
# RL campaign dispatcher (2026-11-20 .. 11-30; user: "keep pushing training whenever a GPU is free"; Nov 22: "we have
# the whole week: train with more steps, test with more seeds").
# Every 2 min: each RUNNING held GPU job that is not in use gets one chunk (a snapshot of scripts/campaign_chunk.sh).
# Arms and weights are read from runs/campaign/arms.conf ("NAME WEIGHT" per line, '#' = comment) on every loop, so
# arms can be added, reweighted or paused without restarting. Fair share: pick the idle arm with the least
# GPU-seconds used / weight (usage.txt). One-off arms (done_NAME exists) are skipped.
# Until CUTOFF any arm may run; after CUTOFF only final-evaluation tasks (task_*, written by scripts/campaign_final.sh)
# are dispatched, until END.
cd ~/cs221/project
C=runs/campaign; mkdir -p $C/claims $C/snap
CUTOFF=$(date -d "2026-12-03 12:00" +%s)   # Nov 29 (user): experiment until the deadline
END=$(date -d "2026-12-04 06:00" +%s)
log() { echo "$(date '+%m-%d %H:%M') [dispatch] $*" | tee -a $C/campaign.log; }
used() { awk -v a=$1 '$1==a{s+=$2} END{print s+0}' $C/usage.txt 2>/dev/null; }
secs() { awk -F'[-:]' '{n=NF; s=$n; if(n>=2) s+=60*$(n-1); if(n>=3) s+=3600*$(n-2); if(n==4) s+=86400*$1; print s}'; }
log "start (v3); training cutoff $(date -d @$CUTOFF), end $(date -d @$END)"
while [ $(date +%s) -lt $END ]; do
  [ -e $C/PAUSE_DISK ] && { sleep 120; continue; }   # disk_guard.sh: home over 50% of quota
  final=0; [ $(date +%s) -ge $CUTOFF ] && final=1
  for j in $(squeue -h -u $USER -p gpu -t R -o "%i"); do
    [ -e $C/claims/$j ] && continue
    left=$(squeue -h -j $j -o %L | secs)
    [ "${left:-0}" -lt 7800 ] && continue   # < 2h10m left: nothing fits
    pick=$(grep -v '^#' $C/arms.conf | while read a w; do
      [ -z "$a" ] && continue
      case $a in task_F_*) need=9000;; awr_kto) need=14400;; awr_kite*) need=72000;; awr_iter) need=48000;; awr_reason*) need=9000;; awr_*) need=30600;; task_*) need=14400;; mappo_hack*) need=13500;; mappo_g64) need=16500;; *) need=7800;; esac   # AWR ~8.5 h, 256-game eval ~4 h, online-hack chunk >= 1 round + dev probe, RL chunk
      [ ! -d runs/$a/adapter ] || [ "${a#awr_}" = "$a" ] || need=9000   # AWR already trained: eval only
      [ "${left:-0}" -lt $need ] && continue
      [ $final = 1 ] && [ "${a#task_}" = "$a" ] && continue
      [ -e $C/done_$a ] && continue
      grep -qx $a $C/claims/* 2>/dev/null && continue
      echo "$a $(awk -v u=$(used $a) -v w=$w 'BEGIN{print (w >= 100 ? -w : u/w)}')"   # weight >= 100 = priority arm
    done | sort -s -k2,2g | head -1 | awk '{print $1}')
    [ -z "$pick" ] && continue   # nothing fits this job; other jobs may still fit
    ( set -C; echo $pick > $C/claims/$j ) 2>/dev/null || continue   # atomic: never overwrite another dispatcher's claim
    snap=$C/snap/chunk_$(date +%m%d_%H%M%S)_$pick.sh; cp scripts/campaign_chunk.sh $snap
    log "job $j -> $pick ($(used $pick)s used)"
    nohup bash $snap $pick $j >> logs/campaign_${pick}.out 2>&1 &
    sleep 5
  done
  sleep 120
done
log "end reached"
