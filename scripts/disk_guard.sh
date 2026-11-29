#!/usr/bin/env bash
# Every 30 min: prune checkpoints (scripts/prune_ckpts.py: every 4th round + latest + dev-64-scored ones) and check
# home usage against 50% of the 50 GB FarmShare quota (user rule 2026-11-20). Over the limit -> pause the campaign
# (touch runs/campaign/PAUSE_DISK; the dispatcher starts no new chunks while it exists) and log it.
cd ~/cs221/project; LIMIT_GB=25
while true; do
  python3 scripts/prune_ckpts.py --yes > /dev/null 2>&1
  used=$(timeout 900 du -s --block-size=1G ~ 2>/dev/null | cut -f1)
  echo "$(date '+%m-%d %H:%M') home ${used:-?} GB (limit $LIMIT_GB)" >> logs/disk_guard.log
  if [ -n "$used" ] && [ "$used" -ge $LIMIT_GB ]; then
    [ -e runs/campaign/PAUSE_DISK ] || echo "$(date '+%m-%d %H:%M') [disk] home ${used} GB >= $LIMIT_GB: pausing new chunks" >> runs/campaign/campaign.log
    touch runs/campaign/PAUSE_DISK
  else rm -f runs/campaign/PAUSE_DISK; fi
  sleep 1800
done
