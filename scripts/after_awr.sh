#!/usr/bin/env bash
# usage: after_awr.sh ARM. When runs/ARM is (re)trained and dev-scored, queue its fresh-map test (2 seeds).
cd ~/cs221/project; C=runs/campaign; A=$1
until [ -e $C/done_$A ] && [ -d runs/$A/adapter ]; do sleep 300; done
for s in 0 1; do echo "runs/$A/adapter $s 400000 256" > $C/tasks/task_T_${A}_s$s; echo "task_T_${A}_s$s ${W:-45}" >> $C/arms.conf; done
echo "$(date '+%m-%d %H:%M') [manual] $A ready: fresh-map test (2 seeds) queued" >> $C/campaign.log
