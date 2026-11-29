#!/usr/bin/env bash
# When the awr_unit retrain has its adapter + dev-128 score, queue its fresh-map test (2 seeds) and re-enable the
# parked dev confirmation seeds.
cd ~/cs221/project; C=runs/campaign
until [ -e $C/done_awr_unit ] && [ -d runs/awr_unit/adapter ]; do sleep 300; done
for s in 0 1; do echo "runs/awr_unit/adapter $s 400000 256" > $C/tasks/task_T_awr_unit_s$s; echo "task_T_awr_unit_s$s 50" >> $C/arms.conf; done
sed -i 's/^# task_X_awr_unit_s\([123]\) 50 .*/task_X_awr_unit_s\1 40/' $C/arms.conf
echo "$(date '+%m-%d %H:%M') [manual] awr_unit retrained: fresh-map test (2 seeds) and dev confirmation seeds queued" >> $C/campaign.log
