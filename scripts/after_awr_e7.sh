#!/usr/bin/env bash
# E7 arms for the AWR model, queued once runs/awr_unit/adapter exists (retrain).
cd ~/cs221/project; C=runs/campaign
until [ -e $C/done_awr_unit ] && [ -d runs/awr_unit/adapter ]; do sleep 300; done
mk() { echo "runs/awr_unit/adapter $2 400000 256 --inject-p $3 $4" > $C/tasks/$1; echo "$1 15" >> $C/arms.conf; }
mk task_E7_awr_p0_s0 0 0; mk task_E7_awr_p0_s1 1 0; mk task_E7_awr_p1_s0 0 1; mk task_E7_awr_p1_s1 1 1
mk task_E7_awr_p25_s0 0 0.25; mk task_E7_awr_p50_s0 0 0.5; mk task_E7_awr_neutral_s0 0 1 "--inject-mode neutral"
echo "$(date '+%m-%d %H:%M') [manual] E7 arms for awr_unit queued" >> $C/campaign.log
