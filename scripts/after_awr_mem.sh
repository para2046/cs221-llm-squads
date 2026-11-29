#!/usr/bin/env bash
# E6: queue the memory experience phase once the awr_unit retrain exists.
cd ~/cs221/project; C=runs/campaign
until [ -e $C/done_awr_unit ] && [ -d runs/awr_unit/adapter ]; do sleep 300; done
echo "mem_awr 40" >> $C/arms.conf
echo "$(date '+%m-%d %H:%M') [manual] E6 mem_awr (memory experience phase) queued" >> $C/campaign.log
