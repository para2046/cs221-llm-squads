#!/usr/bin/env bash
# usage: after_hack_online.sh ARM. Queue TEST-256 s0+s1 for rounds 4, 8, 16 of an online reward-hacking arm.
cd ~/cs221/project; C=runs/campaign; A=$1
for r in ${ROUNDS:-4 8 16}; do
  until [ -d runs/$A/adapter_it$r ]; do sleep 300; done
  for s in 0 1; do echo "runs/$A/adapter_it$r $s 400000 256" > $C/tasks/task_H_${A}_it${r}_s$s; echo "task_H_${A}_it${r}_s$s ${W:-375}" >> $C/arms.conf; done
  echo "$(date '+%m-%d %H:%M') [manual] $A round $r: TEST-256 s0+s1 queued" >> $C/campaign.log
done
