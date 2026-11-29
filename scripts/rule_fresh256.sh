#!/usr/bin/env bash
# Rule-based / null baselines on the fresh test maps 400000-400255 (CPU only, no API). usage: rule_fresh256.sh CPU_JOB
cd ~/cs221/project; J=$1; W=8; N=256; START=400000; E=$((N / W))
for pol in fixed:stop random focus_local kite_local; do
  TAG=rule_${pol//:/_}_fresh256; mkdir -p runs/$TAG logs/$TAG
  for i in $(seq 0 $((W-1))); do
    srun --jobid=$J --overlap --ntasks=1 --cpus-per-task=1 env SC2PATH=$PWD/external/sc2/StarCraftII \
      .venv-smac/bin/python -m smac_llm.play --episodes $E --seed $((1000*i+7)) --scenario-start $((START + E*i)) \
      --out runs/$TAG/s$((START + E*i)).jsonl --a $pol --opponent builtin --brief unified --channel struct \
      > logs/$TAG/s$((START + E*i)).log 2>&1 &
  done
  wait; echo "$(date +%H:%M) $TAG done"
done
