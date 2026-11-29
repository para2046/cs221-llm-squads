#!/usr/bin/env bash
# API models (EVAL ONLY, never training data) on the fresh final-test maps 400000-400255 (Nov 23: re-run every paper
# result on the same maps). Same protocol as scripts/fixed40_api.sh. usage: api_fresh256.sh CPU_JOB TAG MODEL_ID W [play args]
cd ~/cs221/project; set -a; . ./.env; set +a
J=$1; TAG=$2; MODEL=$3; W=$4; shift 4; N=${N:-256}; START=${START:-400000}; E=$((N / W))
mkdir -p runs/$TAG logs/$TAG
for i in $(seq 0 $((W-1))); do
  srun --jobid=$J --overlap --ntasks=1 --cpus-per-task=1 env SC2PATH=$PWD/external/sc2/StarCraftII \
    OPENROUTER_API_KEY=$OPENROUTER_API_KEY .venv-smac/bin/python -m smac_llm.play --episodes $E --seed $((1000*i+7)) \
    --scenario-start $((START + E*i)) --out runs/$TAG/s$((START + E*i)).jsonl --a "llm:https://openrouter.ai/api/v1:$MODEL" \
    --opponent builtin --brief unified --channel struct --api-key-env OPENROUTER_API_KEY --temperature 0.7 "$@" \
    > logs/$TAG/s$((START + E*i)).log 2>&1 &
done
wait; echo "$(date +%H:%M) $TAG done"
