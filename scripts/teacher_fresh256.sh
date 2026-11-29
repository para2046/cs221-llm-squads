#!/usr/bin/env bash
# Gemma 4 31B teacher (EVAL ONLY, never training data) on the fresh final-test maps 400000-400255, the same maps the
# students play in campaign Stage B, so "student vs teacher" is a paired comparison (user OK'd ~$50, Nov 22).
# Same protocol as the earlier teacher runs (scripts/fixed40_api.sh): unified brief, struct channel, T=0.7.
# usage: teacher_fresh256.sh CPU_JOBID [WORKERS]   (~$0.185 per game -> ~$47 for 256 games)
cd ~/cs221/project; set -a; . ./.env; set +a
J=$1; W=${2:-8}; N=${N:-256}; START=${START:-400000}; E=$((N / W)); TAG=teacher31b_fresh256
mkdir -p runs/$TAG logs/$TAG
for i in $(seq 0 $((W-1))); do
  srun --jobid=$J --overlap --ntasks=1 --cpus-per-task=1 env SC2PATH=$PWD/external/sc2/StarCraftII \
    OPENROUTER_API_KEY=$OPENROUTER_API_KEY .venv-smac/bin/python -m smac_llm.play --episodes $E --seed $((1000*i+7)) \
    --scenario-start $((START + E*i)) --out runs/$TAG/s$((START + E*i)).jsonl --a "llm:https://openrouter.ai/api/v1:google/gemma-4-31b-it" \
    --opponent builtin --brief unified --channel struct --api-key-env OPENROUTER_API_KEY --temperature 0.7 \
    > logs/$TAG/w$i.log 2>&1 &
done
wait; echo "$(date +%H:%M) $TAG done"
