#!/usr/bin/env bash
# Dec 3 (user): 31B with the guide revised INSIDE the game every 5 steps (+ after each game). 2 series x 20, maps 570000-570019 / 570025-570044
# Paired with base31_raw (no guide) and evolve31_long_raw (post-game revision only). Credit ~$3.45.
cd ~/cs221/project; J=2056710; set -a; . ./.env; set +a
SCR=/scratch/users/$USER/cs221_runs; T=ingame31_raw; mkdir -p $SCR/runs/$T logs/$T; [ -e runs/$T ] || ln -s $SCR/runs/$T runs/$T
for s in 570000 570025; do
  srun --jobid=$J --overlap --ntasks=1 --cpus-per-task=1 env SMAC_SKILLS=1 SMAC_FORMATION=1 SMAC_EVOLVE_GUIDE=1 SMAC_INGAME_EVERY=5 SC2PATH=$PWD/external/sc2/StarCraftII \
    .venv-smac/bin/python -m smac_llm.play --episodes 20 --seed $(($s+29)) --scenario-start $s \
    --out runs/$T/s$s.jsonl --a "llm:https://openrouter.ai/api/v1:google/gemma-4-31b-it" --api-key-env OPENROUTER_API_KEY \
    --opponent builtin --brief unified --channel struct --temperature 0.7 > logs/$T/s$s.log 2>&1 &
done; wait; echo "$(date +%H:%M) 31B in-game done"
