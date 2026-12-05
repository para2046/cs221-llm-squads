#!/usr/bin/env bash
# Dec 2 (user): the team writes and REVISES ITS OWN strategy guide after every game (system prompt). Skills + formation line. 5 x 8 = 40 games, maps 570000-570039.
# Paired with base31_raw.
cd ~/cs221/project; J=2056710; set -a; . ./.env; set +a
SCR=/scratch/users/$USER/cs221_runs; T=evolve31_raw; mkdir -p $SCR/runs/$T logs/$T; [ -e runs/$T ] || ln -s $SCR/runs/$T runs/$T
E=8; START=570000
for i in $(seq 0 4); do
  srun --jobid=$J --overlap --ntasks=1 --cpus-per-task=1 env SMAC_SKILLS=1 SMAC_FORMATION=1 SMAC_EVOLVE_GUIDE=1 SC2PATH=$PWD/external/sc2/StarCraftII \
    .venv-smac/bin/python -m smac_llm.play --episodes $E --seed $((1000*i+17)) --scenario-start $((START + E*i)) \
    --out runs/$T/s$((START + E*i)).jsonl --a "llm:https://openrouter.ai/api/v1:google/gemma-4-31b-it" --api-key-env OPENROUTER_API_KEY \
    --opponent builtin --brief unified --channel struct --temperature 0.7 > logs/$T/s$((START + E*i)).log 2>&1 &
done; wait; echo "$(date +%H:%M) 31B games done"
