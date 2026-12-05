#!/usr/bin/env bash
# Dec 2 (user: did the 31B get better with plan+reflection?): SAME maps and seeds, OLD protocol (no plan, no reflection,
# no formation line, 5-step history). Paired by lineup with runs/par31_raw.
cd ~/cs221/project; J=2056710; set -a; . ./.env; set +a
SCR=/scratch/users/$USER/cs221_runs; T=base31_raw; mkdir -p $SCR/runs/$T logs/$T; [ -e runs/$T ] || ln -s $SCR/runs/$T runs/$T
E=8; START=570000
for i in $(seq 0 11); do
  srun --jobid=$J --overlap --ntasks=1 --cpus-per-task=1 env SC2PATH=$PWD/external/sc2/StarCraftII \
    .venv-smac/bin/python -m smac_llm.play --episodes $E --seed $((1000*i+17)) --scenario-start $((START + E*i)) \
    --out runs/$T/s$((START + E*i)).jsonl --a "llm:https://openrouter.ai/api/v1:google/gemma-4-31b-it" --api-key-env OPENROUTER_API_KEY \
    --opponent builtin --brief unified --channel struct --temperature 0.7 > logs/$T/s$((START + E*i)).log 2>&1 &
done; wait; echo "$(date +%H:%M) 31B games done"
