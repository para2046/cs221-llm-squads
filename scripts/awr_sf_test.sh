#!/usr/bin/env bash
# Dec 3: paired control for awr_gather: awr_unit on TEST-256 with the SAME flags (skills + formation), seeds 1000i+7.
cd ~/cs221/project; export VLLM_KEY=$(cat /home/users/para2046/projects/202610/multiagent/data/llm_api_key); SCR=/scratch/users/$USER/cs221_runs
T=awr_sf_test; mkdir -p $SCR/runs/$T logs/$T; [ -e runs/$T ] || ln -s $SCR/runs/$T runs/$T
for i in $(seq 0 7); do J=$([ $i -lt 4 ] && echo 2042576 || echo 2042777)
  srun --jobid=$J --overlap --ntasks=1 --cpus-per-task=1 env SMAC_SKILLS=1 SMAC_FORMATION=1 SC2PATH=$PWD/external/sc2/StarCraftII \
    .venv-smac/bin/python -m smac_llm.play --episodes 32 --seed $((1000*i+7)) --scenario-start $((400000+32*i)) \
    --out runs/$T/s$((400000+32*i)).jsonl --a "llm:http://oat-06:8233/v1:awr_unit" --api-key-env VLLM_KEY \
    --opponent builtin --brief unified --channel struct --temperature 0.7 > logs/$T/s$((400000+32*i)).log 2>&1 &
done; wait; echo "$(date +%H:%M) awr_unit skills+formation TEST-256 done"
