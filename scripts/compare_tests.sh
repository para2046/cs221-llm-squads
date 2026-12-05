#!/usr/bin/env bash
# Dec 3 17:30 (user: "能不能用同一批数据做测试"): put si_beta05 on the SAME test sets as earlier results.
#  A. README final table protocol: TEST-256, OLD protocol (no formation line, no skills), play harness, seeds 1000i+7.
#     si_beta05 and awr_unit (paired). Comparable with teacher31b_fresh256 (31B 56.2%, same harness/maps/seeds).
#  B. Progress-report protocol: the 64 dev maps 100000-100063, mappo eval harness, old protocol (SFT 53.1%, MAPPO 60.9%).
# GPU job 2042777 (freed by stopping the awr_last5 seed-2 replicate).
cd ~/cs221/project; KEY=$(cat /home/users/para2046/projects/202610/multiagent/data/llm_api_key); export VLLM_KEY=$KEY
PY=/home/users/para2046/projects/202610/multiagent/.venv-vllm/bin/python; SCR=/scratch/users/$USER/cs221_runs; G=2042777
for p in $(ps -u $USER -o pid,args | awk '/srun --jobid=2042777 / && /vllm.entrypoints|env_server/ && !/awk/{print $1}'); do kill $p; done; sleep 40
srun --jobid=$G --overlap --ntasks=1 env VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=/tmp/$USER-vllm-cache \
  $PY -m vllm.entrypoints.openai.api_server --model google/gemma-4-E4B-it --served-model-name gemma4b \
  --enable-lora --max-lora-rank 16 --max-loras 2 --lora-modules si_beta05=$PWD/runs/si_beta05/adapter awr_unit=$PWD/runs/awr_unit/adapter \
  --host 0.0.0.0 --port 8234 --api-key "$KEY" --max-model-len 8192 --gpu-memory-utilization 0.85 --language-model-only \
  > logs/vllm_compare.log 2>&1 & V=$!
for i in $(seq 1 60); do curl -s -H "Authorization: Bearer $KEY" http://oat-06:8234/v1/models | grep -q '"si_beta05"' && break; sleep 20; done
echo "$(date +%H:%M) vllm up"; P=""
for m in si_beta05 awr_unit; do T=old_test_$m; mkdir -p $SCR/runs/$T logs/$T; [ -e runs/$T ] || ln -s $SCR/runs/$T runs/$T
  for i in $(seq 0 7); do J=$([ $i -lt 4 ] && echo $G || echo 2056710)
    srun --jobid=$J --overlap --ntasks=1 --cpus-per-task=1 env SC2PATH=$PWD/external/sc2/StarCraftII \
      .venv-smac/bin/python -m smac_llm.play --episodes 32 --seed $((1000*i+7)) --scenario-start $((400000+32*i)) \
      --out runs/$T/s$((400000+32*i)).jsonl --a "llm:http://oat-06:8234/v1:$m" --api-key-env VLLM_KEY \
      --opponent builtin --brief unified --channel struct --temperature 0.7 > logs/$T/s$((400000+32*i)).log 2>&1 & P="$P $!"
  done; done
wait $P; echo "$(date +%H:%M) A done"
kill $V; sleep 40
srun --jobid=$G --overlap --ntasks=1 scripts/cluster_env_server.sh 9575 8 --opponent builtin --brief unified --channel struct \
  --reward shaped2 --global-state > logs/env_compare.log 2>&1 & E=$!
sleep 120
srun --jobid=$G --overlap --ntasks=1 scripts/cluster_mappo.sh compare_dev64_si_beta05 http://oat-06:9575 --algo mappo \
  --adapter runs/si_beta05/adapter --out runs/dev64_si_beta05 --iters 0 --eval-first --eval-episodes 64 --eval-scenarios 100000 --save-episodes
kill $E; echo "$(date +%H:%M) B done"
