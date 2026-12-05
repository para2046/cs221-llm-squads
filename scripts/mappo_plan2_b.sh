#!/usr/bin/env bash
# Dec 4 16:05 (rerun on 2042777: 2039270 hit its time limit at 07:26): plan-aware MAPPO from si_plan2_base (2 rounds, same settings as mappo_plan), then TEST-256 with self-planning.
# GPU 2039270 (oat-06). All 8 test workers on the GPU job (the CPU job 2056710 expired).
cd ~/cs221/project; KEY=$(cat /home/users/para2046/projects/202610/multiagent/data/llm_api_key); export VLLM_KEY=$KEY
PY=/home/users/para2046/projects/202610/multiagent/.venv-vllm/bin/python; SCR=/scratch/users/$USER/cs221_runs; G=2042777
SF="SMAC_SKILLS=1 SMAC_FORMATION=1"
for p in $(ps -u $USER -o pid,args | awk -v j="srun --jobid=$G " 'index($0,j) && /vllm.entrypoints|env_server/ && !/awk/{print $1}'); do kill $p; done; sleep 60
srun --jobid=$G --overlap --ntasks=1 env $SF scripts/cluster_env_server.sh 9581 8 --opponent builtin --brief unified --channel struct \
  --reward shaped2 --global-state > logs/env_mappo_plan.log 2>&1 & E=$!
sleep 120; N=mappo_plan2; mkdir -p $SCR/runs/$N; [ -e runs/$N ] || ln -s $SCR/runs/$N runs/$N; echo "$(date +%H:%M) MAPPO from si_plan2_base"
srun --jobid=$G --overlap --ntasks=1 env $SF SMAC_PLAN_START=1 scripts/cluster_mappo.sh campaign_$N http://oat-06:9581 --algo mappo \
  --adapter runs/si_plan2_base/adapter --start-iter 0 --out runs/$N --iters 2 \
  --episodes-per-iter 16 --max-decisions 1024 --ppo-epochs 1 --lr 1e-5 --eval-every 2 --eval-episodes 16 \
  --eval-scenarios 100000 --save-every 2 --save-episodes --ref-adapter runs/si_plan2_base/adapter
kill $E; sleep 30; A=$(ls -d runs/$N/adapter_it* 2>/dev/null | sort -t t -k2 -n | tail -1); echo "$(date +%H:%M) MAPPO done: $A"
[ -n "$A" ] || exit 1
srun --jobid=$G --overlap --ntasks=1 env VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=/tmp/$USER-vllm-cache \
  $PY -m vllm.entrypoints.openai.api_server --model google/gemma-4-E4B-it --served-model-name gemma4b \
  --enable-lora --max-lora-rank 16 --lora-modules $N=$PWD/$A --host 0.0.0.0 --port 8231 --api-key "$KEY" \
  --max-model-len 8192 --gpu-memory-utilization 0.85 --language-model-only > logs/vllm_$N.log 2>&1 &
for i in $(seq 1 60); do curl -s -H "Authorization: Bearer $KEY" http://oat-06:8231/v1/models | grep -q "\"$N\"" && break; sleep 20; done
T=mappo_plan_test; mkdir -p $SCR/runs/$T logs/$T; [ -e runs/$T ] || ln -s $SCR/runs/$T runs/$T; P=""
for i in $(seq 0 7); do
  srun --jobid=$G --overlap --ntasks=1 --cpus-per-task=1 env $SF SMAC_PLAN_START=1 SC2PATH=$PWD/external/sc2/StarCraftII \
    .venv-smac/bin/python -m smac_llm.play --episodes 32 --seed $((1000*i+7)) --scenario-start $((400000+32*i)) \
    --out runs/$T/s$((400000+32*i)).jsonl --a "llm:http://oat-06:8231/v1:$N" --api-key-env VLLM_KEY \
    --opponent builtin --brief unified --channel struct --temperature 0.7 > logs/$T/s$((400000+32*i)).log 2>&1 & P="$P $!"
done; wait $P; echo "$(date +%H:%M) $T done"
