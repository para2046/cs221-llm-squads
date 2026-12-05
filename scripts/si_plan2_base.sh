#!/usr/bin/env bash
# Dec 3 23:20 (user: start from the base 4B, not si_beta05). Fresh LoRA on the API-rewritten plan data
# (runs/selfimprove_train_plan): guide-conditioned actions + planning examples, AWR beta 0.5, lr 1e-4 (the from-base default). TEST-256 with self-planning.
# Exact run reported in the paper (si_plan2_base, saved config: adapter null, lr 1e-4, all data):
#   N=si_plan2_base DATA=runs/selfimprove_train_plan FROM= MT=0 LR=1e-4 scripts/si_plan2_base.sh
cd ~/cs221/project; KEY=$(cat /home/users/para2046/projects/202610/multiagent/data/llm_api_key); export VLLM_KEY=$KEY
PY=/home/users/para2046/projects/202610/multiagent/.venv-vllm/bin/python; SCR=/scratch/users/$USER/cs221_runs; G=2042488; H=oat-03
SF="SMAC_SKILLS=1 SMAC_FORMATION=1"; N=${N:-si_plan_long}; DATA=${DATA:-runs/selfimprove_train}; FROM=${FROM-runs/si_plan/adapter}
MT=${MT:-11000}; EP=${EP:-9578}; VP=${VP:-8232}; G=${G2:-$G}; H=${H2:-$H}
sleep 30
srun --jobid=$G --overlap --ntasks=1 env $SF scripts/cluster_env_server.sh $EP 4 --opponent builtin --brief unified --channel struct \
  --reward shaped2 --global-state > logs/env_$N.log 2>&1 & E=$!
sleep 90; mkdir -p $SCR/runs/$N; [ -e runs/$N ] || ln -s $SCR/runs/$N runs/$N; echo "$(date +%H:%M) train $N"
srun --jobid=$G --overlap --ntasks=1 env $SF SMAC_TRAIN_GUIDE=1 SMAC_TRAIN_PLAN=1 SMAC_PLAN_REPEAT=15 scripts/cluster_train.sh campaign_$N http://$H:$EP --mode bc \
  --data $DATA --weighting awr --awr-beta 0.5 --min-weight 0.3 --teacher-reward v2 $( [ -n "$FROM" ] && echo --adapter $FROM) \
  --max-train $MT --epochs 1 --batch 1 --grad-accum 8 --lr ${LR:-5e-5} --lora-r 16 --max-new-tokens 24 --save-steps 1000000 \
  --out runs/$N --awr-baseline state --awr-credit unit --awr-dmg-coef 3 --seed ${SEED:-0}
kill $E; sleep 30; [ -d runs/$N/adapter ] || { echo "no adapter"; exit 1; }; echo "$(date +%H:%M) trained"
srun --jobid=$G --overlap --ntasks=1 env VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=/tmp/$USER-vllm-cache \
  $PY -m vllm.entrypoints.openai.api_server --model google/gemma-4-E4B-it --served-model-name gemma4b \
  --enable-lora --max-lora-rank 16 --lora-modules $N=$PWD/runs/$N/adapter \
  --host 0.0.0.0 --port $VP --api-key "$KEY" --max-model-len 8192 --gpu-memory-utilization 0.85 --language-model-only \
  > logs/vllm_$N.log 2>&1 &
for i in $(seq 1 60); do curl -s -H "Authorization: Bearer $KEY" http://$H:$VP/v1/models | grep -q "\"$N\"" && break; sleep 20; done
T=${N}_test; mkdir -p $SCR/runs/$T logs/$T; [ -e runs/$T ] || ln -s $SCR/runs/$T runs/$T; P=""
for i in $(seq 0 7); do
  srun --jobid=$G --overlap --ntasks=1 --cpus-per-task=1 env $SF SMAC_PLAN_START=1 SC2PATH=$PWD/external/sc2/StarCraftII \
    .venv-smac/bin/python -m smac_llm.play --episodes 32 --seed $((1000*i+7)) --scenario-start $((400000+32*i)) \
    --out runs/$T/s$((400000+32*i)).jsonl --a "llm:http://$H:$VP/v1:$N" --api-key-env VLLM_KEY \
    --opponent builtin --brief unified --channel struct --temperature 0.7 > logs/$T/s$((400000+32*i)).log 2>&1 & P="$P $!"
done; wait $P; echo "$(date +%H:%M) $T done"
