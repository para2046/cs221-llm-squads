#!/usr/bin/env bash
# Dec 3 (user: "用这个长系列训练 只用最后五局"): awr_last5 = continue awr_unit with AWR on ONLY the last 5 games of every 31B self-evolving series (40 games, 25 won), guide removed. Then TEST-256.
# (DEV maps 570000+, guide REMOVED from the prompt = context distillation), scattered-start games that gathered before
# contact x3, last 5 games of a series x2, plus replay of awr_unit's original data. Same AWR recipe as awr_unit.
# Then TEST-256 (skills + formation flags, as in the training prompts), paired with awr_unit under the same flags.
cd ~/cs221/project; G=2039270; KEY=$(cat /home/users/para2046/projects/202610/multiagent/data/llm_api_key); export VLLM_KEY=$KEY
PY=/home/users/para2046/projects/202610/multiagent/.venv-vllm/bin/python; SCR=/scratch/users/$USER/cs221_runs
for p in $(ps -u $USER -o pid,args | awk '/srun --jobid=2039270 .*vllm.entrypoints/ && !/awk/{print $1}'); do kill $p; done; sleep 60
SF="SMAC_SKILLS=1 SMAC_FORMATION=1"
srun --jobid=$G --overlap --ntasks=1 env $SF scripts/cluster_env_server.sh 9556 4 --opponent builtin --brief unified --channel struct \
  --reward shaped2 --global-state > logs/env_awr_last5.log 2>&1 &
sleep 90
mkdir -p $SCR/runs/awr_last5; [ -e runs/awr_last5 ] || ln -s $SCR/runs/awr_last5 runs/awr_last5
echo "$(date +%H:%M) training"
srun --jobid=$G --overlap --ntasks=1 env $SF scripts/cluster_train.sh campaign_awr_last5 http://oat-01:9556 --mode bc \
  --data runs/last5_train --weighting awr --awr-beta 1.0 --min-weight 0.3 --teacher-reward v2 \
  --adapter runs/awr_unit/adapter --epochs 1 --batch 1 --grad-accum 8 --lr 5e-5 --lora-r 16 \
  --max-new-tokens 24 --save-steps 1000000 --out runs/awr_last5 --awr-baseline state --awr-credit unit --awr-dmg-coef 3
[ -d runs/awr_last5/adapter ] || { echo "no adapter"; exit 1; }
echo "$(date +%H:%M) trained; serving"
for p in $(ps -u $USER -o pid,args | awk '/srun --jobid=2039270 .*env_server/ && !/awk/{print $1}'); do kill $p; done
srun --jobid=$G --overlap --ntasks=1 env VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=/tmp/$USER-vllm-cache \
  $PY -m vllm.entrypoints.openai.api_server --model google/gemma-4-E4B-it --served-model-name gemma4b \
  --enable-lora --max-lora-rank 16 --lora-modules awr_last5=$PWD/runs/awr_last5/adapter \
  --host 0.0.0.0 --port 8231 --api-key "$KEY" --max-model-len 8192 --gpu-memory-utilization 0.85 --language-model-only \
  > logs/vllm_awr_last5.log 2>&1 &
for i in $(seq 1 60); do curl -s -H "Authorization: Bearer $KEY" http://oat-01:8231/v1/models | grep -q awr_last5 && break; sleep 20; done
T=last5_test; mkdir -p $SCR/runs/$T logs/$T; [ -e runs/$T ] || ln -s $SCR/runs/$T runs/$T
for i in $(seq 0 7); do J=$([ $i -lt 4 ] && echo 2039270 || echo 2056710)
  srun --jobid=$J --overlap --ntasks=1 --cpus-per-task=1 env $SF SC2PATH=$PWD/external/sc2/StarCraftII \
    .venv-smac/bin/python -m smac_llm.play --episodes 32 --seed $((1000*i+7)) --scenario-start $((400000+32*i)) \
    --out runs/$T/s$((400000+32*i)).jsonl --a "llm:http://oat-01:8231/v1:awr_last5" --api-key-env VLLM_KEY \
    --opponent builtin --brief unified --channel struct --temperature 0.7 > logs/$T/s$((400000+32*i)).log 2>&1 &
done; wait; echo "$(date +%H:%M) awr_last5 TEST-256 done"
