#!/usr/bin/env bash
# Dec 3 17:15, final round on all 4 GPUs (identical TEST-256 as every other run):
#   oat-01 2039270: MAPPO 2 rounds from si_beta05 (KL anchor si_beta05) -> mappo_si_test   (the earlier MAPPO never started:
#                   my wait-on-vLLM bug)
#   oat-03 2042488: si_beta05 replicate, training seed 1 -> si_beta05_s1_test
#   oat-06 2042576: si_beta05 replicate, training seed 2 -> si_beta05_s2_test
#   oat-06 2042777: awr_last5 replicate, training seed 2 -> last5_s2_test
cd ~/cs221/project; KEY=$(cat /home/users/para2046/projects/202610/multiagent/data/llm_api_key); export VLLM_KEY=$KEY
PY=/home/users/para2046/projects/202610/multiagent/.venv-vllm/bin/python; SCR=/scratch/users/$USER/cs221_runs; SF="SMAC_SKILLS=1 SMAC_FORMATION=1"
killv() { for p in $(ps -u $USER -o pid,args | awk -v j="srun --jobid=$1 " 'index($0,j) && /vllm.entrypoints|env_server/ && !/awk/{print $1}'); do kill $p; done; }
test256() {  # tag lora host port gpujob
  local T=$1 P=""; mkdir -p $SCR/runs/$T logs/$T; [ -e runs/$T ] || ln -s $SCR/runs/$T runs/$T
  for i in $(seq 0 7); do local J=$([ $i -lt 4 ] && echo $5 || echo 2056710)
    srun --jobid=$J --overlap --ntasks=1 --cpus-per-task=1 env $SF SC2PATH=$PWD/external/sc2/StarCraftII \
      .venv-smac/bin/python -m smac_llm.play --episodes 32 --seed $((1000*i+7)) --scenario-start $((400000+32*i)) \
      --out runs/$T/s$((400000+32*i)).jsonl --a "llm:http://$3:$4/v1:$2" --api-key-env VLLM_KEY \
      --opponent builtin --brief unified --channel struct --temperature 0.7 > logs/$T/s$((400000+32*i)).log 2>&1 & P="$P $!"
  done; wait $P; echo "$(date +%H:%M) $T done"
}
serve() {  # gpujob port lora path
  srun --jobid=$1 --overlap --ntasks=1 env VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=/tmp/$USER-vllm-cache \
    $PY -m vllm.entrypoints.openai.api_server --model google/gemma-4-E4B-it --served-model-name gemma4b \
    --enable-lora --max-lora-rank 16 --lora-modules $3=$PWD/$4 --host 0.0.0.0 --port $2 --api-key "$KEY" \
    --max-model-len 8192 --gpu-memory-utilization 0.85 --language-model-only > logs/vllm_$3.log 2>&1 &
  for i in $(seq 1 60); do curl -s -H "Authorization: Bearer $KEY" http://$5:$2/v1/models | grep -q "\"$3\"" && break; sleep 20; done
}
train() {  # name gpujob host envport data beta seed maxtrain
  local N=$1 J=$2 H=$3; killv $J; sleep 60
  srun --jobid=$J --overlap --ntasks=1 env $SF scripts/cluster_env_server.sh $4 4 --opponent builtin --brief unified --channel struct \
    --reward shaped2 --global-state > logs/env_$N.log 2>&1 & local E=$!
  sleep 90; mkdir -p $SCR/runs/$N; [ -e runs/$N ] || ln -s $SCR/runs/$N runs/$N; echo "$(date +%H:%M) train $N"
  srun --jobid=$J --overlap --ntasks=1 env $SF scripts/cluster_train.sh campaign_$N http://$H:$4 --mode bc \
    --data $5 --weighting awr --awr-beta $6 --min-weight 0.3 --teacher-reward v2 --adapter runs/awr_unit/adapter \
    $8 --epochs 1 --batch 1 --grad-accum 8 --lr 5e-5 --lora-r 16 --max-new-tokens 24 --save-steps 1000000 \
    --out runs/$N --awr-baseline state --awr-credit unit --awr-dmg-coef 3 --seed $7
  killv $J; sleep 30; [ -d runs/$N/adapter ] || { echo "$N: no adapter"; return 1; }; echo "$(date +%H:%M) $N trained"
}
( train si_beta05_s1 2042488 oat-03 9571 runs/selfimprove_train 0.5 1 "--max-train 16000" && serve 2042488 8232 si_beta05_s1 runs/si_beta05_s1/adapter oat-03 && test256 si_beta05_s1_test si_beta05_s1 oat-03 8232 2042488 ) &
( train si_beta05_s2 2042576 oat-06 9572 runs/selfimprove_train 0.5 2 "--max-train 16000" && serve 2042576 8233 si_beta05_s2 runs/si_beta05_s2/adapter oat-06 && test256 si_beta05_s2_test si_beta05_s2 oat-06 8233 2042576 ) &
( train awr_last5_s2 2042777 oat-06 9573 runs/last5_train 1.0 2 "" && serve 2042777 8234 awr_last5_s2 runs/awr_last5_s2/adapter oat-06 && test256 last5_s2_test awr_last5_s2 oat-06 8234 2042777 ) &
( killv 2039270; sleep 60
  srun --jobid=2039270 --overlap --ntasks=1 env $SF scripts/cluster_env_server.sh 9574 8 --opponent builtin --brief unified --channel struct \
    --reward shaped2 --global-state > logs/env_mappo_si.log 2>&1 &
  sleep 120; mkdir -p $SCR/runs/mappo_si; [ -e runs/mappo_si ] || ln -s $SCR/runs/mappo_si runs/mappo_si; echo "$(date +%H:%M) MAPPO from si_beta05"
  srun --jobid=2039270 --overlap --ntasks=1 env $SF scripts/cluster_mappo.sh campaign_mappo_si http://oat-01:9574 --algo mappo \
    --adapter runs/si_beta05/adapter --start-iter 0 --out runs/mappo_si --iters 2 \
    --episodes-per-iter 16 --max-decisions 1024 --ppo-epochs 1 --lr 1e-5 --eval-every 2 --eval-episodes 16 \
    --eval-scenarios 100000 --save-every 2 --save-episodes --ref-adapter runs/si_beta05/adapter
  killv 2039270; sleep 30; A=$(ls -d runs/mappo_si/adapter_it* 2>/dev/null | sort -t t -k2 -n | tail -1); echo "$(date +%H:%M) MAPPO done: $A"
  [ -n "$A" ] && serve 2039270 8231 mappo_si $A oat-01 && test256 mappo_si_test mappo_si oat-01 8231 2039270 ) &
wait; echo "$(date +%H:%M) final round done"
