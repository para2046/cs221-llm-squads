#!/usr/bin/env bash
# Dec 3 (user): self-improvement distillation, 3 hyper-parameter variants in parallel + MAPPO, all on the SAME TEST-256
# (maps 400000-400255, 8 workers x 32, seeds 1000i+7, skills + formation flags, T=0.7) as awr_sf_test / last5_test.
#   si_base  : lr 5e-5, awr-beta 1.0   (oat-03, job 2042488)
#   si_lr1e4 : lr 1e-4, awr-beta 1.0   (oat-06, job 2042576)
#   si_beta05: lr 5e-5, awr-beta 0.5   (oat-06, job 2042777)   all: continue awr_unit LoRA, max-train 16000, guide removed
#   mappo_si : MAPPO 4 rounds from si_base, KL anchor si_base (oat-01, job 2039270, after the awr_last5 replicate's TEST)
cd ~/cs221/project; KEY=$(cat /home/users/para2046/projects/202610/multiagent/data/llm_api_key); export VLLM_KEY=$KEY
PY=/home/users/para2046/projects/202610/multiagent/.venv-vllm/bin/python; SCR=/scratch/users/$USER/cs221_runs; SF="SMAC_SKILLS=1 SMAC_FORMATION=1"
until grep -q "series done" logs/series31_more.out; do sleep 60; done
D=runs/selfimprove_train; mkdir -p $SCR/$D; [ -e $D ] || ln -s $SCR/$D $D
.venv-smac/bin/python scripts/selfimprove_build.py $D | tee logs/selfimprove_data.txt
killv() { for p in $(ps -u $USER -o pid,args | awk -v j="srun --jobid=$1 " 'index($0,j) && /vllm.entrypoints|env_server/ && !/awk/{print $1}'); do kill $p; done; }
test256() {  # tag lora_name host port gpujob
  local T=$1; mkdir -p $SCR/runs/$T logs/$T; [ -e runs/$T ] || ln -s $SCR/runs/$T runs/$T
  for i in $(seq 0 7); do local J=$([ $i -lt 4 ] && echo $5 || echo 2056710)
    srun --jobid=$J --overlap --ntasks=1 --cpus-per-task=1 env $SF SC2PATH=$PWD/external/sc2/StarCraftII \
      .venv-smac/bin/python -m smac_llm.play --episodes 32 --seed $((1000*i+7)) --scenario-start $((400000+32*i)) \
      --out runs/$T/s$((400000+32*i)).jsonl --a "llm:http://$3:$4/v1:$2" --api-key-env VLLM_KEY \
      --opponent builtin --brief unified --channel struct --temperature 0.7 > logs/$T/s$((400000+32*i)).log 2>&1 &
  done; wait; echo "$(date +%H:%M) $T done"
}
serve() {  # gpujob port lora_name adapter_path
  srun --jobid=$1 --overlap --ntasks=1 env VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=/tmp/$USER-vllm-cache \
    $PY -m vllm.entrypoints.openai.api_server --model google/gemma-4-E4B-it --served-model-name gemma4b \
    --enable-lora --max-lora-rank 16 --lora-modules $3=$PWD/$4 --host 0.0.0.0 --port $2 --api-key "$KEY" \
    --max-model-len 8192 --gpu-memory-utilization 0.85 --language-model-only > logs/vllm_$3.log 2>&1 &
}
variant() {  # name gpujob host envport vllmport lr beta
  local N=$1 J=$2 H=$3
  killv $J; sleep 60
  srun --jobid=$J --overlap --ntasks=1 env $SF scripts/cluster_env_server.sh $4 4 --opponent builtin --brief unified --channel struct \
    --reward shaped2 --global-state > logs/env_$N.log 2>&1 &
  sleep 90; mkdir -p $SCR/runs/$N; [ -e runs/$N ] || ln -s $SCR/runs/$N runs/$N
  echo "$(date +%H:%M) train $N"
  srun --jobid=$J --overlap --ntasks=1 env $SF scripts/cluster_train.sh campaign_$N http://$H:$4 --mode bc \
    --data runs/selfimprove_train --weighting awr --awr-beta $7 --min-weight 0.3 --teacher-reward v2 --adapter runs/awr_unit/adapter \
    --max-train 16000 --epochs 1 --batch 1 --grad-accum 8 --lr $6 --lora-r 16 --max-new-tokens 24 --save-steps 1000000 \
    --out runs/$N --awr-baseline state --awr-credit unit --awr-dmg-coef 3
  [ -d runs/$N/adapter ] || { echo "$N: no adapter"; return 1; }
  killv $J; sleep 30; echo "$(date +%H:%M) $N trained"; serve $J $5 $N runs/$N/adapter
  for i in $(seq 1 60); do curl -s -H "Authorization: Bearer $KEY" http://$H:$5/v1/models | grep -q "\"$N\"" && break; sleep 20; done
  test256 ${N}_test $N $H $5 $J
}
variant si_base   2042488 oat-03 9561 8232 5e-5 1.0 &
variant si_lr1e4  2042576 oat-06 9562 8233 1e-4 1.0 &
variant si_beta05 2042777 oat-06 9563 8234 5e-5 0.5 &
# MAPPO from si_base on oat-01 once the replicate's TEST is done and si_base is trained
( until grep -q "TEST-256 done" logs/awr_last5_s1.out && [ -d runs/si_base/adapter ]; do sleep 120; done
  killv 2039270; sleep 60
  srun --jobid=2039270 --overlap --ntasks=1 env $SF scripts/cluster_env_server.sh 9564 8 --opponent builtin --brief unified --channel struct \
    --reward shaped2 --global-state > logs/env_mappo_si.log 2>&1 &
  sleep 120; mkdir -p $SCR/runs/mappo_si; [ -e runs/mappo_si ] || ln -s $SCR/runs/mappo_si runs/mappo_si
  echo "$(date +%H:%M) MAPPO from si_base"
  srun --jobid=2039270 --overlap --ntasks=1 env $SF scripts/cluster_mappo.sh campaign_mappo_si http://oat-01:9564 --algo mappo \
    --adapter runs/si_base/adapter --start-iter 0 --out runs/mappo_si --iters 4 \
    --episodes-per-iter 16 --max-decisions 1024 --ppo-epochs 1 --lr 1e-5 --eval-every 4 --eval-episodes 16 \
    --eval-scenarios 100000 --save-every 4 --save-episodes --ref-adapter runs/si_base/adapter
  killv 2039270; sleep 30
  A=$(ls -d runs/mappo_si/adapter_it* 2>/dev/null | sort -t t -k2 -n | tail -1); echo "$(date +%H:%M) MAPPO done: $A"
  [ -n "$A" ] && { serve 2039270 8231 mappo_si $A
    for i in $(seq 1 60); do curl -s -H "Authorization: Bearer $KEY" http://oat-01:8231/v1/models | grep -q '"mappo_si"' && break; sleep 20; done
    test256 mappo_si_test mappo_si oat-01 8231 2039270; } ) &
wait; echo "$(date +%H:%M) pipeline done"
