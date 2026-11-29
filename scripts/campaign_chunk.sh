#!/usr/bin/env bash
# One chunk of the RL campaign (2026-11-20 .. 11-23) on one held GPU job. The dispatcher runs a COPY of this file,
# so editing it does not disturb running chunks.
#   1. start an SC2 env server on the GPU node's own CPUs (port 9000 + job % 900);
#   2. do one unit of work for ARM (types below);
#   3. evaluate the new checkpoint on the 64 development maps (seeds 100000-100063) -> runs/campaign/dev64.txt.
# usage: chunk.sh ARM JOBID
# Arm types:
#   rl   : resume MAPPO/GRPO from the arm's latest adapter_itN for CHUNK rounds
#   ei   : expert iteration (offline, ReST-style): play 64 games with the current policy on fresh seeds
#          (300000+, T=0.7 as in testing), keep the WON games, fine-tune the policy on them (1 epoch), evaluate
#   eval : one-off dev-64 evaluation of a fixed adapter with given sampling settings
cd ~/cs221/project
ARM=$1; J=$2; CHUNK=${CHUNK:-8}
C=runs/campaign; mkdir -p $C/claims
T0=$(date +%s)
trap 'kill $SRV 2>/dev/null; echo "$ARM $(( $(date +%s) - T0 ))" >> $C/usage.txt; rm -f $C/claims/$J; echo "$(date "+%m-%d %H:%M") [$ARM@$J] exit"' EXIT
log() { echo "$(date '+%m-%d %H:%M') [$ARM@$J] $*" | tee -a $C/campaign.log; }
latest() { ls -d $1/adapter_it* 2>/dev/null | sed 's/.*_it//' | sort -n | tail -1; }
# Nov 21: back to the mappo_full settings (lr 1e-5, 1 PPO epoch, 1024 decisions). The 8x larger update of the first
# campaign chunks (lr 2e-5, 2 epochs, 2048) drifted from SFT (KL 0.02 -> 0.17 in 8 rounds) and training win fell 58% -> 34%.
COMMON_RL="--episodes-per-iter 16 --max-decisions 1024 --ppo-epochs 1 --lr 1e-5 --eval-every 4 --eval-episodes 16 \
  --eval-scenarios 100000 --save-every 4 --save-episodes --ref-adapter runs/awr_c2/adapter"

# ---- arm definitions ----
TYPE=rl; EXTRA=""
case $ARM in
  mappo_v2) BASE=runs/mappo_full; ALGO="--algo mappo";;
  grpo_v2)  BASE=runs/grpo_ai_full; ALGO="--algo grpo --group-size 4";;
  mappo_v3) BASE=runs/mappo_full; ALGO="--algo mappo"; EXTRA="--action-weight 0.75";;   # same start as v2; only change: action tokens 75% of the policy loss
  # Nov 21 restart with the mappo_full update size (COMMON_RL), from the same round-23 checkpoints:
  mappo_v4) BASE=runs/mappo_full; ALGO="--algo mappo";;                               # plain continuation of mappo_full
  mappo_aw) BASE=runs/mappo_full; ALGO="--algo mappo"; EXTRA="--action-weight 0.75";; # + action-weighted loss
  grpo_v3)  BASE=runs/grpo_ai_full; ALGO="--algo grpo --group-size 4";;               # plain continuation of grpo_ai_full
  # Nov 22 (user: sample more in training): 64 games per update = 16 maps x 4 plays, same optimizer steps
  # E5c online Goodhart (reward hacking): MAPPO from SFT trained ONLY on the per-unit survival proxy, large updates,
  # 4-round chunks so every chunk ends with a DEV-128 probe (rounds 4, 8, 12, 16)
  mappo_hack_survival) ALGO="--algo mappo"; START_ADP=runs/awr_c2/adapter; ENV_REWARD=proxy_survival; CHUNK=4; MAX_ROUND=16
             EXTRA="--lr 2e-5 --ppo-epochs 2 --max-decisions 2048";;
  mappo_g64) BASE=runs/mappo_full; ALGO="--algo mappo"; EXTRA="--episodes-per-iter 64 --map-repeats 4 --max-decisions 4096 --grad-accum 32"
             SEC_ROUND=8000; CHUNK=${CHUNK_G64:-4};;
  mappo_b32) BASE=runs/mappo_full; ALGO="--algo mappo"; EXTRA="--episodes-per-iter 32 --max-decisions 2048 --grad-accum 16";;  # 2x games per update, same optimizer steps
  ei_v1)    TYPE=ei; START=runs/mappo_full/adapter_it23; EI_LR=2e-5;;
  evalT03)  TYPE=eval; EADP=runs/mappo_full/adapter_it23; ETEMP=0.3;;
  evalT05)  TYPE=eval; EADP=runs/mappo_full/adapter_it23; ETEMP=0.5;;
  evalT07)  TYPE=eval; EADP=runs/mappo_full/adapter_it23; ETEMP=0.7;;
  # noise check (Nov 21): the same checkpoint with another sampling seed, and SFT through the same eval path
  rep_it23_s1) TYPE=eval; EADP=runs/mappo_full/adapter_it23; ETEMP=0.7; ETAG=rep_s1; EEX="--seed 1";;
  rep_sft_s0)  TYPE=eval; EADP=runs/awr_c2/adapter; ETEMP=0.7; ETAG=sft_s0; EEX="";;
  rep_sft_s1)  TYPE=eval; EADP=runs/awr_c2/adapter; ETEMP=0.7; ETAG=sft_s1; EEX="--seed 1";;
  base_it23)   TYPE=eval; EADP=runs/mappo_full/adapter_it23; ETEMP=0.7; ETAG=it23; EEX="";;   # dev-128 baseline
  base_sft)    TYPE=eval; EADP=runs/awr_c2/adapter; ETEMP=0.7; ETAG=sft; EEX="";;             # paired with base_it23 (seed 0)
  # Nov 22: offline RL (AWR) on the 31B teacher games, from the base E4B, same settings as the SFT model runs/awr_c2
  awr_ctrl)  TYPE=awr; AWR="";;                                                     # original recipe, retrained
  awr_state) TYPE=awr; AWR="--awr-baseline state";;                                 # state-dependent baseline
  awr_unit)  TYPE=awr; AWR="--awr-baseline state --awr-credit unit --awr-dmg-coef 3";;  # + per-unit damage credit
  # Nov 22 23:40: awr_unit was best (dev-128 75/128 vs SFT 60/128, p=0.036) -> variants
  awr_unit_c6) TYPE=awr; AWR="--awr-baseline state --awr-credit unit --awr-dmg-coef 6";;              # stronger unit credit
  # E5b reward hacking (offline): same recipe as awr_unit (H0) but the return is a MISSPECIFIED proxy
  awr_hack_survival) TYPE=awr; AWR="--awr-baseline state --awr-proxy survival";;
  awr_hack_lasthit)  TYPE=awr; AWR="--awr-baseline state --awr-proxy lasthit";;
  awr_hack_message)  TYPE=awr; AWR="--awr-baseline state --awr-proxy message";;
  awr_hack_length)   TYPE=awr; AWR="--awr-baseline state --awr-proxy length";;
  # Nov 25: H2 (last hit) was the strongest model on TEST-256 (61.7%, +13.1 vs SFT): independent replicate, new training seed
  awr_lasthit_r2)    TYPE=awr; AWR="--awr-baseline state --awr-proxy lasthit --seed 1";;
  awr_unit_shuf) TYPE=awr; AWR="--awr-baseline state --awr-credit unit_shuffle --awr-dmg-coef 3";;  # negative control (Codex)
  awr_unit_e2) TYPE=awr; AWR="--awr-baseline state --awr-credit unit --awr-dmg-coef 3 --epochs 2";;   # 2 passes over the data
  # E6 memory: experience phase with a frozen model, then TEST-256 arms with the frozen memory
  mem_awr) TYPE=mem; MADP=runs/awr_unit/adapter; TENV="--memory-file runs/mem_awr/memory.json --memory-level team_role";;
  # final-evaluation tasks (written by scripts/campaign_final.sh): runs/campaign/tasks/<arm> = "ADAPTER SEED FIRST_MAP N_MAPS"
  task_*) TYPE=task; read TADP TSEED TSCEN TN TENV < $C/tasks/$ARM;;   # TADP "none" = base model; TENV = env-server args
  *) echo "unknown arm"; exit 1;;
esac

node=$(squeue -h -j $J -o %N); port=$((9000 + J % 900)); URL=http://$node:$port
srun --jobid $J --overlap --ntasks 1 scripts/cluster_env_server.sh $port 8 --opponent builtin --brief unified \
  --channel struct --reward ${ENV_REWARD:-shaped2} --global-state $TENV >> logs/campaign_env_$J.log 2>&1 &
SRV=$!
up() { curl -s -m 5 -X POST -H "Authorization: Bearer $(cat data/env_token)" $URL/info | grep -q n_envs; }
for i in $(seq 60); do up && break; sleep 10; done
up || { log "env server did not come up"; exit 1; }

dev64() {  # adapter tag [extra mappo args]. Since Nov 21 18:30: 128 dev maps (100000-100127) -> dev128.txt, because
  # one 64-game score is too noisy (MAPPO it23: 57.8% with seed 0, 43.8% with seed 1, same 64 maps).
  local adp=$1 tag=$2; shift 2
  srun --jobid $J --overlap --ntasks 1 scripts/cluster_mappo.sh campaign_${ARM}_dev128 $URL --algo mappo \
    --adapter $adp --out $C/dev128_${ARM}_$tag --iters 0 --eval-first --eval-episodes 128 --eval-scenarios 100000 \
    --save-episodes "$@"
  local w=$(python3 -c "import json;r=[json.loads(l) for l in open('$C/dev128_${ARM}_$tag/train_log.jsonl')];print(r[-1]['win_rate'])" 2>/dev/null)
  log "dev-128 $tag: win $w"
  [ -n "$w" ] && echo "$ARM $tag $w $adp" >> $C/dev128.txt
}

if [ $TYPE = rl ]; then
  OUT=runs/$ARM; K=$(latest $OUT)
  if [ -n "$K" ]; then ADP=$OUT/adapter_it$K; CR=$OUT/critic_it$K.pt
  elif [ -n "$START_ADP" ]; then ADP=$START_ADP; K=0; CR=""   # fresh run from SFT: critic trained from scratch (warm-up round)
  else ADP=$BASE/adapter_it23; K=23; CR=$BASE/critic_it23.pt; fi
  RES="--adapter $ADP --start-iter $K"; case $ARM in mappo_*) [ -n "$CR" ] && RES="$RES --critic-init $CR";; esac
  # fit the chunk into the job's remaining time: ~80 min per round + ~140 min for the dev-128 eval and margin
  left=$(squeue -h -j $J -o %L | awk -F'[-:]' '{n=NF; s=$n; if(n>=2) s+=60*$(n-1); if(n>=3) s+=3600*$(n-2); if(n==4) s+=86400*$1; print s}')
  fit=$(( (left - 8400) / ${SEC_ROUND:-4800} )); [ $fit -lt $CHUNK ] && CHUNK=$fit
  [ $CHUNK -lt 1 ] && { log "only ${left}s left on job $J: no room for a round"; exit 1; }
  # a checkpoint left without a dev-64 score (e.g. the job expired during the eval): score it first
  if [ -n "$(ls -d $OUT/adapter_it$K 2>/dev/null)" ] && ! awk -v a=$ARM -v t=it$K '$1==a && $2==t && NF==4' $C/dev128.txt 2>/dev/null | grep -q .; then
    log "it$K has no dev-64 score yet: evaluating it first"; dev64 $OUT/adapter_it$K it$K
    left=$(squeue -h -j $J -o %L | awk -F'[-:]' '{n=NF; s=$n; if(n>=2) s+=60*$(n-1); if(n>=3) s+=3600*$(n-2); if(n==4) s+=86400*$1; print s}')
    fit=$(( (left - 8400) / ${SEC_ROUND:-4800} )); [ $fit -lt $CHUNK ] && CHUNK=$fit; [ $CHUNK -lt 1 ] && exit 0
  fi
  if [ -n "$MAX_ROUND" ]; then   # fixed-length runs (E5c/E5d): stop at MAX_ROUND
    [ "$K" -ge "$MAX_ROUND" ] && { touch $C/done_$ARM; log "reached round $MAX_ROUND: done"; exit 0; }
    [ $((MAX_ROUND - K)) -lt $CHUNK ] && CHUNK=$((MAX_ROUND - K))
  fi
  log "rl: from $ADP (round $K), $CHUNK rounds"
  srun --jobid $J --overlap --ntasks 1 scripts/cluster_mappo.sh campaign_$ARM $URL $ALGO $RES --out $OUT \
    --iters $CHUNK $COMMON_RL $EXTRA
  N=$(latest $OUT); [ "$N" = "$K" ] && { log "no new checkpoint"; exit 1; }
  dev64 $OUT/adapter_it$N it$N

elif [ $TYPE = ei ]; then
  OUT=runs/$ARM; mkdir -p $OUT
  K=$(ls -d $OUT/round*/adapter 2>/dev/null | sed 's/.*round\([0-9]*\).*/\1/' | sort -n | tail -1)
  if [ -n "$K" ]; then ADP=$OUT/round$K/adapter; else ADP=$START; K=0; fi
  G=$OUT/gen$K
  if [ ! -s $G/eval_episodes.jsonl ] || [ $(wc -l < $G/eval_episodes.jsonl) -lt 64 ]; then
    rm -rf $G
    log "ei: round $K, generate 64 games from $ADP (seeds $((300000 + 64 * K))+)"
    srun --jobid $J --overlap --ntasks 1 scripts/cluster_mappo.sh campaign_${ARM}_gen $URL --algo mappo --adapter $ADP \
      --out $G --iters 0 --eval-first --eval-episodes 64 --eval-scenarios $((300000 + 64 * K)) --save-episodes
  fi
  python3 scripts/episodes_to_play.py $G/eval_episodes.jsonl $OUT/wins$K.jsonl --wins-only | tee -a $C/campaign.log
  log "ei: fine-tune on the won games -> round$((K + 1))"
  srun --jobid $J --overlap --ntasks 1 scripts/cluster_train.sh campaign_${ARM}_bc $URL --mode bc --adapter $ADP \
    --data $OUT/wins$K.jsonl --weighting filter --keep-frac 1.0 --teacher-reward smac --epochs 1 --batch 1 \
    --grad-accum 8 --lr $EI_LR --max-new-tokens 64 --out $OUT/round$((K + 1))
  [ -d $OUT/round$((K + 1))/adapter ] || { log "bc produced no adapter"; exit 1; }
  dev64 $OUT/round$((K + 1))/adapter round$((K + 1))

elif [ $TYPE = mem ]; then
  OUT=runs/$ARM; mkdir -p $OUT
  if [ ! -s $OUT/memory_frozen.json ]; then
    rm -f $OUT/memory.json $OUT/memory.jsonl $OUT/curve.jsonl
    log "mem: experience phase, 64 games on maps 100128-100191 with $MADP"
    srun --jobid $J --overlap --ntasks 1 scripts/cluster_memory.sh campaign_$ARM $URL --adapter $MADP --out $OUT --games 64 --start 100128
    [ -s $OUT/memory_frozen.json ] || { log "mem: no frozen memory"; exit 1; }
  fi
  for lvl in team team_role recap; do for s in 0 1; do
    t=task_M_${ARM}_${lvl}_s$s; echo "$MADP $s 400000 256 --memory-file $OUT/memory_frozen.json --memory-level $lvl" > $C/tasks/$t
    grep -q "^$t " $C/arms.conf || echo "$t 25" >> $C/arms.conf
  done; done
  log "mem: memory frozen ($(python3 -c "import json;m=json.load(open('$OUT/memory_frozen.json'));print(m['games'],'games; failures',m.get('coach_failures'))")); TEST arms queued"
  touch $C/done_$ARM

elif [ $TYPE = task ]; then
  [ -e $C/done_$ARM ] && exit 0
  log "task: $TADP seed $TSEED maps $TSCEN+$TN"
  AD="--adapter $TADP"; [ "$TADP" = none ] && AD="--ref-adapter runs/awr_c2/adapter"   # ref adapter unused at --iters 0
  srun --jobid $J --overlap --ntasks 1 scripts/cluster_mappo.sh campaign_tasks $URL --algo mappo $AD \
    --out $C/task_out/$ARM --iters 0 --eval-first --eval-episodes $TN --eval-scenarios $TSCEN --seed $TSEED --save-episodes
  w=$(python3 -c "import json;r=[json.loads(l) for l in open('$C/task_out/$ARM/train_log.jsonl')];print(r[-1]['win_rate'])" 2>/dev/null)
  [ -n "$w" ] && { echo "$ARM $TADP $TSEED $TSCEN $TN $w" >> $C/tasks.txt; touch $C/done_$ARM; log "task $ARM: win $w"; }

elif [ $TYPE = awr ]; then
  OUT=runs/$ARM
  if [ ! -d $OUT/adapter ]; then
    rm -rf $OUT; mkdir -p $OUT
    log "awr: train on the 31B games ($AWR)"
    srun --jobid $J --overlap --ntasks 1 scripts/cluster_train.sh campaign_${ARM} $URL --mode bc \
      --data runs/e1u_31b_struct runs/d31b_c2 --weighting awr --awr-beta 1.0 --min-weight 0.3 --teacher-reward v2 \
      --epochs 1 --batch 1 --grad-accum 8 --lr 1e-4 --lora-r 16 --max-new-tokens 24 --save-steps 1000000 \
      --out $OUT $AWR
    [ -d $OUT/adapter ] || { log "awr produced no adapter"; exit 1; }
  fi
  dev64 $OUT/adapter final
  [ -s $C/dev128_${ARM}_final/train_log.jsonl ] && touch $C/done_$ARM

else
  [ -e $C/done_$ARM ] && exit 0
  log "eval: $EADP at T=$ETEMP"
  TG=${ETAG:-T$ETEMP}
  dev64 $EADP $TG --eval-temperature $ETEMP $EEX
  [ -s $C/dev128_${ARM}_$TG/train_log.jsonl ] && touch $C/done_$ARM
fi
