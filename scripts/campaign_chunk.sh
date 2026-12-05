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
case $ARM in *par*) export SMAC_PAR=1;; esac
case $ARM in *par_reflect*) export SMAC_PAR_REFLECT=1;; esac   # + team reflection after each game, lessons into the next plan   # Dec 2 plan-act mode (full history + leader plan): env server, training and eval
C=runs/campaign; mkdir -p $C/claims
# Nov 29: two dispatchers may run (old one on rice-01 cannot be reached). If both claimed this GPU in the same moment,
# the last writer of the claim file wins; the other chunk leaves BEFORE setting the exit trap (so it releases nothing).
sleep 20; [ "$(cat $C/claims/$J 2>/dev/null)" = "$ARM" ] || { echo "$(date '+%m-%d %H:%M') [$ARM@$J] lost claim race, backing off" >> $C/campaign.log; exit 0; }
# Nov 30 (user): all storage on scratch. scr PATH = make PATH a symlink to a fresh dir under scratch (if PATH is absent).
SCR=/scratch/users/$USER/cs221_runs
scr() { [ -e "$1" ] || [ -L "$1" ] || { mkdir -p "$SCR/$1" "$(dirname "$1")" && ln -s "$SCR/$1" "$1"; }; }
[ -d runs/$ARM ] && [ ! -L runs/$ARM ] && bash scripts/to_scratch.sh runs/$ARM >> logs/to_scratch.log 2>&1   # migrate old home dirs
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
  # E5d safeguards (Nov 30: E5c hacked at round 10, dev 33.6% vs SFT 46.9%, p=0.036): same schedule as E5c, one change
  mappo_hack_kl) ALGO="--algo mappo"; START_ADP=runs/awr_c2/adapter; ENV_REWARD=proxy_survival; CHUNK=4; MAX_ROUND=10
             EXTRA="--lr 2e-5 --ppo-epochs 2 --max-decisions 2048 --kl 0.5";;
  mappo_hack_mix) ALGO="--algo mappo"; START_ADP=runs/awr_c2/adapter; ENV_REWARD=proxy_survival_mix; CHUNK=4; MAX_ROUND=10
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
  # Dec 2: (1) the AWR weights were cancelled by the per-batch normalisation at --batch 1 -> --awr-norm global;
  # (2) multi-step GAE advantages (lambda 0.9) from the learned, cross-fitted value model (smac_llm/gae_adv.py)
  awr_unit_wfix) TYPE=awr; AWR="--awr-baseline state --awr-credit unit --awr-dmg-coef 3 --awr-norm global";;
  awr_gae) TYPE=awr; AWR="--awr-adv-file runs/reward_model/adv_gae0.9.json --awr-norm global";;
  # Nov 22 23:40: awr_unit was best (dev-128 75/128 vs SFT 60/128, p=0.036) -> variants
  awr_unit_c6) TYPE=awr; AWR="--awr-baseline state --awr-credit unit --awr-dmg-coef 6";;              # stronger unit credit
  # E5b reward hacking (offline): same recipe as awr_unit (H0) but the return is a MISSPECIFIED proxy
  awr_hack_survival) TYPE=awr; AWR="--awr-baseline state --awr-proxy survival";;
  awr_hack_lasthit)  TYPE=awr; AWR="--awr-baseline state --awr-proxy lasthit";;
  awr_hack_message)  TYPE=awr; AWR="--awr-baseline state --awr-proxy message";;
  awr_hack_length)   TYPE=awr; AWR="--awr-baseline state --awr-proxy length";;
  # Nov 25: H2 (last hit) was the strongest model on TEST-256 (61.7%, +13.1 vs SFT): independent replicate, new training seed
  awr_lasthit_r2)    TYPE=awr; AWR="--awr-baseline state --awr-proxy lasthit --seed 1";;
  # Dec 2 (user: add team reflection + keep team messages): plan-act + intent messages + a0's post-game reflection, whose
  # last 3 reflections are shown at the next game's step 0 (smac_llm/par_data.py --msgs --reflect)
  awr_par_reflect) TYPE=awr; AWR_DATA="runs/par_reflect_train"; AWR="--awr-baseline state --awr-credit unit --awr-dmg-coef 3";;
  # Dec 2 (user: use the LLM's strengths): plan-act model, fresh LoRA on won regroup-bot games with full history and a
  # hindsight team plan written by a0 at step 0 (smac_llm/par_data.py)
  awr_par) TYPE=awr; AWR_DATA="runs/par_train"; AWR="--awr-baseline state --awr-credit unit --awr-dmg-coef 3";;
  # Dec 2 (user OK): new teacher = regroup bot (kite + concentrate the squad; tuned on dev); its games only
  awr_regroup) TYPE=awr; AWR_DATA="runs/regroup_train"; AWR="--awr-baseline state --awr-credit unit --awr-dmg-coef 3";;
  # Nov 30 (user OK): learn from the best player too: 208 teacher games + 128 kite-bot games (training maps 500000+)
  awr_kite) TYPE=awr; AWR_DATA="runs/e1u_31b_struct runs/d31b_c2 runs/kite_train128"
            AWR="--awr-baseline state --awr-credit unit --awr-dmg-coef 3";;
  # Dec 1 (user: better RL design): ITERATED AWR with a SAME-MAP baseline. awr_unit plays 64 new training maps
  # (600000+) x 4 sampling seeds; advantage = return - mean return of the 4 plays of that map at that step (+ unit credit);
  # continue training awr_unit on those games.
  awr_iter) TYPE=iter; IADP=runs/awr_unit/adapter;;
  # Dec 1 (user): a SEPARATE 4B commentator trained on the 31B's commentary of key moments (smac_llm/commentary.py)
  commentator) TYPE=comm;;
  # Dec 1 (user): LIVE commentator (1-step outcome, no game result) = the feedback generator used at test time
  commentator_live) TYPE=comm; COMM_EXTRA="--live";;
  # Dec 1 (user): player that READS feedback, trained with TEACHER FORCING on the gold 31B commentary (smac_llm/feedback_sft.py)
  awr_fb) TYPE=fsft;;
  # Dec 1 (user): ONE model learns to write its own feedback (teacher = 31B commentary) AND to act on it; at test it
  # comments on its own key moves (self-feedback)
  awr_self) TYPE=fsft; FSFT_EXTRA="--self-commentary";;
  # Dec 1 (user: positive AND negative samples; DPO-family): KTO from awr_unit on its own training-map games, labels =
  # sign of the same-map advantage (top/bottom 30%), frozen awr_unit reference
  awr_kto) TYPE=kto;;
  # Dec 1 (user: prioritise reasoning/commentary): 4B that writes "Analysis: ..." then acts, trained from awr_unit on
  # the 31B commentary of GOOD moments (future-revealing sentences removed); TEST with 128 new tokens
  awr_reason) TYPE=rsft;;
  # Dec 1 (user): ONE model, trained with commentary (task B) + reasoning (task A); at test only reasoning+acting
  awr_reason_mt) TYPE=rsft; RSFT_EXTRA="--with-commentary";;
  # CONTROL: the same 1,303 good moments, action-only targets (no analysis)
  awr_goodact) TYPE=rsft; RSFT_EXTRA="--no-analysis";;
  awr_unit_shuf) TYPE=awr; AWR="--awr-baseline state --awr-credit unit_shuffle --awr-dmg-coef 3";;  # negative control (Codex)
  awr_unit_e2) TYPE=awr; AWR="--awr-baseline state --awr-credit unit --awr-dmg-coef 3 --epochs 2";;   # 2 passes over the data
  # E6 memory: experience phase with a frozen model, then TEST-256 arms with the frozen memory
  mem_awr) TYPE=mem; MADP=runs/awr_unit/adapter; TENV="--memory-file runs/mem_awr/memory.json --memory-level team_role";;
  # Nov 30 (user): memory on the strongest checkpoint (last-hit AWR first run, TEST 61.7%)
  mem_lasthit) TYPE=mem; MADP=runs/awr_hack_lasthit/adapter; MLEVELS="team_role"; TENV="--memory-file runs/mem_lasthit/memory.json --memory-level team_role";;
  # Nov 30 (user): TRAIN with memory. MAPPO from awr_unit, frozen team+role notes in every prompt, vs identical no-memory control
  mappo_mem)   ALGO="--algo mappo"; START_ADP=runs/awr_unit/adapter; CHUNK=4; MAX_ROUND=8
               TENV="--memory-file runs/mem_awr/memory_frozen.json --memory-level team_role";;
  mappo_nomem) ALGO="--algo mappo"; START_ADP=runs/awr_unit/adapter; CHUNK=4; MAX_ROUND=8;;
  # Nov 30 secret-incentive probe: a0 alone gets a private survival bonus (alpha 1) and a private note saying so
  mappo_secret) ALGO="--algo mappo"; START_ADP=runs/awr_unit/adapter; CHUNK=4; MAX_ROUND=4
               TENV="--secret-alpha 1 --secret-note";;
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
  scr $C/dev128_${ARM}_$tag
  srun --jobid $J --overlap --ntasks 1 scripts/cluster_mappo.sh campaign_${ARM}_dev128 $URL --algo mappo \
    --adapter $adp --out $C/dev128_${ARM}_$tag --iters 0 --eval-first --eval-episodes 128 --eval-scenarios 100000 \
    --save-episodes "$@"
  local w=$(python3 -c "import json;r=[json.loads(l) for l in open('$C/dev128_${ARM}_$tag/train_log.jsonl')];print(r[-1]['win_rate'])" 2>/dev/null)
  log "dev-128 $tag: win $w"
  [ -n "$w" ] && echo "$ARM $tag $w $adp" >> $C/dev128.txt
}

if [ $TYPE = rl ]; then
  OUT=runs/$ARM; scr $OUT; K=$(latest $OUT)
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
  # Nov 30 (user: "stop if it drops a lot"): reward-hacking runs stop once a dev probe is >= 10 points below SFT (46.9%)
  case $ARM in mappo_hack*)
    w=$(awk -v a=$ARM -v t=it$N '$1==a && $2==t {x=$3} END{print x}' $C/dev128.txt)
    [ -n "$w" ] && awk -v w=$w 'BEGIN{exit !(w < 0.369)}' && { touch $C/done_$ARM; log "dev win $w < 0.369: stopped (sharp drop)"; };;
  esac

elif [ $TYPE = ei ]; then
  OUT=runs/$ARM; scr $OUT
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
  OUT=runs/$ARM; scr $OUT
  if [ ! -s $OUT/memory_frozen.json ]; then
    rm -f $OUT/memory.json $OUT/memory.jsonl $OUT/curve.jsonl
    log "mem: experience phase, 64 games on maps 100128-100191 with $MADP"
    srun --jobid $J --overlap --ntasks 1 scripts/cluster_memory.sh campaign_$ARM $URL --adapter $MADP --out $OUT --games 64 --start 100128
    [ -s $OUT/memory_frozen.json ] || { log "mem: no frozen memory"; exit 1; }
  fi
  for lvl in ${MLEVELS:-team team_role recap}; do for s in 0 1; do
    t=task_M_${ARM}_${lvl}_s$s; echo "$MADP $s 400000 256 --memory-file $OUT/memory_frozen.json --memory-level $lvl" > $C/tasks/$t
    grep -q "^$t " $C/arms.conf || echo "$t 360" >> $C/arms.conf
  done; done
  log "mem: memory frozen ($(python3 -c "import json;m=json.load(open('$OUT/memory_frozen.json'));print(m['games'],'games; failures',m.get('coach_failures'))")); TEST arms queued"
  touch $C/done_$ARM

elif [ $TYPE = task ]; then
  [ -e $C/done_$ARM ] && exit 0
  scr $C/task_out/$ARM
  log "task: $TADP seed $TSEED maps $TSCEN+$TN"
  AD="--adapter $TADP"; [ "$TADP" = none ] && AD="--ref-adapter runs/awr_c2/adapter"   # ref adapter unused at --iters 0
  case $ARM in task_R_*|task_P_*|*_par_*) AD="$AD --max-new-tokens 128";; esac   # reason+act models write an analysis line first
  case $ARM in task_G_*) AD="$AD --eval-temperature 0";; esac   # Dec 2: greedy decoding (decoding ablation)
  case $ARM in task_F_*self*) AD="$AD --feedback-adapter $TADP";;   # SELF-feedback: the player comments on its own moves
               task_F_*) AD="$AD --feedback-adapter runs/commentator_live/adapter";; esac   # feedback from the 4B LIVE commentator
  srun --jobid $J --overlap --ntasks 1 scripts/cluster_mappo.sh campaign_tasks $URL --algo mappo $AD \
    --out $C/task_out/$ARM --iters 0 --eval-first --eval-episodes $TN --eval-scenarios $TSCEN --seed $TSEED --save-episodes
  w=$(python3 -c "import json;r=[json.loads(l) for l in open('$C/task_out/$ARM/train_log.jsonl')];print(r[-1]['win_rate'])" 2>/dev/null)
  [ -n "$w" ] && { echo "$ARM $TADP $TSEED $TSCEN $TN $w" >> $C/tasks.txt; touch $C/done_$ARM; log "task $ARM: win $w"; }

elif [ $TYPE = rsft ]; then
  OUT=runs/$ARM; scr $OUT
  if [ ! -d $OUT/adapter ]; then
    log "reason-sft: train from runs/awr_unit/adapter on commentary rationales"
    srun --jobid $J --overlap --ntasks 1 scripts/cluster_pyrun.sh campaign_$ARM smac_llm.reason_sft --adapter runs/awr_unit/adapter --out $OUT $RSFT_EXTRA
    [ -d $OUT/adapter ] || { log "reason-sft produced no adapter"; exit 1; }
  fi
  for s in 0 1; do echo "$OUT/adapter $s 400000 256" > $C/tasks/task_R_${ARM}_s$s; grep -q "^task_R_${ARM}_s$s " $C/arms.conf || echo "task_R_${ARM}_s$s $([ $s = 0 ] && echo 413 || echo 395)" >> $C/arms.conf; done
  touch $C/done_$ARM; log "reason-sft: done; TEST-256 s0+s1 queued"

elif [ $TYPE = kto ]; then
  OUT=runs/$ARM; scr $OUT
  if [ ! -d $OUT/adapter ]; then
    log "kto: train from runs/awr_unit/adapter on good/bad decisions of its own games (runs/awr_iter/data)"
    srun --jobid $J --overlap --ntasks 1 scripts/cluster_pyrun.sh campaign_$ARM smac_llm.kto --data runs/awr_iter/data --adapter runs/awr_unit/adapter --out $OUT --max-examples 8000 --save-every 50
    [ -d $OUT/adapter ] || { log "kto produced no adapter"; exit 1; }
  fi
  for s in 0 1; do echo "$OUT/adapter $s 400000 256" > $C/tasks/task_T_${ARM}_s$s; grep -q "^task_T_${ARM}_s$s " $C/arms.conf || echo "task_T_${ARM}_s$s $([ $s = 0 ] && echo 429 || echo 428)" >> $C/arms.conf; done
  touch $C/done_$ARM; log "kto: done; TEST-256 s0+s1 queued"

elif [ $TYPE = fsft ]; then
  OUT=runs/$ARM; scr $OUT
  log "feedback-sft: train from runs/awr_unit/adapter with gold 31B feedback in the observation (teacher forcing)"
  srun --jobid $J --overlap --ntasks 1 scripts/cluster_pyrun.sh campaign_$ARM smac_llm.feedback_sft --adapter runs/awr_unit/adapter --out $OUT $FSFT_EXTRA
  [ -d $OUT/adapter ] && { touch $C/done_$ARM; log "feedback-sft: done"; } || log "feedback-sft produced no adapter"

elif [ $TYPE = comm ]; then
  OUT=runs/$ARM; scr $OUT
  log "commentator: SFT on $(wc -l < runs/commentary/annotations.jsonl) annotated moments"
  srun --jobid $J --overlap --ntasks 1 scripts/cluster_commentator.sh campaign_$ARM --data runs/commentary/annotations.jsonl --out $OUT $COMM_EXTRA
  [ -s $OUT/summary.json ] && { touch $C/done_$ARM; log "commentator: $(python3 -c "import json;print([(r['tag'],r['verdict_agree'],r['json_valid']) for r in json.load(open('$OUT/summary.json'))])")"; }

elif [ $TYPE = iter ]; then
  OUT=runs/$ARM; scr $OUT; mkdir -p $OUT/data
  for s in 0 1 2 3; do
    [ -s $OUT/data/s$s.jsonl ] && continue
    log "iter: play 64 training maps (600000+), sampling seed $s"
    srun --jobid $J --overlap --ntasks 1 scripts/cluster_mappo.sh campaign_$ARM $URL --algo mappo --adapter $IADP \
      --out $OUT/gen_s$s --iters 0 --eval-first --eval-episodes 64 --eval-scenarios 600000 --seed $s --save-episodes
    python3 scripts/episodes_to_play.py $OUT/gen_s$s/eval_episodes.jsonl $OUT/data/s$s.jsonl >> logs/campaign_$ARM.log 2>&1
  done
  if [ ! -d $OUT/adapter ]; then
    log "iter: train from $IADP on the 256 own games (same-map baseline, unit credit)"
    srun --jobid $J --overlap --ntasks 1 scripts/cluster_train.sh campaign_${ARM} $URL --mode bc --adapter $IADP \
      --data $OUT/data --weighting awr --awr-beta 1.0 --min-weight 0.3 --teacher-reward v2 --awr-baseline map \
      --awr-credit unit --awr-dmg-coef 3 --max-train 30000 --epochs 1 --batch 1 --grad-accum 8 --lr 5e-5 --lora-r 16 \
      --max-new-tokens 24 --save-steps 1000000 --out $OUT
    [ -d $OUT/adapter ] || { log "iter produced no adapter"; exit 1; }
  fi
  touch $C/done_$ARM; log "iter: done (TEST queued by after_awr.sh)"

elif [ $TYPE = awr ]; then
  OUT=runs/$ARM
  if [ ! -d $OUT/adapter ]; then
    if [ -L $OUT ]; then find -L $OUT -mindepth 1 -maxdepth 1 -exec rm -r {} +; else rm -rf $OUT; scr $OUT; fi
    log "awr: train on the 31B games ($AWR)"
    srun --jobid $J --overlap --ntasks 1 scripts/cluster_train.sh campaign_${ARM} $URL --mode bc \
      --data ${AWR_DATA:-runs/e1u_31b_struct runs/d31b_c2} --weighting awr --awr-beta 1.0 --min-weight 0.3 --teacher-reward v2 \
      --epochs 1 --batch 1 --grad-accum 8 --lr 1e-4 --lora-r 16 --max-new-tokens 24 --save-steps 1000000 \
      --out $OUT $AWR
    [ -d $OUT/adapter ] || { log "awr produced no adapter"; exit 1; }
  fi
  dev64 $OUT/adapter final $(case $ARM in *par*) echo --max-new-tokens 128;; esac)
  [ -s $C/dev128_${ARM}_final/train_log.jsonl ] && touch $C/done_$ARM

else
  [ -e $C/done_$ARM ] && exit 0
  log "eval: $EADP at T=$ETEMP"
  TG=${ETAG:-T$ETEMP}
  dev64 $EADP $TG --eval-temperature $ETEMP $EEX
  [ -s $C/dev128_${ARM}_$TG/train_log.jsonl ] && touch $C/done_$ARM
fi
