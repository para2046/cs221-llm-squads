#!/usr/bin/env bash
# Dec 3 (user: 3 series x 75 games, win-rate curve, no control): 31B self-evolving guide (same flags as evolve31_long_raw:
# skills + formation + post-game revision, no comms), NEW maps 580000+75i, seed 1000i+29. Credit guard stops at < $0.30.
# Free extra: the same with the 4B awr_unit on oat-06:8234.
cd ~/cs221/project; set -a; . ./.env; set +a; export VLLM_KEY=$(cat /home/users/para2046/projects/202610/multiagent/data/llm_api_key)
SCR=/scratch/users/$USER/cs221_runs
for T in curve31_raw curve4b_awr; do mkdir -p $SCR/runs/$T logs/$T; [ -e runs/$T ] || ln -s $SCR/runs/$T runs/$T; done
for i in 0 1 2; do S=$((580000+75*i))
  srun --jobid=2056710 --overlap --ntasks=1 --cpus-per-task=1 env SMAC_SKILLS=1 SMAC_FORMATION=1 SMAC_EVOLVE_GUIDE=1 SC2PATH=$PWD/external/sc2/StarCraftII \
    .venv-smac/bin/python -m smac_llm.play --episodes 75 --seed $((1000*i+29)) --scenario-start $S \
    --out runs/curve31_raw/s$S.jsonl --a "llm:https://openrouter.ai/api/v1:google/gemma-4-31b-it" --api-key-env OPENROUTER_API_KEY \
    --opponent builtin --brief unified --channel struct --temperature 0.7 > logs/curve31_raw/s$S.log 2>&1 &
  srun --jobid=2042777 --overlap --ntasks=1 --cpus-per-task=1 env SMAC_SKILLS=1 SMAC_FORMATION=1 SMAC_EVOLVE_GUIDE=1 SC2PATH=$PWD/external/sc2/StarCraftII \
    .venv-smac/bin/python -m smac_llm.play --episodes 75 --seed $((1000*i+29)) --scenario-start $S \
    --out runs/curve4b_awr/s$S.jsonl --a "llm:http://oat-06:8234/v1:awr_unit" --api-key-env VLLM_KEY \
    --opponent builtin --brief unified --channel struct --temperature 0.7 > logs/curve4b_awr/s$S.log 2>&1 &
done
( while ps -u $USER -o args | grep -v grep | grep -q "curve31_raw"; do
    c=$(curl -s https://openrouter.ai/api/v1/credits -H "Authorization: Bearer $OPENROUTER_API_KEY" | python3 -c "import sys,json;d=json.load(sys.stdin)['data'];print(d['total_credits']-d['total_usage'])" 2>/dev/null)
    if [ -n "$c" ] && python3 -c "import sys; sys.exit(0 if float('$c') < 0.30 else 1)"; then
      echo "$(date +%H:%M) credit $c < 0.30: stopping 31B curve"; kill $(ps -u $USER -o pid,args | awk '/curve31_raw/ && /smac_llm.play/ && !/awk/{print $1}'); fi
    sleep 120; done ) &
wait; echo "$(date +%H:%M) curves done"
