#!/usr/bin/env bash
# Dec 3 (user): spend remaining credit on more 31B self-evolving 25-game series (same flags as evolve31_long_raw), NEW DEV
# maps 590000+25i, seed 1000i+29; their last 5 games become training data. Credit guard at $0.30.
cd ~/cs221/project; set -a; . ./.env; set +a; SCR=/scratch/users/$USER/cs221_runs
T=series31_more; mkdir -p $SCR/runs/$T logs/$T; [ -e runs/$T ] || ln -s $SCR/runs/$T runs/$T
for i in $(seq 0 6); do S=$((590000+25*i))
  srun --jobid=2056710 --overlap --ntasks=1 --cpus-per-task=1 env SMAC_SKILLS=1 SMAC_FORMATION=1 SMAC_EVOLVE_GUIDE=1 SC2PATH=$PWD/external/sc2/StarCraftII \
    .venv-smac/bin/python -m smac_llm.play --episodes 25 --seed $((1000*i+29)) --scenario-start $S \
    --out runs/$T/s$S.jsonl --a "llm:https://openrouter.ai/api/v1:google/gemma-4-31b-it" --api-key-env OPENROUTER_API_KEY \
    --opponent builtin --brief unified --channel struct --temperature 0.7 > logs/$T/s$S.log 2>&1 &
done
( while ps -u $USER -o args | grep -v grep | grep -q "series31_more/s"; do
    c=$(curl -s https://openrouter.ai/api/v1/credits -H "Authorization: Bearer $OPENROUTER_API_KEY" | python3 -c "import sys,json;d=json.load(sys.stdin)['data'];print(d['total_credits']-d['total_usage'])" 2>/dev/null)
    if [ -n "$c" ] && python3 -c "import sys; sys.exit(0 if float('$c') < 0.30 else 1)"; then
      echo "$(date +%H:%M) credit $c: stopping"; kill $(ps -u $USER -o pid,args | awk '/series31_more\/s/ && /smac_llm.play/ && !/awk/{print $1}'); fi
    sleep 120; done ) &
wait; echo "$(date +%H:%M) series done"
