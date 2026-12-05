#!/usr/bin/env bash
# Dec 3 (user: "把4b的setting和31b做的完全一致"; formation/skills kept wherever the 31B had them).
# Every 31B condition re-run for the 4B models (base E4B, awr_unit, progress-report MAPPO) with the 31B's EXACT
# flags, maps, series layout and seeds:
#  old   = base31_raw       : old protocol (no skills/formation), 12 x 8, seed 1000i+17, maps 570000+8i
#  human = guide31_raw      : SKILLS FORMATION GUIDE (report only), 5 x 8, seed 1000i+17
#  evo   = evolve31_long_raw: SKILLS FORMATION EVOLVE, 3 x 25, seed 1000i+29, maps 570000+25i
#  comms = evolve31_comms   : + EVOLVE_COMMS (base/awr already exact in evolve4b_*_evolve; MAPPO re-run here)
#  in5   = ingame31_raw     : already running exactly (m4b_*_in5)
#  test  = teacher31b_fresh256: old protocol on TEST, workers i=0..3 x 32 maps, seed 1000i+7 (covers 400000-400127)
#  frozen= frozen31_test    : the model's OWN final guides from its evo series, 6 x 21 maps, seed S+7, SKILLS FORMATION
cd ~/cs221/project; export VLLM_KEY=$(cat /home/users/para2046/projects/202610/multiagent/data/llm_api_key)
SCR=/scratch/users/$USER/cs221_runs
play() {  # tag jobid hostport model start episodes seed [env...]
  T=$1; mkdir -p $SCR/runs/$T logs/$T; [ -e runs/$T ] || ln -s $SCR/runs/$T runs/$T
  srun --jobid=$2 --overlap --ntasks=1 --cpus-per-task=1 env "${@:8}" SC2PATH=$PWD/external/sc2/StarCraftII \
    .venv-smac/bin/python -m smac_llm.play --episodes $6 --seed $7 --scenario-start $5 \
    --out runs/$T/s$5.jsonl --a "llm:http://$3/v1:$4" --api-key-env VLLM_KEY \
    --opponent builtin --brief unified --channel struct --temperature 0.7 > logs/$T/s$5.log 2>&1 &
}
SF="SMAC_SKILLS=1 SMAC_FORMATION=1"
MODELS=("base 2039270 oat-01:8231 gemma4b" "awr 2042777 oat-06:8233 awr_unit" "mappo 2042488 oat-03:8232 mappo")
# wave 1: evo, mappo comms, human, TEST control
for spec in "${MODELS[@]}"; do set -- $spec; M=$1; J=$2; H=$3; N=$4
  for i in 0 1 2; do play m4b_${M}_evo $J $H $N $((570000+25*i)) 25 $((1000*i+29)) $SF SMAC_EVOLVE_GUIDE=1; done
  [ $M = mappo ] && for i in 0 1 2; do play m4b_mappo_comms $J $H $N $((570000+25*i)) 25 $((1000*i+29)) $SF SMAC_EVOLVE_GUIDE=1 SMAC_EVOLVE_COMMS=1; done
  for i in 0 1 2 3 4; do play m4b_${M}_human 2056710 $H $N $((570000+8*i)) 8 $((1000*i+17)) $SF SMAC_GUIDE=1; done
  for i in 0 1 2 3; do play m4b_${M}_test 2042576 $H $N $((400000+32*i)) 32 $((1000*i+7)) X=0; done
done
n() { cat runs/m4b_*_human/*.jsonl 2>/dev/null | grep -c '"summary"'; }
until [ $(n) -ge 120 ]; do sleep 60; done
# wave 2: old protocol on the 31B control maps
for spec in "${MODELS[@]}"; do set -- $spec; M=$1; H=$3; N=$4
  for i in $(seq 0 11); do play m4b_${M}_old 2056710 $H $N $((570000+8*i)) 8 $((1000*i+17)) X=0; done
done
e() { cat runs/m4b_$1_evo/*.jsonl 2>/dev/null | grep -c '"summary"'; }
# wave 3: each model's own final evo guides frozen on TEST (as frozen31_test)
for spec in "${MODELS[@]}"; do set -- $spec; M=$1; J=$2; H=$3; N=$4
  ( until [ $(e $M) -ge 75 ]; do sleep 120; done
    k=0; for s in 570000 570025 570050; do
      .venv-smac/bin/python -c "
import json
for l in open('runs/m4b_${M}_evo/s$s.jsonl'):
    d=json.loads(l)
    if d.get('summary') and d['episode']==24: open('runs/frozen_guides/g4b_${M}_evo_s$s.txt','w').write(d['guide_after'])"
      for h in 0 1; do S=$((400000+42*k+21*h)); play m4b_${M}_frozen $J $H $N $S 21 $((S+7)) $SF SMAC_GUIDE_FILE=$PWD/runs/frozen_guides/g4b_${M}_evo_s$s.txt; done
      k=$((k+1)); done; wait ) &
done
wait; echo "$(date +%H:%M) exact 1:1 matrix done"
