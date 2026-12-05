#!/usr/bin/env bash
# Dec 2 (user): generalisation. The 3 final guides the 31B wrote for itself (evolve31_long_raw, game 25) are FROZEN and used
# on unseen TEST maps: guide k on maps 400000+42k .. +41 (126 maps). Paired with runs/teacher31b_fresh256 (old 31B, same maps).
cd ~/cs221/project; J=2056710; set -a; . ./.env; set +a
SCR=/scratch/users/$USER/cs221_runs; T=frozen31_test; mkdir -p $SCR/runs/$T logs/$T; [ -e runs/$T ] || ln -s $SCR/runs/$T runs/$T
k=0
for gf in runs/frozen_guides/g31_s570000.txt runs/frozen_guides/g31_s570025.txt runs/frozen_guides/g31_s570050.txt; do
  for h in 0 1; do   # 2 processes per guide, 21 maps each
    S=$((400000 + 42*k + 21*h))
    srun --jobid=$J --overlap --ntasks=1 --cpus-per-task=1 env SMAC_SKILLS=1 SMAC_FORMATION=1 SMAC_GUIDE_FILE=$PWD/$gf SC2PATH=$PWD/external/sc2/StarCraftII \
      .venv-smac/bin/python -m smac_llm.play --episodes 21 --seed $((S+7)) --scenario-start $S \
      --out runs/$T/s$S.jsonl --a "llm:https://openrouter.ai/api/v1:google/gemma-4-31b-it" --api-key-env OPENROUTER_API_KEY \
      --opponent builtin --brief unified --channel struct --temperature 0.7 > logs/$T/s$S.log 2>&1 &
  done; k=$((k+1))
done; wait; echo "$(date +%H:%M) frozen-guide TEST games done"
