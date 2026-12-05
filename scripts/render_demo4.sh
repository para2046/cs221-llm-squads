#!/usr/bin/env bash
# Render the 4 demo4 replays of one scenario (real SC2, 1 frame per game loop at 16 fps) and dump unit tracks.
# usage: scripts/render_demo4.sh SCENARIO
cd ~/cs221/project; S=$1; G=2042777; M=external/sc2/StarCraftII/Maps/SMAC_Maps/32x32_flat.SC2Map; O=artifacts/final_demo/sc2
mkdir -p $O
.venv-smac/bin/python - "$S" > $O/replays_$S.txt <<'PY'
import sys
sys.path.insert(0, "scripts")
from build_demo4_video import MODELS, game_files
for k, m, _ in MODELS:
    log, rep, summ = game_files(m, int(sys.argv[1]))
    print(k, rep)
PY
cat $O/replays_$S.txt
P=""
while read k rep; do
  srun --jobid $G --overlap --ntasks 1 env SC2PATH=$PWD/external/sc2/StarCraftII .venv-smac/bin/python \
    scripts/dump_replay_units.py $rep $O/${k}_units.json > logs/demo4/dump_$k.log 2>&1 &
  srun --jobid $G --overlap --ntasks 1 env SC2PATH=$PWD/external/sc2/StarCraftII .venv-smac/bin/python \
    scripts/render_replay_sync.py $rep $O/$k.mp4 --map $M --camera fixed --zoom 62 --size 1080x1080 --step-mul 1 --fps 16 --quality 6 \
    > logs/demo4/render_$k.log 2>&1 & P="$P $!"
done < $O/replays_$S.txt
wait; ls -la $O
