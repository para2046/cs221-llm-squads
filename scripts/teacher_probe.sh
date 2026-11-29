#!/usr/bin/env bash
# Wait for the CPU hold job, then play 8 teacher games (maps 400000-400007) and measure the real cost per game
# from the OpenRouter balance before/after.
cd ~/cs221/project; set -a; . ./.env; set +a; J=$1
bal() { curl -s -m 20 https://openrouter.ai/api/v1/credits -H "Authorization: Bearer $OPENROUTER_API_KEY" | python3 -c "import json,sys;d=json.load(sys.stdin)['data'];print(round(d['total_credits']-d['total_usage'],4))"; }
until [ "$(squeue -h -j $J -o %t)" = R ]; do sleep 60; done
b0=$(bal); echo "$(date '+%m-%d %H:%M') probe start, balance $b0"
N=8 START=400000 scripts/teacher_fresh256.sh $J 8
sleep 60; b1=$(bal)
python3 - "$b0" "$b1" <<'PY'
import json, glob, sys
b0, b1 = map(float, sys.argv[1:3])
S = [json.loads(l) for f in glob.glob("runs/teacher31b_fresh256/s40000[0-7].jsonl") for l in open(f) if '"summary"' in l]
err = sum(1 for f in glob.glob("runs/teacher31b_fresh256/s40000[0-7].jsonl") for l in open(f) if '"ERROR' in l)
print(f"probe: {len(S)} games, wins {sum(s['won'] for s in S)}, spent ${b0-b1:.4f} -> ${(b0-b1)/max(len(S),1):.4f} per game; error lines {err}")
PY
