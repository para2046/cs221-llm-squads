#!/usr/bin/env bash
# 4 games each of Luna and Flash-Lite on maps 400000-400003; real cost per game from the OpenRouter balance.
cd ~/cs221/project; set -a; . ./.env; set +a; J=$1
bal() { curl -s -m 20 https://openrouter.ai/api/v1/credits -H "Authorization: Bearer $OPENROUTER_API_KEY" | python3 -c "import json,sys;d=json.load(sys.stdin)['data'];print(round(d['total_credits']-d['total_usage'],4))"; }
for spec in "luna_fresh256 openai/gpt-5.6-luna" "gflashlite_fresh256 google/gemini-3.5-flash-lite"; do
  set -- $spec; b0=$(bal)
  N=4 START=400000 scripts/api_fresh256.sh $J $1 $2 4 --reasoning-effort low
  sleep 90; b1=$(bal)
  python3 - "$1" "$b0" "$b1" <<'PY'
import json, glob, sys
tag, b0, b1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
S = [json.loads(l) for f in glob.glob(f"runs/{tag}/s40000[0-3].jsonl") for l in open(f) if '"summary"' in l]
err = sum(1 for f in glob.glob(f"runs/{tag}/s40000[0-3].jsonl") for l in open(f) if '"ERROR' in l)
print(f"probe {tag}: {len(S)} games, wins {sum(s['won'] for s in S)}, spent ${b0-b1:.3f} -> ${(b0-b1)/max(len(S),1):.3f}/game -> 256 games ~${(b0-b1)/max(len(S),1)*256:.0f}; error lines {err}")
PY
done
