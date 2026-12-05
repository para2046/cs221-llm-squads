#!/usr/bin/env bash
# Dec 4 (user): final-video demo in the "Gemma Squad Battle" style (real SC2 rendering).
# The 4 models (base 4B, si_beta05, si_beta05+MAPPO, si_plan2) play the same scenarios with IDENTICAL spawns
# (SMAC_SPAWN_SEED reseeds the nested SMACv2 position RNGs) under the tools protocol, saving SC2 replays.
# Waits for the mappo_plan2 test to free the GPU on oat-06.
cd ~/cs221/project; KEY=$(cat /home/users/para2046/projects/202610/multiagent/data/llm_api_key); export VLLM_KEY=$KEY
PY=/home/users/para2046/projects/202610/multiagent/.venv-vllm/bin/python; G=2042777; H=oat-06; VP=8239
SF="SMAC_SKILLS=1 SMAC_FORMATION=1"; O=runs/demo4; mkdir -p $O logs/demo4
until grep -q "mappo_plan_test done\|MAPPO done: $" logs/mappo_plan2.out; do sleep 30; done
echo "$(date +%H:%M) GPU free, start vLLM"
srun --jobid=$G --overlap --ntasks=1 env VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=/tmp/$USER-vllm-cache \
  $PY -m vllm.entrypoints.openai.api_server --model google/gemma-4-E4B-it --served-model-name gemma4b \
  --enable-lora --max-lora-rank 16 --max-loras 3 \
  --lora-modules si_beta05=$PWD/runs/si_beta05/adapter mappo_si=$PWD/runs/mappo_si/adapter_it2 si_plan2=$PWD/runs/si_plan2_base/adapter \
  --host 0.0.0.0 --port $VP --api-key "$KEY" --max-model-len 8192 --gpu-memory-utilization 0.85 --language-model-only \
  > logs/demo4/vllm.log 2>&1 & V=$!
for i in $(seq 1 60); do curl -s -H "Authorization: Bearer $KEY" http://$H:$VP/v1/models | grep -q '"si_plan2"' && break; sleep 20; done
echo "$(date +%H:%M) vLLM up"
P=""
for m in gemma4b si_beta05 mappo_si si_plan2; do
  EX=""; [ $m = si_plan2 ] && EX="SMAC_PLAN_START=1"
  for s in 900001 900004; do   # 2 processes per model, 3 consecutive scenarios each (900001-900006)
    mkdir -p $O/$m/rep_$s
    srun --jobid=$G --overlap --ntasks=1 --cpus-per-task=1 env $SF $EX SMAC_SPAWN_SEED=0 SC2PATH=$PWD/external/sc2/StarCraftII \
      .venv-smac/bin/python -m smac_llm.play --episodes 3 --seed 7 --scenario-start $s --replay-dir $PWD/$O/$m/rep_$s \
      --out $O/$m/s$s.jsonl --a "llm:http://$H:$VP/v1:$m" --api-key-env VLLM_KEY \
      --opponent builtin --brief unified --channel struct --temperature 0.7 > logs/demo4/${m}_$s.log 2>&1 & P="$P $!"
  done
done
wait $P; kill $V; echo "$(date +%H:%M) demo4 games done"
