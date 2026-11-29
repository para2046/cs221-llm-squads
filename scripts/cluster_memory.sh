#!/usr/bin/env bash
# E6 experience phase on the held GPU. usage: cluster_memory.sh NAME ENV_URL [memory_build args...]
cd ~/cs221/project; name=$1; url=$2; shift 2
set -a; . ./.env; set +a
exec env HF_HUB_OFFLINE=1 GEN_BS=${GEN_BS:-32} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv-train/bin/python -m smac_llm.memory_build "$@" \
  --env-url $url --env-token-file data/env_token >> logs/$name.log 2>&1
