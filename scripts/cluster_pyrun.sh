#!/usr/bin/env bash
# Run a smac_llm module on the held GPU. usage: cluster_pyrun.sh LOGNAME MODULE [args...]
cd ~/cs221/project; name=$1; mod=$2; shift 2
set -a; . ./.env; set +a
exec env HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv-train/bin/python -m $mod "$@" >> logs/$name.log 2>&1
