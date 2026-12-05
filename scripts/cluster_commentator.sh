#!/usr/bin/env bash
# Separate 4B commentator SFT + held-out evaluation on the held GPU. usage: cluster_commentator.sh NAME [args...]
cd ~/cs221/project; name=$1; shift
set -a; . ./.env; set +a
exec env HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv-train/bin/python -m smac_llm.commentator_sft "$@" >> logs/$name.log 2>&1
