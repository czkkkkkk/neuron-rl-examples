#!/usr/bin/env bash
# Qwen3-8B GPU baseline on one 8-GPU node: THINK=0|1 [STEPS=50] bash gpu_baseline/qwen3_8b/run_container.sh [overrides]
set -euo pipefail
: "${GPU_BASELINE_IMAGE:?Set GPU_BASELINE_IMAGE to the built GPU baseline image}"
: "${WORK_PATH:?Set WORK_PATH to the directory with models/, gsm8k_4k/ and room for runs}"
run_name=gpu-8b-think${THINK:-0}-$(date -u +%Y%m%dT%H%M%SZ); run="$WORK_PATH/runs/$run_name"
mkdir -p "$run"
echo "Training output: $run"
exec docker run --rm --init --gpus all --network=host --ipc=host --shm-size=128g --ulimit memlock=-1:-1 \
    -v "$(realpath "$WORK_PATH/models/Qwen3-8B"):/model:ro" -v "$(realpath "$WORK_PATH/gsm8k_4k"):/data/gsm8k_4k:ro" \
    -v "$(realpath "$run"):/runs" -e MODEL=8b -e THINK="${THINK:-0}" -e STEPS="${STEPS:-50}" \
    -e MODEL_DIR=/model -e DATA_DIR=/data/gsm8k_4k -e RUN_DIR=/runs -e EXPERIMENT_NAME="$run_name" \
    "$GPU_BASELINE_IMAGE" bash run.sh "$@"
