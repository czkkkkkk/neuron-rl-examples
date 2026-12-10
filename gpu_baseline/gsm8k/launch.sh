#!/usr/bin/env bash
# MODEL=8b|27b THINK=0|1 STEPS=50 bash gpu_baseline/gsm8k/launch.sh [Hydra overrides]
set -euo pipefail
case "${MODEL:-}" in
    8b) model_name=Qwen3-8B; mask=0 ;;
    27b) model_name=Qwen3.8-27B; mask=1 ;;
    *) echo "Set MODEL to 8b or 27b (accepted values: 8b, 27b)" >&2; exit 2 ;;
esac
: "${GPU_BASELINE_IMAGE:?Set GPU_BASELINE_IMAGE to the built GPU baseline image}"
: "${WORK_PATH:?Set WORK_PATH to the directory with models/, gsm8k_4k/ and room for runs}"
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
common=$(cd "$here/../common" && pwd)
WORK_PATH=$(realpath "$WORK_PATH")
export WORK_PATH
model=$(realpath "$WORK_PATH/models/$model_name")
data=$(realpath "$WORK_PATH/gsm8k_4k")
prefix=gpu-$MODEL-think${THINK:-0}
task_env=("MODEL=$MODEL" "THINK=${THINK:-0}" "STEPS=${STEPS:-50}" "QWEN38_TOKEN_MASK=$mask")
train=(bash /opt/gpu_baseline/gsm8k/run.sh "$@")
if [[ $MODEL == 27b ]]; then
    exec sbatch -N2 -J gsm8k-4k-gpu2 -o 27b-%j.log --export=ALL \
        "$common/run_2node.sbatch" "$common" "$prefix" "$model" "$data" /data/gsm8k_4k \
        "${task_env[@]}" -- "${train[@]}"
fi
run_name=$prefix-$(date -u +%Y%m%dT%H%M%SZ)
run=$WORK_PATH/runs/$run_name
mkdir -p "$run"
echo "Training output: $run"
read -ra docker <<< "${DOCKER:-docker}"
env_args=()
for value in "${task_env[@]}"; do env_args+=(-e "$value"); done
exec "${docker[@]}" run --rm --init --gpus all --network=host --ipc=host --shm-size=128g --ulimit memlock=-1:-1 \
    -v "$model:/model:ro" -v "$data:/data/gsm8k_4k:ro" -v "$run:/runs" \
    "${env_args[@]}" -e MODEL_DIR=/model -e DATA_DIR=/data/gsm8k_4k -e RUN_DIR=/runs \
    -e EXPERIMENT_NAME="$run_name" "$GPU_BASELINE_IMAGE" "${train[@]}"
