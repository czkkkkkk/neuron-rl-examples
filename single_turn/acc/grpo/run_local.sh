#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../docker/stages.sh"
source "$experiment/settings.sh"
[[ $model == Qwen3-8B && $runtime == gpu_1node ]] || { echo "Use the one-node Qwen3-8B profile here" >&2; exit 2; }
new_run
read -ra docker <<< "${DOCKER:-docker}"
"${docker[@]}" image inspect --format '{{.Id}}' "$image" > "$run_dir/metadata/image-id"
exec "${docker[@]}" run --rm --init --gpus all --network=host --ipc=host --shm-size=128g --ulimit memlock=-1:-1 \
    "${config_mounts[@]}" -v "$model_path:/model:ro" -v "$data_path:/data/gsm8k_4k:ro" -v "$run_dir:/runs" \
    -e MODEL=8b -e THINK -e STEPS \
    -e MODEL_DIR=/model -e DATA_DIR=/data/gsm8k_4k -e RUN_DIR=/runs -e EXPERIMENT_NAME="$(basename "$run_dir")" \
    "$image" bash run.sh "recipes=$recipe" "runtime=$runtime" "${extra[@]}"
