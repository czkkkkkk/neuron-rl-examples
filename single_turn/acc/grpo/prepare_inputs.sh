#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../docker/stages.sh"
source "$experiment/settings.sh"
mkdir -p "$model_path" "$data_path" "$storage/cache"
read -ra docker <<< "${DOCKER:-docker}"
exec "${docker[@]}" run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/cache/huggingface --entrypoint bash \
    -v "$model_path:/model" -v "$data_path:/data/prepared" -v "$storage/cache:/cache" \
    -e MODEL_DIR=/model -e DATA_DIR=/data/prepared "$image" \
    /workspace/single_turn/datasets/gsm8k/prepare.sh "$model" "$stream"
