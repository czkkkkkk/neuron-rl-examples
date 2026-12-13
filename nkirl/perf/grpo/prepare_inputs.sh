#!/usr/bin/env bash
# Run inside the head container with the same input mounts used by Ray.
set -euo pipefail
source "$(dirname "$0")/../../../docker/stages.sh"
source "$experiment/settings.sh"
: "${MODEL_DIR:?Mount the selected checkpoint}" "${DATA_DIR:?Mount the prepared NKIRL data}"
suffix=_hermes
if [[ $model == Qwen3.8-27B ]]; then suffix=; fi
for path in "$MODEL_DIR/config.json" "$DATA_DIR/train$suffix.parquet" "$DATA_DIR/val$suffix.parquet"; do
    [[ -s $path ]] || { echo "Missing input: $path" >&2; exit 1; }
done
compgen -G "$MODEL_DIR/*.safetensors" >/dev/null || { echo "Missing model weights in $MODEL_DIR" >&2; exit 1; }
