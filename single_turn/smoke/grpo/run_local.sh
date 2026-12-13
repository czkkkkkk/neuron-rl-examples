#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../docker/stages.sh"
source "$experiment/settings.sh"
neuron_run_mounts train.parquet test.parquet
verify=()
if [[ ${extra[0]:-} == --verify ]]; then verify=(--verify); extra=("${extra[@]:1}"); fi
case "$model" in
    Qwen3-0.6B) neuron_devices 2; entry=entrypoint.sh; args=(run); shm=16g ;;
    Qwen3.8-27B) neuron_devices 16; entry=train_27b.sh; args=(); shm=160g ;;
esac
exec docker run --rm --init "${devices[@]}" "${mounts[@]}" --network=host --shm-size="$shm" \
    --ulimit memlock=-1:-1 -e MODEL_DIR=/model -e DATA_DIR=/inputs -e RUN_DIR=/runs \
    -e CONTEXT_PARALLEL_SIZE "$image" bash "$entry" "${args[@]}" "${verify[@]}" "${config[@]}" "${extra[@]}"
