#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../docker/stages.sh"
source "$experiment/settings.sh"
neuron_run_mounts train.parquet test.parquet
verify=()
if [[ ${extra[0]:-} == --verify ]]; then verify=(--verify); extra=("${extra[@]:1}"); fi
case "$model" in
    Qwen3-0.6B) service=trn2-2; entry=entrypoint.sh; args=(run) ;;
    Qwen3.8-27B) service=trn2-16; entry=train_27b.sh; args=() ;;
esac
exec_job "${mounts[@]}" -e MODEL_DIR=/model -e DATA_DIR=/inputs -e RUN_DIR=/runs \
    -e CONTEXT_PARALLEL_SIZE "$service" bash "$entry" "${args[@]}" "${verify[@]}" "${config[@]}" "${extra[@]}"
