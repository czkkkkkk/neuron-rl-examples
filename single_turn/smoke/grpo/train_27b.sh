#!/usr/bin/env bash
# Train inside the pinned image. CONFIG_PATH is independent of the caller directory.
set -euo pipefail
example=$(cd "$(dirname "$0")" && pwd)
: "${MODEL_DIR:?Set MODEL_DIR to a Qwen3.8-27B checkpoint}"
: "${DATA_DIR:?Set DATA_DIR to the prepared GSM8K dataset}"
: "${PLUGIN_DIR:?Set PLUGIN_DIR to the installed Neuron verl plugin}"
test -f "$MODEL_DIR/config.json"
test -f "$MODEL_DIR/model.safetensors.index.json"
test -f "$DATA_DIR/train.parquet"
test -f "$DATA_DIR/test.parquet"
export VERL_LOGGING_LEVEL=INFO RAY_DEDUP_LOGS=0 RAY_USAGE_STATS_ENABLED=0
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
export TORCH_CACHING_PRECOMPILE=0 VLLM_NEURON_DISABLE_PARALLEL_TRACE=1
"$VERL_NEURON_PYTHON" /opt/verl/build/check_sdk.py actor --hardware
export CONFIG_PATH="$example" CONFIG_NAME=config VLLM_USE_V2_MODEL_RUNNER=1
layout=()
if [[ -n ${CONTEXT_PARALLEL_SIZE:-} ]]; then
    case "$CONTEXT_PARALLEL_SIZE" in 1|2) ;; *) echo 'CONTEXT_PARALLEL_SIZE must be 1 or 2' >&2; exit 2 ;; esac
    dp=$((8 / CONTEXT_PARALLEL_SIZE))
    for role in actor ref; do
        layout+=("actor_rollout_ref.$role.torchtitan.context_parallel_size=$CONTEXT_PARALLEL_SIZE"
                 "actor_rollout_ref.$role.torchtitan.data_parallel_size=$dp"
                 "actor_rollout_ref.$role.torchtitan.data_parallel_shard_size=$dp")
    done
fi
verification=()
if [[ ${1:-} == --verify ]]; then
    shift
    : "${RUN_DIR:?Set RUN_DIR for verification artifacts}"
    verification=(data.shuffle=false data.seed=271828 trainer.save_freq=3 "trainer.rollout_data_dir=$RUN_DIR/rollouts")
fi
exec bash "$PLUGIN_DIR/scripts/accelerators/neuron/run_neuron.sh" \
    "${layout[@]}" "${verification[@]}" "$@"
