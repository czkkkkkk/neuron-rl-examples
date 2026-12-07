#!/usr/bin/env bash
# Train inside the pinned image. CONFIG_PATH is independent of the caller directory.
set -euo pipefail
example=$(cd "$(dirname "$0")" && pwd)
: "${MODEL_DIR:?Set MODEL_DIR to a Qwen3-8B checkpoint}"
: "${DATA_DIR:?Set DATA_DIR to the downloaded HotpotQA parquet files}"
: "${PLUGIN_DIR:?Set PLUGIN_DIR to the installed Neuron verl plugin}"

# Say what is missing: a bare `test` under `set -e` would exit silently.
need() { compgen -G "$1" > /dev/null || { echo "Missing $1 - run prepare.sh first" >&2; exit 1; }; }
need "$MODEL_DIR/config.json"
need "$MODEL_DIR/*.safetensors"
need "$DATA_DIR/hotpotqa_train_32k.parquet"
need "$DATA_DIR/hotpotqa_dev.parquet"

export VERL_LOGGING_LEVEL=INFO RAY_DEDUP_LOGS=0 RAY_USAGE_STATS_ENABLED=0
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
export TORCH_CACHING_PRECOMPILE=0 VLLM_NEURON_DISABLE_PARALLEL_TRACE=1
export TORCH_NEURONX_NEFF_CACHE_DIR=/cache/neff
export TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR=/cache/neff_local
export TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT=7200
mkdir -p "$TORCH_NEURONX_NEFF_CACHE_DIR" "$TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR"

python "$example/check_sdk.py"
python "$example/check_sdk.py" --hardware

export CONFIG_PATH="$example/config" CONFIG_NAME=neuron_memagent
exec bash "$PLUGIN_DIR/scripts/accelerators/neuron/run_neuron.sh" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.TORCH_NEURONX_NEFF_CACHE_DIR=$TORCH_NEURONX_NEFF_CACHE_DIR" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR=$TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT='$TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT'" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_NEURON_ROLLOUT_PYTHON=\"$VERL_NEURON_ROLLOUT_PYTHON\"" \
    "++data.context_chunk_size=4096" "$@"
