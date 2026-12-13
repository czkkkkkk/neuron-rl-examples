#!/usr/bin/env bash
set -euo pipefail
export MODEL_DIR=${MODEL_DIR:-/data/Qwen3-0.6B} DATA_DIR=${DATA_DIR:-/data/gsm8k}
export CONFIG_PATH=/workspace/single_turn/smoke/grpo CONFIG_NAME=config
prepare() { bash /workspace/single_turn/datasets/gsm8k/prepare.sh Qwen3-0.6B full; }
command=${1:-gsm8k}
if (($#)); then shift; fi
case "$command" in
    check) exec python /opt/verl/build/check_sdk.py both "$@" ;;
    prepare) prepare; exit ;;
    gsm8k) prepare ;;
    run) ;;
    *) exec "$command" "$@" ;;
esac
python /opt/verl/build/check_sdk.py both --hardware
export RUN_DIR=${RUN_DIR:-/runs/$(date -u +%Y%m%d-%H%M%S)}
exec bash "$PLUGIN_DIR/scripts/accelerators/neuron/run_neuron.sh" "$@"
