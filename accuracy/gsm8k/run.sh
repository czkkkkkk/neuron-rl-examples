#!/usr/bin/env bash
# Train inside the GPU baseline image: MODEL=8b|27b, THINK=0|1, STEPS (default 50); extra args are
# Hydra overrides. Qwen3-8B fits one 8-GPU node (4 actor + 4 rollout GPUs); Qwen3.8-27B needs two (ray_entry.sh).
set -euo pipefail
case "${MODEL:-}" in
    8b) config=qwen3_8b; mask=0 ;;
    27b) config=qwen38_27b; mask=1 ;;
    *) echo "MODEL must be 8b or 27b" >&2; exit 2 ;;
esac
: "${MODEL_DIR:?}" "${DATA_DIR:?}" "${RUN_DIR:?}"
export QWEN38_TOKEN_MASK=$mask EXPERIMENT_NAME=${EXPERIMENT_NAME:-$(basename "$RUN_DIR")}
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled RAY_USAGE_STATS_ENABLED=0 OMP_NUM_THREADS=2
export VERL_FILE_LOGGER_PATH="$RUN_DIR/metrics.jsonl"
think=$([[ ${THINK:-0} == 1 ]] && echo true || echo false)
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec uv run --no-project python -m verl.trainer.main_ppo --config-path "$here/config" --config-name "$config" \
    data.apply_chat_template_kwargs.enable_thinking=$think trainer.total_training_steps=${STEPS:-50} "$@"
