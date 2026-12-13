#!/usr/bin/env bash
# Train inside the GPU baseline image: MODEL=8b|27b, THINK=0|1, STEPS (default 50); extra args are
# Hydra overrides. Qwen3-8B fits one 8-GPU node (4 actor + 4 rollout GPUs); Qwen3.8-27B needs two (ray_entry.sh).
set -euo pipefail
case "${MODEL:?Set MODEL to 8b or 27b}" in
    8b) mask=0 ;;
    27b) mask=1 ;;
    *) echo "MODEL must be 8b or 27b" >&2; exit 2 ;;
esac
: "${MODEL_DIR:?}" "${DATA_DIR:?}" "${RUN_DIR:?}"
export QWEN38_TOKEN_MASK=$mask EXPERIMENT_NAME=${EXPERIMENT_NAME:-$(basename "$RUN_DIR")}
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled RAY_USAGE_STATS_ENABLED=0 OMP_NUM_THREADS=2
export VERL_FILE_LOGGER_PATH="$RUN_DIR/metrics.jsonl"
overrides=()
if [[ -n ${THINK:-} ]]; then
    case "$THINK" in
        0) overrides+=(data.apply_chat_template_kwargs.enable_thinking=false) ;;
        1) overrides+=(data.apply_chat_template_kwargs.enable_thinking=true) ;;
        *) echo "THINK must be 0 or 1" >&2; exit 2 ;;
    esac
fi
if [[ -n ${STEPS:-} ]]; then overrides+=("trainer.total_training_steps=$STEPS"); fi
exec python3 -m verl.trainer.main_ppo --config-path /workspace/single_turn/acc/grpo --config-name config \
    "${overrides[@]}" "$@"
