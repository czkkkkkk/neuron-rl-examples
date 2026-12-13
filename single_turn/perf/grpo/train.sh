#!/usr/bin/env bash
set -euo pipefail
export CONFIG_PATH=$(cd "$(dirname "$0")" && pwd) CONFIG_NAME=config
export HF_HUB_OFFLINE=1 RAY_USAGE_STATS_ENABLED=0 OMP_NUM_THREADS=2
export TORCH_CACHING_PRECOMPILE=0 VLLM_NEURON_DISABLE_PARALLEL_TRACE=1
layout=()
case "${CONTEXT_PARALLEL_SIZE:-1}" in
    1) ;;
    2)
        for role in actor ref; do
            layout+=("actor_rollout_ref.$role.torchtitan.context_parallel_size=2"
                     "actor_rollout_ref.$role.torchtitan.data_parallel_size=4"
                     "actor_rollout_ref.$role.torchtitan.data_parallel_shard_size=4")
        done ;;
    *) echo "CONTEXT_PARALLEL_SIZE must be 1 or 2" >&2; exit 2 ;;
esac
verify=()
if [[ ${1:-} == --verify ]]; then
    shift
    export RAY_DEDUP_LOGS=0 VERL_LOGGING_LEVEL=INFO
    verify=(data.shuffle=false data.seed=271828 trainer.save_freq=4 "trainer.rollout_data_dir=$RUN_DIR/rollouts"
        actor_rollout_ref.rollout.calculate_log_probs=true
        ++actor_rollout_ref.rollout.engine_kwargs.vllm.logprobs_mode=processed_logprobs)
fi
exec bash "$PLUGIN_DIR/scripts/accelerators/neuron/run_neuron.sh" "${layout[@]}" "${verify[@]}" "$@"
