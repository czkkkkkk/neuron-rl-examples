#!/usr/bin/env bash
# Inside the GSM8K Neuron image, launched by run_staleness.sh.
set -euo pipefail
: "${STUDY_DIR:?}" "${VERL_NEURON_PYTHON:?}" "${PLUGIN_DIR:?}"
case "$1" in --staleness|--staleness-probe) ;; *) exit 2 ;; esac
mode=$1; shift
config=("$@")
for batch in "$ACTOR_MICROBATCH" "$LOGPROB_MICROBATCH"; do
    case "$batch" in 1|2|4|8) ;; *) echo "Microbatches must divide the 8 sequences per data shard." >&2; exit 2 ;; esac
done
if ! [[ $ROLLOUT_MAX_SEQS =~ ^[1-9][0-9]{0,3}$ ]] || (( ROLLOUT_MAX_SEQS > 4096 )); then
    echo "ROLLOUT_MAX_SEQS must fit the 4096-token scheduler budget." >&2
    exit 2
fi
# Compile powers of two up to the requested ceiling, including the ceiling itself.
buckets=()
for ((n=1; n<ROLLOUT_MAX_SEQS; n*=2)); do buckets+=("$n"); done
buckets+=("$ROLLOUT_MAX_SEQS")
bucket_list=$(IFS=,; echo "[${buckets[*]}]")

here=$(cd "$(dirname "$0")" && pwd)
export CONFIG_PATH="$here" CONFIG_NAME=config
export OMP_NUM_THREADS=2 RAY_USAGE_STATS_ENABLED=0 HF_HUB_OFFLINE=1
export TORCH_CACHING_PRECOMPILE=0 VLLM_NEURON_DISABLE_PARALLEL_TRACE=1
mkdir -p "$STUDY_DIR/data" "$STUDY_DIR/runs"
cp "$DATA_DIR/train.parquet" "$DATA_DIR/test.parquet" "$STUDY_DIR/data/"

run_arm() (
    local warmup=$1 seed=$2 before=false
    local name="warmup-$warmup-seed-$seed"
    export RUN_DIR="$STUDY_DIR/runs/$name"
    mkdir "$RUN_DIR"
    trap 'echo "$?" > "$RUN_DIR/exit-code"' EXIT
    export VERL_FILE_LOGGER_PATH="$RUN_DIR/metrics.jsonl"
    if [[ $warmup == 0 && $seed == 42 ]]; then before=true; fi
    local overrides=(
        "trainer.experiment_name=$name"
        "trainer.v1.separate_async.num_warmup_batches=$warmup"
        "actor_rollout_ref.rollout.seed=$seed" "trainer.val_before_train=$before"
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$ACTOR_MICROBATCH"
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$LOGPROB_MICROBATCH"
        "actor_rollout_ref.rollout.max_num_seqs=$ROLLOUT_MAX_SEQS"
        "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.neuron_config.num_seqs_buckets=$bucket_list"
    )
    if [[ $mode == --staleness-probe ]]; then
        overrides+=(trainer.total_training_steps=3 trainer.test_freq=3 trainer.val_before_train=false)
    fi
    local launch="$PLUGIN_DIR/scripts/accelerators/neuron/run_neuron.sh"
    bash "$launch" --cfg job --resolve "${config[@]}" "${overrides[@]}" > "$RUN_DIR/config.yaml"
    bash "$launch" "${config[@]}" "${overrides[@]}"
)

if [[ $mode == --staleness-probe ]]; then
    run_arm 4 42
else
    for warmup in 0 1 2 4; do run_arm "$warmup" 42; done
    for seed in 43 44; do
        for warmup in 0 4; do run_arm "$warmup" "$seed"; done
    done
fi
