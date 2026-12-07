#!/usr/bin/env bash
set -euo pipefail

export MODEL_DIR=/data/Qwen3-8B DATA_DIR=/data/gsm8k
if [[ ${1:-} == --prepare ]]; then
    hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir "$MODEL_DIR"
    mkdir -p "$DATA_DIR"
    if [[ ! -s "$DATA_DIR/train.parquet" || ! -s "$DATA_DIR/test.parquet" ]]; then
        python /workspace/gsm8k/prepare_gsm8k.py --local_save_dir "$DATA_DIR"
    fi
    exit 0
fi
if [[ ! -s "$MODEL_DIR/model.safetensors.index.json" || ! -s "$DATA_DIR/train.parquet" || ! -s "$DATA_DIR/test.parquet" ]]; then
    echo 'Prepare the model and data first with benchmarks/rl/run.sh --prepare.' >&2
    exit 1
fi
: "${RUN_DIR:?Launch this script through benchmarks/rl/run.sh}"

export CONFIG_PATH=/workspace/gsm8k/config CONFIG_NAME=neuron_gsm8k
export HF_HUB_OFFLINE=1 RAY_USAGE_STATS_ENABLED=0 OMP_NUM_THREADS=2
export TORCH_CACHING_PRECOMPILE=0 VLLM_NEURON_DISABLE_PARALLEL_TRACE=1
cp_size=${CONTEXT_PARALLEL_SIZE:-1}
case "$cp_size" in 1|2) ;; *) echo 'CONTEXT_PARALLEL_SIZE must be 1 or 2' >&2; exit 2 ;; esac
dp=$((8 / cp_size))
verification=()
if [[ ${1:-} == --verify ]]; then
    shift
    export RAY_DEDUP_LOGS=0 VERL_LOGGING_LEVEL=INFO
    verification=(data.shuffle=false data.seed=271828 trainer.save_freq=4 "trainer.rollout_data_dir=$RUN_DIR/rollouts"
        actor_rollout_ref.rollout.calculate_log_probs=true
        ++actor_rollout_ref.rollout.engine_kwargs.vllm.logprobs_mode=processed_logprobs)
fi
exec bash "$PLUGIN_DIR/scripts/accelerators/neuron/run_neuron.sh" \
    data.train_max_samples=-1 data.train_batch_size=16 \
    data.max_prompt_length=1024 data.max_response_length=1024 \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 actor_rollout_ref.actor.use_kl_loss=false \
    trainer.n_gpus_per_node=32 actor_rollout_ref.rollout.n_gpus_per_node=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=8 \
    actor_rollout_ref.rollout.max_num_batched_tokens=2048 actor_rollout_ref.rollout.max_model_len=2048 \
    actor_rollout_ref.rollout.max_num_seqs=8 actor_rollout_ref.rollout.agent.num_workers=2 \
    actor_rollout_ref.rollout.calculate_log_probs=false \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=128 \
    '++actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.neuron_config.num_batched_tokens_buckets=[2048]' \
    '++actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.neuron_config.num_seqs_buckets=[1,2,4,8]' \
    '++actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.neuron_config.on_device_sampling_config.full_vocab_gumbel=true' \
    actor_rollout_ref.actor.torchtitan.context_parallel_size="$cp_size" actor_rollout_ref.actor.torchtitan.tensor_parallel_size=4 \
    actor_rollout_ref.actor.torchtitan.data_parallel_size="$dp" \
    actor_rollout_ref.actor.torchtitan.data_parallel_shard_size="$dp" \
    actor_rollout_ref.actor.torchtitan.activation_checkpoint=full actor_rollout_ref.actor.torchtitan.max_seq_len=2048 \
    actor_rollout_ref.ref.torchtitan.context_parallel_size="$cp_size" actor_rollout_ref.ref.torchtitan.tensor_parallel_size=4 actor_rollout_ref.ref.torchtitan.data_parallel_size="$dp" \
    actor_rollout_ref.ref.torchtitan.data_parallel_shard_size="$dp" actor_rollout_ref.ref.torchtitan.activation_checkpoint=full \
    actor_rollout_ref.ref.torchtitan.max_seq_len=2048 trainer.experiment_name=gsm8k_qwen3_8b_32x32 \
    trainer.v1.trainer_mode=separate_async trainer.v1.separate_async.num_warmup_batches=0 \
    trainer.v1.separate_async.parameter_sync_step=1 trainer.total_training_steps=4 trainer.save_freq=-1 "${verification[@]}" "$@"
