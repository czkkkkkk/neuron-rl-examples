# Qwen3-8B GSM8K staleness sweep

Each of the eight runs starts from the same Qwen3-8B weights. On one `trn2.48xlarge`, 32 logical NeuronCores train the TorchTitan actor (TP4, CP1, eight data shards), and four TP8 vLLM-Neuron replicas generate rollouts on the other 32. Neuron NIXL synchronizes weights after each optimizer update. The GPU reference used four H100s for the actor and four for inference. [Training workload](config/workload_4k.yaml) · [Study settings](config/study/staleness.yaml) · [Trn2 layout](config/qwen3_8b_staleness_trn2.yaml)

| Rollout seed | Prefetched batches (`num_warmup_batches`) | Optimizer updates per run |
| ---: | --- | ---: |
| 42 | 0, 1, 2, 4 | 50 |
| 43 | 0, 4 | 50 |
| 44 | 0, 4 | 50 |

Each GRPO update uses 16 prompts × 4 sampled responses. Thinking is off, temperature is 1, top-k is 256, top-p is 1, and the token limits are 512 for the prompt and 3,584 for the response. The actor recomputes log probabilities and uses AdamW with an initial learning rate of `1e-6` and linear decay to zero over 50 updates. Both KL terms are disabled. The asynchronous sampler has no off-policy cutoff. Warmup controls how many batches are submitted ahead of the trainer. The plots measure the actual policy lag of each batch.

## Run on Trn2

Build the image and export `VERL_DEV_IMAGE` using the [Trn2 GSM8K image instructions](../../benchmarks/rl/README.md#run). Launch the sweep from the repository root on an idle node.

```bash
benchmarks/rl/run.sh --staleness
```

The launcher downloads the pinned model and data, verifies the input stream, and runs the eight arms sequentially on that node. Seed 42 with warmup 0 evaluates the shared starting model. Every arm evaluates all 1,319 held-out questions greedily every ten updates using verl's strict GSM8K scorer. Checkpoint saving is disabled. Each invocation prints a new study directory under `${VERL_DEV_STORAGE:-.docker-data}/runs/`. It contains the prepared `data/` and a `runs/warmup-<n>-seed-<s>/` directory per arm with the resolved Hydra config, metrics, rollouts, validation responses, training log, and exit status.

### Size the hardware batches

The Trn2 defaults are one sequence per actor microbatch, one per scoring microbatch, and eight concurrent sequences per rollout replica. To measure a larger layout, run three optimizer updates at warmup 4 followed by a full validation pass. This example probes eight sequences per actor and scoring microbatch and 16 concurrent sequences per replica, then uses those settings for the sweep.

```bash
export ACTOR_MICROBATCH=8 LOGPROB_MICROBATCH=8 ROLLOUT_MAX_SEQS=16
benchmarks/rl/run.sh --staleness-probe
# After the probe completes successfully:
benchmarks/rl/run.sh --staleness
```

Eight is the largest possible microbatch per data shard for this workload (64 responses / 8 shards). The legal actor and scoring sizes are 1, 2, 4, and 8. `ROLLOUT_MAX_SEQS` sets the vLLM limit and the largest compiled decode batch per TP8 replica. For example, to try 32 concurrent sequences, set it to 32 and repeat the probe. The prefill budget is 4,096 tokens. Choose one set of sizes that fits the node for both training and full validation. The GPU study used actor/scoring microbatches of 8/16 on a TP4 actor with one data shard.

## Reproduce the curves

On the node with the study outputs, use the printed host directory as the input to `plot_staleness.py`.

```bash
study=/path/to/printed/study-directory
UV_CACHE_DIR=/tmp/gsm8k-uv uv run --no-project --with matplotlib==3.10.9 --with pyarrow==23.0.0 \
  python accuracy/gsm8k/plot_staleness.py "$study" "$study/figures"
```

This produces training reward and measured lag in `training-reward.{png,pdf}`, strict held-out accuracy in `validation-accuracy.{png,pdf}`, and both source CSVs. The script checks all 50 learning rates, compares each logged reward with the mean of its 64 saved response scores, and verifies the ground truth and strict score for every held-out question. It accepts the archived GPU and Trn2 run layouts.

## Inputs and GPU configuration

The model revision is `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218` and the dataset revision is `openai/gsm8k@740312add88f781978c0658806c59bc2815b9866`. `prepare_data.py --staleness` verifies the ordered source indices, chat messages, and grading targets against fingerprints of the original GPU inputs. The first 864 training prompts use shuffle seed 271828, providing 800 prompts for training plus 64 for prefetch. All 1,319 test prompts use shuffle seed 1729. The same seeds specify the workload across backends. Asynchronous completion and accelerator numerics can change the sampled responses and scores.

To replay a GPU arm, use a separate `WORK_PATH` prepared with the [GPU instructions](README.md#prepare). After the usual preparation, regenerate the stream inside that image with `uv run --no-project python gsm8k/prepare_data.py /data/gsm8k_4k/full /data/gsm8k_4k --staleness`. This command launches the seed-42 control.

```bash
MODEL=8b THINK=0 STEPS=50 bash accuracy/gsm8k/launch.sh +study=staleness \
  trainer.v1.separate_async.num_warmup_batches=0 actor_rollout_ref.rollout.seed=42 \
  trainer.val_before_train=true actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
  actor_rollout_ref.rollout.max_num_seqs=1319 actor_rollout_ref.rollout.max_num_batched_tokens=65536 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.90
```

For the other seven GPU arms, use the warmups and rollout seeds in the table and set `trainer.val_before_train=false`.
