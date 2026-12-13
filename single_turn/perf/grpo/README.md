# Qwen3-8B GSM8K on Trainium2

Run from this directory on an idle `trn2.48xlarge` with Docker, Git, Python 3, Neuron driver `2.32.6.0`, and EFA. The recipe assigns TorchTitan 32 logical NeuronCores (TP4 × CP1 × DP-shard8 by default) and vLLM-Neuron 32 logical NeuronCores (four TP 8 replicas). NIXL transfers weights directly between their device buffers over EFA. [Host setup](../../../docker/README.md#1-check-the-host-and-enter-the-repository)

## Run

Build the Trn2 image, prepare the pinned Qwen3-8B model and the full GSM8K splits, then launch.

```bash
./prepare_env.sh
./prepare_inputs.sh --model Qwen3-8B --recipe recipes/gsm8k_2k.yaml
out="${WORK_PATH:-$(git rev-parse --show-toplevel)/.docker-data}/runs/gsm8k-perf-$(date -u +%Y%m%dT%H%M%S)"
./run_local.sh --runtime runtime/trn2_1node.yaml --run-dir "$out"
./evaluate.sh --run-dir "$out"
```

The launch uses the plugin, TorchTitan and vLLM-Neuron snapshots pinned in the image. Set `MODEL_PATH` and `DATA_PATH` to reuse inputs, and `WORK_PATH` for caches and run outputs.

For SDK 2.34 verification, run these jobs in sequence. Both layouts reserve 32 actor cores and four TP8 rollout replicas. CP2 uses four data shards. Verification requests the processed log probability of each sampled token, records the responses, and saves the step-four actor checkpoint.

CP1 is the default for dense Qwen3-8B. Treat CP2 as experimental for this model. It completed the four-step GRPO recipe, but two parameter gradients exceeded the CP1 comparison tolerances when replaying the same GSM8K trajectories.

```bash
CONTEXT_PARALLEL_SIZE=1 ./run_local.sh --verify
CONTEXT_PARALLEL_SIZE=2 ./run_local.sh --verify
```

Before training, the launcher sends data from a training core to a rollout core and verifies the received bytes. If that check fails, see `transport.log` in the printed run directory.

Each GRPO step samples two responses for each of 16 prompts using full-vocabulary Gumbel sampling on Neuron. Prompt and response limits are 1,024 tokens each, with a 2,048-token model context. `separate_async` uses dedicated training and rollout pools. Setting `num_warmup_batches=0` disables rollout prefetch, and `parameter_sync_step=1` synchronizes weights after each update.

The launcher prints a fresh run directory under `.docker-data/runs/` containing `train.log` and `timings.csv`. **Do not upload performance data to GitHub.** Keep logs, timing CSVs, and benchmark results local, including when opening issues or pull requests.

The CSV marks step 1 as warmup and steps 2–4 as measured. Training includes old-policy log probabilities and the actor update. Weight sync and total step wall time have separate columns. For this configuration, `rollout_s` estimates dispatch and batch wait by subtracting training, advantage computation, weight sync and any checkpoint save from total step time. It includes untimed trainer overhead. The `rollout_method` column identifies this estimate as `step_residual`. For older logs with a dispatch timer, `dispatch_plus_gen` reports the sum of the measured dispatch and batch wait.

The [Qwen3-8B staleness study](../../acc/grpo/STALENESS.md) runs the 4K accuracy recipe with four rollout warmups.
