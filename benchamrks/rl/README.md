# Qwen3-8B GSM8K on Trainium2

Run from the repository root on an idle `trn2.48xlarge` with Docker, Git, Python 3, Neuron driver `2.31.7.0`, and EFA. The recipe uses `docker/dev.sh` to give TorchTitan 32 logical NeuronCores (TP 4 × FSDP 8) and vLLM-Neuron 32 logical NeuronCores (four TP 8 replicas). NIXL transfers weights directly between their device buffers over EFA. [Host setup](../../docker/README.md#1-check-the-host-and-enter-the-repository)

## Run

Set `VERL_DEV_IMAGE` to your GSM8K image tag. To build it locally, run

```bash
export BASE_IMAGE="$USER-neuron-rl:base"
export VERL_DEV_IMAGE="$USER-neuron-gsm8k:dev"
docker build --platform linux/amd64 -t "$BASE_IMAGE" .
docker build --platform linux/amd64 --build-arg BASE_IMAGE="$BASE_IMAGE" -t "$VERL_DEV_IMAGE" gsm8k
```

Prepare the model and dataset once, then launch training.

```bash
benchamrks/rl/run.sh --prepare
benchamrks/rl/run.sh
```

If `.docker-data/data/` already contains `Qwen3-8B/` and `gsm8k/{train,test}.parquet`, run just the second command. Set `VERL_DEV_STORAGE` to use another storage directory. On first use the launcher fetches pinned revisions of the hardware plugin, TorchTitan-Neuron, and vLLM-Neuron. It adds a prompt-dispatch timer to verl in its dedicated container.

Before training, the launcher sends data from a training core to a rollout core and verifies the received bytes. If that check fails, see `transport.log` in the printed run directory. `run.sh --direct` runs the same benchmark.

Each GRPO step samples two responses for each of 16 prompts using full-vocabulary Gumbel sampling on Neuron. Prompt and response limits are 1,024 tokens each, with a 2,048-token model context. `separate_async` uses dedicated training and rollout pools. Setting `num_warmup_batches=0` disables rollout prefetch, and `parameter_sync_step=1` synchronizes weights after each update.

The launcher prints a fresh run directory under `.docker-data/runs/` containing `train.log` and `timings.csv`. The CSV marks step 1 as warmup and steps 2–4 as measured. Rollout includes dispatch and waiting for the batch. Training includes old-policy log probabilities and the actor update. Weight sync and total step wall time have separate columns.
