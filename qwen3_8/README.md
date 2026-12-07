# Qwen3.8-27B text GRPO on Neuron SDK 2.34.0

This example trains the full BF16 text decoder on GSM8K. One **trn2.48xlarge** runs both roles: 32 logical NeuronCores train the TorchTitan actor, and 32 run four vLLM V2 rollout replicas (TP8 each). The actor defaults to TP4 × CP1 × DP-shard8. Set `CONTEXT_PARALLEL_SIZE=2` for TP4 × CP2 × DP-shard4. No GPU, profiler server, second host, private wheel, or sibling Git checkout is required.

The recipe uses 16 prompts per batch, two sampled responses per prompt, a 256-token prompt limit, a 256-token response limit and three optimizer updates. After each update, the actor ranks assemble weight buckets in Trainium device memory. NIXL transfers the tensor-parallel shards directly over EFA into the device buffers of all four rollout replicas. [Complete configuration](config/qwen38_grpo.yaml)

## 1. Build the image

Start in this repository's root. Use Docker with BuildKit/buildx for the shared base Dockerfile and network access to the public package indexes and GitHub. Running requires an exclusive Trainium2 host with all 16 Neuron devices, EFA, and loaded Neuron driver **2.32.6.0**. The image supplies the SDK 2.34.0 user-space libraries.

```bash
cat /sys/module/neuron/version
ls /dev/neuron{0..15} /dev/infiniband
export BASE_IMAGE="$USER-neuron-rl:base" QWEN_IMAGE="$USER-qwen38-grpo:2.34"
docker build --platform linux/amd64 -t "$BASE_IMAGE" .
docker build --platform linux/amd64 --build-arg BASE_IMAGE="$BASE_IMAGE" \
    -f qwen3_8/Dockerfile -t "$QWEN_IMAGE" .
docker run --rm --device /dev/neuron0 "$QWEN_IMAGE"  # SDK pins, driver and a tensor addition
docker run --rm "$QWEN_IMAGE" cat /opt/verl/source-revisions.txt
```

The controller, actor and rollout workers share one environment with PyTorch 2.13, verl 0.9.1, vLLM 0.32.0 and Transformers 5.17.0. The image records the TorchTitan-Neuron, vLLM-Neuron and verl hardware plugin revisions in `/opt/verl/source-revisions.txt`. TorchTitan uses the GDN kernels shipped in SDK 2.34. If you already built the base for GSM8K, reuse that tag for `BASE_IMAGE`. [Transformers compatibility](../docker/README.md#python-dependency-compatibility)

## 2. Prepare the checkpoint and dataset

Run these commands once with internet access. Use an absolute path on a volume with room for the 27B BF16 checkpoint, the compile caches, and the logs. The container runs as `ubuntu` (UID 1000); make the writable directories accessible to that user. Keep this cache separate from other SDK versions.

```bash
export WORK_PATH="$PWD/qwen38-work"
export MODEL_PATH="$WORK_PATH/Qwen3.8-27B" DATA_PATH="$WORK_PATH/gsm8k"
mkdir -p "$MODEL_PATH" "$DATA_PATH" "$WORK_PATH/cache" "$WORK_PATH/runs"
docker run --rm \
    --mount "type=bind,src=$MODEL_PATH,dst=/data/Qwen3.8-27B" \
    --mount "type=bind,src=$DATA_PATH,dst=/data/gsm8k" \
    --mount "type=bind,src=$WORK_PATH/cache,dst=/cache" \
    "$QWEN_IMAGE" bash prepare.sh
```

[prepare.sh](prepare.sh) downloads [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) and [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) at fixed revisions. It converts the `main` train and test splits with the same preprocessing as the small GSM8K example. If you already have those exact inputs, set the variables to their paths and skip the download.

## 3. Run training

Run on the exclusive host with no other Ray cluster using the devices. Keep the environment variables from steps 1 and 2. The host launcher uses Python 3 to name each run directory.

```bash
bash qwen3_8/run_container.sh
```

The launcher uses the image's source snapshots and mounts the checkpoint and dataset read-only. It prints the run directory under `$WORK_PATH/runs` and returns the training container's exit status. That directory's `train.log` contains the step metrics and weight-transfer logs. The first run compiles training and rollout graphs. Subsequent runs reuse the compiler caches.

To verify both actor layouts, run the following jobs in sequence. Each writes the final actor checkpoint and the sampled responses alongside its training log.

```bash
CONTEXT_PARALLEL_SIZE=1 bash qwen3_8/run_container.sh --verify
CONTEXT_PARALLEL_SIZE=2 bash qwen3_8/run_container.sh --verify
```
