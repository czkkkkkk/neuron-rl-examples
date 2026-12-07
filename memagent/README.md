# MemAgent on HotpotQA: multi-turn GRPO with Qwen3-8B

MemAgent reads a long context in token-bounded chunks. Each chunk is a **fresh** model context of
`[template + question + memory + one chunk]`, the reply becomes the memory carried into the next
chunk, and a final call answers from the last memory in `\boxed{}`. The context never grows, so the
per-call prompt is bounded by the chunk and memory budgets rather than by the number of turns, which
is what lets a multi-turn agent run inside Trainium's fixed compiled frame.

The multi-turn loop is [uni-agent](https://github.com/verl-project/uni-agent)'s, the only component
this example adds to the shared image. It is verl-native: its gateway calls
`LLMServerClient.generate(prompt_ids=...)`, which the Neuron rollout replica already implements.

One `trn2.48xlarge` runs 32 logical cores for the TorchTitan actor (TP4 x FSDP8) and 32 for four
vLLM rollout replicas (TP8 each), with NIXL weight streaming.

## 1. Build the image

Start in this repository's root, with Docker BuildKit and network access to the public package
indexes and GitHub. Running requires an exclusive Trainium2 host with all 16 Neuron devices, EFA and
Neuron driver 2.32.6.0. The image supplies the SDK 2.34.0 user-space libraries.

```bash
cat /sys/module/neuron/version
ls /dev/neuron{0..15} /dev/infiniband
export BASE_IMAGE="$USER-neuron-rl:base" MEMAGENT_IMAGE="$USER-memagent:2.34.0"
docker build --platform linux/amd64 -t "$BASE_IMAGE" .
docker build --platform linux/amd64 --build-arg BASE_IMAGE="$BASE_IMAGE" \
    -f memagent/Dockerfile -t "$MEMAGENT_IMAGE" .
docker run --rm --device /dev/neuron0 "$MEMAGENT_IMAGE"   # driver, SDK pins, a device op
```

If you already built the shared SDK 2.34 base for GSM8K, reuse it here. MemAgent inherits its
TorchTitan-Neuron, vLLM-Neuron and verl plugin revisions. The image adds [uni-agent v0.1.1](https://github.com/verl-project/uni-agent/tree/1fd09f8d8efb66cc3404c688d80b87b4f8fef085)
and verifies its verl imports and task configuration during the build. To inspect the exact pins, run
`docker run --rm "$MEMAGENT_IMAGE" cat /opt/verl/{source-revisions,memagent-revisions}.txt`.

## 2. Prepare the checkpoint and dataset

Download once into host directories that the run mounts read-only. These three paths are the only
machine-specific ones; every path inside the container is fixed by the image.

```bash
export WORK_PATH=<a writable directory with ~40 GB free>
export MODEL_PATH="$WORK_PATH/Qwen3-8B" DATA_PATH="$WORK_PATH/hotpotqa"
mkdir -p "$MODEL_PATH" "$DATA_PATH" "$WORK_PATH/cache" "$WORK_PATH/runs"
docker run --rm \
    --mount "type=bind,src=$MODEL_PATH,dst=$(docker run --rm --entrypoint printenv "$MEMAGENT_IMAGE" MODEL_DIR)" \
    --mount "type=bind,src=$DATA_PATH,dst=$(docker run --rm --entrypoint printenv "$MEMAGENT_IMAGE" DATA_DIR)" \
    --mount "type=bind,src=$WORK_PATH/cache,dst=/cache" \
    "$MEMAGENT_IMAGE" bash prepare.sh
ls "$MODEL_PATH"/*.safetensors "$DATA_PATH"/*.parquet
```

The HotpotQA parquet is used as published: `dataset.py` tokenises and chunks each context at access
time, so there is no preprocessing step.

## 3. Run training

Run on the exclusive host, with no other Ray cluster using the devices, keeping the variables from
steps 1 and 2.

```bash
bash memagent/run_container.sh
```

Any further argument is forwarded as a Hydra override, so a two-step smoke run is:

```bash
bash memagent/run_container.sh trainer.total_training_steps=2 trainer.val_before_train=false \
    trainer.test_freq=-1 trainer.save_freq=-1
```

The [SDK 2.33.1 validation results](RESULTS.md) record the earlier two-step baseline.

The launcher prints its run directory under `$WORK_PATH/runs` and returns the container's exit
status. There, `train.log` holds the step metrics and weight-transfer logs, and `agent_logs/` holds
one directory per episode with its per-call prompts and reward. The first step compiles the training
and rollout graphs, one per `seq_buckets` rung and gradient mode; later runs reuse the caches under
`$WORK_PATH/cache`. Add `'trainer.logger=[console,wandb]'` with `WANDB_API_KEY` set to log to
Weights & Biases.
