# Qwen3.8-27B: GSM8K GRPO at 4k on two 8-GPU nodes

[Configuration](config/gsm8k_4k.yaml): the TorchTitan actor runs TP4 × FSDP2 on all eight GPUs of one node (the FP32
Adam state does not fit four 80 GB GPUs) and eight TP1 vLLM replicas use the other node. The text decoder of the
checkpoint is trained; the rollout masks the vision placeholder tokens. Build the image and prepare the inputs as in
the [overview](../README.md).

The launcher runs through Slurm. The first node starts a Ray head that also runs the verl driver, the second a Ray
worker; both containers mount `WORK_PATH` at the same paths. Ray listens only on the nodes' private addresses, with
Ray's token authentication and no dashboard, and [node.sh](node.sh) refuses a non-private node IP. Set
`DOCKER="sudo -n docker"` if your user is not in the `docker` group, `IMAGE_TAR` to `docker load` a saved image on
nodes that lack it, and `LOCAL_MODEL_ROOT` to copy the checkpoint to node-local disk once ([stage_model.sh](stage_model.sh)).

```bash
GPU_BASELINE_DIR=$PWD/gpu_baseline/qwen38_27b sbatch -N2 -o 27b-%j.log --export=ALL,THINK=0 \
  gpu_baseline/qwen38_27b/run_2node.sbatch    # THINK=1 for thinking mode; STEPS=2 for a smoke run
```

Each run writes `metrics.jsonl`, rollouts and the step-50 actor checkpoint under
`$WORK_PATH/runs/gpu-27b-think<N>-<job>`. [Evaluate](../README.md#evaluate) with `Qwen3.8-27B` as the base and TP1
instances.

## Results (8×H100, one run per mode)

Held-out GSM8K, 1,319 questions, greedy, 3,584-token cap. Strict is the training reward's scorer; the think-off
base model often writes the answer on the line after `####` (364 responses), which only the lenient scorer accepts,
and training removes the habit.

| Thinking | Base, strict | Base, lenient | Step 50, strict | Step 50, lenient | Capped (base / step 50) |
| --- | ---: | ---: | ---: | ---: | ---: |
| off | 0.681 | 0.939 | 0.966 | 0.966 | 8 / 5 |
| on | 0.868 | 0.890 | 0.976 | 0.976 | 21 / 5 |

Training reward (mean of the 64 sampled responses), response length and actor grad norm, by 10-step block:

| Thinking | Steps 1–10 | 11–20 | 21–30 | 31–40 | 41–50 |
| --- | --- | --- | --- | --- | --- |
| off: reward | 0.887 | 0.945 | 0.958 | 0.967 | 0.956 |
| off: length / grad norm | 369 / 0.32 | 430 / 0.36 | 390 / 0.17 | 374 / 0.26 | 376 / 0.26 |
| on: reward | 0.903 | 0.948 | 0.964 | 0.969 | 0.956 |
| on: length / grad norm | 347 / 0.47 | 373 / 0.37 | 299 / 0.83 | 245 / 0.17 | 281 / 0.46 |
