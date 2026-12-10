# GSM8K GPU baselines

Qwen3-8B and Qwen3.8-27B (text) share one GRPO recipe and use separate GPU layouts.
Build the [shared GPU image](../README.md#image) before preparing data or launching training.

Both models run verl 0.9.1 `separate_async` GRPO with a TorchTitan actor, vLLM rollouts and NCCL weight sync. The recipe
([shared base](config/base.yaml)) uses a 4,096-token frame (512 prompt + 3,584 response), 16 prompts × 4
responses per step, temperature 1 with top-k 256 (the Trainium device sampler's cap), AdamW lr 1e-6 decaying
linearly to 0, no KL, verl's strict GSM8K reward and a fixed data order. Held-out evaluation decodes all 1,319 test
questions greedily from frozen prompt token IDs with a 3,584-token cap.

## Prepare

`WORK_PATH` (shared by the nodes) holds `models/`, the 4k data (`gsm8k_4k/`), `runs/` and `eval/`. Download the
pinned checkpoints (Qwen3-8B `b968826d`, Qwen3.8-27B `37561816`) and GSM8K, and build the data stream once; set
`MODELS=Qwen3-8B` or `MODELS=Qwen3.8-27B` to fetch only one:

```bash
export WORK_PATH=/shared/gpu-baseline
mkdir -p "$WORK_PATH"/{models,gsm8k_4k,runs,eval}
docker run --rm -v "$WORK_PATH/models:/data/models" -v "$WORK_PATH/gsm8k_4k:/data/gsm8k_4k" "$GPU_BASELINE_IMAGE" bash gsm8k/prepare.sh
```

To select one model, also pass `-e MODELS=Qwen3-8B` or `-e MODELS=Qwen3.8-27B` to `docker run`.

## Train

Set `GPU_BASELINE_IMAGE` and `WORK_PATH`, then choose the model explicitly from the repository root:

```bash
MODEL=8b  bash gpu_baseline/gsm8k/launch.sh   # Docker on one 8-GPU node
MODEL=27b bash gpu_baseline/gsm8k/launch.sh   # Slurm on two 8-GPU nodes
```

Missing or invalid `MODEL` values fail before Docker or Slurm is invoked. `THINK` defaults to `0` and `STEPS`
to `50`; use `THINK=1` for thinking mode. Trailing arguments are Hydra overrides and take precedence:

```bash
MODEL=8b THINK=1 STEPS=2 bash gpu_baseline/gsm8k/launch.sh trainer.save_freq=2
MODEL=27b THINK=1 STEPS=2 bash gpu_baseline/gsm8k/launch.sh trainer.save_freq=2
```

The 8B command runs on the current GPU host. On a Slurm cluster, run it inside a one-node allocation.
The 27B command submits one exclusive two-node job, writes `27b-<job>.log`, and resolves its shared helper
paths automatically, including when Slurm copies the batch script. No `GPU_BASELINE_DIR` is needed.
The worktree and `WORK_PATH` must be visible at the same paths on both nodes.

Set `DOCKER="sudo -n docker"` if needed. For 27B, `IMAGE_TAR` loads a saved image on nodes that lack it,
and `LOCAL_MODEL_ROOT` stages the checkpoint to node-local disk once using
[stage_model.sh](../common/stage_model.sh). The first node starts a Ray head and runs the training driver;
the second starts a Ray worker. Both containers receive the Qwen3.8 token mask before Ray starts.
Ray uses private node addresses, token authentication, and no dashboard; [node.sh](../common/node.sh)
rejects non-private addresses.

Prepared datasets, checkpoints, and evaluation outputs keep the existing `WORK_PATH` layout. Each run writes
`metrics.jsonl`, rollouts, and actor checkpoints under `runs/gpu-8b-think<N>-<time>` or
`runs/gpu-27b-think<N>-<job>`. The default checkpoint is at step 50.

## Evaluate

Freeze the prompts once per model and thinking mode, export a trained actor over its base checkpoint
(`policy.json` records the `policy_id`), and score base or exported models, several at a time on one node
(`name:model:inputs:policy_id:tp:instances`). For Qwen3-8B with thinking off:

```bash
img=$GPU_BASELINE_IMAGE base=$WORK_PATH/models/Qwen3-8B run=$WORK_PATH/runs/<run>
docker run --rm -v "$base:/model:ro" -v "$WORK_PATH:/work" "$img" uv run --no-project python gsm8k/evaluate.py freeze \
  --model /model --think 0 --data /work/gsm8k_4k/test.parquet --inputs /work/eval/inputs-8b-think0.json
docker run --rm -e CUDA_VISIBLE_DEVICES= -v "$run:/work" -v "$base:/base:ro" "$img" \
  uv run --no-project python common/export_dcp.py cuda /work/checkpoints/global_step_50/actor/step-50 /base /work/export
bash gpu_baseline/gsm8k/eval.sh \
  "8b-base-think0:$base:$WORK_PATH/eval/inputs-8b-think0.json:-:1:4" \
  "8b-step50-think0:$run/export:$WORK_PATH/eval/inputs-8b-think0.json:$(jq -r .policy_id $run/export/policy.json):1:4"
uv run python gpu_baseline/gsm8k/score.py "$WORK_PATH/eval"
```

`score.py` reports the strict accuracy and a lenient one that also accepts the answer on the line after `####`;
`uv run python gpu_baseline/gsm8k/curve.py <run dir>` prints a training curve in 10-step blocks.

## Qwen3-8B

[GPU layout](config/qwen3_8b.yaml): the TorchTitan actor runs TP4 on four GPUs and four TP1 vLLM replicas
use the other four on the same node. Evaluate with TP1 instances (`:1:8` uses all eight GPUs).

### Results (8×H100, one run per mode)

Held-out GSM8K, 1,319 questions, greedy, 3,584-token cap. Strict is the training reward's scorer.

| Thinking | Base, strict | Base, lenient | Step 50, strict | Step 50, lenient | Capped (base / step 50) |
| --- | ---: | ---: | ---: | ---: | ---: |
| off | 0.549 | 0.550 | 0.891 | 0.892 | 3 / 0 |
| on | 0.324 | 0.393 | 0.843 | 0.850 | 147 / 70 |

Training reward (mean of the 64 sampled responses), response length and actor grad norm, by 10-step block:

| Thinking | Steps 1–10 | 11–20 | 21–30 | 31–40 | 41–50 |
| --- | --- | --- | --- | --- | --- |
| off: reward | 0.662 | 0.736 | 0.844 | 0.912 | 0.897 |
| off: length / grad norm | 253 / 0.57 | 268 / 0.34 | 240 / 0.47 | 242 / 0.34 | 232 / 0.26 |
| on: reward | 0.431 | 0.616 | 0.769 | 0.848 | 0.838 |
| on: length / grad norm | 1,296 / 0.39 | 1,320 / 0.36 | 1,119 / 0.31 | 1,003 / 0.33 | 1,076 / 0.23 |

## Qwen3.8-27B

[GPU layout](config/qwen38_27b.yaml): the TorchTitan actor runs TP4 × FSDP2 on all eight GPUs of one node
(the FP32 Adam state does not fit four 80 GB GPUs), and eight TP1 vLLM replicas use the other node.
The text decoder is trained; rollouts mask the vision placeholder tokens. Evaluate with `Qwen3.8-27B`
as the base and TP1 instances.

### Results (two 8×H100 nodes, one run per mode)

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

## Verification

Run the GPU-free launcher tests from the repository root:

```bash
UV_CACHE_DIR=/tmp/gpu-gsm8k-uv uv run python -m unittest discover -s gpu_baseline/gsm8k/tests -v
```

These tests use command stubs and exercise Docker and the copied Slurm batch script, both node containers,
model staging, argument forwarding, token masking, and launch failures. Full configuration comparison and
image entry-point checks use the built image. Training verification requires the corresponding GPU nodes;
the two-step commands above also save a smoke-test checkpoint without changing the default recipe.
`tests/compare_configs.py` compares complete resolved configurations for both models, both thinking modes,
and the default and smoke-test step counts. Run it in the image with the original image-layout config
directory, the new config directory, and an output directory as its three positional arguments.
