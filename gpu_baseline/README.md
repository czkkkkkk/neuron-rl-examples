# GPU baselines

CUDA references for the Trainium RL recipes in this repository. Each model directory holds its training
configuration, launcher and results; `common/` holds the shared image, TorchTitan adapter, data preparation,
evaluation and export tools.

| Model | Recipe | Nodes | Directory |
| --- | --- | --- | --- |
| Qwen3-8B | GSM8K GRPO at 4k, 50 steps, thinking off/on | one 8-GPU node | [qwen3_8b/](qwen3_8b/README.md) |
| Qwen3.8-27B (text) | GSM8K GRPO at 4k, 50 steps, thinking off/on | two 8-GPU nodes | [qwen38_27b/](qwen38_27b/README.md) |

Both run verl 0.9.1 `separate_async` GRPO with a TorchTitan actor, vLLM rollouts and NCCL weight sync. The recipe
([shared base](common/gsm8k_4k_base.yaml)) uses a 4,096-token frame (512 prompt + 3,584 response), 16 prompts × 4
responses per step, temperature 1 with top-k 256 (the Trainium device sampler's cap), AdamW lr 1e-6 decaying
linearly to 0, no KL, verl's strict GSM8K reward and a fixed data order. Held-out evaluation decodes all 1,319 test
questions greedily from frozen prompt token IDs with a 3,584-token cap.

## Image

[common/Dockerfile](common/Dockerfile) pins vLLM 0.29.0, Transformers 5.10.4, PyTorch 2.13.0 (CUDA 13), verl 0.9.1
and Ray 2.55.0, with TorchTitan from
[torchtitan-neuron](https://github.com/czkkkkkk/torchtitan-neuron/commit/f7a0ca1e6999d9c08901535729f57b769a9f488d)
(the CUDA core with the Qwen3.8 text model). [cuda_compat.py](common/cuda_compat.py) connects verl's TorchTitan engine
to both models: it runs the actor on padded rows with causal SDPA, follows verl's `total_training_steps` for the
learning-rate schedule and exports refreshed weights in vLLM's checkpoint layout.
[install_adapter.py](common/install_adapter.py) installs it into the pinned verl and masks the Qwen3.8 placeholder
tokens during rollout (`QWEN38_TOKEN_MASK=1`, set by the 27B launcher).

Use Docker with the NVIDIA Container Toolkit and a driver that supports CUDA 13 (forward compatibility works on
driver 570). From the repository root:

```bash
export GPU_BASELINE_IMAGE="$USER-rl:gpu-baseline"
docker build -f gpu_baseline/common/Dockerfile -t "$GPU_BASELINE_IMAGE" .
docker run --rm "$GPU_BASELINE_IMAGE"    # verifies the package pins
```

## Prepare

`WORK_PATH` (shared by the nodes) holds `models/`, the 4k data (`gsm8k_4k/`), `runs/` and `eval/`. Download the
pinned checkpoints (Qwen3-8B `b968826d`, Qwen3.8-27B `37561816`) and GSM8K, and build the data stream once; set
`MODELS=Qwen3-8B` or `MODELS=Qwen3.8-27B` to fetch only one:

```bash
export WORK_PATH=/shared/gpu-baseline
mkdir -p "$WORK_PATH"/{models,gsm8k_4k,runs,eval}
docker run --rm -v "$WORK_PATH/models:/data/models" -v "$WORK_PATH/gsm8k_4k:/data/gsm8k_4k" "$GPU_BASELINE_IMAGE" bash prepare.sh
```

## Evaluate

Freeze the prompts once per model and thinking mode, export a trained actor over its base checkpoint
(`policy.json` records the `policy_id`), and score base or exported models, several at a time on one node
(`name:model:inputs:policy_id:tp:instances`). For Qwen3-8B with thinking off:

```bash
img=$GPU_BASELINE_IMAGE base=$WORK_PATH/models/Qwen3-8B run=$WORK_PATH/runs/<run>
docker run --rm -v "$base:/model:ro" -v "$WORK_PATH:/work" "$img" python3 evaluate.py freeze \
  --model /model --think 0 --data /work/gsm8k_4k/test.parquet --inputs /work/eval/inputs-8b-think0.json
docker run --rm -e CUDA_VISIBLE_DEVICES= -v "$run:/work" -v "$base:/base:ro" "$img" \
  python3 export_dcp.py cuda /work/checkpoints/global_step_50/actor/step-50 /base /work/export
bash gpu_baseline/common/eval.sh \
  "8b-base-think0:$base:$WORK_PATH/eval/inputs-8b-think0.json:-:1:4" \
  "8b-step50-think0:$run/export:$WORK_PATH/eval/inputs-8b-think0.json:$(jq -r .policy_id $run/export/policy.json):1:4"
python3 gpu_baseline/common/score.py "$WORK_PATH/eval"
```

`score.py` reports the strict accuracy and a lenient one that also accepts the answer on the line after `####`;
`python3 gpu_baseline/common/curve.py <run dir>` prints a training curve in 10-step blocks.
