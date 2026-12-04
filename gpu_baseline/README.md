# GPU baseline: GSM8K GRPO at 4k for Qwen3-8B and Qwen3.8-27B

A CUDA reference for the Trainium RL recipes in this repository. verl 0.9.1 runs GRPO with a TorchTitan actor and
vLLM rollouts (`separate_async`, NCCL weight sync) on 8×H100/B200-class nodes:

| Model | Nodes | Actor | Rollout |
| --- | --- | --- | --- |
| Qwen3-8B (dense) | one 8-GPU node | TP4 on 4 GPUs | 4 × TP1 vLLM on 4 GPUs |
| Qwen3.8-27B (text decoder) | two 8-GPU nodes | TP4 × FSDP2 on one node (the FP32 Adam state needs 8 GPUs) | 8 × TP1 vLLM on the other |

Recipe ([base](config/gsm8k_4k_base.yaml), [8B](config/qwen3_8b.yaml), [27B](config/qwen38_27b.yaml)): 4,096-token
frame (512 prompt + 3,584 response), thinking off or on, 16 prompts × 4 responses per step for 50 steps,
temperature 1 with top-k 256, AdamW lr 1e-6 decaying linearly to 0, no KL, the verl strict GSM8K reward and a fixed
data order. Held-out evaluation decodes all 1,319 test questions greedily from frozen prompt token IDs.
[Results](RESULTS.md).

The image pins vLLM 0.29.0, Transformers 5.10.4, PyTorch 2.13.0 (CUDA 13) and verl 0.9.1. TorchTitan comes from
[torchtitan-neuron](https://github.com/czkkkkkk/torchtitan-neuron/commit/f7a0ca1e6999d9c08901535729f57b769a9f488d)
(the CUDA core with the Qwen3.8 text model). [cuda_compat.py](cuda_compat.py) connects verl's TorchTitan engine to
both models: it runs the actor on padded rows with causal SDPA, follows verl's `total_training_steps` for the
learning-rate schedule and exports refreshed weights in vLLM's checkpoint layout. [install_adapter.py](install_adapter.py)
installs it into the pinned verl and masks the Qwen3.8 placeholder tokens during rollout (`QWEN38_TOKEN_MASK=1`,
set for 27B).

## Build and prepare

Use Docker with the NVIDIA Container Toolkit and a driver that supports CUDA 13 (forward compatibility works on
driver 570). From the repository root:

```bash
export GPU_BASELINE_IMAGE="$USER-rl:gpu-baseline"
docker build -f gpu_baseline/Dockerfile -t "$GPU_BASELINE_IMAGE" .
docker run --rm "$GPU_BASELINE_IMAGE"    # verifies the package pins
```

`WORK_PATH` (shared by the nodes) holds `models/`, the 4k data (`gsm8k_4k/`), `runs/` and `eval/`. Download the
pinned checkpoints and GSM8K and build the data stream once:

```bash
export WORK_PATH=/shared/gpu-baseline
mkdir -p "$WORK_PATH"/{models,gsm8k_4k,runs,eval}
docker run --rm -v "$WORK_PATH/models:/data/models" -v "$WORK_PATH/gsm8k_4k:/data/gsm8k_4k" "$GPU_BASELINE_IMAGE" bash prepare.sh
```

## Train

Qwen3-8B on one node:

```bash
THINK=0 bash gpu_baseline/run_container.sh    # THINK=1 for thinking mode; STEPS=2 for a smoke run
```

Qwen3.8-27B on two nodes through Slurm. The first node starts a Ray head that also runs the verl driver, the second a
worker. Ray listens only on the nodes' private addresses, with Ray's token authentication and no dashboard; the
launcher refuses a non-private node IP. Set `DOCKER="sudo -n docker"` if your user is not in the `docker` group,
`IMAGE_TAR` to `docker load` a saved image on nodes that lack it, and `LOCAL_MODEL_ROOT` to copy the checkpoint to
node-local disk once.

```bash
GPU_BASELINE_DIR=$PWD/gpu_baseline sbatch -N2 -o 27b-%j.log --export=ALL,THINK=0 gpu_baseline/run_2node.sbatch
```

Each run writes `metrics.jsonl`, rollouts and the step-50 TorchTitan checkpoint under `$WORK_PATH/runs/<run>`;
`python3 gpu_baseline/curve.py <run dir>` prints the curve in 10-step blocks.

## Evaluate

Freeze the prompts once per model and thinking mode, export a trained actor over its base checkpoint (`policy.json`
records the `policy_id`), and score base or exported models, several at a time on one node
(`name:model:inputs:policy_id:tp:instances`):

```bash
img=$GPU_BASELINE_IMAGE
docker run --rm -v "$WORK_PATH/models/Qwen3-8B:/model:ro" -v "$WORK_PATH:/work" "$img" \
  python3 evaluate.py freeze --model /model --think 0 --data /work/gsm8k_4k/test.parquet --inputs /work/eval/inputs-8b-think0.json
run=$WORK_PATH/runs/<run>
docker run --rm -e CUDA_VISIBLE_DEVICES= -v "$run:/work" -v "$WORK_PATH/models/Qwen3-8B:/base:ro" "$img" \
  python3 export_dcp.py cuda /work/checkpoints/global_step_50/actor/step-50 /base /work/export
bash gpu_baseline/eval.sh \
  "8b-base-think0:$WORK_PATH/models/Qwen3-8B:$WORK_PATH/eval/inputs-8b-think0.json:-:1:4" \
  "8b-step50-think0:$run/export:$WORK_PATH/eval/inputs-8b-think0.json:$(jq -r .policy_id $run/export/policy.json):1:4"
python3 gpu_baseline/score.py "$WORK_PATH/eval"
```

`score.py` reports the strict accuracy and a lenient one that also accepts the answer on the line after `####`.
