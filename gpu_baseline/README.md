# GPU baselines

CUDA references for the Trainium RL recipes in this repository, organized by task. Each task owns its
training recipes, launcher, data preparation, evaluation, scoring, and results. `common/` holds the GPU
image, TorchTitan adapter, checkpoint exporter, and reusable Slurm/Ray and model-staging helpers.

| Task | Models | GPU layouts | Guide |
| --- | --- | --- | --- |
| GSM8K GRPO at 4k | Qwen3-8B, Qwen3.8-27B (text) | One or two 8-GPU nodes | [Launch, preparation, evaluation, and results](gsm8k/README.md) |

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
