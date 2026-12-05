# Qwen3-8B: GSM8K GRPO at 4k on one 8-GPU node

[Configuration](config/gsm8k_4k.yaml): the TorchTitan actor runs TP4 on four GPUs and four TP1 vLLM replicas use the
other four. Build the image and prepare the inputs as in the [overview](../README.md), then train:

```bash
THINK=0 bash gpu_baseline/qwen3_8b/run_container.sh    # THINK=1 for thinking mode; STEPS=2 for a smoke run
```

Each run writes `metrics.jsonl`, rollouts and the step-50 actor checkpoint under `$WORK_PATH/runs/gpu-8b-think<N>-<time>`.
[Evaluate](../README.md#evaluate) with TP1 instances (`:1:8` uses all eight GPUs).

## Results (8×H100, one run per mode)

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
