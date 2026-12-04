# Results: 50-step GRPO at 4k on 8×H100

One run per configuration (2026-12-03/04), 8×H100 80 GB nodes, driver 570 (CUDA 13 through forward
compatibility). Checkpoints: Qwen3-8B `b968826d`, Qwen3.8-27B `37561816`. Step times are not reported: the recipe is
set up to match the Trainium runs' numerics, not for speed.

## Held-out GSM8K

All 1,319 test questions, greedy decoding, 3,584-token cap, frozen prompt IDs. Strict is the verl GSM8K scorer used
for the training reward (`#### <answer>` on one line); lenient also accepts the answer on the next line.

| Model | Thinking | Base, strict | Base, lenient | Step 50, strict | Step 50, lenient |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-8B | off | 0.549 | 0.550 | 0.891 | 0.892 |
| Qwen3-8B | on | 0.324 | 0.393 | 0.843 | 0.850 |
| Qwen3.8-27B | off | 0.681 | 0.939 | 0.966 | 0.966 |
| Qwen3.8-27B | on | 0.868 | 0.890 | 0.976 | 0.976 |

The 27B think-off base model often puts its answer on the line after `####`, which the strict scorer rejects
(364 of 1,319 responses); training removes the habit. Responses that hit the cap: 8B think-on 147 (base) and 70
(step 50), at most 21 elsewhere.

## Training curves

Means over 10-step blocks of the training reward (strict score of the 64 sampled responses), response length and
actor grad norm.

| Run | Steps 1–10 | 11–20 | 21–30 | 31–40 | 41–50 |
| --- | --- | --- | --- | --- | --- |
| 8B think off: reward | 0.662 | 0.736 | 0.844 | 0.912 | 0.897 |
| length / grad norm | 253 / 0.57 | 268 / 0.34 | 240 / 0.47 | 242 / 0.34 | 232 / 0.26 |
| 8B think on: reward | 0.431 | 0.616 | 0.769 | 0.848 | 0.838 |
| length / grad norm | 1,296 / 0.39 | 1,320 / 0.36 | 1,119 / 0.31 | 1,003 / 0.33 | 1,076 / 0.23 |
| 27B think off: reward | 0.887 | 0.945 | 0.958 | 0.967 | 0.956 |
| length / grad norm | 369 / 0.32 | 430 / 0.36 | 390 / 0.17 | 374 / 0.26 | 376 / 0.26 |
| 27B think on: reward | 0.903 | 0.948 | 0.964 | 0.969 | 0.956 |
| length / grad norm | 347 / 0.47 | 373 / 0.37 | 299 / 0.83 | 245 / 0.17 | 281 / 0.46 |

The learning rate follows 1e-6 × (1 − step/50). With one seed per configuration, differences of about one point are
within run-to-run variation.
