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
