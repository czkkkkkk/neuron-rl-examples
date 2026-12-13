# GSM8K GRPO accuracy on GPU

Both baselines use a [4,096-token recipe](recipes/gsm8k_4k.yaml), with 512 prompt tokens, 3,584 response tokens, four responses per prompt and 50 GRPO steps. The fixed stream contains 800 training prompts. Evaluation compares the base and trained policies on 1,319 held-out questions.

Run from this directory. Set `WORK_PATH` to a shared absolute path for two-node jobs. Preparation writes `models/<model>` and `gsm8k_4k/` underneath it. Set `IMAGE` to a tag available on the selected hosts.

```bash
./prepare_env.sh
./prepare_inputs.sh --model Qwen3-8B
out="${WORK_PATH:-$(git rev-parse --show-toplevel)/.docker-data}/runs/gsm8k-8b-$(date -u +%Y%m%dT%H%M%S)"
THINK=0 ./run_local.sh --model Qwen3-8B --runtime runtime/gpu_1node.yaml --run-dir "$out"
./evaluate.sh --run-dir "$out"
```

For Qwen3.8-27B, the first node runs the TP4 × FSDP2 actor and the second runs eight TP1 rollout replicas. The Slurm launcher starts an authenticated Ray cluster and runs one driver on the head. Run evaluation on a single eight-GPU host with the same image and storage.

```bash
./prepare_inputs.sh --model Qwen3.8-27B
out="${WORK_PATH:?Set WORK_PATH to shared storage}/runs/gsm8k-27b-$(date -u +%Y%m%dT%H%M%S)"
THINK=1 ./run_slurm.sh --model Qwen3.8-27B --runtime runtime/gpu_2node.yaml --run-dir "$out" --wait
./evaluate.sh --run-dir "$out"
```

Set `THINK=1` to enable thinking or `STEPS` to adjust the training length. A short run intended for evaluation needs a saved actor, for example `STEPS=2 ./run_local.sh trainer.save_freq=2`. The evaluator freezes prompt IDs for the run’s thinking mode, exports the latest saved actor, checks its policy ID, and reports strict and lenient accuracy. Use `python3 curve.py <run-directory>` for the training curve. For Slurm, `IMAGE_TAR` supplies an image to load on a node and `LOCAL_MODEL_ROOT` enables node-local checkpoint staging. [Qwen3-8B results](results_8b.md) · [Qwen3.8-27B results](results_27b.md)

The [Qwen3-8B staleness study](STALENESS.md) uses the same 4K workload, four rollout warmups and paired seed repeats on Trn2. Its guide also covers replaying a GPU arm.
