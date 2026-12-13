# GSM8K GRPO smoke runs on Trn2

Run from this directory on an exclusive Trn2 host. Both models can access all 16 Trainium2 devices. The default Qwen3-0.6B smoke runtime uses TP2 for the actor and rollout and runs two GRPO steps. Qwen3.8-27B uses all 16 devices, four TP8 rollout replicas, the V2 model runner, and three GRPO steps. Each model selects its own recipe and runtime by default.

```bash
./prepare_env.sh
./prepare_inputs.sh --model Qwen3-0.6B
out="${WORK_PATH:-$(git rev-parse --show-toplevel)/.docker-data}/runs/gsm8k-smoke-$(date -u +%Y%m%dT%H%M%S)"
./run_local.sh --model Qwen3-0.6B --run-dir "$out"
./evaluate.sh --run-dir "$out"
```

For the 27B run, pass `--model Qwen3.8-27B` to preparation and launch. Use `CONTEXT_PARALLEL_SIZE=2 ./run_local.sh --model Qwen3.8-27B --verify` to record a step-three checkpoint and rollouts with context parallelism. For the longer 0.6B validation run:

```bash
./run_local.sh data.train_max_samples=-1 data.val_max_samples=32 \
    trainer.total_training_steps=20 trainer.test_freq=5
```

The launch scripts start a one-off Compose job from the experiment image and mount the prepared inputs and cache. To run the small example against live checkouts, start the `trn2` development service and run `docker compose exec trn2 bash single_turn/smoke/grpo/entrypoint.sh gsm8k` from the repository root. [Historical 0.6B validation](RESULTS.md) · [Host setup](../../../docker/README.md)
