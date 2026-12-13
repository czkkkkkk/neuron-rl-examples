# NKIRL profiled GRPO on eight Trn2 nodes

The actor uses one Trn2 node and rollout uses seven. The [recipe](recipes/nkirl_16k.yaml) defines 64 prompts, eight samples and up to three tool turns. The [runtime](runtime/trn2_8node.yaml) defines TP8 and the actor and rollout pools.

Build the image from this directory with `./prepare_env.sh`. Use your cluster launcher to start that image on all eight nodes and join them to one Ray cluster. Mount the model, prepared Parquet files, and shared output directory at the same paths on every node. Set `MODEL_DIR`, `DATA_DIR`, `RUN_DIR`, `RAY_ADDRESS`, and `PROFILER_REMOTE_URL` in the head container. Pass the deployed Docker image ID in `IMAGE_ID` to record it alongside the source revisions. For SigV4 also set `PROFILER_REMOTE_AUTH_MODE=sigv4`, `PROFILER_REMOTE_AUTH_REGION`, and `AWS_CONFIG_FILE` to a profile with a refreshable credential process available to workers.

```bash
cd /workspace/nkirl/perf/grpo
./prepare_inputs.sh
./run_profiled.sh --recipe recipes/nkirl_16k.yaml --runtime runtime/trn2_8node.yaml
./evaluate.sh --run-dir "$RUN_DIR"
```

For Qwen3-32B, supply `train_hermes.parquet` and `val_hermes.parquet`. For Qwen3.8-27B, pass `--model Qwen3.8-27B` to preparation and launch, and supply `train.parquet` and `val.parquet`. The 27B runtime selects TP4 × FSDP16 and Qwen3-Coder tool calls. Use `run_ray.sh` directly for training without the benchmark instrumentation. See [profiling and standalone rollout measurements](PROFILING.md).

The launch validates profiler connectivity, forwards tool and reward settings to Ray workers, and writes metrics, generated kernels and profiler traces under the shared run directory. Evaluation summarizes the step breakdown.
