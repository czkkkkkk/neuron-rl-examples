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

## Input data

This repository does not include a dataset. Put the Parquet files in your own directory and set `DATA_DIR` to it. Each row is one kernel optimization problem. The recipes read the same columns from the Qwen3-32B and the Qwen3.8-27B files.

| Column | Required | Contents |
| --- | --- | --- |
| `prompt` | yes | The chat messages, a list of `{role, content}`: usually a system message and a user message with the kernel to optimize. verl adds the `profile_kernel` tool schema from the recipe's tool config. |
| `data_source` | yes | A string. Validation metrics are grouped by it. |
| `agent_name` | yes | `tool_agent`. Without it, verl runs its default single-turn agent loop and the model cannot call the tool. |
| `reward_model.ground_truth` | yes | A string, for example the problem ID. verl passes it to the reward. |
| `extra_info.seed_kernel` | yes | The complete kernel file, imports included, with one `def kernel(...)`. The model's kernel replaces that function, or everything after a `# ===== GENERATED NKI KERNEL =====` line. |
| `extra_info.initial_code` | yes | Python that defines the reference `forward(...)` and `get_inputs(**config)`, which builds the inputs for one test shape. |
| `extra_info.tools_kwargs.profile_kernel.create_kwargs.extra_info` | yes | The profiling context of the tool: at least `seed_kernel` and `initial_code`, plus any of the optional fields below. If it is missing, every tool call returns "the profiling context is missing". |
| `extra_info.benchmark_code` | no | The Python that the profiler runs around the kernel. Without it, the profiler uses `initial_code`. |
| `extra_info.test_configs` | no | A JSON string with a list of `{config_idx, config, baseline_p50_s, baseline_on_device_s}`. `config` holds the keyword arguments of `get_inputs`, and `TEST_CONFIG_MODE` selects the entry. `baseline_on_device_s` is the reward's baseline for that shape, in seconds. Without this field, `get_inputs()` gets no arguments. |
| `extra_info.initial_kernel_total_time` | no | The latency of the seed kernel in seconds. The tool uses it as the baseline for the speedup. When a baseline is missing (this field for the tool, `baseline_on_device_s` for the reward), the seed kernel is profiled once and the result is cached. |
| `extra_info.kernel_name` | no | The cache key for that measured baseline, and the name in logs. |
| `extra_info.split` | no | `train` or `val`. The reward keeps `val` rows out of the kernel replay buffer. The default is `train`. |
| `extra_info.need_tools_kwargs` | no | `true` makes verl log a warning when `tools_kwargs` is empty. |
| `extra_info.difficulty`, `num_ops`, `op_categories`, `nki_source` | no | Metadata for diagnostics. The reward groups its pass@k metrics by `difficulty`. |

An example row, with placeholder values:

```json
{
  "data_source": "my_kernels",
  "agent_name": "tool_agent",
  "prompt": [
    {"role": "system", "content": "You optimize NKI kernels. Call profile_kernel to measure a kernel."},
    {"role": "user", "content": "Optimize this kernel:\n@nki.jit\ndef kernel(x):\n    ..."}
  ],
  "reward_model": {"style": "rule", "ground_truth": "my_kernel_0001"},
  "extra_info": {
    "kernel_name": "my_kernel_0001",
    "split": "train",
    "seed_kernel": "import nki\nimport nki.language as nl\n\n@nki.jit\ndef kernel(x):\n    ...",
    "initial_code": "import torch\n\ndef forward(x):\n    ...\n\ndef get_inputs(**config):\n    ...",
    "benchmark_code": "<the same as initial_code>",
    "test_configs": "[{\"config_idx\": 0, \"config\": {\"batch_size\": 8}, \"baseline_on_device_s\": 0.0001}]",
    "initial_kernel_total_time": 0.0001,
    "need_tools_kwargs": true,
    "tools_kwargs": {
      "profile_kernel": {
        "create_kwargs": {
          "extra_info": {"kernel_name": "...", "seed_kernel": "...", "initial_code": "...", "benchmark_code": "...", "test_configs": "...", "initial_kernel_total_time": 0.0001}
        }
      }
    }
  }
}
```
