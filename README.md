# RL examples on AWS Trainium2 and GPU

Choose an experiment, enter its directory, and use its preparation, launch and evaluation scripts. Every Trn2 image uses [Dockerfile.trn2](docker/Dockerfile.trn2). CUDA baselines use [Dockerfile.gpu](docker/Dockerfile.gpu). Trn2 builds also read the sibling checkouts `../vllm-neuron`, `../torchtitan-neuron` and `../upstream-to-verl-hardware-plugin`. Each can be a linked Git worktree. [Source setup and path overrides](docker/README.md#2-select-the-source-checkouts)

## Start a development container

From the repository root on a Trainium2 host, start the Compose service and open a shell.

```bash
mkdir -p "${VERL_DEV_STORAGE:-.docker-data}"/{data,cache,runs}
docker compose up -d --build trn2
docker compose exec trn2 bash
```

Compose mounts the three sibling checkouts into the container so source edits are immediately visible. If you use Git inside a linked worktree, configure its metadata mounts before starting the service. [Worktree setup](docker/README.md#4-develop-in-the-container)

## Examples

| Application | Experiment | Supported launch |
| --- | --- | --- |
| Single-turn | [GSM8K GRPO smoke](single_turn/smoke/grpo/README.md) | Qwen3-0.6B or Qwen3.8-27B on one Trn2 |
| Single-turn | [GSM8K GRPO performance](single_turn/perf/grpo/README.md) | Qwen3-8B on one Trn2 |
| Single-turn | [GSM8K GRPO accuracy](single_turn/acc/grpo/README.md) | Qwen3-8B on one 8×H100 host or Qwen3.8-27B on two under Slurm |
| Single-turn | [C4 text training performance](single_turn/perf/training/README.md) | Qwen3.8-27B on one Trn2 |
| Single-turn | [GSM8K staleness study](single_turn/acc/grpo/STALENESS.md) | Qwen3-8B on one Trn2, with a one-node GPU reference |
| MemAgent | [HotpotQA multi-turn GRPO](memagent/acc/grpo/README.md) | Qwen3-8B on one Trn2 |
| NKIRL | [Kernel-generation GRPO performance](nkirl/perf/grpo/README.md) | Qwen3-32B or Qwen3.8-27B on an existing eight-node Trn2 Ray cluster |
| SWE-rebench | [Agentic software-engineering GRPO performance](swe_rebench/perf/grpo/README.md) | Qwen3-32B on two Trn2 nodes or Qwen3.8-27B on three, over ssh or Slurm |

## Running an experiment

From the repository root, run the small GSM8K example on a Trn2 host:

```bash
cd single_turn/smoke/grpo
./prepare_env.sh
./prepare_inputs.sh
out="${WORK_PATH:-$(git rev-parse --show-toplevel)/.docker-data}/runs/gsm8k-smoke-$(date -u +%Y%m%dT%H%M%S)"
./run_local.sh --run-dir "$out"
./evaluate.sh --run-dir "$out"
```

The preparation scripts build the image and stage inputs once. Experiment launchers use one-off Compose services. Every Trainium job has access to all 16 devices on the host through the shared Trn2 configuration. Set `IMAGE` to select an image tag and `WORK_PATH` to choose persistent storage (default `.docker-data/` at the repository root). Set `MODEL_PATH` and `DATA_PATH` to reuse existing inputs. Use a shared absolute storage path for multi-node jobs.

An experiment’s `recipes/` directory holds dataset, sampling, and measurement settings. Its `runtime/` directory holds the framework and hardware layout. Launchers accept `--recipe`, `--runtime`, `--model`, and `--run-dir`. For verl experiments, append Hydra overrides after those options. The run directory holds the logs, Hydra config, and input and image metadata. The C4 sweep writes a resolved config for each layout.

Application dependencies go in `<application>/deps/install.sh`. Experiment-specific dependencies go in `<application>/<purpose>/<experiment>/deps/install.sh`. The platform Dockerfiles run these in order when building an experiment image. For host requirements and editable development containers, see the [Docker guide](docker/README.md).
