# RL examples refactor plan

Base the migration on `ccbb8cf` in the `refactor/workload-layout` worktree. Organize examples by application, then by what the experiment measures. Each experiment owns its launch scripts. Reuse dataset preparation, scoring, and platform dependencies where the implementation is shared.

## Target layout

```text
docker/
  Dockerfile.trn2
  Dockerfile.gpu
  dev.sh
single_turn/
  datasets/gsm8k/                 # Parquet conversion, fixed splits, prompts and scoring
  acc/grpo/                       # GSM8K 4K accuracy baselines
    README.md
    prepare_env.sh
    prepare_inputs.sh
    run_local.sh
    run_slurm.sh
    evaluate.sh
    recipes/gsm8k_4k.yaml
    runtime/gpu_1node.yaml
    runtime/gpu_2node.yaml
  perf/grpo/                      # GSM8K end-to-end RL timing
    recipes/gsm8k_2k.yaml
    runtime/trn2_1node.yaml
  perf/training/                  # TorchTitan training on the bundled C4 sample
  perf/rollout/                   # Reserved for a dedicated generation benchmark
  smoke/grpo/                     # Short Qwen3-0.6B and Qwen3.8-27B runs
memagent/
  shared/                         # HotpotQA dataset adapter and agent task definition
  deps/install.sh                 # Pinned uni-agent install
  acc/grpo/
nkirl/
  shared/                         # Kernel tool, reward, profiler client and trace analysis
  perf/grpo/
```

The accuracy directory shows the full file convention. Each experiment implements the launch modes it supports. NKIRL also needs a `run_ray.sh` entry point for its existing cluster. Reserve `single_turn/perf/rollout/` in the application README until there is a generation benchmark to put there. That benchmark can accept GSM8K questions or C4 text prefixes. The existing C4 training sweep continues to use TorchTitan’s packed-text loader.

## Run and config conventions

| File in an experiment | Responsibility |
| --- | --- |
| `prepare_env.sh` | Build or select the platform image. Apply any application and experiment dependencies. |
| `prepare_inputs.sh` | Prepare the selected model and dataset in reusable storage, or validate externally supplied inputs. |
| `run_local.sh` / `run_slurm.sh` | Resolve this experiment’s config, check resources on the allocated host, launch the task and propagate its exit status. The Slurm script owns allocation and worker startup for this experiment. |
| `evaluate.sh` | Read a completed run directory. For accuracy runs, score the checkpoint or summarize the experiment’s built-in validation. For timing runs, extract the measured steps. |
| `recipes/*.yaml` | Define the dataset and ordering, token limits, batch and sampling settings, and training or measurement protocol. |
| `runtime/*.yaml` | Define the platform, node count, actor and rollout placement, framework engines, parallelism, and transport. |

For verl experiments, compose the existing Hydra defaults with the selected recipe, runtime, and explicit user overrides, in that order. Resolve the model to its pinned revision. Save the effective configuration, input revisions and image ID alongside the logs so evaluation uses the settings of that run. Keep model-dependent settings explicit, including the 27B GPU rollout token mask. The standalone C4 benchmark keeps its TorchTitan entry point and sweep arguments.

### Proposed command sequence

Run the four-step Trn2 performance benchmark from its own directory. The output path below uses the existing ignored storage directory at the repository root.

```bash
cd single_turn/perf/grpo
recipe=recipes/gsm8k_2k.yaml
runtime=runtime/trn2_1node.yaml
model=Qwen3-8B
storage="$(git rev-parse --show-toplevel)/.docker-data"
mkdir -p "$storage/runs"
out=$(mktemp -d "$storage/runs/gsm8k-grpo-XXXXXX")

./prepare_env.sh --runtime "$runtime"
./prepare_inputs.sh --recipe "$recipe" --model "$model" --runtime "$runtime"
./run_local.sh --recipe "$recipe" --model "$model" --runtime "$runtime" --run-dir "$out"
./evaluate.sh --run-dir "$out"
```

For GPU accuracy, use the scripts in `single_turn/acc/grpo/`. Prepare `recipes/gsm8k_4k.yaml` with Qwen3-8B and `runtime/gpu_1node.yaml` for a local run. For Qwen3.8-27B, prepare the same recipe with `runtime/gpu_2node.yaml`, then call `./run_slurm.sh` with those selections, a shared `--run-dir`, and `--wait`. Both use that directory’s `evaluate.sh` to score the base and trained checkpoints on the same held-out prompts.

The shared image build commands run from the repository root.

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.trn2 -t "$USER-rl:trn2" .
docker build -f docker/Dockerfile.gpu -t "$USER-rl:gpu" .
```

## Implementation sequence

1. **Relocate the two platform builds.** Move the root `Dockerfile` to `docker/Dockerfile.trn2` and `gpu_baseline/common/Dockerfile` to `docker/Dockerfile.gpu`. Build both with the repository root as context. Rename the GPU Dockerfile-specific ignore file to `docker/Dockerfile.gpu.dockerignore`, update the Trn2 build context rules, and fix all build instructions and callers. Preserve package and source pins, the Trn2 `base` target, CUDA adapter installation, and the editable-source workflow in `docker/dev.sh`. Build both images and run their package checks before moving examples.
2. **Move the GSM8K preparation code and migrate the Trn2 timing benchmark first.** Move the existing converters and shared GSM8K logic to `single_turn/datasets/gsm8k/`. Move `benchmarks/rl/` to `single_turn/perf/grpo/`, fixing host root discovery, container paths, and references to the old GSM8K entry point. Extract the 2K recipe and Trn2 runtime from the current config and shell overrides. Preserve the NIXL transport check, CP1 default, CP2 verification option, and timing extraction. Compare resolved trainer settings and run the timing parser on the same saved log before and after the move.
3. **Migrate single-turn accuracy and smoke runs.** Move both `gpu_baseline/` model examples under `single_turn/acc/grpo/`. Share one 4K recipe and retain the one-node local and two-node Slurm launchers, checkpoint export, thinking modes and frozen-prompt evaluation. Move the short Trn2 examples from `gsm8k/` and `qwen3_8/` under `single_turn/smoke/grpo/`, preserving their distinct model settings, device counts and verify options. Keep the documented longer 0.6B validation run accessible. As each example moves, update the image’s bundled scripts and configs, standalone invocation and development mounts together.
4. **Migrate C4, MemAgent and NKIRL.** Move `benchmarks/training/` to `single_turn/perf/training/`, including its dry-run layout sweep and pinned runtime setup. Treat that setup as an experiment dependency. Move MemAgent’s launcher and config to `memagent/acc/grpo/` and share its HotpotQA code at application level. Move NKIRL’s launcher and config to `nkirl/perf/grpo/`. Preserve its supplied Hermes Parquet inputs, profiler connection, shared run storage, worker environment and ability to join an existing eight-node Ray cluster. Update imports and dotted paths used by remote workers.
5. **Finish image packaging and documentation.** Use the platform Dockerfiles to build the common base layers and package the selected application with its scripts. Allow an optional application dependency install followed by an optional experiment-specific install on top of the cached base. Exercise this with MemAgent’s uni-agent pin and the C4 training setup. Retire the superseded example Dockerfiles once their replacement builds work. Update the root index, Docker guide, experiment READMEs and links to historical results. Check executable paths, Docker build contexts, Hydra search paths, mount paths and Slurm job paths from a fresh checkout.

## Acceptance checks

| Experiment | Evidence to collect during implementation |
| --- | --- |
| Trn2 GSM8K performance | Four GRPO steps complete with the 1,024 + 1,024 token recipe. The report marks step 1 as warmup, measures steps 2–4, and labels the rollout-time estimate. |
| GPU GSM8K accuracy | Both launch modes resolve the same 512 + 3,584 token recipe and fixed data order. Check one local and one two-node job, their exported checkpoints, and the evaluator’s strict and lenient scores over 1,319 held-out prompts. |
| Trn2 GSM8K smoke | Confirm the 0.6B two-step path and the 27B three-step path load the intended models, complete updates, and synchronize weights. |
| C4 training | Compare the old and new dry-run layouts. Run one representative layout and check the measured-step count and tokens/s report. |
| MemAgent | Run the existing short HotpotQA path, check multi-turn episode logs, and exercise the configuration that emits validation rewards. |
| NKIRL | Check tool and reward imports on a Ray worker, attach to the existing-cluster launch mode, and verify profiler traces and run metrics land on shared storage. |

Record which hardware checks ran and the exact configuration used. Keep raw benchmark logs and timing outputs in run storage. Link to their location when reporting migration results.
