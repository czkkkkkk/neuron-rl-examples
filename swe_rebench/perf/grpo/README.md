# SWE-rebench GRPO performance on Trainium2

Runs a fixed [SWE-rebench](https://huggingface.co/datasets/nebius/SWE-rebench) GRPO workload on `trn2.48xlarge`
nodes and reports where the time goes: startup, rollout (LLM, tools, sandbox setup, reward, straggler tail),
training (old log-probabilities, actor update), weight sync and the whole step. A rollout-only mode measures the
inference side alone.

| `--model` | Recipe (default) | Context | Turns | Tokens per turn | Episodes per step | Runtime: actor | Runtime: rollout |
|---|---|---|---|---|---|---|---|
| `Qwen3-32B`, thinking off | [`swe_rebench_16k`](recipes/swe_rebench_16k.yaml) | 16,384 | 16 | 8,192 | 16 prompts × 4 | [`trn2_qwen3_32b`](runtime/trn2_qwen3_32b.yaml): 1 node, TP8 × FSDP8 (`tp8_fsdp8` core order), sequence parallel, optimizer offload | 1 node, 8 × TP8 replicas, 8 sequences each |
| `Qwen3.8-27B` (text) | [`swe_rebench_64k`](recipes/swe_rebench_64k.yaml) | 65,536 | 40 | 8,192 | 16 prompts × 4 | [`trn2_qwen38_27b`](runtime/trn2_qwen38_27b.yaml): 1 node, TP4 × CP16 (`tp4_cp16` core order), optimizer offload, rungs 16K/32K | 2 nodes, 16 × TP8 replicas, 4 sequences each |

These are the defaults for all three modes. 64K / 40 turns is Nebius's first RL stage on SWE-rebench. Two
long-context recipes are kept for rollout-only measurements (`--recipe`), since their actor update does not fit
one trn2 node with this stack:

| Rollout-only recipe | Model | Context | Turns | Training limit |
|---|---|---|---|---|
| [`swe_rebench_32k`](recipes/swe_rebench_32k.yaml) | Qwen3-32B | 32,768 | 16 | The actor update runs out of device memory with TP4 (CP1, CP2) and with TP8 × FSDP8; TP4 × CP4 fails NeuronCore initialization |
| [`swe_rebench_128k`](recipes/swe_rebench_128k.yaml) | Qwen3.8-27B | 131,072 | 80 | The actor update runs out of device memory with TP4 × CP16 and optimizer offload. Each replica admits ~2 sequences, ~16 per node |

A recipe sets the workload (turns, context frame, batch, steps, timeouts) and a runtime sets the model's layouts
and rollout servers; [config.yaml](config.yaml) holds the shared verl settings. Each model's numbers stand alone:
the two models run different workloads.

- **Agent.** uni-agent v0.1.1 ReAct with shell, editor and submit tools. Each episode gets its own Docker sandbox
  built from the instance's SWE-rebench image. The reward is the instance's tests, run in that sandbox.
- **System prompt.** Every prompt starts with the fixed instruction in
  [system_prompt.txt](system_prompt.txt). Without it, Qwen3-32B answers the issue in prose and
  the episode ends after one turn.
- **Thinking off for Qwen3-32B.** uni-agent's RL gateway applies vLLM's tool parser to the raw response with no
  reasoning parser. With thinking on, `<think>` text reaches the hermes parser and breaks tool calls.

**Do not upload performance data to GitHub.** Keep run directories, CSVs and reports local, including when
opening issues or pull requests.

## Requirements

- Idle, exclusive trn2.48xlarge nodes with Neuron driver 2.32.6.0, EFA, Docker and the buildx plugin.
  A run removes leftover benchmark containers on its nodes before it starts.
- The nodes reach each other with `ssh` (or set `NODE_EXEC`, below) and share `WORK_PATH` at the same path.
- The nodes are in a private subnet whose security groups admit only the cluster. RL runs start Ray with host
  networking. The Ray dashboard and the rollout-only servers bind 127.0.0.1; reach them over an SSH tunnel.
- `docker` must work for your user; otherwise set `DOCKER="sudo -n docker"`.

## Build

From this directory, build the image from [Dockerfile.trn2](../../../docker/Dockerfile.trn2) and the sibling
checkouts (see the [Docker guide](../../../docker/README.md)). [deps/install.sh](../../deps/install.sh) adds
uni-agent, the SWE-rebench evaluator and a Docker CLI; [deps/install.sh](deps/install.sh) patches the plugin.

```bash
./prepare_env.sh    # tags ${USER}-rl:swe_rebench-perf-grpo-trn2; set IMAGE to choose another tag
```

Every node needs the image: build it on each, or `docker save` / `docker load` it through `WORK_PATH`. `run.sh`
uses `IMAGE` (default: the tag above).

## Prepare

`WORK_PATH` holds `data/`, `cache/` (compiled graphs) and `runs/`. Checkpoints are read from
`MODELS_PATH/<checkpoint>` (default `WORK_PATH/models`) or `--model-path`. Use untied checkpoints:
Qwen/Qwen3-32B and Qwen3.8-27B.

```bash
export WORK_PATH=/shared/swe-bench
./run.sh prepare --model Qwen3-32B --nodes node-a,node-b
./run.sh prepare --model Qwen3.8-27B --nodes node-a,node-b,node-c
```

`prepare` does three things:
1. Converts the `filtered` split with uni-agent's preprocessor. This is done once and needs network access to
   Hugging Face.
2. Writes `data/swe_rebench/<model>-<recipe>/{train.parquet,images.txt,manifest.json}`. These come from a seeded
   sample (seed 0) in a fixed training order, with the system prompt prepended and over-long prompts dropped.
3. Pulls every instance's sandbox image on each node.

## Run

```bash
# Rollout only: replicas + uni-agent at one or more concurrency levels per node
./run.sh rollout --model Qwen3-32B --nodes node-b [--levels 32,64] [--prefix-caching]
./run.sh rollout --model Qwen3.8-27B --recipe swe_rebench_128k --nodes node-b
# End to end: one actor node, then the rollout nodes
./run.sh rl --model Qwen3-32B --actor node-a --rollout node-b [--steps 3]
./run.sh rl --model Qwen3.8-27B --actor node-a --rollout node-b,node-c
```

Train only: replay an RL run's recorded trajectories (`agent_logs/step_*/session-*/trajectory.npz`) instead of
running agents. The actor trains on the same SWE-rebench lengths and rewards, and weight sync still runs every
step to the runtime's full rollout pool. A smaller pool changed Ray's placement of the actor and its NeuronCore
assignment failed.

```bash
./run.sh train --model Qwen3-32B --actor node-a --rollout node-b \
    --replay "$WORK_PATH/runs/<rl run>" [--steps 3]
```

- **Node transport.** `NODE_EXEC=ssh` (the default) reaches each node over ssh. `NODE_EXEC=local` runs on the
  current host for single-node runs. Any other value is used as a prefix, `$NODE_EXEC <host> bash -c ...`.
  [sbatch_example.sh](sbatch_example.sh) wraps `run.sh` in a Slurm allocation.
- **Hydra overrides.** Anything after `--` is passed to verl, for example
  `-- actor_rollout_ref.actor.torchtitan.context_parallel_size=8`.

## Outputs

Each run writes `WORK_PATH/runs/<mode>-<model>_<frame>-<time>-<n>/`, for example `rl-qwen38_27b_64k-...`:

| File | Contents |
|---|---|
| `report.md` | Per-step table, steady-state means, startup, decode step times, episode mix, host peaks |
| `timings.csv` (RL) | Per step: `total_s`, `rollout_s` (`rollout_method`: dispatch + gen, or step residual), `old_log_prob_s`, `update_actor_s`, `training_s`, `adv_s`, `weight_sync_s`, lengths, turns, score, grad norm, `train_tokens_per_s`, all `timing_s/*` in `timing_extra`. Step 1 is warmup |
| `episodes.csv` | Per episode: termination (finished, max_steps, token_limit, context_overflow), resolved, turns, tool calls, prompt and completion tokens, `signature` (per-turn token counts; equal signatures within a prompt group are identical samples, reported as `distinct_samples_ratio`), `wall_s`, `sandbox_setup_s`, `llm_s`, `tool_s`, `reward_s`, `other_s` |
| `startup.csv` (RL) | `containers_and_ray_s`, `trainer_init_s` (actor and rollout init, first weight sync), `time_to_first_step_s` |
| `rollout_metrics.json` | Rollout only: per level and node, Prometheus deltas summed over replicas (TTFT, ITL, prefill, queue, decode, tokens, prefix hits), occupancy and decode step time by running count. RL runs have no server-side metrics: verl's in-process vLLM server never runs vLLM's periodic stats logger, so use rollout-only mode for TTFT, ITL and decode step times |
| `host/<host>.csv` | Every 10 s: CPU busy %, memory, load, running sandboxes |
| `config.json`, `launch.json` | Image IDs, source revisions, nodes, model, recipe, runtime, overrides |
| `train.log`, `stamps.txt`, `agent_logs/`, `ray_logs/` (RL) | Raw logs; `stamps.txt` records when notable trainer lines appeared |
| `node<i>/` (rollout only) | Per-node replica logs, `rollout.json` and per-level metrics, driver logs and task logs |

**How episode time is attributed.** It comes from uni-agent's task-log timestamps at 1 s resolution:
- `llm_s` runs from each turn's start to the moment the model returns.
- `tool_s` runs from each action to its observation.
- `reward_s` is the evaluator's own timing.
- The `tail s` column in `report.md` is the time from the 90th-percentile episode end to the last episode end
  of a step or level.

## Notes

- **Image-build patches.** The image applies four small patches to pinned sources. The Python ones check for the
  exact code they replace and are idempotent; the `.patch` files go through `git apply`, which fails if the code
  differs.
  - [uni_agent_fork_fix.py](../../deps/uni_agent_fork_fix.py): fixes uni-agent v0.1.1's log dispatcher. It closed inherited file
    objects in each forked child (every sandbox `docker exec`). If the parent's log writer was mid-flush at that
    moment, the child deadlocked and the episode hung after a model reply.
  - [uni-agent-write-file.patch](../../deps/uni-agent-write-file.patch): backports uni-agent #305 and #325. Without
    them a large editor write fails with `Argument list too long`, which Qwen3.8 at 64K hits regularly.
  - [uni-agent-shell-exit.patch](../../deps/uni-agent-shell-exit.patch): if the model's `set -e` or `exit`
    ends the persistent shell, uni-agent waited out the command timeout and then failed the episode
    (`send_keys failed: no server running`). The patched shell tool starts a new shell and tells the model.
  - [deps/plugin_core_order.py](deps/plugin_core_order.py): adds a `tp4_cp16` actor core order to the plugin, so each CP group
    sits on one row of the chip torus. In rank order, the first backward all-to-all fails.
- **Episode timeout.** Each episode is bounded by `episode_timeout_s` (uni-agent's session timeout in RL mode, a
  level timeout in rollout mode), so one stuck sandbox cannot hold a step.
- **Replica seeds.** Rollout-only mode seeds each replica differently. With one shared seed, a prompt group's
  samples on different replicas can come out identical.
- **Qwen3.8 at 128K: KV admission.** The scheduler reserves `max_model_len` per sequence, so each TP8 replica
  admits about 2 concurrent sequences (KV cap 0.5), about 16 per rollout node. At 64K it admits 4.
- The first run of a recipe and runtime compiles its graphs into `WORK_PATH/cache`, which takes tens of minutes.
  Later runs load them; `startup.csv` shows the difference.
- Qwen3.8-27B uses 2,048-token prefill chunks, because 8,192-token chunks run out of device memory at long
  contexts.
- The actor pads every micro-batch to a `seq_buckets` rung or to `max_seq_len`. Qwen3-32B uses one frame: with 8
  data-parallel ranks they would pick different rungs and stall in each other's collectives while compiling.
  Qwen3.8-27B has one data-parallel shard, so its rungs (16K, 32K, 64K, 128K) are safe. `train_tokens_per_s` counts
  valid tokens, so padding shows up as lower throughput.
