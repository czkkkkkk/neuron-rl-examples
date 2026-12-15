# NKIRL benchmark

This tool runs the [NKIRL recipe](README.md) as a benchmark. It reports where each training step spends its time and how well training and rollout use the hardware. With NRT profiles turned on, it also reports what each compiled graph does on the device. An NRT profile is a Neuron Runtime profile.

The tool adds no code to the recipe. A `sitecustomize` hook times the rollout and reward calls, a Ray actor on each node samples `neuron-monitor`, and an analyzer joins these samples with verl's step metrics.

**Do not upload performance data to GitHub.** Keep run directories, reports and profiles local, including when you open issues or pull requests.

## Run

Use `run_profiled.sh` in place of `run_ray.sh`. It takes the same environment and Hydra overrides. Call it in the head node's container, on a Ray cluster that is already up:

```bash
RAY_ADDRESS=<head ip>:<port> RUN_DIR=<shared run directory> MODEL_DIR=... DATA_DIR=... \
    PROFILER_REMOTE_URL=... bash /workspace/nkirl/perf/grpo/run_profiled.sh [hydra overrides...]
```

At the end, `run_profiled.sh` writes `report.md` and `report.json` in `RUN_DIR`. To make the report again, for example during a run or with other peak values, run the analyzer:

```bash
PYTHONPATH=/workspace/nkirl/perf/grpo python3 -m nkirl_bench.analyze "$RUN_DIR" [--skip-steps 1]
```

`run_profiled.sh` writes these files in `RUN_DIR`:

| Path | Contents | Written by |
| --- | --- | --- |
| `calls/` | One line for each rollout generate call, profiler batch and profiler kernel request | `nkirl_bench/call_trace.py` |
| `telemetry/neuron_monitor_<host>.jsonl` | NeuronCore utilization, effective FLOPS and device memory of each core, every 10 s (`MONITOR_PERIOD`) | `nkirl_bench/telemetry.py` |
| `telemetry/host_<host>.txt` | Host memory, every 30 s | `nkirl_bench/telemetry.py` |
| `telemetry/metrics_stamps.txt` | The wall-clock time of each verl metrics line, so that each step's phases can be put on the clock | `run_profiled.sh` |
| `bench/model_config.json` | The model config, for the FLOP and byte counts | `run_profiled.sh` |
| `bench/profile/` | NRT profiles and their summary, when profiling is on | verl, the plugin and `nkirl_bench/neuron_profile.py` |
| `report.md`, `report.json` | The report | `nkirl_bench/analyze.py` |

The telemetry keeps about 1.2 KB per sample. Add `--raw` to the telemetry command in `run_profiled.sh` to keep the full `neuron-monitor` reports. A full report is about 2 MB per sample on 64 cores.

## Report

The report has these sections. The steady-state means leave out the warm-up steps (`--skip-steps`, default 1) and the profiled steps (`global_profiler.steps`).

| Section | What it shows |
| --- | --- |
| Summary | Step time, OTPS, rollout MFU and MBU, actor tokens per second and MFU |
| Per-step phase time | verl's `timing_s/*` for each phase: switch_wait, gen, reward, old_log_prob, update_actor, update_weights, switch_to_rollout and others |
| Rollout throughput | OTPS, running sequences, and estimated MFU and MBU for each step |
| Actor throughput | Tokens per second and MFU of the old-log-prob forward and of the update |
| Rollout timeline and bubbles | Busy share of each replica, straggler tail, and fleet idle time |
| Profiler requests | Latency, queue time and errors of the kernel profiler requests of the reward and of the tool calls |
| NeuronCore utilization by node and phase | `neuron-monitor` utilization and effective TFLOPS of each node in each phase. The actor and rollout nodes run at the same time, so read the trainer phases on the actor nodes. |
| Host memory | Host memory of each node |
| NRT profiles | Engine use, MFU and MBU of each profiled session (see [NRT profiles](#nrt-profiles)) |

### Metrics

| Metric | Definition |
| --- | --- |
| OTPS (total) | Generated tokens of the step's rollout window divided by its wall time. Prompt and tool tokens do not count. |
| OTPS per replica (busy) | Generated tokens of one replica divided by the time that replica has at least one call in flight |
| OTPS per request | Generated tokens of one call divided by its time on the server |
| Running sequences | Mean number of calls in flight on one replica while it is busy, at most `max_num_seqs`. When vLLM-Neuron caps the concurrency by the KV cache, the limit is that cap, which the replicas log ("Effective concurrency will be capped at N") and the analyzer reads from `train.log` or `rollout.log`. Calls above the limit wait in the server. |
| Rollout MFU (estimate) | (Prefill FLOPs + decode FLOPs) / (busy time × peak FLOP/s of the replica's cores) |
| Rollout MBU (estimate) | Decode bytes / (busy time × peak HBM bandwidth of the replica's cores). Each decode step reads every weight once, the KV cache of each running sequence, and the linear-attention state of each running sequence (read and written). Decode steps = output tokens / running sequences. |
| Actor tokens per second | The real sequence lengths of the step, without padding, divided by the phase time |
| Actor MFU | Model FLOPs / (phase time × peak FLOP/s of the actor's cores). The update counts 3 × the forward FLOPs. |
| Actor HFU | The same as MFU, but the update counts 4 × the forward FLOPs when full activation checkpointing recomputes the forward |
| Straggler tail | Gen wall time after 90% of the trajectories have finished. Only with a gen window. |
| Fleet idle | Time in the rollout window when no replica has a call in flight, because every live trajectory waits on a tool |

The rollout window of a step depends on the trainer mode:

- `sync` (and the legacy trainer) with `parameter_sync_step` 1: the gen phase. The trainer waits there for the generation of the step. The analyzer takes the calls that start in it.
- Other modes, for example `separate_async`: the time since the previous step's metrics line. The rollout replicas generate all the time, and gen is only the wait for the replay buffer. The analyzer takes the calls that end in the window. The actor metrics then use the mean sequence length from verl's metrics, because the trajectories that end in a step are not the ones that it trains on.

With `parameter_sync_step` N > 1, verl adds up the time of the N repeats of gen to update_actor. The analyzer places the repeats one after the other with equal shares, so the phase windows for `neuron-monitor` are estimates.

The FLOP and byte counts come from `nkirl_bench/model_cost.py`. It reads the model config. It counts the matmul weights (with the LM head), causal full attention and the recurrent form of Gated DeltaNet linear attention. The module docstring gives the formulas. The rollout MFU and MBU are estimates from these counts and the call times. Use the NRT profiles for measured values of one graph.

### Peak values

MFU and MBU use these values per chip (`nkirl_bench/hardware.py`). Select the chip with `--chip`, or set other values with `--bf16-tflops` and `--hbm-tb-per-s`.

| Chip | Dense BF16 TFLOPS | HBM TB/s | HBM GiB | Logical cores per chip | Source |
| --- | --- | --- | --- | --- | --- |
| `trn2` | 667 | 2.9 | 96 | 4 (at `NEURON_LOGICAL_NC_CONFIG=2`) | [AWS Trainium2 architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trainium2.html) |
| `h200` | 989 | 4.8 | 141 | 1 | NVIDIA H200 datasheet |
| `h100` | 989 | 3.35 | 80 | 1 | NVIDIA H100 SXM datasheet |

verl counts each logical NeuronCore as one device. The analyzer reads the number of actor cores, rollout cores and the rollout TP size from the run's Hydra config. Override them with `--actor-cores`, `--rollout-cores` and `--rollout-tp`.

## NRT profiles

Set `NKIRL_BENCH_PROFILE_STEPS` to capture NRT profiles of some training steps. `run_profiled.sh` then adds verl's `global_profiler` overrides, with the plugin's `neuron` contents, and summarizes the sessions with `neuron-explorer` at the end of the run.

| Variable | Default | Meaning |
| --- | --- | --- |
| `NKIRL_BENCH_PROFILE_STEPS` | empty (no profile) | Training steps to profile, for example `2` or `2,3` |
| `NKIRL_BENCH_PROFILE_ROLES` | `actor,rollout` | The roles to profile: `actor`, `rollout` or both |
| `NKIRL_BENCH_PROFILE_RANKS` | `0` | The profiled ranks of each role |
| `NKIRL_BENCH_PROFILE_DEVICE` | `0` | `1` also captures the device profile, the hardware instructions of each graph. It reserves about 5 GB of device memory on each profiled core. |
| `NKIRL_BENCH_PROFILE_MINI_BATCHES` | `1` | Update mini-batches in the actor profile. Set it to an empty value to profile the whole update. |
| `NKIRL_BENCH_PROFILE_DECODE_STEPS` | `32:96` | The rollout engine steps of each rollout profile, as `start:end` |
| `NEURON_PROFILE_CAPTURE_NC` | `0,1` | The captured physical cores of each profiled process. Each process sees its own logical core as core 0. |

Each profiled process writes one session for each profiled phase:

- Actor: `bench/profile/neuron/<role>_step<k>_rank<r>/`, for example the old-log-prob forward and the update.
- Rollout: `bench/profile/agent_loop_rollout_replica_<r>/`.

The verl torch traces (`*.json.gz`) are next to them.

Start with the system profile. It shows when each graph runs on the device, the collectives and the host work between them. Add the device profile for one step and one rank when you need the engine use of each graph. A device profile file can be about 1 GB per core.

### Summarize the profiles

`nkirl_bench/neuron_profile.py` runs `neuron-explorer view --output-format summary-json` once for each session and keeps the result in `<session>/summary.json`. It writes `profile_summary.md` and `profile_summary.json` in the profile root. The main report includes the session table.

```bash
PYTHONPATH=/workspace/nkirl/perf/grpo python3 -m nkirl_bench.neuron_profile "$RUN_DIR/bench/profile" [--perfetto] [--top 30]
```

| Column | Meaning |
| --- | --- |
| device ms | Device time of the graph |
| tensor, vector, scalar, gpsimd | Percent of the device time that each compute engine is active |
| dma | Percent of the device time that DMA is active |
| collectives | Percent of the device time in collective operations |
| busiest | The engine with the highest active percent. It is the first place to look for the bottleneck of the graph. |
| MFU, MBU | `neuron-explorer`'s estimates for the graph |
| HBM GB/s | HBM bytes read and written divided by the device time |
| spill GB | Bytes that the graph spills from on-chip memory to HBM and reloads |

A device profile covers only the first part of a call, because its trace buffer fills after about 2 s of device time, and it merges all the graphs of that part. So the tool also exports the system trace events of each session to `<session>/system_tables/` and adds a device timeline to the report:

| Column | Meaning |
| --- | --- |
| window ms | The traced time. The system trace buffer also limits it, so it can be shorter than the profiled call. |
| executions, graphs | Graph executions on the device and the number of different graphs |
| device busy ms, busy % | Time with a graph running on the device |
| mean execution µs | Mean device time of one execution |
| device→host copies, copy ms, copy GB | Tensor copies from the device to the host |

The time with no graph running is host time: graph launch, synchronization and other host work. Below it, a table lists each graph with its executions, device time and share. The graph is the NEFF hash; the NEFF is `neffs/<hash>.neff` for a vLLM profile. If a graph runs a fixed number of times in each step (for example once per layer), the run counts show it. Use `--no-timeline` to skip this part.

`--perfetto` also writes `<session>/trace.pftrace`. Open it at [ui.perfetto.dev](https://ui.perfetto.dev). To open a session in the Neuron Explorer UI, run `neuron-explorer view -d <session>`.

`neuron-explorer` needs the NEFFs of the profiled graphs. The runtime copies them into the session from `TORCH_NEURONX_NEFF_CACHE_DIR`. If the cache is somewhere else, set `NEURON_PROFILE_NEFF_CACHE_DIR`. vLLM-Neuron keeps the NEFFs in one `neffs/` directory for all sessions. `neuron-explorer view -d` reads every session under its directory, so the tool gives it `.views/<session>/`: links to one session and to `neffs/`.

## Rollout benchmark

`run_rollout.sh` runs the RL rollout alone, without the trainer. It uses the recipe's prompts (`data.train_files` under `DATA_DIR`), verl's agent loop, the `profile_kernel` tool and the reward. It starts only the standalone rollout replicas of `actor_rollout_ref.rollout`, so it needs only the rollout nodes, and the replicas serve the weights in `MODEL_DIR`. Call it where you would call `run_ray.sh`, with the same environment, options and overrides, and set `actor_rollout_ref.rollout.nnodes` to the nodes of the Ray cluster:

```bash
RAY_ADDRESS=<head ip>:<port> RUN_DIR=<shared run directory> MODEL_DIR=... DATA_DIR=... PROFILER_REMOTE_URL=... \
    NKIRL_BENCH_PROMPTS=8 bash /workspace/nkirl/perf/grpo/run_rollout.sh --model Qwen3.8-27B \
    actor_rollout_ref.rollout.nnodes=1 [hydra overrides...]
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `NKIRL_BENCH_PROMPTS` | `data.train_batch_size` | Prompts to send, from the start of `data.train_files` in the dataloader's order. Each prompt is one group of `rollout.n` trajectories, as in training. |
| `NKIRL_BENCH_INFLIGHT` | all prompts | Prompt groups that run at the same time. A new group starts when one ends. With all groups at once, the run is one gen phase of the sync trainer. With fewer, it is closer to the separate_async trainer, which sends prompts while other trajectories run. |
| `NKIRL_BENCH_REWARD` | `1` | `0` skips the reward. The reward sends profiler requests too. |

It writes these files in `RUN_DIR`:

| Path | Contents |
| --- | --- |
| `rollout.md` | Wall time, output tokens per second (OTPS), trajectories per hour, the straggler tail, the mean score, per-trajectory distributions, and the replicas' busy share, running sequences and estimated MFU and MBU |
| `rollout.json` | Every number, and one row per trajectory: prompt, response and generated tokens, turns, generate, tool and reward time, preemptions, score and the reward's extra fields |
| `rollout.log` | The driver log |
| `calls/`, `telemetry/` | The call trace and the telemetry, as for `run_profiled.sh` |

OTPS here counts the generated tokens of all trajectories, divided by the wall time from the first prompt to the end of the last trajectory. Tool output tokens do not count.

## Rollout engine benchmark

The full run and `run_rollout.sh` measure the real RL workload: real prompt and output lengths, multi-turn tool calls, and the rollout's real concurrency. Use them for RL performance numbers.

`rollout_bench.py` measures one rollout replica alone, with a synthetic workload: random prompts at fixed lengths and batch sizes, with no tool calls. Use it to isolate the rollout engine, for example to see how prefill and decode scale with the input length and the batch size, or to compare engine changes. Its numbers are not the RL rollout performance. It builds the replica from the recipe's own Hydra config, so it uses the same layout and engine settings as the RL run. Pass the same overrides as the run. Run it in the container on an idle node, with `PYTHONPATH=/workspace/nkirl/perf/grpo`.

```bash
python -m nkirl_bench.rollout_bench --config-dir /workspace/nkirl/perf/grpo --config-name config \
    --input-lens 1024,8192 --batches 1,8 --output-len 256 --cores 0-7 --out "$OUT/rollout_bench.json" runtime=trn2_8node_27b [hydra overrides...]
```

The tool runs one replica (`tensor_model_parallel_size` cores) as an offline `vllm.LLM`, with the plugin's rollout environment and engine settings. `--load-format dummy` skips the weights; the times do not change, but the generated text is noise. For each input length and batch size it times a 1-token call and an `--output-len` call with `ignore_eos`:

| Field | Meaning |
| --- | --- |
| `ttft_s` | Time to first token of the batch: the prefill of all requests and one sampling step |
| `tpot_ms` | Time per output token of each request: (full call − 1-token call) / (output length − 1) |
| `decode_otps` | Output tokens per second of the batch during decode: batch / TPOT |
| `end_to_end_otps` | Output tokens / time of the full call, with the prefill |
| `prefill_mfu`, `decode_mfu`, `decode_mbu` | MFU and MBU against the peak of the replica's cores, from `model_cost.py` |

`--profile neuron` or `--profile neuron_device` profiles one extra call for the smallest and for the largest batch. Each call is mostly decode: `--profile-input-len` tokens (default 128) and `--profile-output-len` output tokens (default 64). Compare the two device timelines to see what grows with the batch size. A device trace buffer fills in about 2 s of device time, so a long prefill would hide the decode steps. The sessions go to `<out>_profile/`; summarize them with `nkirl_bench.neuron_profile`.

## Limits

- The rollout MFU and MBU are model-based estimates. They do not include padding, recompute or idle time inside a busy replica.
- The actor metrics use the phase time of the whole actor. They include time that the actor waits, for example for weight offload.
- `neuron-monitor` samples every 10 s. Phases shorter than about 30 s get few samples.
- Profiling slows the profiled step. Do not use a profiled step for step-time numbers.
- verl does not log the time of `dump_rollout_generations`. With `trainer.rollout_data_dir` set, the phase windows of each step are placed later than the real phases by the dump time.
