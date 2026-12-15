# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Report where an NKIRL run spends its time, and how well it uses the hardware.

    python -m nkirl_bench.analyze <RUN_DIR> [--skip-steps 1] [--out <RUN_DIR>/report]

Inputs, all optional and all under RUN_DIR (``run.sh`` writes them):

* ``metrics.jsonl``: verl's file logger, one line per step (``timing_s/*``, ``agent_loop/*``, lengths).
* ``telemetry/metrics_stamps.txt``: ``<epoch> <line prefix>`` for each metrics line, the wall-clock
  time it appeared, so each step's phases can be placed on the clock.
* ``calls/*.jsonl`` (``profiler_trace/*.jsonl`` in older runs): one line per rollout generate call,
  profiler batch and profiler kernel request (``call_trace.py``).
* ``telemetry/neuron_monitor_<host>.jsonl`` and ``telemetry/host_<host>.txt`` (``telemetry.py``).
* ``.hydra/config.yaml`` (or ``outputs/*/*/.hydra/config.yaml``) and ``bench/model_config.json``: the run's layout and model.

Writes ``<out>.json`` (every number) and ``<out>.md`` (the tables). Steps up to ``--skip-steps`` count
as warm-up, and the steps in ``global_profiler.steps`` carry the profiler's overhead: they are reported,
but left out of the steady-state means.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
from collections import Counter, defaultdict
from typing import Any

from nkirl_bench import hardware, model_cost

# The phases of verl 0.9.1's v1 trainer step, in execution order. The step timer covers PREPARE, then
# parameter_sync_step repeats of SUB_STEP (their timers add up), then FINISH. AFTER runs after the step timer.
PREPARE = ["switch_wait", "switch_to_trainer"]
SUB_STEP = ["gen", "reward", "old_log_prob", "ref", "values", "adv", "update_critic", "update_actor"]
FINISH = ["save_checkpoint", "update_weights", "switch_to_rollout"]
AFTER = ["testing", "dump_rollout_generations"]
PHASES = PREPARE + SUB_STEP + FINISH + AFTER


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def _dist(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "min": min(values),
        "p50": _pct(values, 0.5),
        "p90": _pct(values, 0.9),
        "p99": _pct(values, 0.99),
        "max": max(values),
        "sum": sum(values),
    }


def _union(intervals: list[tuple[float, float]]) -> float:
    total, end = 0.0, None
    for a, b in sorted(iv for iv in intervals if iv[1] > iv[0]):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


# ----------------------------------------------------------------------------------------------- inputs


def load_steps(run_dir: str) -> list[dict[str, Any]]:
    steps = []
    path = os.path.join(run_dir, "metrics.jsonl")
    if os.path.exists(path):
        with open(path) as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # the last line of a running job can be partly written
                steps.append({"step": rec["step"], **rec["data"]})
    stamps: list[float] = []
    by_step: dict[int, float] = {}
    stamp_path = os.path.join(run_dir, "telemetry", "metrics_stamps.txt")
    if os.path.exists(stamp_path):
        with open(stamp_path) as handle:
            for line in handle:
                if not line.strip():
                    continue
                t = float(line.split()[0])
                stamps.append(t)
                m = re.search(r'"step":\s*(\d+)', line)
                if m:
                    by_step[int(m.group(1))] = t
    for i, step in enumerate(steps):
        if by_step:
            step["_t_end"] = by_step.get(step["step"])
        else:
            step["_t_end"] = stamps[i] if i < len(stamps) else None
    return steps


def phase_windows(steps: list[dict[str, Any]], sub_steps: int = 1, rollout_in_gen: bool = True) -> list[dict[str, Any]]:
    """Place the phases of each step on the clock, backward from the time its metrics were logged.

    ``phases`` maps a phase to its intervals. The sub-step timers are sums, so each repeat gets an equal
    share; the layout is an estimate when ``sub_steps`` > 1. ``rollout`` is the window of the step's
    rollout: the gen phase when the trainer waits for generation there, else the time since the previous
    metrics line, because the rollout replicas then generate all the time.
    """
    out = []
    prev_stamp = None
    for step in steps:
        w: dict[str, Any] = {"_step": step["step"]}
        out.append(w)
        stamp = step.get("_t_end")
        if stamp is None:
            prev_stamp = None
            continue
        end = stamp - sum(step.get(f"timing_s/{p}") or 0.0 for p in AFTER)
        start = end - step.get("timing_s/step", 0.0)

        def took(phase: str, step: dict = step) -> float:
            return step.get(f"timing_s/{phase}") or 0.0

        inside = [(p, took(p)) for p in PREPARE]
        inside += [(p, took(p) / sub_steps) for _ in range(sub_steps) for p in SUB_STEP]
        inside += [(p, took(p)) for p in FINISH]
        phases: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for t, order in ((start, inside), (end, [(p, took(p)) for p in AFTER])):
            for p, d in order:
                if d:
                    phases[p].append((t, t + d))
                    t += d
        w["phases"] = dict(phases)
        w["step"] = (start, end)
        if rollout_in_gen and sub_steps == 1 and phases.get("gen"):
            w["rollout"], w["rollout_window"] = phases["gen"][0], "gen"
        else:
            w["rollout"], w["rollout_window"] = (prev_stamp or start, stamp), "since_previous_step"
        prev_stamp = stamp
    return out


def load_trace(run_dir: str) -> tuple[list[dict], list[dict], list[dict]]:
    kernels, batches, gens = [], [], []
    paths = glob.glob(os.path.join(run_dir, "calls", "*.jsonl")) + glob.glob(
        os.path.join(run_dir, "profiler_trace", "*.jsonl")
    )
    for path in paths:
        with open(path) as handle:
            for line in handle:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                kind = rec.get("kind")
                (kernels if kind == "kernel" else gens if kind == "generate" else batches).append(rec)
    return kernels, batches, gens


RUN_LOGS = ("train.log", "rollout.log")
_CONCURRENCY_CAP = re.compile(r"Effective concurrency will be capped at (\d+)")


def max_running(run_dir: str, max_num_seqs: int | None) -> int | None:
    """The sequences one replica runs at once: ``max_num_seqs``, or less when vLLM-Neuron caps the
    concurrency by the KV cache. The replicas log that cap, and the driver log in RUN_DIR has it."""
    caps = []
    for name in RUN_LOGS:
        path = os.path.join(run_dir, name)
        if os.path.exists(path):
            with open(path, errors="replace") as handle:
                caps += [int(m) for line in handle for m in _CONCURRENCY_CAP.findall(line)]
    values = [v for v in (max_num_seqs, *caps) if v]
    return min(values) if values else None


def load_run_config(run_dir: str) -> dict[str, Any]:
    """The layout fields of the run's Hydra config, and its forwarded environment."""
    paths = sorted(glob.glob(os.path.join(run_dir, "outputs", "*", "*", ".hydra", "config.yaml")))
    paths += glob.glob(os.path.join(run_dir, ".hydra", "config.yaml"))
    if not paths:
        return {}
    try:
        import yaml
    except ImportError:
        return {}
    with open(paths[-1]) as handle:
        cfg = yaml.safe_load(handle)
    env: dict[str, str] = {}
    overrides = os.path.join(os.path.dirname(paths[-1]), "overrides.yaml")
    if os.path.exists(overrides):
        with open(overrides) as handle:
            for item in yaml.safe_load(handle) or []:
                m = re.match(r"\+*ray_kwargs\.ray_init\.runtime_env\.env_vars\.(\w+)=(.*)", item)
                if m:
                    env[m.group(1)] = m.group(2).strip('"')
    aro = cfg.get("actor_rollout_ref", {})
    rollout, trainer = aro.get("rollout", {}), cfg.get("trainer", {})
    titan = aro.get("actor", {}).get("torchtitan") or {}
    v1 = trainer.get("v1") or {}
    mode = v1.get("trainer_mode") if trainer.get("use_v1") else None
    profiled = (cfg.get("global_profiler") or {}).get("steps") or []
    return {
        "actor_cores": (trainer.get("n_gpus_per_node") or 0) * (trainer.get("nnodes") or 0),
        "rollout_cores": (rollout.get("n_gpus_per_node") or 0) * (rollout.get("nnodes") or 0),
        "rollout_tp": rollout.get("tensor_model_parallel_size"),
        "rollout_max_num_seqs": rollout.get("max_num_seqs"),
        "rollout_max_running": max_running(run_dir, rollout.get("max_num_seqs")),
        "prefix_caching": rollout.get("enable_prefix_caching"),
        "recompute": titan.get("activation_checkpoint", "full") == "full",
        "trainer_mode": mode,
        "parameter_sync_step": int(((v1.get(mode) or {}) if mode else {}).get("parameter_sync_step") or 1),
        "profiled_steps": [int(s) for s in profiled],
        "device": trainer.get("device"),
        "model_dir": env.get("MODEL_DIR"),
        "config_path": paths[-1],
    }


def load_model(run_dir: str, model_config: str | None, model_dir: str | None) -> model_cost.ModelCost | None:
    for path in (model_config, os.path.join(run_dir, "bench", "model_config.json")):
        if path and os.path.exists(path):
            with open(path) as handle:
                config = json.load(handle)
            name = (
                (os.path.basename(os.path.normpath(model_dir)) if model_dir else None)
                or config.get("_name_or_path")
                or config.get("model_type")
                or os.path.basename(path)
            )
            return model_cost.from_config(config, name)
    if model_dir and os.path.exists(os.path.join(model_dir, "config.json")):
        return model_cost.from_model_dir(model_dir)
    return None


def load_monitor(run_dir: str, period_s: float = 10.0) -> dict[str, list[dict[str, Any]]]:
    """Per node: samples of mean NeuronCore utilization (%), summed effective FLOP/s and device memory.

    Reads the compact records of ``telemetry.py`` and the full neuron-monitor reports of older runs. A
    core is counted once, at its highest value over the runtimes that report it.
    """
    from nkirl_bench.telemetry import compact

    series: dict[str, list[dict[str, Any]]] = {}
    for path in glob.glob(os.path.join(run_dir, "telemetry", "neuron_monitor_*.jsonl")):
        node = os.path.basename(path)[len("neuron_monitor_") : -len(".jsonl")]
        raw = []
        with open(path) as handle:
            for line in handle:
                ts = None
                head, _, rest = line.partition(" ")
                if rest and head.replace(".", "", 1).isdigit():
                    ts, line = float(head), rest
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "neuron_runtime_data" in rec:
                    rec = compact(rec)
                util = rec.get("util") or {}
                raw.append(
                    {
                        "t": ts,
                        "util": statistics.fmean(util.values()) if util else 0.0,
                        "flops": sum((rec.get("flops") or {}).values()),
                        "device_gb": rec.get("device_bytes", 0) / 1e9,
                    }
                )
        if raw and raw[-1]["t"] is None:
            t_last = os.path.getmtime(path)
            for i, sample in enumerate(raw):
                sample["t"] = t_last - (len(raw) - 1 - i) * period_s
        series[node] = raw
    return series


def load_nrt_profiles(run_dir: str) -> dict[str, Any] | None:
    """The session table of ``nkirl_bench.neuron_profile``, if it ran."""
    path = os.path.join(run_dir, "bench", "profile", "profile_summary.json")
    if not os.path.exists(path):
        return None
    with open(path) as handle:
        report = json.load(handle)
    return {"markdown": path.removesuffix(".json") + ".md", "sessions": report.get("sessions", [])}


def host_memory(run_dir: str) -> dict[str, Any]:
    out = {}
    for path in glob.glob(os.path.join(run_dir, "telemetry", "host_*.txt")):
        node = os.path.basename(path)[5:-4]
        used = []
        with open(path) as handle:
            for line in handle:
                parts = line.split()
                if len(parts) >= 3:
                    used.append(float(parts[1]) / 1e9)
        if used:
            out[node] = {"first_gb": used[0], "last_gb": used[-1], "max_gb": max(used)}
    return out


# -------------------------------------------------------------------------------------------- summaries


def _error_class(err: str | None) -> str:
    if not err:
        return "ok"
    e = err.lower()
    for tag in (
        "timed out",
        "submit_5",
        "submit_4",
        "connection",
        "compil",
        "accuracy error",
        "failed to load kernel",
        "mismatch",
        "incorrect",
        "nrt",
        "capacity",
        "thread exception",
        "async exception",
    ):
        if tag in e:
            return tag
    return re.sub(r"[0-9]+", "N", e[:40])


def profiler_summary(kernels: list[dict], windows: list[dict]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    by_caller: dict[str, list[dict]] = defaultdict(list)
    for rec in kernels:
        by_caller[rec.get("caller", "unknown")].append(rec)
    for caller, recs in sorted(by_caller.items()):
        out[caller] = {
            "requests": len(recs),
            "client_total_s": _dist([r["t_end"] - r["t_start"] for r in recs]),
            "client_queue_s": _dist([r["t_slot"] - r["t_start"] for r in recs if r.get("t_slot")]),
            "service_s": _dist([r["t_end"] - r["t_slot"] for r in recs if r.get("t_slot")]),
            "outcome": dict(Counter(_error_class(r.get("error")) for r in recs).most_common(12)),
        }
    if kernels:
        t0 = min(r["t_start"] for r in kernels)
        t1 = max(r["t_end"] for r in kernels)
        events = sorted([(r["t_start"], 1) for r in kernels] + [(r["t_end"], -1) for r in kernels])
        inflight, peak, area, last = 0, 0, 0.0, events[0][0]
        for t, d in events:
            area += inflight * (t - last)
            inflight += d
            peak = max(peak, inflight)
            last = t
        out["overall"] = {
            "requests": len(kernels),
            "span_s": t1 - t0,
            "requests_per_min": 60 * len(kernels) / max(t1 - t0, 1e-9),
            "mean_in_flight": area / max(t1 - t0, 1e-9),
            "peak_in_flight": peak,
        }
    per_step = []
    for w in windows:
        if "step" not in w:
            continue
        s0, s1 = w["step"]
        inside = [r for r in kernels if s0 <= r["t_start"] < s1]
        per_step.append(
            {
                "step": w["_step"],
                "requests": len(inside),
                "by_caller": dict(Counter(r.get("caller") for r in inside)),
                "service_s_sum": sum((r["t_end"] - (r.get("t_slot") or r["t_start"])) for r in inside),
                "in_gen": sum(1 for r in inside if any(a <= r["t_start"] < b for a, b in w["phases"].get("gen", []))),
            }
        )
    out["per_step"] = per_step
    return out


def _rollout_calls(gens: list[dict], w: dict) -> list[dict]:
    """The step's generate calls: those that start in the gen phase, or that end in the step's window."""
    g0, g1 = w["rollout"]
    if w["rollout_window"] == "gen":
        return [r for r in gens if r.get("t_end") and g0 - 1 <= r["t_start"] < g1 + 1]
    return [r for r in gens if r.get("t_end") and g0 <= r["t_end"] < g1]


def _running_area(spans: list[tuple[float, float]], cap: int | None) -> float:
    """The time integral of the calls in flight, at most ``cap`` at a time."""
    events = sorted([(a, 1) for a, _ in spans] + [(b, -1) for _, b in spans])
    n, last, area = 0, None, 0.0
    for t, d in events:
        if last is not None and n:
            area += (min(n, cap) if cap else n) * (t - last)
        n += d
        last = t
    return area


def generation_summary(gens: list[dict], windows: list[dict]) -> list[dict[str, Any]]:
    """Per step: trajectory timelines, per-replica busy share, tool-wait bubbles and the straggler tail.

    The straggler fields need a gen window; without one, a trajectory can span two steps.
    """
    out = []
    for w in windows:
        if "rollout" not in w:
            continue
        g0, g1 = w["rollout"]
        calls = _rollout_calls(gens, w)
        if not calls:
            continue
        wall = g1 - g0
        in_gen = w["rollout_window"] == "gen"
        trajs: dict[str, list[dict]] = defaultdict(list)
        for r in calls:
            trajs[r["request_id"]].append(r)
        t_gen, t_gap, t_done, n_turns = [], [], [], []
        for turns in trajs.values():
            turns.sort(key=lambda r: r["t_start"])
            busy = sum(r["t_end"] - r["t_start"] for r in turns)
            t_gen.append(busy)
            t_gap.append(max(turns[-1]["t_end"] - turns[0]["t_start"] - busy, 0.0))
            t_done.append(turns[-1]["t_end"] - g0)
            n_turns.append(len(turns))
        servers: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for r in calls:
            servers[str(r.get("server_id"))].append((max(r.get("t_acquired") or r["t_start"], g0), min(r["t_end"], g1)))
        busy_share = [_union(iv) / wall for iv in servers.values()] if wall > 0 else []
        # Time in the window with no generate call in flight on any server: every live trajectory is in
        # a tool call or between turns, so the whole rollout fleet is idle.
        any_busy = _union([(max(r["t_start"], g0), min(r["t_end"], g1)) for r in calls])
        row = {
            "step": w["_step"],
            "window": w["rollout_window"],
            "window_s": wall,
            "generate_calls": len(calls),
            "trajectories": len(trajs),
            "call_s": _dist([r["t_end"] - (r.get("t_acquired") or r["t_start"]) for r in calls]),
            "lb_wait_s": _dist([(r.get("t_acquired") or r["t_start"]) - r["t_start"] for r in calls]),
            "output_len": _dist([float(r.get("output_len") or 0) for r in calls]),
            "traj_generate_s": _dist(t_gen),
            "traj_between_turns_s": _dist(t_gap),
            "turns": _dist(n_turns),
            "servers": len(servers),
            "server_busy_share": _dist(busy_share),
            "fleet_idle_s": max(wall - any_busy, 0.0),
        }
        if in_gen:
            row["traj_done_after_gen_start_s"] = _dist(t_done)
            row["straggler_tail_s"] = wall - (_pct(t_done, 0.9) or 0.0)
            row["first_request_after_gen_start_s"] = min(r["t_start"] for r in calls) - g0
        out.append(row)
    return out


def rollout_throughput(
    gens: list[dict],
    windows: list[dict],
    model: model_cost.ModelCost | None,
    chip: hardware.Chip,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Per step: output tokens per second (OTPS) and estimated MFU and MBU of the rollout replicas.

    A call's time on a server runs from the load balancer's answer to the end of the call; it includes
    the prefill and any wait inside the server. A server is busy while at least one call is in flight.
    The decode-step count of a server is its output tokens divided by its mean number of running
    sequences while busy: the calls in flight, at most ``rollout_max_running`` (``max_num_seqs`` or the
    replicas' logged KV-cache cap), because one decode step makes one token for each running sequence.
    """
    tp = cfg.get("rollout_tp") or 0
    cap = cfg.get("rollout_max_running") or cfg.get("rollout_max_num_seqs")
    peak_flops, peak_bytes = chip.per_core(tp) if tp else (None, None)
    out = []
    for w in windows:
        if "rollout" not in w:
            continue
        g0, g1 = w["rollout"]
        wall = g1 - g0
        calls = [r for r in _rollout_calls(gens, w) if r.get("output_len")]
        if not calls or wall <= 0:
            continue
        by_server: dict[str, list[dict]] = defaultdict(list)
        for r in calls:
            by_server[str(r.get("server_id"))].append(r)
        tokens = sum(r["output_len"] for r in calls)
        per_server = []
        for server, rs in by_server.items():
            spans = [(r.get("t_acquired") or r["t_start"], r["t_end"]) for r in rs]
            busy = _union(spans)
            in_flight = sum(b - a for a, b in spans) / busy if busy else 0.0
            running = _running_area(spans, cap) / busy if busy else 0.0
            out_tokens = sum(r["output_len"] for r in rs)
            row = {
                "server": server,
                "busy_s": busy,
                "mean_in_flight": in_flight,
                "mean_running": running,
                "output_tokens": out_tokens,
                "otps_busy": out_tokens / busy if busy else None,
            }
            if model is not None and busy:
                steps = out_tokens / max(running, 1e-9)
                prefill = sum(model.forward_flops(r.get("prompt_len") or 0) for r in rs)
                decode = sum(
                    r["output_len"] * model.decode_flops((r.get("prompt_len") or 0) + r["output_len"] / 2) for r in rs
                )
                kv_tokens = sum(r["output_len"] * ((r.get("prompt_len") or 0) + r["output_len"] / 2) for r in rs)
                decode_bytes = (
                    steps * model.weight_bytes
                    + model.kv_bytes_per_token * kv_tokens
                    + 2.0 * model.state_bytes_per_sequence * out_tokens
                )
                row.update(
                    {
                        "decode_steps_est": steps,
                        "prefill_tflops": prefill / 1e12,
                        "decode_tflops": decode / 1e12,
                        "hbm_gb_est": decode_bytes / 1e9,
                        "mfu": (prefill + decode) / (busy * peak_flops) if peak_flops else None,
                        "mbu": decode_bytes / (busy * peak_bytes) if peak_bytes else None,
                    }
                )
            per_server.append(row)
        request_rate = [r["output_len"] / max(r["t_end"] - (r.get("t_acquired") or r["t_start"]), 1e-9) for r in calls]
        out.append(
            {
                "step": w["_step"],
                "window": w["rollout_window"],
                "window_s": wall,
                "replicas_seen": len(by_server),
                "output_tokens": tokens,
                "prompt_tokens": sum(r.get("prompt_len") or 0 for r in calls),
                "otps_total": tokens / wall,
                "otps_per_replica": tokens / wall / len(by_server),
                "otps_per_replica_busy": _dist([s["otps_busy"] for s in per_server if s["otps_busy"]]),
                "otps_per_request": _dist(request_rate),
                "mean_in_flight_per_replica": _dist([s["mean_in_flight"] for s in per_server]),
                "mean_running_per_replica": _dist([s["mean_running"] for s in per_server]),
                "mfu_est": _dist([s["mfu"] for s in per_server if s.get("mfu") is not None]),
                "mbu_est": _dist([s["mbu"] for s in per_server if s.get("mbu") is not None]),
                "per_server": per_server,
            }
        )
    return out


def trajectory_lengths(gens: list[dict], w: dict) -> list[float]:
    """Final sequence length of each trajectory: its last turn's prompt plus that turn's output."""
    last: dict[str, dict] = {}
    for r in _rollout_calls(gens, w):
        if r["request_id"] not in last or r["t_start"] > last[r["request_id"]]["t_start"]:
            last[r["request_id"]] = r
    return [float((r.get("prompt_len") or 0) + (r.get("output_len") or 0)) for r in last.values()]


def training_throughput(
    steps: list[dict],
    windows: list[dict],
    gens: list[dict],
    model: model_cost.ModelCost | None,
    chip: hardware.Chip,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Per step: actor tokens per second and MFU of the old-log-prob forward and of the update."""
    cores = cfg.get("actor_cores") or 0
    peak_flops = chip.per_core(cores)[0] if cores else None
    out = []
    for s, w in zip(steps, windows, strict=True):
        # Without a gen window, the trajectories that finish in a step are not the ones it trains on.
        lengths = trajectory_lengths(gens, w) if w.get("rollout_window") == "gen" else []
        source = "trace"
        if not lengths:
            mean = (s.get("prompt_length/mean") or 0) + (s.get("response_length/mean") or 0)
            total = s.get("perf/total_num_tokens")
            if not mean or not total:
                continue
            lengths, source = [mean] * round(total / mean), "metrics_mean"
        tokens = sum(lengths)
        row: dict[str, Any] = {"step": s["step"], "sequences": len(lengths), "tokens": tokens, "lengths_from": source}
        logp_s, update_s = s.get("timing_s/old_log_prob"), s.get("timing_s/update_actor")
        if logp_s:
            row["log_prob_tokens_per_s"] = tokens / logp_s
        if update_s:
            row["update_tokens_per_s"] = tokens / update_s
        if model is not None:
            fwd = sum(model.forward_flops(n) for n in lengths)
            row["forward_pflops"] = fwd / 1e15
            if peak_flops and logp_s:
                row["log_prob_mfu"] = fwd / (logp_s * peak_flops)
            if peak_flops and update_s:
                row["update_mfu"] = 3 * fwd / (update_s * peak_flops)
                row["update_hfu"] = (4 if cfg.get("recompute", True) else 3) * fwd / (update_s * peak_flops)
        out.append(row)
    return out


def monitor_by_phase(series: dict[str, list[dict]], windows: list[dict], chip: hardware.Chip) -> dict[str, Any]:
    """Per node and phase: NeuronCore utilization and effective TFLOPS.

    Per node, because the actor and rollout nodes run at the same time: an all-node mean of a trainer
    phase would mostly show the rollout nodes.
    """
    util: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    flops: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    mem_peak = 0.0
    node_peak = chip.per_core(chip.logical_cores * chip.chips_per_node)[0]
    for node, samples in series.items():
        for sample in samples:
            mem_peak = max(mem_peak, sample["device_gb"])
            for w in windows:
                for phase, spans in (w.get("phases") or {}).items():
                    if any(a <= sample["t"] < b for a, b in spans):
                        util[node][phase].append(sample["util"])
                        flops[node][phase].append(sample["flops"])
    return {
        "neuroncore_util_pct_by_node_phase": {
            n: {p: _dist(v) for p, v in phases.items()} for n, phases in sorted(util.items())
        },
        "effective_tflops_by_node_phase": {
            n: {p: _dist([f / 1e12 for f in v]) for p, v in phases.items()} for n, phases in sorted(flops.items())
        },
        "node_peak_tflops": node_peak / 1e12,
        "device_mem_used_gb_peak_per_node": mem_peak,
    }


def step_table(steps: list[dict]) -> list[dict]:
    rows = []
    for s in steps:
        total = s.get("timing_s/step", 0.0)
        row = {"step": s["step"], "step_s": total}
        accounted = 0.0
        for phase in PHASES:
            d = s.get(f"timing_s/{phase}")
            if d:
                row[phase] = d
                if phase not in AFTER:
                    accounted += d
        row["other"] = max(total - accounted, 0.0)
        for key in (
            "agent_loop/generate_sequences/mean",
            "agent_loop/generate_sequences/max",
            "agent_loop/tool_calls/mean",
            "agent_loop/tool_calls/max",
            "agent_loop/compute_score/mean",
            "agent_loop/compute_score/max",
            "agent_loop/slowest/generate_sequences",
            "agent_loop/slowest/tool_calls",
            "agent_loop/slowest/compute_score",
            "agent_loop/slowest/response_length",
            "response_length/mean",
            "response_length/max",
            "prompt_length/mean",
            "num_turns/mean",
            "num_turns/max",
            "critic/score/mean",
            "global_seqlen/mean",
            "perf/throughput",
            "perf/total_num_tokens",
        ):
            for prefix in ("", "timing_s/"):
                if prefix + key in s:
                    row[key] = s[prefix + key]
                    break
        rows.append(row)
    return rows


def _steady(rows: list[dict], skip: int, exclude: set[int]) -> list[dict]:
    """Rows after the warm-up steps and outside the profiled steps; all rows if that leaves none."""
    return [r for r in rows if r.get("step", 0) > skip and r.get("step") not in exclude] or rows


def steady_state(rows: list[dict], skip: int, exclude: set[int]) -> dict[str, Any]:
    steady = _steady(rows, skip, exclude)
    ss: dict[str, Any] = {"steps": [r["step"] for r in steady], "phases": {}}
    if steady:
        mean_step = statistics.fmean(r["step_s"] for r in steady)
        ss["step_s"] = mean_step
        for p in PHASES + ["other"]:
            vals = [r.get(p, 0.0) for r in steady]
            if any(vals):
                m = statistics.fmean(vals)
                ss["phases"][p] = {"mean_s": m, "share": m / mean_step if mean_step else 0.0}
    return ss


def _steady_mean(rows: list[dict], key: str, skip: int, exclude: set[int]) -> float | None:
    vals = [r[key] for r in _steady([r for r in rows if r.get(key) is not None], skip, exclude)]
    return statistics.fmean(vals) if vals else None


def startup_info(run_dir: str, windows: list[dict]) -> dict[str, Any]:
    startup: dict[str, Any] = {}
    for name in ("bench.log", "driver.log"):
        log = os.path.join(run_dir, name)
        if not os.path.exists(log):
            continue
        with open(log, errors="replace") as handle:
            for line in handle:
                if line.startswith("driver_start_epoch"):
                    startup["driver_start_epoch"] = float(line.split()[1])
                elif line.startswith("profiler_version"):
                    startup.setdefault("profiler_version", []).append(line.strip())
    if windows and "step" in windows[0] and "driver_start_epoch" in startup:
        startup["driver_to_first_step_s"] = windows[0]["step"][0] - startup["driver_start_epoch"]
    return startup


# --------------------------------------------------------------------------------------------- markdown


def _fmt(v: Any, nd: int = 1) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:,.{nd}f}"
    return str(v)


def _pct_fmt(v: Any) -> str:
    return "-" if v is None else f"{100 * v:.1f}%"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]


_WINDOWS = {
    "gen": "the step's gen phase; calls that start in it.",
    "since_previous_step": (
        "the time since the previous step's metrics line, because the rollout replicas generate all the time; "
        "calls that end in it."
    ),
}


def write_markdown(report: dict[str, Any], path: str) -> None:
    lines = [f"# NKIRL benchmark report: {report['run_dir']}", ""]
    hw = report["hardware"]
    model = report.get("model") or {}
    cfg = report.get("config") or {}
    lines += [
        (
            f"Hardware: {hw['chip']} at {hw['bf16_tflops']:g} dense BF16 TFLOPS and {hw['hbm_tb_per_s']:g} TB/s per chip, "
            f"{hw['logical_cores_per_chip']} logical cores per chip. Actor: {cfg.get('actor_cores') or '-'} cores. "
            f"Rollout: {cfg.get('rollout_cores') or '-'} cores at TP {cfg.get('rollout_tp') or '-'}."
        ),
    ]
    if model:
        lines.append(
            f"Model: {model['name']}, {model['total_params'] / 1e9:.2f} B parameters, "
            f"{model['full_layers']} full-attention and {model['linear_layers']} linear-attention layers."
        )
    summary = report.get("summary") or {}
    if summary:
        lines += ["", "## Summary (steady-state means)", ""]
        lines += _table(
            ["metric", "value"],
            [
                ["step time (s)", _fmt(summary.get("step_s"))],
                ["rollout OTPS, whole fleet (tokens/s)", _fmt(summary.get("otps_total"))],
                ["rollout OTPS per replica, while busy", _fmt(summary.get("otps_per_replica_busy"))],
                ["rollout OTPS per request", _fmt(summary.get("otps_per_request"))],
                ["rollout MFU (estimate)", _pct_fmt(summary.get("rollout_mfu_est"))],
                ["rollout decode MBU (estimate)", _pct_fmt(summary.get("rollout_mbu_est"))],
                ["actor update tokens/s", _fmt(summary.get("update_tokens_per_s"))],
                ["actor update MFU", _pct_fmt(summary.get("update_mfu"))],
                ["actor old-log-prob MFU", _pct_fmt(summary.get("log_prob_mfu"))],
            ],
        )

    rows = report["steps"]
    if rows:
        cols = ["step", "step_s"] + [p for p in PHASES if any(p in r for r in rows)] + ["other"]
        lines += ["", "## Per-step phase time (s)", ""]
        lines += _table(cols, [[_fmt(r.get(c)) for c in cols] for r in rows])
        ss = report["steady_state"]
        lines += ["", f"Steady state (steps {ss['steps']}): mean step {_fmt(ss.get('step_s'))} s", ""]
        lines += _table(
            ["phase", "mean s", "share of step"],
            [[p, _fmt(v["mean_s"]), f"{_fmt(100 * v['share'])}%"] for p, v in ss["phases"].items()],
        )

    roll = report.get("rollout_throughput") or []
    if roll:
        lines += ["", "## Rollout throughput", ""]
        lines += _table(
            [
                "step",
                "window s",
                "replicas",
                "output tokens",
                "OTPS total",
                "OTPS / replica",
                "OTPS / replica busy (mean)",
                "OTPS / request p50",
                "running / replica",
                "MFU est",
                "MBU est",
            ],
            [
                [
                    str(r["step"]),
                    _fmt(r["window_s"]),
                    str(r["replicas_seen"]),
                    str(r["output_tokens"]),
                    _fmt(r["otps_total"]),
                    _fmt(r["otps_per_replica"]),
                    _fmt(r["otps_per_replica_busy"].get("mean")),
                    _fmt(r["otps_per_request"].get("p50")),
                    _fmt(r["mean_running_per_replica"].get("mean"), 2),
                    _pct_fmt(r["mfu_est"].get("mean")),
                    _pct_fmt(r["mbu_est"].get("mean")),
                ]
                for r in roll
            ],
        )
        lines += [
            "",
            (
                f"Window: {_WINDOWS.get(roll[0]['window'], roll[0]['window'])} "
                "OTPS counts generated tokens only, not prompt or tool tokens. MFU and MBU are model-based estimates "
                "over each replica's busy time: prefill and decode FLOPs, and per decode step every weight once plus "
                "the KV cache and linear-attention state of each running sequence. The NRT profiles give measured "
                "values for single graphs."
            ),
        ]

    train = report.get("training_throughput") or []
    if train:
        lines += ["", "## Actor throughput", ""]
        lines += _table(
            [
                "step",
                "sequences",
                "tokens",
                "log-prob tokens/s",
                "log-prob MFU",
                "update tokens/s",
                "update MFU",
                "update HFU",
            ],
            [
                [
                    str(r["step"]),
                    str(r["sequences"]),
                    _fmt(r["tokens"], 0),
                    _fmt(r.get("log_prob_tokens_per_s")),
                    _pct_fmt(r.get("log_prob_mfu")),
                    _fmt(r.get("update_tokens_per_s")),
                    _pct_fmt(r.get("update_mfu")),
                    _pct_fmt(r.get("update_hfu")),
                ]
                for r in train
            ],
        )
        lines += [
            "",
            (
                "Tokens are the real sequence lengths, without padding. MFU counts model FLOPs (forward, and 3x forward "
                "for the update); HFU adds the recomputed forward of full activation checkpointing."
            ),
        ]

    gen = report.get("generation") or []
    if gen:
        lines += ["", "## Rollout timeline and bubbles", ""]
        lines += _table(
            [
                "step",
                "window s",
                "trajectories",
                "turns mean",
                "traj generate mean s",
                "traj tool wait mean s",
                "traj done p50 / p90 / max s",
                "straggler tail s",
                "replica busy share mean / min",
                "fleet idle s",
            ],
            [
                [
                    str(g["step"]),
                    _fmt(g["window_s"]),
                    str(g["trajectories"]),
                    _fmt(g["turns"].get("mean"), 2),
                    _fmt(g["traj_generate_s"].get("mean")),
                    _fmt(g["traj_between_turns_s"].get("mean")),
                    " / ".join(_fmt(g.get("traj_done_after_gen_start_s", {}).get(q)) for q in ("p50", "p90", "max")),
                    _fmt(g.get("straggler_tail_s")),
                    f"{_pct_fmt(g['server_busy_share'].get('mean'))} / {_pct_fmt(g['server_busy_share'].get('min'))}",
                    _fmt(g["fleet_idle_s"]),
                ]
                for g in gen
            ],
        )
        lines += [
            "",
            (
                f"Window: {_WINDOWS.get(gen[0]['window'], gen[0]['window'])} "
                "Straggler tail: gen wall time after 90% of trajectories finished (gen windows only). Fleet idle: time "
                "in the window with no generate call in flight on any replica (every live trajectory is waiting on a "
                "tool)."
            ),
        ]

    prof = report["profiler"]
    if prof:
        lines += ["", "## Profiler requests", ""]
        body = []
        for caller, v in prof.items():
            if caller in ("overall", "per_step"):
                continue
            t, q, s = v["client_total_s"], v["client_queue_s"], v["service_s"]
            body.append(
                [
                    caller,
                    str(v["requests"]),
                    f"{_fmt(t.get('p50'))} / {_fmt(t.get('p90'))} / {_fmt(t.get('max'))}",
                    f"{_fmt(q.get('p50'))} / {_fmt(q.get('p90'))}",
                    f"{_fmt(s.get('p50'))} / {_fmt(s.get('p90'))} / {_fmt(s.get('max'))}",
                    str(v["outcome"]),
                ]
            )
        lines += _table(
            [
                "caller",
                "requests",
                "client total p50 / p90 / max s",
                "client queue p50 / p90 s",
                "service p50 / p90 / max s",
                "outcomes",
            ],
            body,
        )
        if "overall" in prof:
            o = prof["overall"]
            lines += [
                "",
                (
                    f"Overall: {o['requests']} requests over {_fmt(o['span_s'])} s, {_fmt(o['requests_per_min'])} per "
                    f"minute, mean {_fmt(o['mean_in_flight'])} in flight, peak {o['peak_in_flight']}."
                ),
            ]
        if prof.get("per_step"):
            lines += [""] + _table(
                ["step", "requests", "by caller", "service time sum s", "started during gen"],
                [
                    [
                        str(p["step"]),
                        str(p["requests"]),
                        str(p["by_caller"]),
                        _fmt(p["service_s_sum"]),
                        str(p["in_gen"]),
                    ]
                    for p in prof["per_step"]
                ],
            )

    mon = report.get("monitor") or {}
    if mon.get("neuroncore_util_pct_by_node_phase"):
        lines += ["", "## NeuronCore utilization by node and phase (neuron-monitor)", ""]
        flops = mon.get("effective_tflops_by_node_phase", {})
        peak = mon.get("node_peak_tflops")
        lines += _table(
            ["node", "phase", "samples", "util mean %", "util p90 %", "effective TFLOPS, mean", "share of node peak"],
            [
                [
                    n,
                    p,
                    str(d.get("n")),
                    _fmt(d.get("mean")),
                    _fmt(d.get("p90")),
                    _fmt(flops.get(n, {}).get(p, {}).get("mean")),
                    _pct_fmt((flops.get(n, {}).get(p, {}).get("mean") or 0) / peak) if peak else "-",
                ]
                for n, phases in mon["neuroncore_util_pct_by_node_phase"].items()
                for p, d in phases.items()
            ],
        )
        lines.append(f"\nPeak device memory used on one node: {_fmt(mon.get('device_mem_used_gb_peak_per_node'))} GB")
    if report.get("host_memory"):
        lines += ["", "## Host memory (GB used)", ""]
        lines += _table(
            ["node", "first", "last", "max"],
            [
                [n, _fmt(v["first_gb"]), _fmt(v["last_gb"]), _fmt(v["max_gb"])]
                for n, v in sorted(report["host_memory"].items())
            ],
        )
    nrt = report.get("nrt_profiles")
    if nrt:
        lines += ["", "## NRT profiles (neuron-explorer)", "", f"Details: {nrt['markdown']}", ""]
        if any(s.get("aggregate") for s in nrt["sessions"]):
            lines += _table(
                ["session", "graphs", "device ms", "tensor %", "vector %", "dma %", "collectives %", "MFU %", "MBU %"],
                [
                    [s["label"], str(a["graphs"]), _fmt(a["time_ms"])]
                    + [_fmt(a["engine_pct"][k]) for k in ("tensor", "vector", "dma", "collectives")]
                    + [_fmt(a["mfu_pct"]), _fmt(a["mbu_pct"])]
                    for s in nrt["sessions"]
                    if (a := s.get("aggregate"))
                ],
            )
        systems = [s for s in nrt["sessions"] if s.get("system") and not s.get("aggregate")]
        if systems:
            lines += ["", "System profiles only (no per-graph data; profile with `neuron_device` for it):", ""]
            lines += _table(
                ["session", "duration s", "executions", "model switches", "collectives"],
                [
                    [s["label"], _fmt(s["system"]["duration_s"], 2)]
                    + [str(s["system"][k]) for k in ("executions", "model_switches", "collectives")]
                    for s in systems
                ],
            )
    if report.get("startup"):
        lines += ["", "## Startup", "", "```", json.dumps(report["startup"], indent=1), "```"]
    with open(path, "w") as handle:
        handle.write("\n".join(lines) + "\n")


# ------------------------------------------------------------------------------------------------- main


def build_report(run_dir: str, args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_run_config(run_dir)
    for key in ("actor_cores", "rollout_tp", "rollout_cores"):
        if getattr(args, key, None):
            cfg[key] = getattr(args, key)
    chip = hardware.chip(args.chip, args.bf16_tflops, args.hbm_tb_per_s)
    model = load_model(run_dir, args.model_config, args.model_dir or cfg.get("model_dir"))
    steps = load_steps(run_dir)
    windows = phase_windows(steps, cfg.get("parameter_sync_step") or 1, cfg.get("trainer_mode") in (None, "sync"))
    rows = step_table(steps)
    kernels, _, gens = load_trace(run_dir)
    roll = rollout_throughput(gens, windows, model, chip, cfg)
    train = training_throughput(steps, windows, gens, model, chip, cfg)
    skip, exclude = args.skip_steps, set(cfg.get("profiled_steps") or [])
    ss = steady_state(rows, skip, exclude)
    summary = {
        "step_s": ss.get("step_s"),
        "otps_total": _steady_mean(roll, "otps_total", skip, exclude),
        "otps_per_replica_busy": _steady_mean(
            [{**r, "v": r["otps_per_replica_busy"].get("mean")} for r in roll], "v", skip, exclude
        ),
        "otps_per_request": _steady_mean(
            [{**r, "v": r["otps_per_request"].get("p50")} for r in roll], "v", skip, exclude
        ),
        "rollout_mfu_est": _steady_mean([{**r, "v": r["mfu_est"].get("mean")} for r in roll], "v", skip, exclude),
        "rollout_mbu_est": _steady_mean([{**r, "v": r["mbu_est"].get("mean")} for r in roll], "v", skip, exclude),
        "update_tokens_per_s": _steady_mean(train, "update_tokens_per_s", skip, exclude),
        "update_mfu": _steady_mean(train, "update_mfu", skip, exclude),
        "log_prob_mfu": _steady_mean(train, "log_prob_mfu", skip, exclude),
    }
    return {
        "run_dir": run_dir,
        "hardware": {
            "chip": chip.name,
            "bf16_tflops": chip.bf16_tflops,
            "hbm_tb_per_s": chip.hbm_tb_per_s,
            "logical_cores_per_chip": chip.logical_cores,
        },
        "config": cfg,
        "model": None
        if model is None
        else {
            "name": model.name,
            "total_params": model.total_params,
            "matmul_params": model.matmul_params,
            "full_layers": model.full_layers,
            "linear_layers": model.linear_layers,
            "kv_bytes_per_token": model.kv_bytes_per_token,
            "state_bytes_per_sequence": model.state_bytes_per_sequence,
        },
        "summary": summary,
        "steps": rows,
        "steady_state": ss,
        "rollout_throughput": roll,
        "training_throughput": train,
        "generation": generation_summary(gens, windows),
        "profiler": profiler_summary(kernels, windows) if kernels else {},
        "monitor": monitor_by_phase(load_monitor(run_dir), windows, chip),
        "host_memory": host_memory(run_dir),
        "startup": startup_info(run_dir, windows),
        "nrt_profiles": load_nrt_profiles(run_dir),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--skip-steps", type=int, default=1, help="warm-up steps left out of the means")
    ap.add_argument("--out", default=None, help="output path without suffix (default <RUN_DIR>/report)")
    ap.add_argument("--model-config", help="the model's config.json (default: bench/model_config.json)")
    ap.add_argument("--model-dir", help="the model directory (default: MODEL_DIR of the run)")
    ap.add_argument("--chip", default="trn2", choices=sorted(hardware.CHIPS))
    ap.add_argument("--bf16-tflops", type=float, help="peak dense BF16 TFLOPS per chip")
    ap.add_argument("--hbm-tb-per-s", type=float, help="peak HBM bandwidth per chip, TB/s")
    ap.add_argument("--actor-cores", type=int, help="logical cores of the actor (default: from the config)")
    ap.add_argument("--rollout-cores", type=int, help="logical cores of the rollout (default: from the config)")
    ap.add_argument("--rollout-tp", type=int, help="cores per rollout replica (default: from the config)")
    args = ap.parse_args()
    run_dir = os.path.abspath(args.run_dir)
    out = args.out or os.path.join(run_dir, "report")
    report = build_report(run_dir, args)
    with open(out + ".json", "w") as handle:
        json.dump(report, handle, indent=1, default=str)
    write_markdown(report, out + ".md")
    print(f"wrote {out}.json and {out}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
