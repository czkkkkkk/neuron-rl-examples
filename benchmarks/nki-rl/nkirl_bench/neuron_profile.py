# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Summarize the NRT profiles of a run with ``neuron-explorer``.

    python -m nkirl_bench.neuron_profile <RUN_DIR>/bench/profile [--perfetto] [--top 20]

A session is a directory that holds ``.ntff`` (device) or ``.pb`` (system) profile files. For each
session the tool runs ``neuron-explorer view --output-format summary-json`` once, keeps the result in
``<session>/summary.json``, and writes ``profile_summary.json`` and ``profile_summary.md`` in the root.
Each profiled graph (NEFF) gets one row: its device time, the active time of each engine, the time in
collectives, neuron-explorer's MFU and MBU estimates, HBM traffic and spill traffic.

The device profile covers only the first part of a call, and it merges every graph in it. So the tool also
exports the system trace events (``<session>/system_tables``) and reports each graph's executions and device
time, the device busy time, the host time between executions and the device-to-host copies. ``--perfetto``
also writes ``<session>/trace.pftrace`` for https://ui.perfetto.dev.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

ENGINES = {
    "tensor": "tensor_engine_active_time_percent",
    "vector": "vector_engine_active_time_percent",
    "scalar": "scalar_engine_active_time_percent",
    "gpsimd": "gpsimd_engine_active_time_percent",
    "dma": "dma_active_time_percent",
    "collectives": "cc_op_active_time_percent",
}
ESTIMATES = {
    "mfu": "mfu_estimated_percent",
    "mbu": "mbu_estimated_percent",
    "hfu": "hfu_estimated_percent",
}
PROFILE_SUFFIXES = (".ntff", ".pb")
VIEWS = ".views"
OUTPUTS = {"summary.json", "trace.pftrace", "system_tables"}


def find_sessions(root: str) -> list[str]:
    """The top-most directories under ``root`` that hold profile files."""
    sessions: list[str] = []
    for path, dirs, files in os.walk(root):
        if any(f.endswith(PROFILE_SUFFIXES) for f in files):
            sessions.append(path)
            dirs[:] = []
        else:
            dirs[:] = sorted(d for d in dirs if d != VIEWS)
    return sorted(sessions)


def _link_tree(src: str, dst: str) -> None:
    for path, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in OUTPUTS]
        target = os.path.join(dst, os.path.relpath(path, src))
        os.makedirs(target, exist_ok=True)
        for name in files:
            if name not in OUTPUTS:
                os.symlink(os.path.join(path, name), os.path.join(target, name))


def _session_view(session: str, parent: str) -> str:
    """A directory with links to this session and to the shared ``neffs/``, and nothing else.

    neuron-explorer reads every session under its ``-d`` directory, so ``-d <parent>`` would merge the
    sessions that share one ``neffs/``.
    """
    rel = os.path.relpath(session, parent)
    view = os.path.join(parent, VIEWS, rel.replace(os.sep, "__"))
    if not os.path.isdir(view):
        staging = f"{view}.{os.getpid()}"
        shutil.rmtree(staging, ignore_errors=True)
        _link_tree(session, os.path.join(staging, rel))
        _link_tree(os.path.join(parent, "neffs"), os.path.join(staging, "neffs"))
        os.rename(staging, view)
    return view


def _view_args(session: str) -> list[str]:
    # vLLM-Neuron keeps the NEFFs of a device profile in a ``neffs/`` directory next to the session tree.
    parent = session
    for _ in range(3):
        parent = os.path.dirname(parent)
        if os.path.isdir(os.path.join(parent, "neffs")) and glob.glob(os.path.join(session, "*.ntff")):
            return ["-d", _session_view(session, parent)]
    neffs = glob.glob(os.path.join(session, "*.neff"))
    ntffs = glob.glob(os.path.join(session, "*.ntff"))
    pbs = glob.glob(os.path.join(session, "*.pb"))
    if len(neffs) == 1 and len(ntffs) == 1 and not pbs:
        return ["-n", neffs[0], "-s", ntffs[0]]
    return ["-d", session]


def _first_json(text: str) -> Any:
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON in the neuron-explorer output")
    return json.JSONDecoder().raw_decode(text[start:])[0]


def summarize_session(session: str, explorer: str, timeout: float, perfetto: bool, force: bool) -> dict[str, Any]:
    cache = os.path.join(session, "summary.json")
    result: dict[str, Any] = {"session": session}
    if os.path.exists(cache) and not force:
        with open(cache) as handle:
            result["summary"] = json.load(handle)
    else:
        cmd = [explorer, "view", *_view_args(session), "--output-format", "summary-json"]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        except (subprocess.TimeoutExpired, OSError) as err:
            result["error"] = f"{type(err).__name__}: {err}"
            return result
        try:
            result["summary"] = _first_json(proc.stdout)
            if not result["summary"]:
                raise ValueError("an empty summary")
        except ValueError as err:
            result.pop("summary", None)
            result["error"] = f"rc {proc.returncode}: {err}"
            result["stderr"] = (proc.stderr or proc.stdout)[-2000:]
            return result
        with open(cache, "w") as handle:
            json.dump(result["summary"], handle)
    if perfetto:
        out = os.path.join(session, "trace.pftrace")
        if force or not os.path.exists(out):
            cmd = [explorer, "view", *_view_args(session), "--output-format", "perfetto", "--output-file", out]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
                if proc.returncode != 0:
                    result["perfetto_error"] = proc.stderr[-2000:]
            except (subprocess.TimeoutExpired, OSError) as err:
                result["perfetto_error"] = f"{type(err).__name__}: {err}"
        if os.path.exists(out):
            result["perfetto"] = out
    return result


def _scale(entry: dict[str, Any]) -> float:
    """neuron-explorer reports the ``*_percent`` fields as fractions; accept true percentages too."""
    values = [entry.get(k) for k in (*ENGINES.values(), *ESTIMATES.values(), "total_active_time_percent")]
    numbers = [v for v in values if isinstance(v, int | float)]
    return 1.0 if numbers and max(numbers) > 1.0 else 100.0


def _util_limit(entry: dict[str, Any]) -> float | None:
    """The mean utilization limit that power and activity throttling set (100 means no throttling)."""
    limits = [v for k, v in entry.items() if k.startswith("throttle_avg_util_limit_") and isinstance(v, int | float)]
    return 100.0 * sum(limits) / len(limits) if limits else None


def graph_rows(summary: dict[str, Any], label: str) -> list[dict[str, Any]]:
    rows = []
    for name, entry in summary.items():
        if not isinstance(entry, dict) or "total_time" not in entry:
            continue
        scale = _scale(entry)
        seconds = float(entry.get("total_time") or 0.0)
        hbm = float(entry.get("hbm_read_bytes") or 0) + float(entry.get("hbm_write_bytes") or 0)
        engines = {k: float(entry.get(f) or 0.0) * scale for k, f in ENGINES.items()}
        row = {
            "session": label,
            "graph": name.removeprefix("device_profile_").removesuffix("_profile"),
            "time_ms": seconds * 1e3,
            "active_pct": float(entry.get("total_active_time_percent") or 0.0) * scale,
            "engine_pct": engines,
            "busiest": max(engines, key=engines.get) if any(engines.values()) else None,
            **{f"{k}_pct": float(entry.get(f) or 0.0) * scale for k, f in ESTIMATES.items()},
            "hbm_gb": hbm / 1e9,
            "hbm_gb_per_s": hbm / seconds / 1e9 if seconds else None,
            "spill_gb": (float(entry.get("spill_save_bytes") or 0) + float(entry.get("spill_reload_bytes") or 0)) / 1e9,
            "model_tflop": float(entry.get("model_flops") or 0.0) / 1e12,
            "device": entry.get("nd_idx"),
            "core": entry.get("nc_idx"),
            "util_limit_pct": _util_limit(entry),
        }
        rows.append(row)
    return rows


SYSTEM_EVENTS = {
    "executions": "nrt_model_submit",
    "model_switches": "nc_model_switch",
    "collectives": "cc_running",
    "tensor_writes": "nrt_tensor_write",
    "tensor_reads": "nrt_tensor_read",
}


def system_summary(summary: dict[str, Any]) -> dict[str, Any] | None:
    """Duration and NRT event counts of a system profile (the only part when DEVICE mode is off)."""
    system = summary.get("system_profile_") if isinstance(summary, dict) else None
    if not isinstance(system, dict):
        return None
    counts = system.get("event_type_count") or {}
    row: dict[str, Any] = {"duration_s": (system.get("total_duration_ns") or 0) / 1e9}
    row.update({name: counts.get(event, 0) for name, event in SYSTEM_EVENTS.items()})
    return row


def _export_events(session: str, explorer: str, timeout: float, force: bool) -> str | None:
    out = os.path.join(session, "system_tables")
    tables = [os.path.join(out, "system_profile", f"{t}.parquet") for t in ("SystemProfileEvents", "SystemProfileMetadata")]
    if os.path.exists(tables[0]) and not force:
        return tables[0]
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    cmd = [explorer, "view", *_view_args(session), "--ignore-device-profile", "--disable-ui",
           "--output-format", "parquet", "--output-file", out]
    # neuron-explorer writes the tables in about a minute, then keeps building its UI database (in the working
    # directory) for many minutes. Stop it once the tables stop growing.
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=out)
    deadline, last, stable = time.monotonic() + timeout, None, 0
    try:
        while proc.poll() is None and time.monotonic() < deadline:
            sizes = [os.path.getsize(t) if os.path.exists(t) else -1 for t in tables]
            stable = stable + 1 if sizes == last and min(sizes) > 0 else 0
            if stable >= 5:
                break
            last = sizes
            time.sleep(2)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
    return tables[0] if all(os.path.exists(t) for t in tables) else None


def timeline(session: str, explorer: str, timeout: float, force: bool, top: int) -> dict[str, Any]:
    """Graph executions on the device and host time between them, from the system trace events."""
    try:
        import pandas as pd
    except ImportError:
        return {"error": "pandas is not installed"}
    try:
        events = _export_events(session, explorer, timeout, force)
    except (subprocess.TimeoutExpired, OSError) as err:
        return {"error": f"{type(err).__name__}: {err}"}
    if events is None:
        return {"error": "neuron-explorer wrote no system events"}
    columns = ["name", "start_ts", "end_ts", "duration_ns", "pcore_idx", "extra_attributes_json"]
    try:
        df = pd.read_parquet(events, columns=columns)
    except Exception as err:  # noqa: BLE001  pyarrow raises its own types for a partial or old table
        return {"error": f"cannot read {events}: {type(err).__name__}: {err}"}
    runs = df[df.name == "nc_exec_running"]
    if runs.empty:
        return {"error": "no graph executions in the system trace"}
    # With LNC=2 each execution appears once on each physical core of the logical core.
    runs = runs[runs.pcore_idx == runs.pcore_idx.value_counts().idxmax()]
    graphs = runs.extra_attributes_json.map(
        lambda s: json.loads(s or "{}").get("model_name", "?").removeprefix("module.neff_")
    )
    span_ns = int(df.end_ts.max() - df.start_ts.min())
    busy_ns = int(runs.duration_ns.sum())
    per_graph = (
        runs.assign(graph=graphs).groupby("graph").duration_ns.agg(["size", "sum", "mean"])
        .sort_values("sum", ascending=False).head(top)
    )
    copies = {}
    for name, key in (("dmem_buf_copyout", "device_to_host"), ("dmem_buf_copyin", "host_to_device")):
        sub = df[df.name == name]
        # The size is a number or a string, and is empty for some events.
        size = pd.to_numeric(sub.extra_attributes_json.map(lambda s: json.loads(s or "{}").get("size")), errors="coerce")
        copies[key] = {"count": len(sub), "ms": sub.duration_ns.sum() / 1e6, "gb": float(size.fillna(0).sum()) / 1e9}
    return {
        "span_ms": span_ns / 1e6,
        "executions": len(runs),
        "graphs": int(graphs.nunique()),
        "device_busy_ms": busy_ns / 1e6,
        "device_busy_pct": 100.0 * busy_ns / span_ns if span_ns else None,
        "mean_execution_us": busy_ns / len(runs) / 1e3,
        "collectives_ms": df[df.name == "cc_running"].duration_ns.sum() / 1e6,
        "copies": copies,
        "per_graph": [
            {"graph": g, "runs": int(r["size"]), "device_ms": r["sum"] / 1e6, "mean_us": r["mean"] / 1e3,
             "share_pct": 100.0 * r["sum"] / busy_ns}
            for g, r in per_graph.iterrows()
        ],
    }


def _weighted(rows: list[dict[str, Any]], get) -> float | None:
    total = sum(r["time_ms"] for r in rows)
    if not total:
        return None
    return sum(get(r) * r["time_ms"] for r in rows) / total


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Device-time-weighted means over the graphs of one session."""
    if not rows:
        return {}
    return {
        "graphs": len(rows),
        "time_ms": sum(r["time_ms"] for r in rows),
        "engine_pct": {k: _weighted(rows, lambda r, k=k: r["engine_pct"][k]) for k in ENGINES},
        **{f"{k}_pct": _weighted(rows, lambda r, k=k: r[f"{k}_pct"]) for k in ESTIMATES},
        "hbm_gb": sum(r["hbm_gb"] for r in rows),
        "spill_gb": sum(r["spill_gb"] for r in rows),
    }


def _f(v: Any, nd: int = 1) -> str:
    return "-" if v is None else f"{v:.{nd}f}"


def write_markdown(report: dict[str, Any], path: str, top: int) -> None:
    lines = [f"# NRT profiles: {report['root']}", ""]
    lines += [
        ("Engine columns are the percent of device time that each engine is active. MFU, MBU and HFU are "
        "neuron-explorer's estimates for each graph. All means are weighted by device time."),
        "",
        "## Sessions",
        "",
        ("| session | graphs | device ms | tensor | vector | scalar | gpsimd | dma | collectives | MFU | MBU | HBM GB "
        "| spill GB |"),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in report["sessions"]:
        a = s.get("aggregate") or {}
        if not a:
            note = "no graphs (system profile only)" if s.get("system") else "no graphs"
            lines.append(f"| {s['label']} | {s.get('error', note)} |" + " |" * 11)
            continue
        e = a["engine_pct"]
        lines.append(
            f"| {s['label']} | {a['graphs']} | {_f(a['time_ms'])} | "
            + " | ".join(_f(e[k]) for k in ENGINES)
            + f" | {_f(a['mfu_pct'])} | {_f(a['mbu_pct'])} | {_f(a['hbm_gb'], 2)} | {_f(a['spill_gb'], 2)} |"
        )
    rows = sorted(report["graphs"], key=lambda r: r["time_ms"], reverse=True)[:top]
    lines += [
        "",
        f"## Top {len(rows)} graphs by device time",
        "",
        ("| session | graph | ms | active | busiest | tensor | vector | dma | collectives | MFU | MBU | HBM GB/s "
        "| spill GB | util limit |"),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        e = r["engine_pct"]
        lines.append(
            f"| {r['session']} | {r['graph']} | {_f(r['time_ms'], 2)} | {_f(r['active_pct'])} | {r['busiest'] or '-'} "
            f"| {_f(e['tensor'])} | {_f(e['vector'])} | {_f(e['dma'])} | {_f(e['collectives'])} "
            f"| {_f(r['mfu_pct'])} | {_f(r['mbu_pct'])} | {_f(r['hbm_gb_per_s'])} | {_f(r['spill_gb'], 3)} "
            f"| {_f(r.get('util_limit_pct'))} |"
        )
    systems = [s for s in report["sessions"] if s.get("system")]
    if systems:
        lines += [
            "",
            "## System profiles",
            "",
            "Per-graph engine, MFU and MBU data needs the device profile (`neuron_device`).",
            "",
            "| session | duration s | executions | model switches | collectives | tensor writes | tensor reads |",
            "|---|---|---|---|---|---|---|",
        ]
        for s in systems:
            y = s["system"]
            lines.append(
                f"| {s['label']} | {_f(y['duration_s'], 2)} | " + " | ".join(str(y[k]) for k in SYSTEM_EVENTS) + " |"
            )
    timelines = [s for s in report["sessions"] if s.get("timeline") and "error" not in s["timeline"]]
    if timelines:
        lines += [
            "",
            "## Device timeline (system trace)",
            "",
            ("The system trace records every graph execution on the device. Host time is the part of the traced "
            "window with no graph running: graph launch, synchronization and host work. The trace buffer "
            "limits the window, so it can be shorter than the profiled call."),
            "",
            ("| session | window ms | executions | graphs | device busy ms | busy % | mean execution µs "
            "| collectives ms | device→host copies | copy ms | copy GB |"),
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for s in timelines:
            t, c = s["timeline"], s["timeline"]["copies"]["device_to_host"]
            lines.append(
                f"| {s['label']} | {_f(t['span_ms'])} | {t['executions']} | {t['graphs']} | {_f(t['device_busy_ms'])} "
                f"| {_f(t['device_busy_pct'])} | {_f(t['mean_execution_us'])} | {_f(t['collectives_ms'])} "
                f"| {c['count']} | {_f(c['ms'])} | {_f(c['gb'], 2)} |"
            )
        for s in timelines:
            lines += [
                "",
                f"### Graphs by device time: {s['label']}",
                "",
                "| graph | runs | device ms | mean µs | share % |",
                "|---|---|---|---|---|",
            ]
            lines += [
                f"| {g['graph']} | {g['runs']} | {_f(g['device_ms'])} | {_f(g['mean_us'])} | {_f(g['share_pct'])} |"
                for g in s["timeline"]["per_graph"]
            ]
    traces = [s["perfetto"] for s in report["sessions"] if s.get("perfetto")]
    if traces:
        lines += ["", "## Perfetto traces", ""] + [f"- {t}" for t in traces]
    with open(path, "w") as handle:
        handle.write("\n".join(lines) + "\n")


def build(
    root: str, explorer: str, timeout: float, perfetto: bool, force: bool, jobs: int, top: int = 30, events: bool = True
) -> dict[str, Any]:
    sessions = find_sessions(root)
    with ThreadPoolExecutor(max_workers=max(jobs, 1)) as pool:
        results = list(pool.map(lambda s: summarize_session(s, explorer, timeout, perfetto, force), sessions))
        lines = list(pool.map(lambda s: timeline(s, explorer, timeout, force, top), sessions)) if events else []
    report: dict[str, Any] = {"root": root, "sessions": [], "graphs": []}
    for index, res in enumerate(results):
        label = os.path.relpath(res["session"], root)
        rows = graph_rows(res.get("summary") or {}, label)
        entry = {"label": label, "aggregate": aggregate(rows), "system": system_summary(res.get("summary") or {})}
        if lines:
            entry["timeline"] = lines[index]
        for key in ("error", "stderr", "perfetto", "perfetto_error"):
            if key in res:
                entry[key] = res[key]
        report["sessions"].append(entry)
        report["graphs"] += rows
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="the profile root, for example <RUN_DIR>/bench/profile")
    ap.add_argument("--explorer", default=shutil.which("neuron-explorer") or "/opt/aws/neuron/bin/neuron-explorer")
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds per neuron-explorer call")
    ap.add_argument("--jobs", type=int, default=4, help="sessions processed at the same time")
    ap.add_argument("--top", type=int, default=30, help="graphs in the top-graphs table")
    ap.add_argument("--perfetto", action="store_true", help="also write a Perfetto trace of each session")
    ap.add_argument("--force", action="store_true", help="ignore the cached summary.json and system_tables files")
    ap.add_argument("--no-timeline", action="store_true", help="skip the per-execution system-trace breakdown")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        print(f"no profile directory: {root}")
        return 1
    report = build(root, args.explorer, args.timeout, args.perfetto, args.force, args.jobs, args.top, not args.no_timeline)
    with open(os.path.join(root, "profile_summary.json"), "w") as handle:
        json.dump(report, handle, indent=1)
    write_markdown(report, os.path.join(root, "profile_summary.md"), args.top)
    failed = sum(1 for s in report["sessions"] if "error" in s)
    sessions, graphs = len(report["sessions"]), len(report["graphs"])
    print(f"{sessions} sessions, {graphs} graphs, {failed} failed: {root}/profile_summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
