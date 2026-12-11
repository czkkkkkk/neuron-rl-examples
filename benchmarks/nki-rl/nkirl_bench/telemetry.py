# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Sample every node of the Ray cluster while a run is in progress.

    python -m nkirl_bench.telemetry <out dir> [--period 10]

One sampler actor runs on each alive node, pinned there and holding no resources. It writes:

* ``neuron_monitor_<host>.jsonl``: one line per neuron-monitor report, ``<epoch> <json>``. The JSON
  holds per NeuronCore the utilization (%) and ``effective_flops``, the device memory in use and the
  number of completed executions, summed over the runtimes on the node. ``--raw`` keeps the full
  report instead, which is about 2 MB per sample on a 64-core node;
* ``host_<host>.txt``: ``<epoch> <used bytes> <available bytes> <1-min load>`` every 30 s.

The process stays in the foreground; stop it with SIGTERM, and the samplers and their neuron-monitor
child processes stop with it.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import signal
import socket
import subprocess
import threading
import time

MONITOR = "/opt/aws/neuron/bin/neuron-monitor"


def _die_with_parent() -> None:
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


def compact(report: dict) -> dict:
    util: dict[str, float] = {}
    flops: dict[str, float] = {}
    device_bytes = 0
    completed = 0
    for runtime in report.get("neuron_runtime_data") or []:
        data = runtime.get("report", {})
        for core, counters in data.get("neuroncore_counters", {}).get("neuroncores_in_use", {}).items():
            util[core] = max(util.get(core, 0.0), float(counters.get("neuroncore_utilization") or 0.0))
            flops[core] = max(flops.get(core, 0.0), float(counters.get("effective_flops") or 0.0))
        device_bytes += int(data.get("memory_used", {}).get("neuron_runtime_used_bytes", {}).get("neuron_device") or 0)
        completed += int(data.get("execution_stats", {}).get("execution_summary", {}).get("completed") or 0)
    return {"util": util, "flops": flops, "device_bytes": device_bytes, "completed": completed}


def _host_sampler(path: str, stop: threading.Event) -> None:
    with open(path, "a") as out:
        while not stop.is_set():
            info = {}
            with open("/proc/meminfo") as handle:
                for line in handle:
                    key, value = line.split(":", 1)
                    info[key] = int(value.split()[0]) * 1024
            with open("/proc/loadavg") as handle:
                load = handle.read().split()[0]
            used = info["MemTotal"] - info["MemAvailable"]
            out.write(f"{time.time():.3f} {used} {info['MemAvailable']} {load}\n")
            out.flush()
            stop.wait(30)


class Sampler:
    def __init__(self, out_dir: str, period: str, raw: bool = False) -> None:
        os.makedirs(out_dir, exist_ok=True)
        self.raw = raw
        self.host = socket.gethostname().split(".")[0]
        self.stop = threading.Event()
        self.threads = [
            threading.Thread(
                target=_host_sampler, args=(os.path.join(out_dir, f"host_{self.host}.txt"), self.stop), daemon=True
            )
        ]
        self.proc = None
        monitor = MONITOR if os.path.exists(MONITOR) else shutil.which("neuron-monitor")
        if monitor:
            config = os.path.join(out_dir, f"neuron_monitor_{self.host}.config.json")
            with open(config, "w") as handle:
                json.dump(
                    {
                        "period": period,
                        "neuron_runtimes": [
                            {
                                "tag_filter": ".*",
                                "metrics": [
                                    {"type": "neuroncore_counters"},
                                    {"type": "memory_used"},
                                    {"type": "execution_stats"},
                                ],
                            }
                        ],
                        "system_metrics": [{"type": "memory_info"}],
                    },
                    handle,
                )
            self.proc = subprocess.Popen(
                [monitor, "-c", config],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                preexec_fn=_die_with_parent,  # noqa: PLW1509
            )
            self.threads.append(
                threading.Thread(
                    target=self._stamp, args=(os.path.join(out_dir, f"neuron_monitor_{self.host}.jsonl"),), daemon=True
                )
            )
        for thread in self.threads:
            thread.start()

    def _stamp(self, path: str) -> None:
        with open(path, "a") as out:
            for line in self.proc.stdout:
                now = time.time()
                if not self.raw:
                    try:
                        line = json.dumps(compact(json.loads(line)), separators=(",", ":")) + "\n"
                    except json.JSONDecodeError:
                        continue
                out.write(f"{now:.3f} {line}")
                out.flush()

    def describe(self) -> dict:
        return {"host": self.host, "neuron_monitor": self.proc is not None}

    def shutdown(self) -> None:
        self.stop.set()
        if self.proc is not None:
            self.proc.terminate()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--period", default="10s")
    ap.add_argument("--raw", action="store_true", help="keep the full neuron-monitor reports")
    args = ap.parse_args()

    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    # Every node mounts the repository at the same path, so the samplers import this module from it.
    package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ray.init(
        address=os.environ.get("RAY_ADDRESS", "auto"),
        namespace="nki_rl_bench",
        log_to_driver=False,
        runtime_env={"env_vars": {"PYTHONPATH": package_root}},
    )
    # After ray.init, which installs its own SIGTERM handler.
    done = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    signal.signal(signal.SIGINT, lambda *_: done.set())
    remote = ray.remote(num_cpus=0)(Sampler)
    samplers = [
        remote.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node["NodeID"], soft=False)).remote(
            os.path.abspath(args.out_dir), args.period, args.raw
        )
        for node in ray.nodes()
        if node["Alive"]
    ]
    print(json.dumps(ray.get([s.describe.remote() for s in samplers])), flush=True)
    done.wait()
    ray.get([s.shutdown.remote() for s in samplers], timeout=30)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
