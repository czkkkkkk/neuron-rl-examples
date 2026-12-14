"""Rollout-only benchmark on one node: vllm-neuron replicas + one uni-agent driver per concurrency level.

    python rollout.py --recipe swe_rebench_16k --runtime trn2_qwen3_32b --data /data/.../train.parquet --model-dir /models/Qwen3-32B \
        --run-dir /runs/<run> [--node-index 0 --node-count 1] [--levels 64] [--prefix-caching]

Starts ``replicas_per_node`` OpenAI servers on 127.0.0.1 (TP from the runtime, each on its own cores), the first
alone so the others load its compiled graphs, then for each concurrency level runs the first
``train_batch_size`` prompts x ``rollout.n`` samples (this node's share of them) through ``tools/proxy.py``.
Per level it records Prometheus deltas summed over the replicas, occupancy every 5 s, decode step times from
the servers' stats lines and per-episode timings. Writes ``<run>/node<i>/rollout.json`` and ``episodes.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
from omegaconf import OmegaConf

BENCH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BENCH / "tools"))
import episodes as episodes_mod  # noqa: E402
import bench_profile as profile_mod  # noqa: E402
import rollout_metrics as rm  # noqa: E402
import task_config  # noqa: E402

BASE_PORT = 18100


def log(msg: str) -> None:
    print(f"[rollout {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            return r.status == 200
    except OSError:
        return False


class Replicas:
    def __init__(self, args, profile, out: Path):
        self.args, self.profile, self.out = args, profile, out
        bench, rollout = profile.swe_bench, profile.actor_rollout_ref.rollout
        self.count = args.replicas or int(bench.replicas_per_node)
        self.tp = int(rollout.tensor_model_parallel_size)
        self.ports = [BASE_PORT + 1 + i for i in range(self.count)]
        self.procs: list[subprocess.Popen] = []
        self.logs = [out / f"replica{i}.log" for i in range(self.count)]

    def command(self, index: int) -> tuple[list[str], dict]:
        rollout, bench = self.profile.actor_rollout_ref.rollout, self.profile.swe_bench
        neuron = OmegaConf.to_container(rollout.engine_kwargs.vllm.additional_config.neuron_config)
        python = os.environ.get("VERL_NEURON_ROLLOUT_PYTHON") or os.environ["VERL_NEURON_PYTHON"]
        cmd = [
            python,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.ports[index]),
            "--model",
            str(self.args.model_dir),
            "--served-model-name",
            str(bench.served_model_name),
            "--dtype",
            "bfloat16",
            "--tensor-parallel-size",
            str(self.tp),
            "--max-model-len",
            str(rollout.max_model_len),
            "--max-num-seqs",
            str(rollout.max_num_seqs),
            "--max-num-batched-tokens",
            str(rollout.max_num_batched_tokens),
            "--enable-chunked-prefill",
            "--enable-prefix-caching" if self.args.prefix_caching else "--no-enable-prefix-caching",
            "--enable-auto-tool-choice",
            *map(str, bench.server_args),
            "--additional-config",
            json.dumps({"neuron_config": neuron}),
            "--generation-config",
            "vllm",
            "--disable-uvicorn-access-log",
            "--seed",
            # Distinct per replica: with one shared seed, a group's samples on different replicas can be identical.
            str(1000 * self.args.node_index + index),
        ]
        first = index * self.tp
        env = dict(os.environ)
        env.update(
            {
                "NEURON_VISIBLE_DEVICES": f"{first}-{first + self.tp - 1}",
                "VLLM_PLUGINS": "neuron",
                "VLLM_NEURON_BACKEND": "neuron_native",
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                "NEURON_ENFORCE_NKI_LNC_CONSISTENCY": "0",
                "NEURON_RT_MAP_HBM": "1",
                "NEURON_RT_ENABLE_P2P": "0",
                "TORCH_CACHING_PRECOMPILE": "0",
                "HF_HUB_OFFLINE": "1",
                "OMP_NUM_THREADS": "4",
                "NEURON_COMPILE_CACHE_URL": f"/cache/neuron-compile-cache/{bench.model}",
                "VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION": str(bench.kv_cap_fraction),
                **{k: str(v) for k, v in (bench.server_env or {}).items()},
            }
        )
        return cmd, env

    def start(self, index: int) -> None:
        cmd, env = self.command(index)
        (self.out / f"replica{index}.cmd").write_text(shlex.join(cmd) + "\n")
        self.procs.append(
            subprocess.Popen(
                cmd, env=env, stdout=open(self.logs[index], "w"), stderr=subprocess.STDOUT, start_new_session=True
            )
        )

    def wait(self, indices, deadline_s: float) -> None:
        t0 = time.time()
        pending = set(indices)
        while pending:
            for i in list(pending):
                if self.procs[i].poll() is not None:
                    tail = "".join(self.logs[i].read_text(errors="replace").splitlines(True)[-30:])
                    raise SystemExit(f"replica {i} exited with {self.procs[i].returncode}:\n{tail}")
                if healthy(self.ports[i]):
                    pending.discard(i)
            if time.time() - t0 > deadline_s:
                raise SystemExit(f"replicas {sorted(pending)} not ready after {deadline_s:.0f} s")
            time.sleep(10)

    def urls(self, path: str) -> list[str]:
        return [f"http://127.0.0.1:{p}{path}" for p in self.ports]

    def stop(self) -> None:
        for proc in self.procs:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
        for proc in self.procs:
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)


def warm(port: int, name: str) -> None:
    body = json.dumps({"model": name, "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 16})
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=body.encode(), headers={"Content-Type": "application/json"}
    )
    urllib.request.urlopen(request, timeout=1800).read()


def sample_occupancy(urls: list[str], path: Path, stop: threading.Event) -> None:
    with path.open("w") as out:
        while not stop.is_set():
            running = waiting = 0.0
            for url in urls:
                m = rm.parse(rm.fetch(url, timeout=5))
                running += sum(v for (n, _), v in m.items() if n == "vllm:num_requests_running")
                waiting += sum(v for (n, _), v in m.items() if n == "vllm:num_requests_waiting")
            out.write(f"{time.time():.1f} {running:g} {waiting:g}\n")
            out.flush()
            stop.wait(5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    profile_mod.add_arguments(parser)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--node-index", type=int, default=0)
    parser.add_argument("--node-count", type=int, default=1)
    parser.add_argument(
        "--levels", default="", help="Comma list of node concurrency levels (default: replicas x max_num_seqs)"
    )
    parser.add_argument("--prompts", type=int, help="Prompts per level across all nodes (default: train_batch_size)")
    parser.add_argument("--replicas", type=int, help="Override replicas_per_node")
    parser.add_argument("--prefix-caching", action="store_true")
    parser.add_argument("--max-steps", type=int, help="Override the recipe's agent turns (smoke tests)")
    parser.add_argument("--ready-timeout", type=float, default=4 * 3600)
    args = parser.parse_args()

    profile = profile_mod.load(args.recipe, args.runtime)
    rollout, bench = profile.actor_rollout_ref.rollout, profile.swe_bench
    out = args.run_dir / f"node{args.node_index}"
    out.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or args.run_dir.name
    tc = out / "task_config.yaml"
    tasks = task_config.build(args.recipe, args.runtime, run_id)
    if args.max_steps:
        tasks[0]["agent"]["max_steps"] = args.max_steps
    tc.write_text(__import__("yaml").safe_dump(tasks, sort_keys=False))

    prompts = args.prompts or int(profile.data.train_batch_size)
    table = pq.read_table(args.data).slice(0, prompts)
    mine = [i for i in range(table.num_rows) if i % args.node_count == args.node_index]
    shard = out / "prompts.parquet"
    pq.write_table(table.take(mine), shard)
    n = int(rollout.n)

    replicas = Replicas(args, profile, out)
    levels = [int(x) for x in args.levels.split(",") if x] or [replicas.count * int(rollout.max_num_seqs)]
    result = {
        "recipe": args.recipe,
        "runtime": args.runtime,
        "node_index": args.node_index,
        "node_count": args.node_count,
        "replicas": replicas.count,
        "prefix_caching": args.prefix_caching,
        "prompts": len(mine),
        "samples_per_prompt": n,
        "startup": {},
        "levels": {},
    }
    proxy = None
    try:
        t0 = time.time()
        replicas.start(0)
        replicas.wait([0], args.ready_timeout)
        result["startup"]["first_replica_ready_s"] = round(time.time() - t0, 1)
        log(f"replica 0 ready after {result['startup']['first_replica_ready_s']} s")
        for i in range(1, replicas.count):
            replicas.start(i)
        replicas.wait(range(replicas.count), args.ready_timeout)
        result["startup"]["all_replicas_ready_s"] = round(time.time() - t0, 1)
        for port in replicas.ports:
            warm(port, str(bench.served_model_name))
        result["startup"]["warm_s"] = round(time.time() - t0, 1)
        log(f"{replicas.count} replicas ready after {result['startup']['all_replicas_ready_s']} s")

        proxy_port = BASE_PORT
        proxy = subprocess.Popen(
            [
                sys.executable,
                str(BENCH / "tools" / "proxy.py"),
                "--port",
                str(proxy_port),
                *[f"http://127.0.0.1:{p}" for p in replicas.ports],
            ],
            stdout=open(out / "proxy.log", "w"),
            stderr=subprocess.STDOUT,
        )
        time.sleep(3)
        driver = (
            Path(os.environ.get("UNI_AGENT_DIR", "/opt/verl/sources/uni-agent"))
            / "examples/inference/parallel_infer_api.py"
        )
        python = os.environ["VERL_NEURON_PYTHON"]
        for level in levels:
            d = out / f"c{level}"
            d.mkdir(exist_ok=True)
            offsets = [p.stat().st_size for p in replicas.logs]
            stop = threading.Event()
            sampler = threading.Thread(
                target=sample_occupancy, args=(replicas.urls("/metrics"), d / "occupancy.txt", stop)
            )
            sampler.start()
            start_metrics = "\n".join(rm.fetch(u) for u in replicas.urls("/metrics"))
            (d / "metrics_start.txt").write_text(start_metrics)
            ts = time.time()
            env = dict(os.environ, NUM_WORKERS=str(min(level, 16)), HF_HUB_OFFLINE="1")
            cmd = [
                python,
                str(driver),
                "--data-path",
                str(shard),
                "--n",
                str(n),
                "--task-config",
                str(tc),
                "--base-url",
                f"http://127.0.0.1:{proxy_port}/v1",
                "--model",
                str(bench.served_model_name),
                "--api-key",
                "EMPTY",
                "--concurrency",
                str(level),
                "--log-dir",
                str(d / "logs"),
                "--result-path",
                str(d / "result.json"),
            ]
            log(f"level c{level}: {len(mine)} prompts x {n} samples")
            driver = subprocess.Popen(
                cmd, env=env, stdout=open(d / "driver.log", "w"), stderr=subprocess.STDOUT, start_new_session=True
            )
            try:  # a hung episode must not hold the level: same bound as the RL session timeout
                rc = driver.wait(timeout=float(bench.episode_timeout_s) + 600)
            except subprocess.TimeoutExpired:
                os.killpg(driver.pid, signal.SIGTERM)
                rc = "timeout"
                log(f"level c{level}: driver stopped after the {bench.episode_timeout_s} s episode timeout")
            wall = time.time() - ts
            end_metrics = "\n".join(rm.fetch(u) for u in replicas.urls("/metrics"))
            (d / "metrics_end.txt").write_text(end_metrics)
            stop.set()
            sampler.join()
            window = d / "replica_stats.log"
            with window.open("w") as w:
                for path, offset in zip(replicas.logs, offsets):
                    with path.open(errors="replace") as f:
                        f.seek(offset)
                        w.write(f.read())
            summary = rm.summarize(start_metrics, end_metrics, rm.read_occupancy(d / "occupancy.txt"), wall)
            summary["decode_step"] = rm.decode_rate([window])
            summary["driver_rc"] = rc
            eps = episodes_mod.collect(d / "logs")
            for e in eps:
                e["step"] = f"c{level}"
            summary["episodes"] = len(eps)
            summary["episodes_unfinished"] = len(mine) * n - sum(1 for e in eps if e["termination"])
            summary["episodes_per_hour"] = round(3600 * len(eps) / wall, 2) if wall else None
            result["levels"][f"c{level}"] = summary
            with (out / "episodes.csv").open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=episodes_mod.FIELDS)
                if f.tell() == 0:
                    writer.writeheader()
                writer.writerows(eps)
            (out / "rollout.json").write_text(json.dumps(result, indent=1) + "\n")
            log(f"level c{level}: {len(eps)} episodes in {wall:.0f} s (driver rc={rc})")
    finally:
        if proxy is not None:
            proxy.terminate()
        replicas.stop()
        (out / "rollout.json").write_text(json.dumps(result, indent=1) + "\n")
    print("ROLLOUT_DONE", out)


if __name__ == "__main__":
    main()
