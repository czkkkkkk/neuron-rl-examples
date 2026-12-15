# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Run the recipe's rollout alone: verl's agent loop on the dataset's prompts, with the tool and the reward.

    NKIRL_MAIN_MODULE=nkirl_bench.agent_rollout bash run_ray.sh [options] [hydra overrides...]

``run_rollout.sh`` calls it this way. It takes the training config and starts what the trainer starts for
rollout, and nothing else: the standalone replicas of ``actor_rollout_ref.rollout`` (``rollout.nnodes``
nodes), the reward loop workers and the agent loop workers. The actor, the weight sync and the trainer
are not started, so the replicas serve the weights in ``actor_rollout_ref.model.path``.

The tool sends ``NKIRL_BENCH_PROMPTS`` prompts (default ``data.train_batch_size``) of ``data.train_files``
in the dataloader's order, each as one group of ``rollout.n`` trajectories, as the trainer prepares them.
At most ``NKIRL_BENCH_INFLIGHT`` groups (default: all of them) run at a time; a new group starts when
one ends. With all groups at once, the time is that of one gen phase of the sync trainer. With fewer,
it is closer to the separate_async trainer, which feeds prompts as trajectories end.
``NKIRL_BENCH_REWARD=0`` skips the reward.

It writes ``rollout.json`` (every number) and ``rollout.md`` in the working directory. With the call trace
(``NKIRL_BENCH_TRACE_DIR``) and the telemetry, it also reports the replicas, as ``analyze.py`` does for one
gen phase.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import statistics
import time
import uuid
from typing import Any

import hydra
import numpy as np
import ray
from omegaconf import DictConfig, OmegaConf

from nkirl_bench import analyze, hardware, model_cost


def _ray_init(config: DictConfig) -> None:
    """The same as verl.trainer.main_ppo.run_ppo."""
    from verl.trainer.constants_ppo import get_ppo_ray_runtime_env

    if ray.is_initialized():
        return
    ray_init = config.ray_kwargs.get("ray_init", {})
    runtime_env = OmegaConf.merge(get_ppo_ray_runtime_env(config), ray_init.get("runtime_env", {}))
    ray.init(**OmegaConf.to_container(OmegaConf.create({**ray_init, "runtime_env": runtime_env})))


def _groups(config: DictConfig, prompts: int) -> list:
    """The first ``prompts`` prompts, each repeated ``rollout.n`` times as the trainer does."""
    from torchdata.stateful_dataloader import StatefulDataLoader
    from verl.protocol import DataProto
    from verl.trainer.ppo.utils import create_rl_dataset, create_rl_sampler
    from verl.utils.config import omega_conf_to_dataclass
    from verl.utils.dataset.rl_dataset import collate_fn

    model = omega_conf_to_dataclass(config.actor_rollout_ref.model)
    dataset = create_rl_dataset(config.data.train_files, config.data, model.tokenizer, model.processor, is_train=True)
    loader = StatefulDataLoader(
        dataset=dataset,
        batch_size=1,
        num_workers=0,
        drop_last=True,
        collate_fn=collate_fn,
        sampler=create_rl_sampler(config.data, dataset),
    )
    n = config.actor_rollout_ref.rollout.n
    groups = []
    for batch_dict in loader:
        if len(groups) == prompts:
            break
        batch = DataProto.from_single_dict(batch_dict)
        batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4())], dtype=object)
        gen = batch.pop(batch_keys=[], non_tensor_batch_keys=list(batch.non_tensor_batch.keys()))
        gen.meta_info["global_steps"] = 1
        gen = gen.repeat(repeat_times=n, interleave=True)
        first = len(groups) * n
        gen.non_tensor_batch["priority"] = np.arange(first, first + n, dtype=np.int64)
        groups.append(gen)
    if len(groups) < prompts:
        raise ValueError(f"{config.data.train_files} has {len(groups)} usable prompts; {prompts} were asked for")
    return groups


async def _run(workers: list, groups: list, inflight: int) -> list[dict[str, Any]]:
    """One agent-loop call per trajectory: the reward's extra fields differ between trajectories, and
    verl's batch postprocess needs the same fields in every row of a call."""
    slots = asyncio.Semaphore(inflight)

    async def trajectory(k: int, part) -> dict[str, Any]:
        started = time.time()
        try:
            out, error = await workers[k % len(workers)].generate_sequences.remote(part), None
        except Exception as exc:  # noqa: BLE001 - one failed trajectory must not drop the others
            out, error = None, repr(exc)[-2000:]
        return {"start": started, "end": time.time(), "out": out, "error": error}

    async def group(i: int, batch) -> list[dict[str, Any]]:
        async with slots:
            admitted = time.time()
            parts = batch.chunk(len(batch))
            done = await asyncio.gather(*(trajectory(i * len(parts) + j, p) for j, p in enumerate(parts)))
            return [{"group": i, "group_start": admitted, **r} for r in done]

    return [r for g in await asyncio.gather(*(group(i, b) for i, b in enumerate(groups))) for r in g]


def _scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    return value if isinstance(value, (int, float, str, bool)) or value is None else None


def _trajectories(results: list[dict[str, Any]], t0: float) -> list[dict[str, Any]]:
    rows = []
    group_end: dict[int, float] = {}
    for r in results:
        group_end[r["group"]] = max(group_end.get(r["group"], 0.0), r["end"])
    for r in results:
        row = {
            "group": r["group"],
            "group_start_s": r["group_start"] - t0,
            "group_end_s": group_end[r["group"]] - t0,
            "start_s": r["start"] - t0,
            "end_s": r["end"] - t0,
            "error": r["error"],
        }
        out = r["out"]
        if out is not None:
            prompt_len = out.batch["prompts"].shape[1]
            mask = out.batch["attention_mask"][0]
            info = out.non_tensor_batch.get("extra_info")
            extra = info[0] if info is not None and isinstance(info[0], dict) else {}
            metrics = out.meta_info["metrics"][0]
            source = out.non_tensor_batch.get("data_source")
            row.update(
                {
                    "data_source": _scalar(source[0]) if source is not None else None,
                    "kernel_name": extra.get("kernel_name"),
                    "prompt_tokens": int(mask[:prompt_len].sum()),
                    "response_tokens": int(mask[prompt_len:].sum()),
                    "generated_tokens": int(out.batch["response_mask"][0].sum()),
                    "turns": int(out.non_tensor_batch["__num_turns__"][0]),
                    "score": float(out.batch["rm_scores"][0].sum()) if "rm_scores" in out.batch else None,
                    **{
                        k: metrics.get(k)
                        for k in ("generate_sequences", "tool_calls", "compute_score", "num_preempted")
                    },
                }
            )
            for key in out.meta_info.get("reward_extra_keys") or []:
                value = _scalar(out.non_tensor_batch[key][0]) if key in out.non_tensor_batch else None
                if value is not None:
                    row[f"reward/{key}"] = value
        rows.append(row)
    return rows


def _summary(rows: list[dict], wall: float) -> dict[str, Any]:
    gen = [r.get("generated_tokens") or 0 for r in rows]
    ends = [r["end_s"] for r in rows]
    scores = [r["score"] for r in rows if r.get("score") is not None]
    out_failed = sum(1 for r in rows if r["error"])
    out = {
        "trajectories": len(rows),
        "failed": out_failed,
        "wall_s": wall,
        "generated_tokens_total": sum(gen),
        "otps": sum(gen) / wall if wall > 0 else None,
        "trajectories_per_hour": 3600 * (len(rows) - out_failed) / wall if wall > 0 else None,
        "straggler_tail_s": wall - (analyze._pct(ends, 0.9) or 0.0),
        "mean_score": statistics.fmean(scores) if scores else None,
    }
    for key in (
        "prompt_tokens",
        "response_tokens",
        "generated_tokens",
        "turns",
        "generate_sequences",
        "tool_calls",
        "compute_score",
        "num_preempted",
    ):
        # verl reports num_preempted = -1 when the server does not count preemptions.
        out[key] = analyze._dist([float(r[key]) for r in rows if r.get(key) is not None and r[key] != -1])
    out["group_s"] = analyze._dist(sorted({r["group"]: r["group_end_s"] - r["group_start_s"] for r in rows}.values()))
    return out


def _replicas(config: DictConfig, t0: float, t1: float) -> dict[str, Any]:
    """The call trace and the telemetry of the window, with analyze.py's functions for one gen phase."""
    run_dir = os.getcwd()
    rollout = config.actor_rollout_ref.rollout
    window = {"_step": 1, "rollout": (t0, t1), "rollout_window": "gen", "step": (t0, t1), "phases": {"gen": [(t0, t1)]}}
    kernels, _, gens = analyze.load_trace(run_dir)
    model_dir = config.actor_rollout_ref.model.path
    model = model_cost.from_model_dir(model_dir) if os.path.exists(os.path.join(model_dir, "config.json")) else None
    chip = hardware.chip(os.getenv("NKIRL_BENCH_CHIP", "trn2"))
    cfg = {
        "rollout_tp": rollout.tensor_model_parallel_size,
        "rollout_max_num_seqs": rollout.max_num_seqs,
        "rollout_max_running": analyze.max_running(run_dir, rollout.max_num_seqs),
    }
    out: dict[str, Any] = {}
    if gens:
        out["generation"] = (analyze.generation_summary(gens, [window]) or [None])[0]
        out["throughput"] = (analyze.rollout_throughput(gens, [window], model, chip, cfg) or [None])[0]
    if kernels:
        out["profiler"] = analyze.profiler_summary(kernels, [window])
    monitor = analyze.load_monitor(run_dir)
    if monitor:
        out["neuron_monitor"] = analyze.monitor_by_phase(monitor, [window], chip)
    return out


def _fmt(value: Any, nd: int = 1) -> str:
    return analyze._fmt(value, nd)


def _markdown(result: dict[str, Any], path: str) -> None:
    s, layout = result["summary"], result["layout"]
    lines = [
        "# NKIRL rollout benchmark",
        "",
        (
            f"{layout['replicas']} replicas at TP={layout['tp']}, max_model_len {layout['max_model_len']}, "
            f"max_num_seqs {layout['max_num_seqs']} (at most {layout.get('max_running')} running), "
            f"response_length {layout['response_length']}. "
            f"{layout['prompts']} prompts x n={layout['n']}, at most {layout['inflight']} prompts at a time, "
            f"reward {'on' if layout['reward'] else 'off'}."
        ),
        "",
    ]
    lines += analyze._table(
        [
            "Wall (s)",
            "Trajectories",
            "Failed",
            "Generated tokens",
            "OTPS",
            "Trajectories / h",
            "Tail after 90% (s)",
            "Score",
        ],
        [
            [
                _fmt(s["wall_s"]),
                str(s["trajectories"]),
                str(s["failed"]),
                str(s["generated_tokens_total"]),
                _fmt(s["otps"]),
                _fmt(s["trajectories_per_hour"]),
                _fmt(s["straggler_tail_s"]),
                _fmt(s["mean_score"], 3),
            ]
        ],
    )
    lines += ["", "Per trajectory:", ""]
    rows = []
    for key, label in (
        ("prompt_tokens", "Prompt tokens"),
        ("response_tokens", "Response tokens (with tool output)"),
        ("generated_tokens", "Generated tokens"),
        ("turns", "Turns (assistant and tool messages)"),
        ("generate_sequences", "Generate time (s)"),
        ("tool_calls", "Tool time (s)"),
        ("compute_score", "Reward time (s)"),
        ("num_preempted", "Preemptions"),
    ):
        d = s[key]
        rows.append([label] + [_fmt(d.get(q)) for q in ("mean", "p50", "p90", "max")])
    lines += analyze._table(["", "Mean", "p50", "p90", "Max"], rows)
    replicas = result.get("replicas") or {}
    t, g = replicas.get("throughput"), replicas.get("generation")
    if t and g:
        lines += ["", "Replicas (from the call trace):", ""]
        lines += analyze._table(
            [
                "Replicas seen",
                "Busy share",
                "Running seqs",
                "OTPS per replica (busy)",
                "MFU (est.)",
                "MBU (est.)",
                "Fleet idle (s)",
            ],
            [
                [
                    str(t["replicas_seen"]),
                    analyze._pct_fmt(g["server_busy_share"].get("mean")),
                    _fmt(t["mean_running_per_replica"].get("mean")),
                    _fmt(t["otps_per_replica_busy"].get("mean")),
                    analyze._pct_fmt(t["mfu_est"].get("mean")),
                    analyze._pct_fmt(t["mbu_est"].get("mean")),
                    _fmt(g["fleet_idle_s"]),
                ]
            ],
        )
    with open(path, "w") as handle:
        handle.write("\n".join(lines) + "\n")


@hydra.main(config_path=None, config_name=None, version_base=None)
def main(config: DictConfig) -> None:
    from verl.experimental.agent_loop import AgentLoopManager
    from verl.experimental.reward_loop import RewardLoopManager
    from verl.utils.device import auto_set_device
    from verl.workers.rollout.llm_server import LLMServerManager

    auto_set_device(config)
    OmegaConf.resolve(config)
    rollout = config.actor_rollout_ref.rollout
    prompts = int(os.getenv("NKIRL_BENCH_PROMPTS") or config.data.train_batch_size)
    inflight = int(os.getenv("NKIRL_BENCH_INFLIGHT") or prompts)
    reward = os.getenv("NKIRL_BENCH_REWARD", "1") == "1"
    groups = _groups(config, prompts)

    _ray_init(config)
    started = time.time()
    servers = LLMServerManager.create(config=config)
    servers_s = time.time() - started
    handles = RewardLoopManager(config=config).reward_loop_worker_handles if reward else None
    agents = AgentLoopManager.create(
        config=config, llm_client=servers.get_client(), teacher_client=None, reward_loop_worker_handles=handles
    )
    print(f"agent_rollout: {len(servers.rollout_replicas)} replicas up in {servers_s:.0f} s", flush=True)

    t0 = time.time()
    results = asyncio.run(_run(agents.agent_loop_workers, groups, inflight))
    t1 = time.time()
    rows = _trajectories(results, t0)
    result = {
        "host": socket.gethostname(),
        "layout": {
            "replicas": len(servers.rollout_replicas),
            "tp": rollout.tensor_model_parallel_size,
            "max_model_len": rollout.max_model_len,
            "max_num_seqs": rollout.max_num_seqs,
            "max_running": analyze.max_running(os.getcwd(), rollout.max_num_seqs),
            "response_length": rollout.response_length,
            "max_assistant_turns": rollout.multi_turn.max_assistant_turns,
            "n": rollout.n,
            "prompts": prompts,
            "inflight": inflight,
            "reward": reward,
            "train_files": str(config.data.train_files),
            "kv_admission": os.getenv("VLLM_NEURON_KV_ADMISSION"),
        },
        "servers_startup_s": servers_s,
        "start_epoch": t0,
        "end_epoch": t1,
        "summary": _summary(rows, t1 - t0),
        "replicas": _replicas(config, t0, t1),
        "trajectories": rows,
    }
    with open("rollout.json", "w") as handle:
        json.dump(result, handle, indent=1, default=str)
    _markdown(result, "rollout.md")
    print("AGENT_ROLLOUT " + json.dumps(result["summary"], default=str), flush=True)
    print(f"wrote {os.path.abspath('rollout.json')} and rollout.md", flush=True)


if __name__ == "__main__":
    main()
