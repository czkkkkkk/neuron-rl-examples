"""Assemble a run directory's results: config.json, startup.csv, timings.csv, episodes.csv, rollout_metrics.json
and report.md.     python report.py <run dir>

Rollout-only runs (``node*/rollout.json``) and RL runs (``train.log``) are both handled. Missing inputs are
reported as unavailable rather than failing the report.
"""

from __future__ import annotations

import csv
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import episodes as episodes_mod  # noqa: E402
import rollout_metrics as rm  # noqa: E402
import timings as timings_mod  # noqa: E402


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def fmt(x, nd=1):
    if x is None or x == "":
        return "n/a"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    return f"{x:,}" if isinstance(x, int) else str(x)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(fmt(c) if not isinstance(c, str) else c for c in r) + " |" for r in rows]
    return "\n".join(out)


def _distinct(eps):
    groups = {}
    for e in eps:
        groups.setdefault((e.get("step"), e.get("instance_id")), []).append(e.get("signature"))
    total = sum(len(g) for g in groups.values())
    return round(sum(len(set(g)) for g in groups.values()) / total, 3) if total else None


def episode_mix(eps):
    if not eps:
        return {}
    term = {}
    for e in eps:
        term[e["termination"] or "unknown"] = term.get(e["termination"] or "unknown", 0) + 1
    f = lambda k: mean([float(e[k]) for e in eps if e[k] not in ("", None)])  # noqa: E731
    return {
        "episodes": len(eps),
        "termination": term,
        "resolved": sum(int(e["resolved"] or 0) for e in eps),
        # GRPO needs distinct samples within a prompt group: distinct trajectories / samples, over all groups
        "distinct_samples_ratio": _distinct(eps),
        "turns_mean": f("turns"),
        "tool_calls_mean": f("tool_calls"),
        "last_prompt_tokens_mean": f("last_prompt_tokens"),
        "completion_tokens_mean": f("completion_tokens"),
        "wall_s_mean": f("wall_s"),
        "llm_s_sum": sum(float(e["llm_s"]) for e in eps),
        "tool_s_sum": sum(float(e["tool_s"]) for e in eps),
        "sandbox_setup_s_sum": sum(float(e["sandbox_setup_s"]) for e in eps),
        "reward_s_sum": sum(float(e["reward_s"]) for e in eps),
    }


def tail_s(eps):
    ends = sorted(float(e["end_epoch"]) for e in eps if e["end_epoch"] not in ("", None))
    if len(ends) < 2:
        return None
    return ends[-1] - ends[int(0.9 * (len(ends) - 1))]


def rollout_report(run: Path, launch: dict) -> list[str]:
    nodes = sorted(run.glob("node*/rollout.json"))
    md = [
        f"# Rollout-only benchmark: {launch.get('model')}, {launch.get('recipe')}, {launch.get('runtime')}",
        "",
        f"Run `{run.name}`, nodes `{launch.get('nodes')}`, image `{launch.get('image')}`.",
        "",
    ]
    all_eps, levels = [], {}
    for path in nodes:
        r = json.loads(path.read_text())
        md.append(
            f"- node {r['node_index']}: {r['replicas']} replicas, prefix caching {r['prefix_caching']}, "
            f"startup {json.dumps(r['startup'])}"
        )
        for name, s in r["levels"].items():
            levels.setdefault(name, []).append(s)
        ep_path = path.parent / "episodes.csv"
        if ep_path.exists():
            all_eps += list(csv.DictReader(ep_path.open()))
    md.append("")
    rows = []
    for name, per_node in sorted(levels.items(), key=lambda kv: int(kv[0][1:])):
        wall = max(s.get("wall_s") or 0 for s in per_node)
        gen = sum(s["generation_tokens"] for s in per_node)
        eps = [e for e in all_eps if e["step"] == name]
        mix = episode_mix(eps)
        g = lambda k, sub="mean": mean([(s.get(k) or {}).get(sub) for s in per_node])  # noqa: E731
        rows.append(
            [
                name,
                len(eps),
                mix.get("resolved"),
                wall,
                3600 * len(eps) / wall if wall else None,
                gen / wall if wall else None,
                g("ttft_s"),
                1000 * (g("itl_s") or 0) or None,
                g("prefill_s"),
                g("queue_s"),
                mean([s.get("running_mean") for s in per_node]),
                mean([s.get("waiting_mean") for s in per_node]),
                mix.get("turns_mean"),
                tail_s(eps),
            ]
        )
    md += [
        "## Levels (all nodes)",
        "",
        table(
            [
                "level",
                "episodes",
                "resolved",
                "wall s",
                "episodes/h",
                "gen tok/s",
                "TTFT s",
                "ITL ms",
                "prefill s",
                "queue s",
                "running/node",
                "waiting/node",
                "turns/ep",
                "tail s",
            ],
            rows,
        ),
        "",
    ]
    for name, per_node in sorted(levels.items()):
        md.append(f"Decode step by running count, {name}, node 0: `{json.dumps(per_node[0].get('decode_step'))}`")
    md += ["", "## Episodes", "", "```", json.dumps(episode_mix(all_eps), indent=1), "```"]
    if all_eps:
        with (run / "episodes.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=episodes_mod.FIELDS)
            w.writeheader()
            w.writerows(all_eps)
    (run / "rollout_metrics.json").write_text(json.dumps(levels, indent=1) + "\n")
    return md


def rl_report(run: Path, launch: dict) -> list[str]:
    md = [
        f"# RL benchmark: {launch.get('model')}, {launch.get('recipe')}, {launch.get('runtime')}",
        "",
        f"Run `{run.name}`; actor `{launch.get('actor')}`, rollout `{launch.get('rollout_nodes')}`, "
        f"image `{launch.get('image')}`.",
        "",
    ]
    steps = timings_mod.rows(run / "train.log", warmup=1) if (run / "train.log").exists() else []
    with (run / "timings.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=timings_mod.COLUMNS)
        w.writeheader()
        w.writerows(steps)
    eps = episodes_mod.collect(run / "agent_logs") if (run / "agent_logs").exists() else []
    with (run / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=episodes_mod.FIELDS)
        w.writeheader()
        w.writerows(eps)

    # Startup: launch -> trainer start -> end of step 1 (minus step 1's own time) = first step start.
    stamps = []
    if (run / "stamps.txt").exists():
        for line in (run / "stamps.txt").read_text(errors="replace").splitlines():
            t, _, text = line.partition(" ")
            try:
                stamps.append((float(t), text))
            except ValueError:
                pass
    launch_t = launch.get("launch_epoch")
    trainer_t = next((t for t, s in stamps if s == "STAMP_START"), None)
    step1_end = next((t for t, s in stamps if re.search(r"(^|\s)step:1 - ", s)), None)
    startup = {"containers_and_ray_s": (trainer_t - launch_t) if trainer_t and launch_t else None}
    if step1_end and steps:
        first_start = step1_end - steps[0]["total_s"]
        startup["trainer_init_s"] = first_start - trainer_t if trainer_t else None
        startup["time_to_first_step_s"] = first_start - launch_t if launch_t else None
    with (run / "startup.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(startup))
        w.writeheader()
        w.writerow(startup)

    # Rollout servers: decode step times from the vLLM stats lines in every node's Ray logs.
    logs = (
        [p for p in (run / "ray_logs").rglob("*") if p.is_file() and p.suffix in (".out", ".err", ".log")]
        if (run / "ray_logs").exists()
        else []
    )
    decode = rm.decode_rate(logs) if logs else {}
    (run / "rollout_metrics.json").write_text(json.dumps({"decode_step": decode}, indent=1) + "\n")

    by_step = {}
    for e in eps:
        by_step.setdefault(e["step"], []).append(e)
    rows = []
    for s in steps:
        se = by_step.get(str(s["step"])) or by_step.get(str(s["step"] - 1)) or []
        mix = episode_mix(se)
        rows.append(
            [
                s["step"],
                s["phase"],
                s["total_s"],
                s["rollout_s"],
                mix.get("llm_s_sum"),
                mix.get("tool_s_sum"),
                mix.get("sandbox_setup_s_sum"),
                mix.get("reward_s_sum"),
                tail_s(se),
                s["old_log_prob_s"],
                s["update_actor_s"],
                s["weight_sync_s"],
                s["adv_s"],
                s["train_tokens_per_s"],
                s["grad_norm"],
                mix.get("episodes"),
                mix.get("resolved"),
            ]
        )
    measured = [s for s in steps if s["phase"] == "measured"]
    md += [
        "## Steps",
        "",
        table(
            [
                "step",
                "phase",
                "total s",
                "rollout s",
                "Σ llm s",
                "Σ tool s",
                "Σ setup s",
                "Σ reward s",
                "tail s",
                "old log-prob s",
                "update s",
                "weight sync s",
                "adv s",
                "train tok/s",
                "grad norm",
                "episodes",
                "resolved",
            ],
            rows,
        ),
        "",
    ]
    if measured:
        md += [
            "## Steady state (mean of measured steps)",
            "",
            table(
                ["total s", "rollout s", "training s", "weight sync s", "other s"],
                [
                    [
                        mean([s["total_s"] for s in measured]),
                        mean([s["rollout_s"] for s in measured]),
                        mean([s["training_s"] for s in measured]),
                        mean([s["weight_sync_s"] for s in measured]),
                        mean([s["total_s"] - s["rollout_s"] - s["training_s"] - s["weight_sync_s"] for s in measured]),
                    ]
                ],
            ),
            "",
        ]
    total_wall = (stamps[-1][0] - launch_t) if stamps and launch_t else None
    md += [
        "## Startup and wall time",
        "",
        "```",
        json.dumps({**startup, "workload_wall_s": total_wall}, indent=1),
        "```",
        "",
        "## Rollout decode step (ms) by running count",
        "",
        "```",
        json.dumps(decode, indent=1)
        if decode
        else "n/a: verl's in-process vLLM server logs no periodic stats; use a rollout-only run",
        "```",
        "",
        "## Episodes",
        "",
        "```",
        json.dumps(episode_mix(eps), indent=1),
        "```",
    ]
    return md


def hosts(run: Path) -> list[str]:
    md = ["", "## Hosts", ""]
    rows = []
    for path in sorted((run / "host").glob("*.csv")):
        data = list(csv.DictReader(path.open()))
        if data:
            rows.append(
                [
                    path.stem,
                    max(float(r["cpu_busy_pct"]) for r in data),
                    max(float(r["mem_used_gb"]) for r in data),
                    max(int(r["sandboxes"]) for r in data),
                ]
            )
    return md + [table(["host", "CPU busy % max", "memory used GB max", "sandboxes max"], rows)] if rows else []


def main() -> None:
    run = Path(sys.argv[1])
    launch = json.loads((run / "launch.json").read_text()) if (run / "launch.json").exists() else {}
    (run / "config.json").write_text(json.dumps({"launch": launch, "revisions": _revisions()}, indent=1) + "\n")
    md = rollout_report(run, launch) if list(run.glob("node*/rollout.json")) else rl_report(run, launch)
    md += hosts(run)
    (run / "report.md").write_text("\n".join(md) + "\n")
    print(f"wrote {run / 'report.md'}")


def _revisions() -> dict:
    out = {}
    for path in (Path("/opt/verl/source-revisions.txt"),):
        if path.exists():
            for line in path.read_text().splitlines():
                name, _, rev = line.partition(" ")
                out[name] = rev
    return out


if __name__ == "__main__":
    main()
