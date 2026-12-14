"""Rollout-server metrics: Prometheus scrapes, occupancy sampling, per-level summaries and decode step times.

    python rollout_metrics.py scrape <out.txt> <url> [<url> ...]          # concatenated /metrics of all replicas
    python rollout_metrics.py occupancy <out.txt> <interval_s> <url> ...  # running/waiting summed over replicas, until killed
    python rollout_metrics.py summarize <start.txt> <end.txt> [--occupancy f] [--wall s]   # JSON for one interval
    python rollout_metrics.py decode-rate <log> [<log> ...]               # JSON: decode step time by running count

Counters and histograms are summed across replicas (series that differ only by model or engine labels are
merged), so a summary describes the whole rollout pool. Histogram quantiles are bucket upper bounds.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+eE0-9.naNInf]+)$")
STATS = re.compile(
    r"Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, "
    r"Running: (\d+) reqs, Waiting: (\d+) reqs"
)


def fetch(url: str, timeout: float = 10.0) -> str:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.read().decode()
    except OSError:
        return ""


def parse(text: str) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = defaultdict(float)
    for line in text.splitlines():
        line = line.strip()
        m = LINE.match(line)
        if not m or line.startswith("#"):
            continue
        labels = m.group(2) or ""
        keep = ",".join(
            sorted(p for p in labels.strip("{}").split(",") if p and not p.startswith(("model_name", "engine")))
        )
        out[(m.group(1), keep)] += float(m.group(3))
    return out


def _delta(a, b, name, labels=""):
    return b.get((name, labels), 0.0) - a.get((name, labels), 0.0)


def _hist(a, b, base):
    count = _delta(a, b, f"{base}_count")
    if count <= 0:
        return None
    buckets = sorted(
        (float(k[1].split('le="')[1].split('"')[0]), _delta(a, b, k[0], k[1]))
        for k in b
        if k[0] == f"{base}_bucket" and 'le="' in k[1] and "+Inf" not in k[1]
    )
    quantile = {p: next((le for le, c in buckets if c >= p * count), float("inf")) for p in (0.5, 0.9)}
    return {
        "mean": round(_delta(a, b, f"{base}_sum") / count, 4),
        "p50_le": quantile[0.5],
        "p90_le": quantile[0.9],
        "n": int(count),
    }


def summarize(start: str, end: str, occupancy: list[list[float]] | None = None, wall: float | None = None) -> dict:
    a, b = parse(start), parse(end)

    def hist(*names):
        return next((h for h in (_hist(a, b, n) for n in names) if h), None)

    out = {
        "requests": int(_delta(a, b, "vllm:e2e_request_latency_seconds_count")),
        "prompt_tokens": int(_delta(a, b, "vllm:prompt_tokens_total")),
        "generation_tokens": int(_delta(a, b, "vllm:generation_tokens_total")),
        "ttft_s": hist("vllm:time_to_first_token_seconds"),
        "itl_s": hist("vllm:inter_token_latency_seconds", "vllm:time_per_output_token_seconds"),
        "e2e_s": hist("vllm:e2e_request_latency_seconds"),
        "queue_s": hist("vllm:request_queue_time_seconds"),
        "prefill_s": hist("vllm:request_prefill_time_seconds"),
        "decode_s": hist("vllm:request_decode_time_seconds"),
        "prompt_len": hist("vllm:request_prompt_tokens"),
        "gen_len": hist("vllm:request_generation_tokens"),
    }
    hits, queries = _delta(a, b, "vllm:prefix_cache_hits_total"), _delta(a, b, "vllm:prefix_cache_queries_total")
    out["prefix_hit_rate"] = round(hits / queries, 4) if queries else None
    if occupancy:
        out["running_mean"] = round(sum(o[0] for o in occupancy) / len(occupancy), 2)
        out["waiting_mean"] = round(sum(o[1] for o in occupancy) / len(occupancy), 2)
        out["running_max"] = max(o[0] for o in occupancy)
    if wall:
        out["wall_s"] = round(wall, 1)
        out["gen_tokens_per_s"] = round(out["generation_tokens"] / wall, 1)
        out["prompt_tokens_per_s"] = round(out["prompt_tokens"] / wall, 1)
    return out


def read_occupancy(path: Path) -> list[list[float]]:
    rows = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 3:
            rows.append([float(parts[1]), float(parts[2])])
    return rows


def decode_rate(paths: list[Path]) -> dict:
    """Per-sequence decode step time from vLLM's periodic stats lines, by running count and prefill presence.

    A stats line covers ~10 s; with no prompt throughput the interval was pure decode, so
    generation tokens/s divided by running requests is the per-sequence rate and its inverse the step time.
    """
    groups: dict[tuple[int, str], list[float]] = defaultdict(list)
    for path in paths:
        for line in path.read_text(errors="replace").splitlines():
            m = STATS.search(line)
            if not m:
                continue
            prompt, gen, running = float(m.group(1)), float(m.group(2)), int(m.group(3))
            if running and gen:
                groups[(running, "decode" if prompt == 0 else "mixed")].append(gen / running)
    out = {}
    for (running, kind), rates in sorted(groups.items()):
        rates.sort()
        median = rates[len(rates) // 2]
        out[f"running={running},{kind}"] = {"n": len(rates), "step_ms_median": round(1000 / median, 1)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("scrape")
    p.add_argument("out", type=Path)
    p.add_argument("urls", nargs="+")
    p = sub.add_parser("occupancy")
    p.add_argument("out", type=Path)
    p.add_argument("interval", type=float)
    p.add_argument("urls", nargs="+")
    p = sub.add_parser("summarize")
    p.add_argument("start", type=Path)
    p.add_argument("end", type=Path)
    p.add_argument("--occupancy", type=Path)
    p.add_argument("--wall", type=float)
    p = sub.add_parser("decode-rate")
    p.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()

    if args.cmd == "scrape":
        args.out.write_text("\n".join(fetch(u) for u in args.urls))
    elif args.cmd == "occupancy":
        with args.out.open("a") as out:
            while True:
                running = waiting = 0.0
                for url in args.urls:
                    m = parse(fetch(url, timeout=5))
                    running += sum(v for (n, _), v in m.items() if n == "vllm:num_requests_running")
                    waiting += sum(v for (n, _), v in m.items() if n == "vllm:num_requests_waiting")
                out.write(f"{time.time():.1f} {running:g} {waiting:g}\n")
                out.flush()
                time.sleep(args.interval)
    elif args.cmd == "summarize":
        occupancy = read_occupancy(args.occupancy) if args.occupancy and args.occupancy.exists() else None
        json.dump(summarize(args.start.read_text(), args.end.read_text(), occupancy, args.wall), sys.stdout, indent=1)
        print()
    elif args.cmd == "decode-rate":
        json.dump(decode_rate(args.logs), sys.stdout, indent=1)
        print()


if __name__ == "__main__":
    main()
