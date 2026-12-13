"""Verify a completed GSM8K staleness sweep and render its reward and accuracy curves.

Usage: uv run python -m single_turn.acc.grpo.plot_staleness STUDY_DIR OUTPUT_DIR
STUDY_DIR contains data/test.parquet and runs/warmup-{0,1,2,4}-seed-{42,43,44}.
"""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyarrow.parquet as pq
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from single_turn.datasets.gsm8k.gsm8k_verl import compute_score


COLORS = {0: "#334E68", 1: "#008374", 2: "#C36908", 4: "#8C4DA5"}
SEED_STYLES = {42: "-", 43: "--", 44: ":"}
VALIDATION_STEPS = (10, 20, 30, 40, 50)


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def validated_scores(path, expected):
    samples = read_jsonl(path)
    if len(samples) != len(expected):
        raise ValueError(f"{path}: found {len(samples)} responses for {len(expected)} questions")
    # Reconstruct decoded chat wrappers once, then check the exact question and answer of every row.
    first_input = samples[0]["input"]
    first_prompt, = (prompt for prompt in expected if prompt in first_input)
    prefix, _, suffix = first_input.partition(first_prompt)
    answers = {prefix + prompt + suffix: answer for prompt, answer in expected.items()}
    counts = Counter(row["input"] for row in samples)
    if counts.keys() != answers.keys() or max(counts.values()) != 1:
        raise ValueError(f"{path}: missing, duplicated, or unexpected validation prompts")
    correct = 0
    for row in samples:
        truth = answers[row["input"]]
        score = compute_score(row["output"], truth)
        if str(row["gts"]) != truth or row["score"] != score:
            raise ValueError(f"{path}: ground truth or strict score differs for {row['input']!r}")
        correct += int(score)
    return correct


def collect_run(run, expected):
    _, warmup, _, seed = run.name.split("-")
    warmup, seed = int(warmup), int(seed)
    if (run / "exit-code").read_text().strip() != "0":
        raise ValueError(f"{run}: training did not complete successfully")
    train, val, rewards = [], [], []
    for record in read_jsonl(run / "metrics.jsonl"):
        step, m = record["step"], record["data"]
        if "critic/score/mean" in m:
            reward = m["critic/score/mean"]
            if not math.isclose(m["actor/lr"], 1e-6 * (1 - step / 50), abs_tol=1e-12):
                raise ValueError(f"{run}, step {step}: expected linear learning-rate decay over 50 updates")
            samples = read_jsonl(run / "rollouts" / f"{step}.jsonl")
            group_sizes = Counter(row["input"] for row in samples)
            if len(group_sizes) != 16 or set(group_sizes.values()) != {4}:
                raise ValueError(f"{run}, step {step}: expected 16 groups of four training responses")
            if not math.isclose(reward, mean(row["score"] for row in samples), abs_tol=1e-6):
                raise ValueError(f"{run}, step {step}: training reward disagrees with rollout scores")
            rewards.append(reward)
            train.append(dict(
                warmup=warmup, seed=seed, step=step, reward=reward,
                reward_trailing_10=mean(rewards[-10:]) if len(rewards) >= 10 else None,
                lag=m["training/off_policy/trajectory_staleness/mean"],
                oldest_token_lag=m["training/off_policy/trajectory_staleness_worst/mean"],
                training_seconds=m["timing_s/step"],
                validation_seconds=m.get("timing_s/testing", 0),
                actor_seconds=m["timing_s/update_actor"],
                old_log_prob_seconds=m["timing_s/old_log_prob"],
                actor_peak_allocated_gib=m.get("actor/perf/max_memory_allocated_gb"),
            ))
        keys = [key for key in m if key.startswith("val-core/openai/gsm8k/") and key.endswith("/mean@1")]
        if keys:
            key, = keys
            correct = validated_scores(run / "validation" / f"{step}.jsonl", expected)
            accuracy = correct / len(expected)
            if not math.isclose(accuracy, m[key], abs_tol=1e-6):
                raise ValueError(f"{run}, step {step}: {correct}/{len(expected)} disagrees with {key}={m[key]}")
            val.append(dict(warmup=warmup, seed=seed, step=step, correct=correct,
                            questions=len(expected), accuracy=accuracy))
    if [r["step"] for r in train] != list(range(1, 51)):
        raise ValueError(f"{run}: expected one reward per update from 1 to 50")
    val_steps = ((0,) if (warmup, seed) == (0, 42) else ()) + VALIDATION_STEPS
    if tuple(r["step"] for r in val) != val_steps:
        raise ValueError(f"{run}: expected validation at {val_steps}")
    return (warmup, seed), train, val


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE4E8", linewidth=0.7)
    ax.tick_params(length=3, color="#93A2AD")
    ax.set_xlim(-0.8, 50.8)
    ax.set_xticks(range(0, 51, 10))


def render(out, data, repeated):
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "pdf.fonttype": 42})
    panels = [[((w, 42), data[w, 42]) for w in COLORS]]
    titles = ["Warmup sweep · seed 42"]
    if repeated is not None:
        panels.append([((w, s), data[w, s]) for w in (0, repeated) for s in SEED_STYLES])
        titles.append(f"Matched seeds · warmup 0 and {repeated}")
    width = 5.6 if len(panels) == 1 else 10.2
    fig1, reward_axes = plt.subplots(2, len(panels), figsize=(width, 6.3), sharex=True, sharey="row", squeeze=False)
    fig2, val_grid = plt.subplots(1, len(panels), figsize=(width, 4.1), sharex=True, sharey=True, squeeze=False)
    val_axes = val_grid[0]
    base = data[0, 42][1][0]["accuracy"]
    for i, runs in enumerate(panels):
        reward_ax, lag_ax = reward_axes[:, i]
        val_ax = val_axes[i]
        for (warmup, seed), (train, val) in runs:
            line = dict(color=COLORS[warmup], linestyle=SEED_STYLES[seed], linewidth=1.8)
            steps = [r["step"] for r in train]
            if i == 0:
                reward_ax.plot(steps, [r["reward"] for r in train], color=COLORS[warmup],
                               linewidth=0.75, alpha=0.24)
                lag_ax.fill_between(steps, [r["lag"] for r in train], [r["oldest_token_lag"] for r in train],
                                    color=COLORS[warmup], alpha=0.16, linewidth=0)
            reward_ax.plot(steps, [r["reward_trailing_10"] for r in train], **line)
            lag_ax.plot(steps, [r["lag"] for r in train], **line)
            val = [r for r in val if r["step"]]
            val_ax.plot([0] + [r["step"] for r in val], [base] + [r["accuracy"] for r in val],
                        marker="o", markersize=3.6, **line)
        for ax in (reward_ax, lag_ax, val_ax):
            style_axis(ax)
        reward_ax.set_title(titles[i])
        val_ax.set_title(titles[i])
        lag_ax.set_xlabel("Optimizer update")
        val_ax.set_xlabel("Optimizer update")
    reward_axes[0, 0].set_ylabel("Training reward")
    reward_axes[1, 0].set_ylabel("Mean policy lag (updates)")
    reward_axes[1, 0].yaxis.set_major_locator(MaxNLocator(integer=True))
    val_axes[0].set_ylabel("Strict GSM8K accuracy")
    val_axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    warmup_handles = [Line2D([], [], color=c, label=f"Warmup {w}") for w, c in COLORS.items()]
    seed_handles = [Line2D([], [], color="#39434B", linestyle=style, label=f"Seed {s}")
                    for s, style in SEED_STYLES.items()]
    handles = warmup_handles + (seed_handles if repeated is not None else [])
    for fig, filename, top, bottom in ((fig1, "training-reward", 0.85, 0.10),
                                        (fig2, "validation-accuracy", 0.77, 0.16)):
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
                   fontsize=10, columnspacing=1.1)
        fig.subplots_adjust(left=0.085, right=0.985, top=top, bottom=bottom, hspace=0.18, wspace=0.14)
        for extension in ("pdf", "png"):
            fig.savefig(out / f"{filename}.{extension}", dpi=200, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sweep-only", action="store_true", help="plot only the four seed-42 runs")
    args = parser.parse_args()
    rows = pq.read_table(args.study / "data/test.parquet").to_pylist()
    expected = {r["prompt"][0]["content"]: str(r["reward_model"]["ground_truth"]) for r in rows}
    if len(expected) != 1319 or len(rows) != len(expected):
        raise ValueError("Expected the 1,319 unique held-out GSM8K questions")
    data = {}
    pattern = "warmup-*-seed-42" if args.sweep_only else "warmup-*-seed-*"
    for run in sorted((args.study / "runs").glob(pattern)):
        key, train, val = collect_run(run, expected)
        data[key] = train, val
    planned = {(w, 42) for w in COLORS}
    repeated = None
    if not args.sweep_only:
        repeated = 4  # Replay the same matched arms on each backend, regardless of observed lag.
        planned |= {(w, s) for w in (0, repeated) for s in (43, 44)}
    if data.keys() != planned:
        raise ValueError(f"Expected runs {sorted(planned)}, found {sorted(data)}")
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "training.csv", [r for train, _ in data.values() for r in train])
    write_csv(args.output / "validation.csv", [r for _, val in data.values() for r in val])
    render(args.output, data, repeated)


if __name__ == "__main__":
    main()
