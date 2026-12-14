"""verl console log -> one CSV row per RL step.

    python timings.py <train.log> [--warmup 1] > timings.csv

``rollout_s`` is dispatch + generation when verl reports a dispatch timer, otherwise the step residual after
training, advantage computation and weight sync (``rollout_method`` says which; the residual includes untimed
trainer overhead). Every ``timing_s/*`` key verl logged is kept in ``timing_extra`` as JSON.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

PAIR = re.compile(r"([\w/@.\-]+):([-0-9.eE+]+|nan|inf)(?=\s|$)")
COLUMNS = [
    "step",
    "phase",
    "total_s",
    "rollout_s",
    "rollout_method",
    "old_log_prob_s",
    "update_actor_s",
    "training_s",
    "adv_s",
    "weight_sync_s",
    "save_s",
    "prompt_len_mean",
    "response_len_mean",
    "response_len_max",
    "response_clip_ratio",
    "num_turns_mean",
    "score_mean",
    "grad_norm",
    "train_tokens",
    "train_tokens_per_s",
    "timing_extra",
]


def rows(path: Path, warmup: int) -> list[dict]:
    out = []
    for line in path.read_text(errors="replace").splitlines():
        if "timing_s/step:" not in line:
            continue
        line = re.sub(r"np\.float\d+\(([^)]*)\)", r"\1", line)  # verl prints some numpy scalars as np.float64(x)
        m = {k: float(v) for k, v in PAIR.findall(line)}
        g = lambda *keys: next((m[k] for k in keys if k in m), None)  # noqa: E731
        step = int(m["training/global_step"]) if "training/global_step" in m else len(out) + 1
        total = m["timing_s/step"]
        old = g("timing_s/old_log_prob") or 0.0
        update = g("timing_s/update_actor") or 0.0
        sync = g("timing_s/update_weights") or 0.0
        adv = g("timing_s/adv") or 0.0
        save = g("timing_s/save_checkpoint") or 0.0
        if "timing_s/rollout_dispatch" in m:
            rollout, method = m["timing_s/rollout_dispatch"] + m.get("timing_s/gen", 0.0), "dispatch_plus_gen"
        else:
            rollout, method = total - old - update - sync - adv - save, "step_residual"
        tokens = g("perf/total_num_tokens")
        out.append(
            {
                "step": step,
                "phase": "warmup" if step <= warmup else "measured",
                "total_s": total,
                "rollout_s": rollout,
                "rollout_method": method,
                "old_log_prob_s": old,
                "update_actor_s": update,
                "training_s": old + update,
                "adv_s": adv,
                "weight_sync_s": sync,
                "save_s": save,
                "prompt_len_mean": g("prompt_length/mean"),
                "response_len_mean": g("response_length/mean"),
                "response_len_max": g("response_length/max"),
                "response_clip_ratio": g("response_length/clip_ratio"),
                "num_turns_mean": g("num_turns/mean", "training/num_turns/mean"),
                "score_mean": g("critic/score/mean"),
                "grad_norm": g("actor/grad_norm"),
                "train_tokens": tokens,
                "train_tokens_per_s": (tokens / (old + update)) if tokens and old + update else None,
                "timing_extra": json.dumps({k: v for k, v in m.items() if k.startswith(("timing_s/", "perf/"))}),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log", type=Path)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()
    writer = csv.DictWriter(sys.stdout, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(rows(args.log, args.warmup))


if __name__ == "__main__":
    main()
