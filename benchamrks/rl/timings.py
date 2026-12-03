"""Write the four per-step timings from a completed verl console log as CSV."""
import csv
import re
import sys
from pathlib import Path


def read_steps(path):
    rows = []
    with path.open(errors="replace") as log:
        for line in log:
            if "timing_s/step:" not in line:
                continue
            metrics = dict(re.findall(r"([\w/]+):([0-9.eE+-]+)", line))
            step = int(metrics["training/global_step"])
            rows.append({
                "step": step,
                "phase": "warmup" if step == 1 else "measured",
                "rollout_s": float(metrics["timing_s/rollout_dispatch"]) + float(metrics["timing_s/gen"]),
                "training_s": float(metrics["timing_s/old_log_prob"]) + float(metrics["timing_s/update_actor"]),
                "weight_sync_s": float(metrics["timing_s/update_weights"]),
                "total_s": float(metrics["timing_s/step"]),
                "mean_prompt_tokens": float(metrics["prompt_length/mean"]),
                "mean_response_tokens": float(metrics["response_length/mean"]),
            })
    steps = [row["step"] for row in rows]
    if steps != [1, 2, 3, 4]:
        raise ValueError(f"Expected four completed steps in {path}, found {steps}")
    return rows


if __name__ == "__main__":
    rows = read_steps(Path(sys.argv[1]))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
