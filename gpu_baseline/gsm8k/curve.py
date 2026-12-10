"""Training curve of verl runs in 10-step blocks: reward, response length and grad norm from metrics.jsonl.

    python curve.py <run dir> [<run dir> ...]
"""

import json
import sys
from pathlib import Path

keys = [("critic/score/mean", "reward", "{:.3f}"), ("response_length/mean", "resp_len", "{:.0f}"),
        ("response_length/clip_ratio", "clipped", "{:.3f}"), ("actor/grad_norm", "grad_norm", "{:.3f}")]
for run in sys.argv[1:]:
    rows = []
    for line in Path(run, "metrics.jsonl").read_text().splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        m = d.get("data", d)
        if "critic/score/mean" in m:
            rows.append(m)
    print(f"== {run}: {len(rows)} steps")
    print("  steps  " + " ".join(f"{h:>9s}" for _, h, _ in keys))
    for a in range(0, len(rows), 10):
        block = rows[a:a + 10]
        print(f"  {a + 1:2d}-{a + len(block):2d}  " + " ".join(
            f"{fmt.format(sum(r[k] for r in block) / len(block)):>9s}" for k, _, fmt in keys))
