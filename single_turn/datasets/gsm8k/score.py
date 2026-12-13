"""Accuracy per evaluation in a results directory: strict (the training reward and headline metric) and a lenient
variant that also accepts the answer on the line after `####` (a formatting habit of the 27B base model).

    python score.py <eval dir>
"""

import collections
import json
import re
import sys
from pathlib import Path

rows = collections.defaultdict(dict)
for f in Path(sys.argv[1]).glob("*.jsonl"):
    name = f.stem.rsplit("-", 1)[0]
    for line in f.read_text().splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        rows[name][d["id"]] = d
print(f"{'evaluation':28s} {'n':>5s} {'strict':>7s} {'lenient':>7s} {'capped':>6s}")
for name, cases in sorted(rows.items()):
    n = len(cases)
    strict = sum(d["correct"] for d in cases.values())
    lenient = 0
    for d in cases.values():
        found = re.findall(r"####\s*(-?[0-9.,]+)", d["text"])
        lenient += bool(found) and found[-1].replace(",", "").rstrip(".") == str(d["ground_truth"]).replace(",", "")
    capped = sum(d["finish"] == "length" for d in cases.values())
    print(f"{name:28s} {n:5d} {strict / n:7.3f} {lenient / n:7.3f} {capped:6d}")
