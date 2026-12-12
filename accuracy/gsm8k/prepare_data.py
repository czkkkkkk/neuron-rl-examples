"""Build the 4k data stream: the full GSM8K train split shuffled with seed 271828, first 800 prompts (50 steps x 16),
and the full test split shuffled with seed 1729 for evaluation. The Trainium runs use the same stream.

    uv run python prepare_data.py <full GSM8K parquet dir> <out dir> [train rows, default 800]
    uv run python prepare_data.py <full GSM8K parquet dir> <out dir> --staleness
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

# Fingerprints of the GPU study's ordered source indices, chat messages, and strict targets.
STALENESS_SHA256 = {
    "train": "a8d2664ff110500dcb974ea47be6ce1f2a3550eb764a6d4a6c308fa8cc491288",
    "test": "129c0c1d34a93544dfe43bb82a2c16df7fdf0639a624a9561d560bb673aec214",
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("src", type=Path)
parser.add_argument("out", type=Path)
selection = parser.add_mutually_exclusive_group()
selection.add_argument("rows", nargs="?", type=int, default=800)
selection.add_argument("--staleness", action="store_true", help="prepare and verify the 864-row staleness stream")
args = parser.parse_args()
n = 864 if args.staleness else args.rows
args.out.mkdir(parents=True, exist_ok=True)
for split, seed, count, expected in [("train", 271828, n, 7473), ("test", 1729, 1319, 1319)]:
    table = pq.read_table(args.src / f"{split}.parquet")
    if table.num_rows != expected or [x["index"] for x in table["extra_info"].to_pylist()] != list(range(expected)):
        raise ValueError(f"expected the full GSM8K {split} split in source order")
    ids = list(range(expected))
    random.Random(seed).shuffle(ids)
    selected = table.take(ids[:count])
    if args.staleness:
        digest = hashlib.sha256()
        for row in selected.to_pylist():
            fields = [row["extra_info"]["index"], row["prompt"], row["reward_model"]["ground_truth"]]
            line = json.dumps(fields, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            digest.update((line + "\n").encode())
        if digest.hexdigest() != STALENESS_SHA256[split]:
            raise ValueError(f"{split}: indices, prompts, or answers differ from the GPU staleness study")
    path = args.out / f"{split}.parquet"
    pq.write_table(selected, path)
    print(split, count, hashlib.sha256(path.read_bytes()).hexdigest()[:16])
