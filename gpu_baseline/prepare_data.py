"""Build the 4k data stream: the full GSM8K train split shuffled with seed 271828, first 800 prompts (50 steps x 16),
and the full test split shuffled with seed 1729 for evaluation. The Trainium runs use the same stream.

    python3 prepare_data.py <full GSM8K parquet dir> <out dir> [train rows, default 800]
"""

import hashlib
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq

src, out = Path(sys.argv[1]), Path(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 800
out.mkdir(parents=True, exist_ok=True)
for split, seed, count, expected in [("train", 271828, n, 7473), ("test", 1729, 1319, 1319)]:
    table = pq.read_table(src / f"{split}.parquet")
    if table.num_rows != expected or [x["index"] for x in table["extra_info"].to_pylist()] != list(range(expected)):
        raise ValueError(f"expected the full GSM8K {split} split in source order")
    ids = list(range(expected))
    random.Random(seed).shuffle(ids)
    pq.write_table(table.take(ids[:count]), out / f"{split}.parquet")
    print(split, count, hashlib.sha256((out / f"{split}.parquet").read_bytes()).hexdigest()[:16])
