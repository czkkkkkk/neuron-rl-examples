"""Build the fixed SWE-rebench workload for one recipe and model (runs inside the benchmark image).

    python prepare.py --recipe swe_rebench_16k --runtime trn2_qwen3_32b \
        --raw /data/swe_rebench/swe_rebench_filtered.parquet --model-dir /models/Qwen3-32B \
        --out /data/swe_rebench/qwen3_32b-swe_rebench_16k

Takes a seeded sample of the filtered split (``random.Random(seed).sample``; its order is the training order,
since the trainer does not shuffle), prepends the fixed system prompt, drops instances whose first prompt does
not fit ``max_prompt_length`` minus a margin for the tool schemas, and keeps the first
``train_batch_size * total_training_steps`` instances. Writes ``train.parquet``, ``images.txt`` and
``manifest.json`` (seed, counts, instance IDs, prompt-length stats, system-prompt hash).
"""

from __future__ import annotations

import argparse
import sys
import hashlib
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "tools"))
import bench_profile as profile_mod  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    profile_mod.add_arguments(parser)
    parser.add_argument("--raw", type=Path, required=True, help="uni-agent swe_rebench_filtered.parquet")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pool", type=int, default=128, help="Seeded sample size before the length filter")
    parser.add_argument("--steps", type=int, help="Training steps to cover (default: the recipe's)")
    parser.add_argument("--tool-margin", type=int, default=1536, help="Tokens reserved for the tool schemas")
    args = parser.parse_args()

    profile = profile_mod.load(args.recipe, args.runtime)
    batch = int(profile.data.train_batch_size)
    steps = args.steps or int(profile.trainer.total_training_steps)
    budget = int(profile.data.max_prompt_length) - args.tool_margin
    template_kwargs = dict(profile.data.get("apply_chat_template_kwargs") or {})
    system = (HERE / "system_prompt.txt").read_text().strip()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    table = pq.read_table(args.raw)
    order = random.Random(args.seed).sample(range(table.num_rows), min(args.pool, table.num_rows))
    rows, dropped, lengths = [], [], []
    for index in order:
        row = table.slice(index, 1).to_pylist()[0]
        prompt = list(row["prompt"])
        assert prompt[0]["role"] == "user", prompt[0]["role"]
        row["prompt"] = [{"role": "system", "content": system}, *prompt]
        text = tokenizer.apply_chat_template(
            row["prompt"], add_generation_prompt=True, tokenize=False, **template_kwargs
        )
        length = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        instance = row["extra_info"]["tools_kwargs"]["task"]["metadata"]["instance_id"]
        if length > budget:
            dropped.append({"index": index, "instance_id": instance, "prompt_tokens": length})
            continue
        rows.append((index, instance, length, row))
        if len(rows) == batch * steps:
            break
    if len(rows) < batch * steps:
        raise SystemExit(f"only {len(rows)} of {batch * steps} instances fit {budget} tokens; raise --pool")

    args.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist([r[3] for r in rows], schema=table.schema), args.out / "train.parquet")
    images = [r[3]["extra_info"]["tools_kwargs"]["task"]["sandbox"]["image"] for r in rows]
    (args.out / "images.txt").write_text("\n".join(images) + "\n")
    lengths = sorted(r[2] for r in rows)
    manifest = {
        "recipe": args.recipe,
        "runtime": args.runtime,
        "raw": str(args.raw),
        "raw_rows": table.num_rows,
        "seed": args.seed,
        "pool": len(order),
        "instances": len(rows),
        "train_batch_size": batch,
        "steps": steps,
        "prompt_budget_tokens": budget,
        "first_prompt_tokens": {"min": lengths[0], "median": lengths[len(lengths) // 2], "max": lengths[-1]},
        "dropped_too_long": dropped,
        "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
        "order": [{"index": r[0], "instance_id": r[1], "prompt_tokens": r[2]} for r in rows],
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{len(rows)} instances (dropped {len(dropped)} over {budget} tokens) -> {args.out}")


if __name__ == "__main__":
    main()
