"""Held-out GSM8K evaluation at 4k: the full 1,319-question test split, greedy, strict verl scorer.

Supports Qwen3-8B and Qwen3.8-27B, with the thinking mode and token budgets of the training run.
Prompts are frozen once as token IDs
(``freeze``), so every model and backend scores the same inputs; ``score`` shards them with --start/--count.

    python3 evaluate.py freeze --model <base> --think 0|1 --data test.parquet --inputs inputs.json
    python3 evaluate.py score --model <dir> --inputs inputs.json --output out.jsonl [--policy-id ID]
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

PROMPT_LIMIT, RESPONSE_LIMIT = 512, 3584
QWEN38_PLACEHOLDERS = [248056, 248057]  # <|image_pad|>, <|video_pad|>


def is_qwen38(model: str) -> bool:
    return json.loads(Path(model, "config.json").read_text()).get("model_type") in ("qwen3_5", "qwen3_5_text")


def freeze(a):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    rows = pq.read_table(a.data).to_pylist()
    assert len(rows) == 1319
    # Canonical (source) order first, so the frozen order does not depend on how the split file was ordered.
    rows.sort(key=lambda r: r["extra_info"]["index"])
    random.Random(1729).shuffle(rows)
    cases = []
    for r in rows:
        ids = tok.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=True,
                                      enable_thinking=bool(a.think), return_dict=False)
        assert len(ids) <= a.prompt_limit, len(ids)
        cases.append(dict(id=r["extra_info"]["index"], prompt_ids=list(ids), ground_truth=r["reward_model"]["ground_truth"]))
    manifest = dict(model_config_sha256=hashlib.sha256(Path(a.model, "config.json").read_bytes()).hexdigest(),
                    tokenizer_sha256=hashlib.sha256(Path(a.model, "tokenizer.json").read_bytes()).hexdigest(),
                    think=bool(a.think), prompt_limit=a.prompt_limit, response_limit=a.response_limit,
                    data_sha256=hashlib.sha256(Path(a.data).read_bytes()).hexdigest(), cases=cases)
    Path(a.inputs).write_text(json.dumps(manifest))
    print(f"froze {len(cases)} prompts (think={bool(a.think)}) to {a.inputs}")


def score(a):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from gsm8k_verl import compute_score, extract_solution

    manifest = json.loads(Path(a.inputs).read_text())
    tok = AutoTokenizer.from_pretrained(a.model)
    assert hashlib.sha256(Path(a.model, "tokenizer.json").read_bytes()).hexdigest() == manifest["tokenizer_sha256"]
    policy_path = Path(a.model, "policy.json")
    if a.policy_id:
        policy = json.loads(policy_path.read_text())
        assert policy["policy_id"] == a.policy_id and policy["changed_parameters"] > 0
    else:
        assert not policy_path.exists(), "an exported checkpoint requires --policy-id"
    cases = manifest["cases"][a.start:a.start + a.count]
    qwen38 = is_qwen38(a.model)
    response_limit = manifest.get("response_limit", RESPONSE_LIMIT)
    frame = manifest.get("prompt_limit", PROMPT_LIMIT) + response_limit
    stop = sorted({i for i in (tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id) if isinstance(i, int)})
    banned = (QWEN38_PLACEHOLDERS + list(range(len(tok), 248320))) if qwen38 else []
    kw = dict(model=a.model, dtype="bfloat16", tensor_parallel_size=a.tp, max_model_len=frame, max_num_seqs=8,
              enable_prefix_caching=False, generation_config="vllm", seed=42, async_scheduling=False)
    sp = dict(temperature=0, max_tokens=response_limit, stop_token_ids=stop, skip_special_tokens=True)
    kw.update(enforce_eager=True, gpu_memory_utilization=0.85, max_num_batched_tokens=frame)
    if qwen38:
        kw.update(limit_mm_per_prompt={"image": 0, "video": 0})
        sp.update(logit_bias={i: float("-inf") for i in banned})
    out = Path(a.output)
    done = {json.loads(line)["id"] for line in out.read_text().splitlines()} if out.exists() else set()
    todo = [c for c in cases if c["id"] not in done]
    if not todo:
        return
    llm = LLM(**kw)
    params = SamplingParams(**sp)
    with out.open("a", buffering=1) as f:
        for i in range(0, len(todo), a.batch):
            batch = todo[i:i + a.batch]
            result = llm.generate([{"prompt_token_ids": c["prompt_ids"]} for c in batch], params, use_tqdm=False)
            for c, item in zip(batch, result, strict=True):
                assert list(item.prompt_token_ids) == c["prompt_ids"]
                o = item.outputs[0]
                ids = list(o.token_ids)
                assert not set(ids).intersection(banned)
                txt = tok.decode(ids, skip_special_tokens=True)
                f.write(json.dumps(dict(id=c["id"], backend="cuda", policy=a.policy_id, think=manifest["think"],
                                        n_tokens=len(ids), finish=o.finish_reason, ground_truth=c["ground_truth"],
                                        parsed=extract_solution(txt), correct=bool(compute_score(txt, c["ground_truth"])),
                                        token_ids=ids, text=txt), ensure_ascii=False) + "\n")
            print(f"scored {len(done) + i + len(batch)}/{len(cases)} at {time.time():.0f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--model", required=True)
    f.add_argument("--think", type=int, choices=(0, 1), required=True)
    f.add_argument("--data", default="/data/gsm8k/test.parquet")
    f.add_argument("--inputs", required=True)
    f.add_argument("--prompt-limit", type=int, default=PROMPT_LIMIT)
    f.add_argument("--response-limit", type=int, default=RESPONSE_LIMIT)
    s = sub.add_parser("score")
    s.add_argument("--model", required=True)
    s.add_argument("--inputs", required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--policy-id")
    s.add_argument("--tp", type=int, default=1)
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--count", type=int, default=1319)
    s.add_argument("--batch", type=int, default=8)
    a = p.parse_args()
    freeze(a) if a.cmd == "freeze" else score(a)


if __name__ == "__main__":
    main()
