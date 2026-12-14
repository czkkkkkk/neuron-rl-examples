"""uni-agent task logs -> one CSV row per episode, with where the episode's wall time went.

    python episodes.py <log root> [--out episodes.csv] [--step-from-path]

Reads every ``task.log`` under the root. Time is attributed from the log's own timestamps (1 s resolution):
sandbox setup (task start -> first agent step), LLM (each ``STEP n`` line -> the following ``Prompt Tokens``
line, which uni-agent prints when the model returns), tool (each ``ACTION`` -> its ``OBSERVATION``, timeout or
error line) and reward (the evaluator's own ``eval finished in X s``). ``other_s`` is what is left of the
episode wall time.
"""

from __future__ import annotations

import argparse
import hashlib
import csv
import re
import sys
from datetime import datetime
from pathlib import Path

STAMP = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \| [^|]+\| \w+\s+\| (.*)$")
FIELDS = [
    "step",
    "session",
    "instance_id",
    "termination",
    "resolved",
    "turns",
    "tool_calls",
    "timeouts",
    "errors",
    "first_prompt_tokens",
    "last_prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "context_overflow",
    "signature",
    "start_epoch",
    "end_epoch",
    "wall_s",
    "sandbox_setup_s",
    "llm_s",
    "tool_s",
    "reward_s",
    "other_s",
    "log",
]


def _epoch(text: str) -> float:
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S").timestamp()


def parse_log(path: Path) -> dict | None:
    events = []
    for line in path.read_text(errors="replace").splitlines():
        m = STAMP.match(line)
        if m:
            events.append((_epoch(m.group(1)), m.group(2)))
    if not events:
        return None
    row = {k: "" for k in FIELDS}
    row["log"] = str(path)
    row["start_epoch"] = events[0][0]
    row["end_epoch"] = events[-1][0]
    llm = tool = reward = 0.0
    step_t = action_t = None
    first_step_t = None
    prompts, completions, completion = [], [], 0
    for t, msg in events:
        if msg.startswith("starting ") and "instance_id=" in msg:
            m = re.search(r"instance_id=([^,)]+)", msg)
            if m:
                row["instance_id"] = m.group(1)
        if re.search(r"={5,} STEP \d+ ={5,}", msg):
            step_t = t
            first_step_t = first_step_t if first_step_t is not None else t
        elif msg.startswith("Prompt Tokens:") and step_t is not None:
            llm += t - step_t
            step_t = None
            m = re.match(r"Prompt Tokens: (\d+), Completion Tokens: (\d+)", msg)
            if m:
                prompts.append(int(m.group(1)))
                completion += int(m.group(2))
                completions.append(int(m.group(2)))
        elif "ACTION (" in msg:
            action_t = t
        elif action_t is not None and ("OBSERVATION (" in msg or "TIMEOUT (" in msg or "TOOL " in msg):
            tool += t - action_t
            action_t = None
        elif msg.startswith("Episode done:"):
            for key, field in (
                ("termination_reason", "termination"),
                ("steps", "turns"),
                ("tool_calls", "tool_calls"),
                ("timeouts", "timeouts"),
                ("errors", "errors"),
                ("total_tokens", "total_tokens"),
            ):
                m = re.search(rf"{key}=(\S+)", msg)
                if m:
                    row[field] = m.group(1)
        elif msg.startswith("eval finished in"):
            m = re.match(r"eval finished in ([0-9.]+)s", msg)
            if m:
                reward += float(m.group(1))
        elif msg.startswith("task done:"):
            m = re.search(r"resolved=(\w+)", msg)
            if m:
                row["resolved"] = int(m.group(1) == "True")
        if "maximum context length" in msg:
            row["context_overflow"] = 1
    text = path.read_text(errors="replace")
    if not row["context_overflow"]:
        row["context_overflow"] = int("maximum context length" in text or "exceeds the max" in text)
    if row["context_overflow"] and row["termination"] in ("unknown_error", "error", ""):
        row["termination"] = "context_overflow"
    # Same instance and per-turn token counts means the same trajectory; report.py counts distinct samples per group.
    row["signature"] = hashlib.sha1(repr((prompts, completions)).encode()).hexdigest()[:12]
    row["first_prompt_tokens"] = prompts[0] if prompts else ""
    row["last_prompt_tokens"] = prompts[-1] if prompts else ""
    row["completion_tokens"] = completion
    wall = row["end_epoch"] - row["start_epoch"]
    setup = (first_step_t - row["start_epoch"]) if first_step_t is not None else 0.0
    row.update(
        wall_s=wall,
        sandbox_setup_s=setup,
        llm_s=llm,
        tool_s=tool,
        reward_s=reward,
        other_s=max(0.0, wall - setup - llm - tool - reward),
    )
    return row


def collect(root: Path) -> list[dict]:
    rows = []
    for log in sorted(root.rglob("task.log")):
        row = parse_log(log)
        if row is None:
            continue
        rel = log.relative_to(root).parts
        step = next((p.split("_", 1)[1] for p in rel if re.fullmatch(r"step_\d+", p)), "")
        row["step"] = step
        row["session"] = rel[-2] if len(rel) >= 2 else ""
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = collect(args.root)
    out = open(args.out, "w", newline="") if args.out else sys.stdout
    writer = csv.DictWriter(out, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    if args.out:
        out.close()
        print(f"{len(rows)} episodes -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
