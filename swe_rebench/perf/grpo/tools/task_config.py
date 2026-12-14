"""Write the uni-agent task config for one recipe, runtime and run.

    python task_config.py --recipe swe_rebench_64k --runtime trn2_qwen38_27b --run-id <id> \
        --out <run dir>/task_config.yaml

Turns, tokens per turn, sampling and the sandbox runtime come from the recipe and runtime, so rollout-only and RL runs use
the same agent. Sandboxes carry the label ``swe-bench-run=<run id>`` so the launcher can remove them, and they
start only from images already on the node (``pull_policy: never``; ``run.sh prepare`` pulls them).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "tools"))
import bench_profile as profile_mod  # noqa: E402


def build(recipe: str, runtime: str, run_id: str) -> list[dict]:
    profile = profile_mod.load(recipe, runtime)
    bench, rollout = profile.swe_bench, profile.actor_rollout_ref.rollout
    if int(bench.sandbox_runtime_timeout) <= int(bench.episode_timeout_s):
        # The sandbox container exits when its sleep ends; an episode still running then loses its reward eval.
        raise ValueError("swe_bench.sandbox_runtime_timeout must exceed swe_bench.episode_timeout_s")
    sampling = {"temperature": 1.0, "top_p": 1.0, "max_tokens_per_turn": int(bench.max_tokens_per_turn)}
    if int(rollout.top_k) > 0:
        sampling["top_k"] = int(rollout.top_k)
    return [
        {
            "name": "swe_rebench",
            "sandbox": {
                "provider": "docker",
                "runtime_timeout": int(bench.sandbox_runtime_timeout),
                "sandbox_kwargs": {
                    "pull_policy": "never",
                    "start_timeout": 600,
                    "run_args": ["--label", f"swe-bench-run={run_id}"],
                },
            },
            "agent": {
                "name": "react",
                "max_steps": int(bench.max_steps),
                "tools": [
                    {
                        "name": "stateful_shell",
                        "command_timeout": 120,
                        "env_vars": {"PAGER": "cat", "GIT_PAGER": "cat", "PIP_PROGRESS_BAR": "off"},
                    },
                    {"name": "str_replace_editor"},
                    {"name": "submit"},
                ],
                "sampling_params_override": sampling,
            },
        }
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    profile_mod.add_arguments(parser)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, help="Override the recipe's agent turns (smoke tests)")
    args = parser.parse_args()
    tasks = build(args.recipe, args.runtime, args.run_id)
    if args.max_steps:
        tasks[0]["agent"]["max_steps"] = args.max_steps
    args.out.write_text(yaml.safe_dump(tasks, sort_keys=False))


if __name__ == "__main__":
    main()
