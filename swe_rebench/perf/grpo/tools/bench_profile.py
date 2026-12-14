"""Load a recipe and a runtime merged over the shared verl config, as Hydra composes them for the trainer.

from bench_profile import load; cfg = load("swe_rebench_16k", "trn2_qwen3_32b")
python bench_profile.py swe_rebench_16k trn2_qwen3_32b swe_bench.checkpoint [KEY...]   # print keys, one per line
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

EXPERIMENT = Path(__file__).resolve().parent.parent


def load(recipe: str, runtime: str) -> DictConfig:
    base = OmegaConf.load(EXPERIMENT / "config.yaml")
    for key in ("defaults", "hydra"):
        base.pop(key, None)
    return OmegaConf.merge(
        base,
        OmegaConf.load(EXPERIMENT / "recipes" / f"{recipe}.yaml"),
        OmegaConf.load(EXPERIMENT / "runtime" / f"{runtime}.yaml"),
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--recipe", required=True, help="recipes/<name>.yaml")
    parser.add_argument("--runtime", required=True, help="runtime/<name>.yaml")


if __name__ == "__main__":
    cfg = load(sys.argv[1], sys.argv[2])
    for key in sys.argv[3:]:
        print(OmegaConf.select(cfg, key))
