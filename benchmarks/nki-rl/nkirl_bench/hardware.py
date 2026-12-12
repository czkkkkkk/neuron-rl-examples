# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Peak compute and memory bandwidth, the denominators of MFU and MBU.

Values are per chip, from the public specifications (README.md lists them). A trn2.48xlarge has 16
Trainium2 chips, each with 667 dense BF16 TFLOPS, 96 GiB of HBM and 2.9 TB/s. With
``NEURON_LOGICAL_NC_CONFIG=2`` a chip shows 4 logical NeuronCores, and verl counts each logical core as
one "GPU". Override the values on the command line if your hardware differs.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chip:
    name: str
    bf16_tflops: float
    hbm_tb_per_s: float
    hbm_gib: float
    logical_cores: int
    chips_per_node: int

    def per_core(self, cores: int) -> tuple[float, float]:
        """Peak FLOP/s and HBM bytes/s of ``cores`` logical cores."""
        chips = cores / self.logical_cores
        return chips * self.bf16_tflops * 1e12, chips * self.hbm_tb_per_s * 1e12


CHIPS = {
    "trn2": Chip("trn2", bf16_tflops=667.0, hbm_tb_per_s=2.9, hbm_gib=96.0, logical_cores=4, chips_per_node=16),
    "h200": Chip("h200", bf16_tflops=989.0, hbm_tb_per_s=4.8, hbm_gib=141.0, logical_cores=1, chips_per_node=8),
    "h100": Chip("h100", bf16_tflops=989.0, hbm_tb_per_s=3.35, hbm_gib=80.0, logical_cores=1, chips_per_node=8),
}


def chip(name: str, bf16_tflops: float | None = None, hbm_tb_per_s: float | None = None) -> Chip:
    base = CHIPS[name]
    return Chip(
        base.name,
        bf16_tflops if bf16_tflops is not None else base.bf16_tflops,
        hbm_tb_per_s if hbm_tb_per_s is not None else base.hbm_tb_per_s,
        base.hbm_gib,
        base.logical_cores,
        base.chips_per_node,
    )
