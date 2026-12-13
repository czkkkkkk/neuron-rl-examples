# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""FLOPs and bytes of a decoder-only model, from its Hugging Face ``config.json``.

Covered: dense Qwen3/Llama-style decoders and the Qwen3.5/3.8 hybrid decoder (Gated DeltaNet linear
attention plus gated full attention, ``layer_types``). One multiply-add counts as 2 FLOPs.

* Matmul FLOPs per token: ``2 x`` the weights that multiply activations, including the LM head and
  excluding the embedding lookup.
* Full attention: ``4 x heads x head_dim x t`` FLOPs for the token at position ``t`` (QK^T and AV), so
  a causal sequence of ``L`` tokens costs ``2 x heads x head_dim x L^2``.
* Gated DeltaNet: the recurrent form, ``6 x dk x dv`` FLOPs per value head per token (state read,
  rank-1 update, output). The chunked kernel's extra intra-chunk work is not counted.
* Training: model FLOPs are 3 forward passes (forward and backward). With full activation
  checkpointing the hardware runs a 4th forward; ``hardware_flops`` counts it.
* Decode bytes per step: every weight once (BF16), plus per sequence the KV cache of its full-attention
  layers and a read and a write of the linear-attention state.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


@dataclass
class ModelCost:
    name: str
    matmul_params: float
    total_params: float
    full_layers: int
    linear_layers: int
    heads: int
    head_dim: int
    kv_heads: int
    linear_value_heads: int = 0
    linear_key_dim: int = 0
    linear_value_dim: int = 0
    weight_bytes_per_param: float = 2.0
    kv_bytes_per_value: float = 2.0
    state_bytes_per_value: float = 4.0
    notes: list[str] = field(default_factory=list)

    def forward_flops(self, seq_len: float) -> float:
        """Forward FLOPs of one causal sequence of ``seq_len`` tokens."""
        linear = 2.0 * self.matmul_params * seq_len
        attention = self.full_layers * 2.0 * self.heads * self.head_dim * seq_len * seq_len
        recurrent = self.linear_layers * 6.0 * self.linear_key_dim * self.linear_value_dim
        recurrent *= self.linear_value_heads * seq_len
        return linear + attention + recurrent

    def decode_flops(self, context: float) -> float:
        """Forward FLOPs of one new token that attends to ``context`` earlier tokens."""
        return (
            2.0 * self.matmul_params
            + self.full_layers * 4.0 * self.heads * self.head_dim * context
            + self.linear_layers * 6.0 * self.linear_key_dim * self.linear_value_dim * self.linear_value_heads
        )

    def train_flops(self, seq_lens: list[float]) -> float:
        return 3.0 * sum(self.forward_flops(n) for n in seq_lens)

    def hardware_flops(self, seq_lens: list[float], recompute: bool = True) -> float:
        return (4.0 if recompute else 3.0) * sum(self.forward_flops(n) for n in seq_lens)

    @property
    def weight_bytes(self) -> float:
        return self.total_params * self.weight_bytes_per_param

    @property
    def kv_bytes_per_token(self) -> float:
        return self.full_layers * 2.0 * self.kv_heads * self.head_dim * self.kv_bytes_per_value

    @property
    def state_bytes_per_sequence(self) -> float:
        per_layer = self.linear_value_heads * self.linear_key_dim * self.linear_value_dim * self.state_bytes_per_value
        return self.linear_layers * per_layer

    def decode_step_bytes(self, contexts: list[float]) -> float:
        """HBM bytes of one decode step of a batch whose sequences have ``contexts`` earlier tokens."""
        return (
            self.weight_bytes
            + self.kv_bytes_per_token * sum(contexts)
            + 2.0 * self.state_bytes_per_sequence * len(contexts)
        )


def _text_config(config: dict) -> dict:
    return config.get("text_config", config)


def from_config(config: dict, name: str = "model") -> ModelCost:
    c = _text_config(config)
    hidden = c["hidden_size"]
    layers = c["num_hidden_layers"]
    heads = c["num_attention_heads"]
    kv_heads = c.get("num_key_value_heads", heads)
    head_dim = c.get("head_dim") or hidden // heads
    inter = c["intermediate_size"]
    vocab = c["vocab_size"]
    types = c.get("layer_types") or ["full_attention"] * layers
    full = sum(1 for t in types if t == "full_attention")
    linear = sum(1 for t in types if t == "linear_attention")
    notes = []
    if full + linear != layers:
        notes.append(f"layer_types has {len(types)} entries of kinds {sorted(set(types))}")

    q_out = heads * head_dim * (2 if c.get("attn_output_gate") else 1)
    attn = hidden * q_out + 2 * hidden * kv_heads * head_dim + heads * head_dim * hidden
    mlp = 3 * hidden * inter
    lin_k_heads = c.get("linear_num_key_heads", 0)
    lin_v_heads = c.get("linear_num_value_heads", 0)
    dk = c.get("linear_key_head_dim", 0)
    dv = c.get("linear_value_head_dim", 0)
    key_dim, value_dim = lin_k_heads * dk, lin_v_heads * dv
    gdn = hidden * (2 * key_dim + 2 * value_dim) + hidden * 2 * lin_v_heads + value_dim * hidden
    gdn_conv = (2 * key_dim + value_dim) * c.get("linear_conv_kernel_dim", 0)
    head = hidden * vocab
    embed = 0 if c.get("tie_word_embeddings") else hidden * vocab
    matmul = full * (attn + mlp) + linear * (gdn + mlp) + head
    total = matmul + linear * gdn_conv + embed
    return ModelCost(
        name=name,
        matmul_params=float(matmul),
        total_params=float(total),
        full_layers=full,
        linear_layers=linear,
        heads=heads,
        head_dim=head_dim,
        kv_heads=kv_heads,
        linear_value_heads=lin_v_heads,
        linear_key_dim=dk,
        linear_value_dim=dv,
        state_bytes_per_value=4.0 if c.get("mamba_ssm_dtype", "float32") == "float32" else 2.0,
        notes=notes,
    )


def from_model_dir(path: str) -> ModelCost:
    with open(os.path.join(path, "config.json")) as handle:
        return from_config(json.load(handle), os.path.basename(os.path.normpath(path)))
