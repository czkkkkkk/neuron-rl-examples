"""Export a TorchTitan DCP actor checkpoint (verl step-N) as an HF checkpoint over its verified base.

Works for Qwen3.8-27B and dense Qwen3 at any saved step:
the text weights of the base checkpoint are replaced by the trained ones (kept in each tensor's source dtype);
every other file and tensor (vision tower, MTP) is copied unchanged. Writes policy.json with the step, the DCP
metadata digest, per-shard digests and a policy_id the evaluator checks.

    python export_dcp.py <backend> <.../global_step_N/actor/step-N> <base_dir> <out_dir>
"""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from safetensors.torch import save_file


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""):
            h.update(b)
    return h.hexdigest()


def adapter_for(base: Path, model_keys: set[str]):
    cfg = json.loads((base / "config.json").read_text())
    model_type = cfg.get("model_type")
    if model_type in ("qwen3_5", "qwen3_5_text"):
        from torchtitan.models.qwen3_5 import model_registry
        from torchtitan.models.qwen3_5.state_dict_adapter import Qwen35StateDictAdapter

        text = model_registry("27B", attn_backend="sdpa").model
        text.vision_encoder = None
        return Qwen35StateDictAdapter(text, str(base)), lambda k: k.startswith("model.language_model.") or k == "lm_head.weight"
    if model_type == "qwen3":
        from torchtitan.models import qwen3
        from torchtitan.models.qwen3.state_dict_adapter import Qwen3StateDictAdapter

        fused = any(".wqkv." in k for k in model_keys)
        original = qwen3._build_qwen3_layers

        def build(*args, **kwargs):
            kwargs["fuse_qkv"] = fused  # match the trained layout (the plugin's NeuronTorchtitanEngineConfig.fuse_qkv)
            return original(*args, **kwargs)

        qwen3._build_qwen3_layers = build
        try:
            flavor = {(4096, 36): "8B", (2560, 36): "4B", (1024, 28): "0.6B"}[(cfg["hidden_size"], cfg["num_hidden_layers"])]
            spec = qwen3.model_registry(flavor, attn_backend="sdpa")
        finally:
            qwen3._build_qwen3_layers = original
        spec.model.enable_weight_tying = bool(cfg.get("tie_word_embeddings"))
        return Qwen3StateDictAdapter(spec.model, str(base)), lambda k: True
    raise ValueError(f"unsupported model_type {model_type}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("backend", choices=["cuda", "neuron"])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(6)
    m = re.fullmatch(r"step-(\d+)", a.checkpoint.name)
    assert m and f"global_step_{m.group(1)}" in a.checkpoint.parts, a.checkpoint
    step = int(m.group(1))
    if a.out.exists():
        raise FileExistsError(a.out)
    tmp = a.out.with_name(a.out.name + ".building")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    wm = json.loads((a.base / "model.safetensors.index.json").read_text())["weight_map"]
    meta = dcp.FileSystemReader(a.checkpoint).read_metadata().state_dict_metadata
    model_keys = {k for k in meta if k.startswith("layers.") or k in ("norm.weight", "lm_head.weight", "output.weight", "tok_embeddings.weight")}
    ad, is_text = adapter_for(a.base, model_keys)
    # Assemble the FP32 model tensors from all TP/FSDP DCP shards on CPU.
    state = {k: torch.empty(meta[k].size, dtype=meta[k].properties.dtype) for k in model_keys}
    dcp.load(state, storage_reader=dcp.FileSystemReader(a.checkpoint), no_dist=True)
    learned = ad.to_hf(state)
    del state
    text_keys = {k for k in wm if is_text(k)}
    assert set(learned) == text_keys, (len(learned), len(text_keys), sorted(set(learned) ^ text_keys)[:8])
    for f in a.base.iterdir():
        if f.is_file() and f.suffix != ".safetensors" and f.name not in ("README.md", "crc32.txt"):
            shutil.copy2(f, tmp / f.name)
    stats, digests = {}, {}
    for shard in sorted(set(wm.values())):
        result = {}
        with safe_open(str(a.base / shard), framework="pt", device="cpu") as f:
            for name in f.keys():  # noqa: SIM118 (safe_open is not iterable)
                orig = f.get_tensor(name)
                if name in learned:
                    t = learned.pop(name)
                    assert t.shape == orig.shape and torch.isfinite(t).all(), name
                    t = t.to(dtype=orig.dtype).contiguous()
                    stats[name] = int(torch.count_nonzero(t != orig))
                    result[name] = t
                else:
                    result[name] = orig
            save_file(result, str(tmp / shard), metadata=f.metadata())
        # safetensors writes owner-only files; evaluation containers may run as another user.
        (tmp / shard).chmod(0o644)
        digests[shard] = sha(tmp / shard)
        print("exported", shard, "changed", sum(stats.values()), flush=True)
    assert not learned and sum(stats.values()) > 0
    base_rev = (a.base / "REVISION").read_text().strip() if (a.base / "REVISION").exists() else None
    info = dict(backend=a.backend, global_step=step, base_revision=base_rev, dcp_metadata_sha256=sha(a.checkpoint / ".metadata"),
                shard_sha256=digests, covered_text_tensors=len(text_keys), frozen_source_tensors=len(wm) - len(text_keys),
                changed_parameters=sum(stats.values()), changed_by_tensor=stats)
    info["policy_id"] = f"{a.backend}-step{step}-" + hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()[:20]
    (tmp / "policy.json").write_text(json.dumps(info, indent=2) + "\n")
    tmp.rename(a.out)
    print("EXPORTED_POLICY", info["policy_id"], info["changed_parameters"], flush=True)


if __name__ == "__main__":
    main()
