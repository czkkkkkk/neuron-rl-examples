"""Verify the GA package pins and the Qwen Python source actually selected by this interpreter."""

import argparse
import hashlib
import importlib.util
import subprocess
from importlib.metadata import version
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("role", choices=["trainer", "actor", "rollout", "qwen-rollout"])
p.add_argument(
    "--hardware",
    action="store_true",
    help="also check the host driver and a real tensor operation",
)
args = p.parse_args()
serving = args.role in {"rollout", "qwen-rollout"}


def require(name, actual, expected):
    if actual != expected:
        raise SystemExit(f"{name}: expected {expected}; found {actual}")
    print(f"{name}={actual}")


for name, pin in {
    "torch": "2.13.0+cpu",
    "torch-neuronx": "2.13.3.1.53673+12cb4e6",
    "nki": "0.8.0+44686950052.g5b291982",
    "neuronx-cc": "2.29.16866.0+afdc7c06",
    "libtorch-neuronx-lite": "2.13.0.1.0.4452+284c23a0",
    "torchtitan-neuron": "0.2.2+neuron.2",
    "vllm-neuron": "0.32.0.1.3.0+a52d3fa",
    "verl": "0.9.1",
    "vllm": "0.32.0" if serving else "0.29.0",
    "transformers": "5.17.0" if serving else "5.10.4",
}.items():
    require(name, version(name), pin)
for name, pin in {
    "runtime-lib": "2.36.8.0-bc66b3e06",
    "collectives": "2.36.0.0-b015ace79",
    "tools": "2.34.29.0-c71b80fa5",
}.items():
    package = f"aws-neuronx-{name}"
    require(
        package,
        subprocess.check_output(
            ["dpkg-query", "-W", "-f=${Version}", package], text=True
        ),
        pin,
    )

# The wheel/version metadata alone can't distinguish a working tree from the unpatched GA packages.
sources = {
    "actor": {
        "torchtitan_neuron/models/qwen3_8/nki_gdn.py": "d498716fbf40eae6d34d56ac14723a1ae8664de83877f29ea3467e1881f31ece",
        "torchtitan_neuron/models/qwen3_8/__init__.py": "44e950af95096db3bb9480118e3c0ebdee06b8fe5bf97b83c3b554507b005c2b",
        "torchtitan/models/qwen3_5/model.py": "f7e95244837e9d125c0224c07ab83e5d489cee9436092f24f933a7a3fe15a322",
    },
    "qwen-rollout": {
        "vllm_neuron/model/qwen3_5/model_bf16.py": "013e3a8263f729fce37b02eb1952b7a371fec26b32305f23b8593fb2995b2a79",
        "vllm_neuron/model/qwen3_5/recurrent_cache.py": "0b89fc4164a71582c6e4dc17fdf72c9b80cd1588bc2e8f8923f6de2ec1a288c6",
        "vllm_neuron/model/registry.py": "00ddd5b1343264e378f60088141765636a6ca8a97ba65ca4b8c3dd3b42494824",
        "vllm_neuron/functional/sampling_vocabulary.py": "ef8f558a19d28c1feb93853e44790bd64c363ee0f52f2f1536074d09fbf88e08",
    },
}
for relative, expected in sources.get(args.role, {}).items():
    package, child = relative.split("/", 1)
    path = Path(importlib.util.find_spec(package).origin).parent / child
    require(relative, hashlib.sha256(path.read_bytes()).hexdigest(), expected)
if args.role == "qwen-rollout":
    package = Path(importlib.util.find_spec("vllm_neuron").origin).parent
    tree = hashlib.sha256()
    for f in sorted(package.rglob("*.py")):
        tree.update(
            str(f.relative_to(package.parent)).encode()
            + b"\0"
            + hashlib.sha256(f.read_bytes()).digest()
        )
    require(
        "vllm_neuron Python tree",
        tree.hexdigest(),
        "0032af8a646cd2bde6e098dfdd4d4cc6aeb6260d9f54c510ce82b5288951019d",
    )
if args.hardware:
    require(
        "host driver",
        Path("/sys/module/neuron/version").read_text().strip(),
        "2.32.6.0",
    )
    import torch
    import torch_neuronx  # noqa: F401 - registers the Neuron device

    torch.testing.assert_close(
        (torch.tensor([1.0], device="neuron") + 1).cpu(), torch.tensor([2.0])
    )
