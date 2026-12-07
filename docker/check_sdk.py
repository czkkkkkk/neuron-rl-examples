"""Check SDK 2.34 packages and source checkout selection for the requested role."""

import argparse
import importlib.util
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("role", choices=["both", "trainer", "actor", "rollout", "qwen-rollout"])
p.add_argument(
    "--hardware",
    action="store_true",
    help="also check the host driver and a real tensor operation",
)
args = p.parse_args()
if args.role == "both":
    for interpreter, role in [("VERL_NEURON_PYTHON", "actor"), ("VERL_NEURON_ROLLOUT_PYTHON", "rollout")]:
        python = Path(os.environ[interpreter])
        command = [str(python), __file__, role]
        if args.hardware:
            command.append("--hardware")
        environment = {
            **os.environ,
            "VIRTUAL_ENV": str(python.parent.parent),
            "PATH": f"{python.parent}:{os.environ['PATH']}",
            "LD_LIBRARY_PATH": f"{python.parent.parent / 'lib'}:{os.environ['LD_LIBRARY_PATH']}",
        }
        subprocess.run(command, env=environment, check=True)
    sys.exit(0)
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
    "vllm-neuron": "0.32.0.1.3.0",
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

# A wheel could report the same version while taking precedence over the source checkout.
for module, checkout in {
    "torchtitan_neuron": "torchtitan-neuron",
    "torchtitan": "torchtitan-neuron",
    "vllm_neuron": "vllm-neuron",
    "verl_hardware_plugin": "verl-hardware-plugin",
}.items():
    root = Path("/opt/verl/sources") / checkout
    require(module, Path(importlib.util.find_spec(module).origin).resolve().parent, root / module)
if args.hardware:
    require(
        "host driver",
        Path("/sys/module/neuron/version").read_text().strip(),
        "2.32.6.0",
    )
    os.environ["VERL_NEURON_PROCESS_ROLE"] = "rollout" if serving else "trainer"
    if serving:
        import vllm_neuron  # noqa: F401 - initializes the GA vLLM native backend
        import libtorch_neuronx_lite  # noqa: F401 - registers the lite Neuron device
        import torch

        expected = torch.tensor([1.5, -2.0], dtype=torch.bfloat16)
        torch.testing.assert_close(expected.to("neuron:0").cpu(), expected, rtol=0, atol=0)
        if "torch_neuronx" in sys.modules:
            raise SystemExit("Rollout unexpectedly loaded the actor's torch_neuronx runtime")
        print("Rollout lite BF16 device round trip passed")
    else:
        import torch
        import torch_neuronx  # noqa: F401 - registers the native training device

        torch.testing.assert_close(
            (torch.tensor([1.0], device="neuron") + 1).cpu(), torch.tensor([2.0])
        )
        print("Actor native device addition passed")
