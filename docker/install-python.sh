#!/usr/bin/env bash
set -euo pipefail
uv venv --managed-python --python 3.12.13 /opt/verl/venv

# This is the complete tested package set. --no-deps preserves the Neuron
# recipe's intentional exclusions of CUDA kernels, audio libraries, and cu13.
uv pip install --python "$VERL_NEURON_PYTHON" --torch-backend cpu \
    --index https://pip.repos.neuron.amazonaws.com --index-strategy unsafe-best-match \
    --no-deps -r /opt/verl/build/requirements.lock
uv pip install --python "$VERL_NEURON_PYTHON" --no-deps --no-build-isolation \
    -e "$PLUGIN_DIR"

"$VERL_NEURON_PYTHON" - <<'PY'
import sys
import sysconfig
from pathlib import Path

prefix = Path(sys.prefix)
links = prefix / "lib/nixl-cuda-stubs"
links.mkdir()
runtime = prefix / "lib/python3.12/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12"
(links / "libcudart.so.12").symlink_to(runtime)
(links / "libcuda.so.1").symlink_to("/opt/aws/neuron/cuda-stubs/libcuda.so.1")
# The lite runtime imports TorchXLA, which links against shared libpython.
shared_python = Path(sysconfig.get_config_var("LIBDIR")) / sysconfig.get_config_var("LDLIBRARY")
for name in {shared_python.name, sysconfig.get_config_var("INSTSONAME")} - {None}:
    (prefix / "lib" / name).symlink_to(shared_python)
PY
# vLLM 0.32 requires newer Transformers than the verl 0.9.1 actor.
# Seed the second environment from the same locked packages, then update only its serving dependencies.
cp -a /opt/verl/venv /opt/verl/rollout
"$VERL_NEURON_PYTHON" - <<'PYTHON'
from pathlib import Path
for path in Path("/opt/verl/rollout/bin").iterdir():
    if path.is_file() and not path.is_symlink():
        with path.open("rb") as f:
            if f.read(17) == b"#!/opt/verl/venv/":
                path.write_bytes(path.read_bytes().replace(b"#!/opt/verl/venv/", b"#!/opt/verl/rollout/", 1))
PYTHON
uv pip install --python "$VERL_NEURON_ROLLOUT_PYTHON" --no-deps --default-index https://pypi.org/simple \
    vllm==0.32.0 transformers==5.17.0 tokenizers==0.23.3 xgrammar==0.2.8 flashinfer-python==0.7.0.post1
"$VERL_NEURON_PYTHON" /opt/verl/build/check_sdk.py trainer
"$VERL_NEURON_ROLLOUT_PYTHON" /opt/verl/build/check_sdk.py rollout
uv pip freeze --python "$VERL_NEURON_PYTHON" > /opt/verl/installed-packages.txt
