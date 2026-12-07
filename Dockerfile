# syntax=docker/dockerfile:1
FROM ubuntu:26.04@sha256:d66b366dac61b575bee2aef07e9c26e8070096fbe84a3d4d3eb0da069b5d76db AS base

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG TARGETARCH
RUN test "$TARGETARCH" = amd64 || { echo "Build with --platform linux/amd64 for Trainium2."; exit 1; }

COPY docker/install-system.sh /tmp/install-system.sh
RUN bash /tmp/install-system.sh && rm /tmp/install-system.sh

COPY --from=ghcr.io/astral-sh/uv:0.11.14 /uv /uvx /usr/local/bin/
ENV UV_PYTHON_INSTALL_DIR=/opt/verl/python \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/opt/verl/venv \
    VERL_NEURON_ROLLOUT_PYTHON=/opt/verl/rollout/bin/python \
    VERL_NEURON_PYTHON=/opt/verl/venv/bin/python \
    PLUGIN_DIR=/opt/verl/sources/verl-hardware-plugin \
    PATH=/opt/verl/venv/bin:/opt/aws/neuron/bin:/opt/amazon/efa/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/opt/verl/venv/lib:/opt/aws/neuron/lib:/opt/aws/neuron/cuda-stubs:/opt/amazon/efa/lib:/opt/amazon/efa/lib64 \
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    VERL_PLATFORM=aws \
    VERL_NEURON_PROCESS_ROLE=controller \
    VLLM_PLUGINS="" \
    NEURON_LOGICAL_NC_CONFIG=2

COPY docker/requirements.lock docker/install-python.sh /opt/verl/build/
RUN --mount=type=cache,target=/root/.cache/uv \
    bash /opt/verl/build/install-python.sh \
    && chown -R ubuntu:ubuntu /opt/verl

# libarchive is required by neuronx-cc's native compiler. GitHub CLI and SSH
# support development against the mounted Git checkouts.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libarchive13t64 gh openssh-client \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Check native compiler dependencies even on builders without Neuron hardware.
RUN python - <<'PY'
from pathlib import Path
import subprocess
import sys

compiler = Path(sys.prefix) / "lib/python3.12/site-packages/neuronxcc"
checked = 0
for binary in compiler.glob("**/bin/*"):
    if not binary.is_file():
        continue
    with binary.open("rb") as stream:
        if stream.read(4) != b"\x7fELF":
            continue
    result = subprocess.check_output(["ldd", str(binary)], text=True)
    if "not found" in result:
        raise SystemExit(f"Missing compiler dependencies for {binary}:\n{result}")
    checked += 1
assert checked, "No native Neuron compiler binaries found"
print(f"Checked shared libraries for {checked} Neuron compiler binaries.")
PY

# Immutable public source snapshots.
ARG PLUGIN_REVISION=6a2d9af081add3a3bd3b76c08c7f12b0b5535ec9
ARG TORCHTITAN_REVISION=98afedf244786dbf8696ae47d7c0fe4ab37f1edf
ARG VLLM_NEURON_REVISION=df145077e00e23d201249fbb877a08ef65b4af39
RUN <<'BASH'
set -euo pipefail
fetch_source() {
    local repository=$1 revision=$2 destination=$3
    mkdir -p "$destination"
    curl --fail --location --retry 3 "https://codeload.github.com/$repository/tar.gz/$revision" \
        | tar -xz --strip-components=1 -C "$destination"
}
fetch_source czkkkkkk/upstream-to-verl-hardware-plugin "$PLUGIN_REVISION" "$PLUGIN_DIR"
fetch_source czkkkkkk/torchtitan-neuron "$TORCHTITAN_REVISION" /opt/verl/sources/torchtitan-neuron
fetch_source czkkkkkk/vllm-neuron "$VLLM_NEURON_REVISION" /opt/verl/sources/vllm-neuron
printf 'verl-hardware-plugin %s\ntorchtitan-neuron %s\nvllm-neuron %s\n' \
    "$PLUGIN_REVISION" "$TORCHTITAN_REVISION" "$VLLM_NEURON_REVISION" > /opt/verl/source-revisions.txt
chown -R ubuntu:ubuntu /opt/verl/sources
BASH

COPY docker/check_sdk.py /opt/verl/build/
USER ubuntu
RUN <<'BASH'
set -euo pipefail
for python in "$VERL_NEURON_PYTHON" "$VERL_NEURON_ROLLOUT_PYTHON"; do
    uv pip install --python "$python" --no-deps --no-build-isolation \
        -e /opt/verl/sources/torchtitan-neuron -e /opt/verl/sources/vllm-neuron -e "$PLUGIN_DIR"
done
"$VERL_NEURON_PYTHON" /opt/verl/build/check_sdk.py both
uv pip freeze --python "$VERL_NEURON_PYTHON" > /opt/verl/installed-packages.txt
uv pip freeze --python "$VERL_NEURON_ROLLOUT_PYTHON" > /opt/verl/rollout-installed-packages.txt
BASH

ENV RAY_DEDUP_LOGS=1 \
    HF_HOME=/cache/huggingface \
    XDG_CACHE_HOME=/cache \
    NKI_COMPILE_CACHE_URL=/cache/nki \
    VLLM_CACHE_ROOT=/cache/vllm \
    TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor \
    PYTHONPYCACHEPREFIX=/cache/pycache
USER root
RUN mkdir -p /data /cache /runs \
    && chown ubuntu:ubuntu /data /cache /runs
USER ubuntu
