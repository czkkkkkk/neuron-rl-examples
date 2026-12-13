#!/usr/bin/env bash
set -euo pipefail
UNI_AGENT_REV=1fd09f8d8efb66cc3404c688d80b87b4f8fef085
UNI_AGENT_DIR=/opt/verl/sources/uni-agent
mkdir -p "$UNI_AGENT_DIR"
curl --fail --location --retry 3 "https://codeload.github.com/verl-project/uni-agent/tar.gz/$UNI_AGENT_REV" \
    | tar -xz -C "$UNI_AGENT_DIR" --strip-components=1
uv pip install --python "$VERL_NEURON_PYTHON" --no-deps --no-build-isolation -e "$UNI_AGENT_DIR"
printf 'uni-agent %s\n' "$UNI_AGENT_REV" > /opt/verl/memagent-revisions.txt
