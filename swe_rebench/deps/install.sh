#!/usr/bin/env bash
# SWE-rebench application dependencies (run as root by docker/Dockerfile.trn2): uni-agent v0.1.1 (the memagent pin)
# with three fixes, the SWE-rebench evaluator, and a Docker CLI for the per-episode sandboxes. No package already in
# the image changes version.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
UNI_AGENT_REV=1fd09f8d8efb66cc3404c688d80b87b4f8fef085
UNI_AGENT_DIR=/opt/verl/sources/uni-agent
apt-get update
apt-get install -y --no-install-recommends docker-cli || apt-get install -y --no-install-recommends docker.io
apt-get clean && rm -rf /var/lib/apt/lists/*
mkdir -p "$UNI_AGENT_DIR"
curl --fail --location --retry 3 "https://codeload.github.com/verl-project/uni-agent/tar.gz/$UNI_AGENT_REV" \
    | tar -xz -C "$UNI_AGENT_DIR" --strip-components=1
python3 "$here/uni_agent_fork_fix.py" "$UNI_AGENT_DIR"
(cd "$UNI_AGENT_DIR" && git apply "$here/uni-agent-write-file.patch" && git apply "$here/uni-agent-shell-exit.patch")
uv pip install --python "$VERL_NEURON_PYTHON" --no-deps --no-build-isolation -e "$UNI_AGENT_DIR"
# Constrain every installed package to its current version; only new packages are added.
uv pip freeze --python "$VERL_NEURON_PYTHON" | grep -vE '^-e | @ ' > /tmp/installed.txt
uv pip install --python "$VERL_NEURON_PYTHON" --constraint /tmp/installed.txt swebench==4.1.0 docker==7.1.0 jsonschema
rm /tmp/installed.txt
chown -R ubuntu:ubuntu "$UNI_AGENT_DIR"
printf 'uni-agent %s\n' "$UNI_AGENT_REV" >> /opt/verl/source-revisions.txt
"$VERL_NEURON_PYTHON" -c "import uni_agent.framework.entry, uni_agent.tasks.swe_rebench.task, swebench.harness.grading"
docker --version
