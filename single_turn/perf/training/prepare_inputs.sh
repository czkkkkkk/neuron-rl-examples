#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../docker/stages.sh"
source "$experiment/settings.sh"
mkdir -p "$model_path"
[[ -f "$TORCHTITAN_DIR/torchtitan_neuron/models/qwen3_8/context_parallel.py" ]] || { echo "Set TORCHTITAN_DIR to TorchTitan-Neuron with Qwen3.8 support" >&2; exit 1; }
docker run --rm -v "$model_path:/model" "$image" bash -ec '
    rev=37561816e66b5b9153b1b64c10968c18c1e6f4a0
    hf download Qwen/Qwen3.8-27B --revision "$rev" --local-dir /model
    echo "$rev" > /model/REVISION
'
