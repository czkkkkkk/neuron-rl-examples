#!/usr/bin/env bash
# Experiment dependencies (run as root by docker/Dockerfile.trn2 after swe_rebench/deps/install.sh).
set -euo pipefail
python3 "$(dirname "$0")/plugin_core_order.py" "$PLUGIN_DIR"
