#!/bin/bash
# Copy a model directory from shared storage to node-local disk once and print the local path, so the actor ranks
# and every vLLM replica read local disk. The copy is reused while file names and sizes match.
#   stage_model.sh <model dir> <local root>
set -euo pipefail
src=${1%/}; root=${2%/}; dst=$root/$(basename "$src")
listing() { (cd "$1" && find . -type f ! -name '.staged' -printf '%P %s\n' | sort); }
if [ -f "$dst/.staged" ] && [ "$(listing "$src")" = "$(listing "$dst")" ]; then echo "$dst"; exit 0; fi
mkdir -p "$root"; rm -rf "$dst.tmp"; cp -a "$src" "$dst.tmp"
[ "$(listing "$src")" = "$(listing "$dst.tmp")" ] || { echo "stage copy mismatch for $src" >&2; exit 1; }
touch "$dst.tmp/.staged"; rm -rf "$dst"; mv "$dst.tmp" "$dst"; echo "$dst"
