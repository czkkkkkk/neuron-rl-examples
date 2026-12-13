#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && $1 == --run-dir ]] || { echo "Usage: $0 --run-dir DIR" >&2; exit 2; }
exec python3 -m json.tool "$2/results.json"
