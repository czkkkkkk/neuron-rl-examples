#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 2 && $1 == --run-dir ]] || { echo "Usage: $0 --run-dir DIR [analysis options]" >&2; exit 2; }
shift
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m nkirl_bench.analyze "$@"
