#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && $1 == --run-dir ]] || { echo "Usage: $0 --run-dir DIR" >&2; exit 2; }
tmp=$(mktemp "$2/.timings-XXXXXX")
trap 'rm -f "$tmp"' EXIT
python3 "$(dirname "$0")/timings.py" "$2/train.log" > "$tmp"
mv "$tmp" "$2/timings.csv"
echo "Timings: $2/timings.csv"
