#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && $1 == --run-dir ]] || { echo "Usage: $0 --run-dir DIR" >&2; exit 2; }
# verl prints validation rewards and training metrics on the step lines.
grep -E 'step:[[:space:]]*[0-9]+|val-core/|val-aux/' "$2/train.log"
