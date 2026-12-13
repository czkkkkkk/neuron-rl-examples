#!/usr/bin/env bash
# Download public inputs into writable host-mounted directories.
set -euo pipefail
MODEL_REVISION=b968826d9c46dd6066d109eabc6255188de91218
: "${MODEL_DIR:?}" "${DATA_DIR:?}" "${MODEL_REVISION:?}"
mkdir -p "$MODEL_DIR" "$DATA_DIR"
hotpotqa_rev=27275ff4fee67ac0acb6478e405e7ac07efbdc1a
hf download Qwen/Qwen3-8B --revision "$MODEL_REVISION" --local-dir "$MODEL_DIR"
hf download --repo-type dataset BytedTsinghua-SIA/hotpotqa --revision "$hotpotqa_rev" \
    hotpotqa_train_32k.parquet hotpotqa_dev.parquet --local-dir "$DATA_DIR"
test -f "$DATA_DIR/hotpotqa_train_32k.parquet" || { echo "hotpotqa_train_32k.parquet did not download" >&2; exit 1; }
test -f "$DATA_DIR/hotpotqa_dev.parquet" || { echo "hotpotqa_dev.parquet did not download" >&2; exit 1; }
printf '%s\n' "$MODEL_REVISION" > "$MODEL_DIR/REVISION"
printf '%s\n' "$hotpotqa_rev" > "$DATA_DIR/REVISION"
