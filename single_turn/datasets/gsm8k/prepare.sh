#!/usr/bin/env bash
# Prepare a pinned checkpoint and either full GSM8K or the fixed 4K training stream.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
model=$1
stream=$2
case "$model" in
    Qwen3-0.6B) revision=c1899de289a04d12100db370d81485cdf75e47ca ;;
    Qwen3-8B) revision=b968826d9c46dd6066d109eabc6255188de91218 ;;
    Qwen3.8-27B) revision=37561816e66b5b9153b1b64c10968c18c1e6f4a0 ;;
    *) echo "Unknown model: $model" >&2; exit 2 ;;
esac
gsm8k_revision=740312add88f781978c0658806c59bc2815b9866
mkdir -p "$MODEL_DIR" "$DATA_DIR"
(
    flock 9
    if [[ $(cat "$MODEL_DIR/REVISION" 2>/dev/null || true) != "$revision" ]]; then
        hf download "Qwen/$model" --revision "$revision" --local-dir "$MODEL_DIR"
        printf '%s\n' "$revision" > "$MODEL_DIR/REVISION"
    fi
) 9>"$MODEL_DIR/.prepare.lock"
exec 9>"$DATA_DIR/.prepare.lock"
flock 9
if [[ -f $DATA_DIR/STREAM && $(cat "$DATA_DIR/STREAM") != "$stream" ]]; then
    echo "Choose a distinct DATA_PATH for the $stream stream" >&2
    exit 2
fi
if [[ -s $DATA_DIR/train.parquet && -s $DATA_DIR/test.parquet &&
      $(cat "$DATA_DIR/REVISION" 2>/dev/null || true) == "$gsm8k_revision" &&
      $(cat "$DATA_DIR/STREAM" 2>/dev/null || true) == "$stream" ]]; then exit 0; fi
hf download --repo-type dataset openai/gsm8k --revision "$gsm8k_revision" --local-dir "$DATA_DIR/raw"
staging=$(mktemp -d "$DATA_DIR/.prepare-XXXXXX")
trap 'rm -rf "$staging"' EXIT
mkdir "$staging/full"
python3 "$here/prepare_gsm8k.py" --local_dataset_path "$DATA_DIR/raw" --local_save_dir "$staging/full"
case "$stream" in
    full) result="$staging/full" ;;
    staleness) result="$staging/staleness"; python3 "$here/prepare_data.py" "$staging/full" "$result" --staleness ;;
    fixed) result="$staging/fixed"; python3 "$here/prepare_data.py" "$staging/full" "$result" ;;
    *) echo "Unknown GSM8K stream: $stream" >&2; exit 2 ;;
esac
mv "$result/train.parquet" "$result/test.parquet" "$DATA_DIR/"
printf '%s\n' "$gsm8k_revision" > "$DATA_DIR/REVISION"
printf '%s\n' "$stream" > "$DATA_DIR/STREAM"
