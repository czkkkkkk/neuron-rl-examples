#!/usr/bin/env bash
# Download the pinned checkpoints and GSM8K, then build the 4k data stream. Run in the GPU baseline image with
#   /data/models (writable) and /data/gsm8k_4k (writable) mounted.
set -euo pipefail
models=/data/models data=/data/gsm8k_4k
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
declare -A revision=([Qwen3-8B]=b968826d9c46dd6066d109eabc6255188de91218 [Qwen3.8-27B]=37561816e66b5b9153b1b64c10968c18c1e6f4a0)
for name in ${MODELS:-Qwen3-8B Qwen3.8-27B}; do
    if [[ $(cat "$models/$name/REVISION" 2>/dev/null) != "${revision[$name]}" ]]; then
        hf download "Qwen/$name" --revision "${revision[$name]}" --local-dir "$models/$name"
        printf '%s\n' "${revision[$name]}" > "$models/$name/REVISION"
    fi
done
gsm8k_rev=740312add88f781978c0658806c59bc2815b9866
hf download --repo-type dataset openai/gsm8k --revision "$gsm8k_rev" --local-dir "$data/raw"
uv run --no-project python /opt/verl/examples/gsm8k/prepare_gsm8k.py --local_dataset_path "$data/raw" --local_save_dir "$data/full"
uv run --no-project python "$here/prepare_data.py" "$data/full" "$data"
printf '%s\n' "$gsm8k_rev" > "$data/REVISION"
