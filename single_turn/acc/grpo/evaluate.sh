#!/usr/bin/env bash
# Freeze prompts once, export the latest saved actor, then score base and trained policies.
set -euo pipefail
[[ $# == 2 && $1 == --run-dir ]] || { echo "Usage: $0 --run-dir DIR" >&2; exit 2; }
out=$(realpath "$2")
here=$(cd "$(dirname "$0")" && pwd)
base=$(cat "$out/metadata/model-path")
data=$(cat "$out/metadata/data-path")
image=$(cat "$out/metadata/image-id")
read -ra docker <<< "${DOCKER:-docker}"
step_dir=$(find "$out/checkpoints" -mindepth 1 -maxdepth 1 -type d -name 'global_step_*' | sort -V | tail -1)
[[ -n $step_dir ]] || { echo "No saved actor in $out/checkpoints" >&2; exit 1; }
step=${step_dir##*_}
mkdir -p "$out/eval"
exec 9>"$out/eval/.lock"
flock 9
common=(--rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$base:/model:ro" -v "$data:/data:ro" -v "$out:/runs")
if [[ ! -s "$out/eval/inputs.json" ]]; then
    settings=$("${docker[@]}" run "${common[@]}" "$image" python3 -c '
from omegaconf import OmegaConf
data = OmegaConf.load("/runs/.hydra/config.yaml").data
print(int(data.apply_chat_template_kwargs.enable_thinking), data.max_prompt_length, data.max_response_length)
')
    read -r think prompt response <<< "$settings"
    "${docker[@]}" run "${common[@]}" "$image" python3 /workspace/single_turn/datasets/gsm8k/evaluate.py freeze \
        --model /model --think "$think" --prompt-limit "$prompt" --response-limit "$response" \
        --data /data/test.parquet --inputs /runs/eval/inputs.tmp
    mv "$out/eval/inputs.tmp" "$out/eval/inputs.json"
fi
if [[ ! -f "$out/export-$step/policy.json" ]]; then
    "${docker[@]}" run "${common[@]}" "$image" python3 export_dcp.py cuda \
        "/runs/checkpoints/global_step_$step/actor/step-$step" /model "/runs/export-$step"
fi
policy=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["policy_id"])' "$out/export-$step/policy.json")
GPU_BASELINE_IMAGE="$image" WORK_PATH="$out" bash "$here/eval.sh" \
    "base:$base:$out/eval/inputs.json:-:1:4" \
    "step$step:$out/export-$step:$out/eval/inputs.json:$policy:1:4"
python3 "$here/../../datasets/gsm8k/score.py" "$out/eval"
