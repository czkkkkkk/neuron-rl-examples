#!/usr/bin/env bash
# Held-out GSM8K on one 8-GPU node (vLLM), several evaluations in parallel. Each spec is
#   name:model_dir:inputs_json:policy_id_or_-:tp:instances
# and every instance scores its contiguous slice of the 1,319 frozen prompts on its own GPUs.
#   bash gpu_baseline/gsm8k/eval.sh "gpu-8b-base-think0:$WORK_PATH/models/Qwen3-8B:$WORK_PATH/eval/inputs-8b-think0.json:-:1:8"
set -euo pipefail
: "${GPU_BASELINE_IMAGE:?}" "${WORK_PATH:?}"
read -ra docker <<< "${DOCKER:-docker}"
mkdir -p "$WORK_PATH/eval"
names=(); trap 'for n in "${names[@]}"; do "${docker[@]}" rm -f "$n" >/dev/null 2>&1 || true; done' EXIT
trap 'exit 143' TERM INT
gpu=0; pids=()
for spec in "$@"; do
    IFS=: read -r name model inputs policy tp inst <<< "$spec"
    per=$(( (1319 + inst - 1) / inst )); per=$(( (per + 7) / 8 * 8 ))
    for ((k = 0; k < inst; k++)); do
        start=$((k * per)); [[ $start -ge 1319 ]] && break
        [[ $((gpu + tp)) -le 8 ]] || { echo "specs need more than 8 GPUs" >&2; exit 2; }
        cname=gsm8k-4k-geval-$$-$name-$k; names+=("$cname")
        pol=(); [[ $policy != - ]] && pol=(--policy-id "$policy")
        # Select GPUs inside the container: --gpus device=<list> did not isolate replicas on our hosts.
        "${docker[@]}" run --name "$cname" --init --rm --user "$(id -u):$(id -g)" --gpus all \
            -e CUDA_VISIBLE_DEVICES="$(seq -s, $gpu $((gpu + tp - 1)))" --ipc=host --shm-size=40g --ulimit memlock=-1:-1 \
            -v "$(realpath "$model"):/model:ro" -v "$(realpath "$inputs"):/inputs.json:ro" -v "$(realpath "$WORK_PATH/eval"):/results" \
            -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=2 -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
            "$GPU_BASELINE_IMAGE" uv run --no-project python -u /opt/gpu_baseline/gsm8k/evaluate.py score \
            --model /model --inputs /inputs.json --output "/results/$name-$start.jsonl" "${pol[@]}" \
            --tp "$tp" --start "$start" --count "$per" > "$WORK_PATH/eval/$name-$start.log" 2>&1 &
        pids+=($!); gpu=$((gpu + tp))
    done
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done; exit $rc
