#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../docker/stages.sh"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then exec python3 "$experiment/benchmark.py" --help; fi
source "$experiment/settings.sh"
args=(--recipe "$experiment/recipes/$recipe.yaml" --runtime "$experiment/runtime/$runtime.yaml" "${extra[@]}")
for arg in "${extra[@]}"; do
    case "$arg" in --dry-run|--help|-h) exec python3 "$experiment/benchmark.py" "${args[@]}" ;; esac
done
python3 "$experiment/benchmark.py" "${args[@]}" --dry-run >/dev/null
[[ -f "$model_path/model.safetensors.index.json" ]] || { echo "Missing checkpoint at $model_path" >&2; exit 1; }
[[ -f "$TORCHTITAN_DIR/torchtitan_neuron/models/qwen3_8/context_parallel.py" ]] || { echo "Missing Qwen3.8 support in $TORCHTITAN_DIR" >&2; exit 1; }
new_run
run=$run_dir
mkdir -p "$storage/cache"
for repo in examples titan; do
    dir=$TORCHTITAN_DIR; if [[ $repo == examples ]]; then dir="$root"; fi
    git -C "$dir" rev-parse HEAD > "$run/$repo.revision"
    git -C "$dir" status --short > "$run/$repo.status"
    git -C "$dir" diff HEAD > "$run/$repo.patch"
done
"${docker[@]}" image inspect --format '{{.Id}}' "$image" > "$run/image.id"
printf 'Benchmark results: %s\n' "$run"
exec_job -v "$experiment:/benchmark:ro" -v "$TORCHTITAN_DIR:/opt/verl/sources/torchtitan-neuron:ro" \
    -v "$model_path:/data/Qwen3.8-27B:ro" -v "$storage/cache:/cache" -v "$run:/runs" \
    -e OMP_NUM_THREADS=1 -e TOKENIZERS_PARALLELISM=false -e HF_HUB_OFFLINE=1 \
    -e NEURON_USE_NKI_ALLTOALLV=0 -e NEURON_RT_MAP_HBM=1 -e NEURON_RT_ENABLE_P2P=0 -e FI_EFA_ENABLE_SHM_TRANSFER=0 \
    --entrypoint bash trn2-benchmark -ec '
        neuron-ls -j > /runs/devices.json
        export VERL_NEURON_PROCESS_ROLE=trainer TORCH_DEVICE_BACKEND_AUTOLOAD=1
        exec python /benchmark/benchmark.py "$@"
    ' bash --recipe "/benchmark/recipes/$recipe.yaml" --runtime "/benchmark/runtime/$runtime.yaml" "${extra[@]}"
