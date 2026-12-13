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
container="c4-$(basename "$run")-$$"
mkdir -p "$storage/cache"
neuron_devices 16
for repo in examples titan; do
    dir=$TORCHTITAN_DIR; if [[ $repo == examples ]]; then dir="$root"; fi
    git -C "$dir" rev-parse HEAD > "$run/$repo.revision"
    git -C "$dir" status --short > "$run/$repo.status"
    git -C "$dir" diff HEAD > "$run/$repo.patch"
done
docker image inspect --format '{{.Id}}' "$image" > "$run/image.id"
printf 'Benchmark results: %s\n' "$run"
trap 'docker rm -f "$container" >/dev/null 2>&1 || true' EXIT
docker run -d --init --name "$container" "${devices[@]}" --shm-size 16g --ulimit memlock=-1:-1 \
    --mount "type=bind,src=$experiment,dst=/benchmark,readonly" \
    --mount "type=bind,src=$(realpath "$TORCHTITAN_DIR"),dst=/opt/verl/sources/torchtitan-neuron,readonly" \
    --mount "type=bind,src=$model_path,dst=/data/Qwen3.8-27B,readonly" \
    --mount "type=bind,src=$(realpath "$storage/cache"),dst=/cache" --mount "type=bind,src=$run,dst=/runs" \
    -e OMP_NUM_THREADS=1 -e TOKENIZERS_PARALLELISM=false -e HF_HUB_OFFLINE=1 \
    -e NEURON_USE_NKI_ALLTOALLV=0 -e NEURON_RT_MAP_HBM=1 -e NEURON_RT_ENABLE_P2P=0 -e FI_EFA_ENABLE_SHM_TRANSFER=0 \
    --entrypoint sleep "$image" infinity >/dev/null
docker exec "$container" neuron-ls -j > "$run/devices.json"
docker exec -e VERL_NEURON_PROCESS_ROLE=trainer -e TORCH_DEVICE_BACKEND_AUTOLOAD=1 "$container" python /benchmark/benchmark.py --recipe "/benchmark/recipes/$recipe.yaml" --runtime "/benchmark/runtime/$runtime.yaml" "${extra[@]}"
