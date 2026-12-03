#!/usr/bin/env bash
set -euo pipefail

usage() { echo "Usage: VERL_DEV_IMAGE=<gsm8k-image> $0 [--prepare|--direct]"; }
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    ''|--prepare|--direct) ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then usage >&2; exit 2; fi

: "${VERL_DEV_IMAGE:?Set VERL_DEV_IMAGE to the GSM8K Docker image tag}"
recipe=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$recipe/../.." && pwd)
VERL_DEV_STORAGE=$(realpath -m "${VERL_DEV_STORAGE:-$root/.docker-data}")
export VERL_DEV_STORAGE
sources="$VERL_DEV_STORAGE/rl-sources"
mkdir -p "$sources" "$VERL_DEV_STORAGE/runs"

# Publish each checkout only after fetching and applying its recipe patch.
checkout() (
    set -euo pipefail
    local repo=$1 rev=$2 patch=${3:-} suffix=${4:-}
    local dest="$sources/${repo##*/}-$rev$suffix"
    if [[ ! -d "$dest/.git" ]]; then
        local staging
        staging=$(mktemp -d "$sources/.checkout-XXXXXX")
        trap 'rm -rf "$staging"' EXIT
        git -C "$staging" init -q
        git -C "$staging" fetch -q --depth=1 "https://github.com/$repo.git" "$rev"
        git -C "$staging" checkout -q --detach FETCH_HEAD
        if [[ -n "$patch" ]]; then git -C "$staging" apply "$patch"; fi
        mv -T "$staging" "$dest" || [[ -d "$dest/.git" ]]
    fi
    printf '%s\n' "$dest"
)

plugin_patch="$recipe/host-staging.patch"
mode_suffix=''
if [[ ${1:-} == --direct ]]; then
    plugin_patch=''
    mode_suffix=-direct
fi
VERL_DEV_PLUGIN_DIR=$(checkout amazon-contributing/upstream-to-verl-hardware-plugin \
    a6706bd3f8b249f493cc90f280c2f396e45b7ab9 "$plugin_patch" "$mode_suffix")
VERL_DEV_TORCHTITAN_DIR=$(checkout czkkkkkk/torchtitan-neuron 272a4ff1ab77e2c42e80995c95d8ce761c2ea197)
VERL_DEV_VLLM_DIR=$(checkout czkkkkkk/vllm-neuron 38ecd0e31db2bfd39ff2c234079277e36d5ace07)
export VERL_DEV_PLUGIN_DIR VERL_DEV_TORCHTITAN_DIR VERL_DEV_VLLM_DIR
export VERL_DEV_NEURON_DEVICE_COUNT=16
export VERL_DEV_CONTAINER=${VERL_DEV_CONTAINER:-${VERL_DEV_IMAGE//[!a-zA-Z0-9_.-]/-}-rl-gsm8k$mode_suffix}

dev=(bash "$root/docker/dev.sh")
train=/workspace/benchamrks/rl/train.sh
if [[ ${1:-} == --prepare ]]; then
    exec "${dev[@]}" bash "$train" --prepare
fi

run_dir=$(mktemp -d "$VERL_DEV_STORAGE/runs/gsm8k-qwen3-8b$mode_suffix-$(date -u +%Y%m%d-%H%M%S)-XXXXXX")
echo "Run directory: $run_dir"
if [[ ${1:-} == --direct ]]; then
    echo 'Checking direct NIXL weight transfer between two Trainium cores.'
    "${dev[@]}" env RUN_NEURON_NIXL_TESTS=1 OMP_NUM_THREADS=2 python -m pytest -q -s \
        /opt/verl/sources/verl-hardware-plugin/tests/accelerators/neuron/test_nixl_hardware.py \
        |& tee "$run_dir/transport.log"
fi
"${dev[@]}" env RUN_DIR="/runs/${run_dir##*/}" bash "$train"
python3 "$recipe/timings.py" "$run_dir/train.log" > "$run_dir/timings.csv.tmp"
mv "$run_dir/timings.csv.tmp" "$run_dir/timings.csv"
echo "Timings: $run_dir/timings.csv"
