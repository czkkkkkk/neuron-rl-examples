#!/usr/bin/env bash
set -euo pipefail

usage() { echo "Usage: VERL_DEV_IMAGE=<gsm8k-image> $0 [--prepare|--direct|--verify|--staleness|--staleness-probe]"; }
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    ''|--prepare|--direct|--verify|--staleness|--staleness-probe) ;;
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

# Publish each checkout only after fetching its pinned revision.
checkout() (
    set -euo pipefail
    local repo=$1 rev=$2
    local dest="$sources/${repo##*/}-$rev"
    if [[ ! -d "$dest/.git" ]]; then
        local staging
        staging=$(mktemp -d "$sources/.checkout-XXXXXX")
        trap 'rm -rf "$staging"' EXIT
        git -C "$staging" init -q
        git -C "$staging" fetch -q --depth=1 "https://github.com/$repo.git" "$rev"
        git -C "$staging" checkout -q --detach FETCH_HEAD
        mv -T "$staging" "$dest" || [[ -d "$dest/.git" ]]
    fi
    printf '%s\n' "$dest"
)

# Use the same source revisions as the packages checked when the image was built.
manifest=$(docker run --rm --entrypoint cat "$VERL_DEV_IMAGE" /opt/verl/source-revisions.txt)
revision() {
    local sha
    sha=$(awk -v name="$1" '$1 == name { print $2 }' <<< "$manifest")
    [[ $sha =~ ^[a-f0-9]{40}$ ]] || { echo "Invalid revision for $1 in $VERL_DEV_IMAGE" >&2; return 1; }
    printf '%s\n' "$sha"
}
plugin_sha=$(revision verl-hardware-plugin)
titan_sha=$(revision torchtitan-neuron)
vllm_sha=$(revision vllm-neuron)
VERL_DEV_PLUGIN_DIR=$(checkout amazon-contributing/upstream-to-verl-hardware-plugin "$plugin_sha")
VERL_DEV_TORCHTITAN_DIR=$(checkout czkkkkkk/torchtitan-neuron "$titan_sha")
VERL_DEV_VLLM_DIR=$(checkout czkkkkkk/vllm-neuron "$vllm_sha")
export VERL_DEV_PLUGIN_DIR VERL_DEV_TORCHTITAN_DIR VERL_DEV_VLLM_DIR
export VERL_DEV_NEURON_DEVICE_COUNT=16
export VERL_DEV_CONTAINER=${VERL_DEV_CONTAINER:-${VERL_DEV_IMAGE//[!a-zA-Z0-9_.-]/-}-rl-gsm8k-direct}

dev=(bash "$root/docker/dev.sh")
train=/workspace/benchmarks/rl/train.sh
case "${1:-}" in
    --staleness|--staleness-probe)
        study=$(mktemp -d "$VERL_DEV_STORAGE/runs/gsm8k${1#-}-XXXXXXXX")
        echo "Study directory: $study"
        exec "${dev[@]}" env "STUDY_DIR=/runs/${study##*/}" \
            "ACTOR_MICROBATCH=${ACTOR_MICROBATCH:-1}" "LOGPROB_MICROBATCH=${LOGPROB_MICROBATCH:-1}" \
            "ROLLOUT_MAX_SEQS=${ROLLOUT_MAX_SEQS:-8}" \
            bash /workspace/accuracy/gsm8k/staleness_trn2.sh "$1"
        ;;
esac
if [[ ${1:-} == --prepare ]]; then
    exec "${dev[@]}" bash "$train" --prepare
fi

cp_size=${CONTEXT_PARALLEL_SIZE:-1}
case "$cp_size" in 1|2) ;; *) echo 'CONTEXT_PARALLEL_SIZE must be 1 or 2' >&2; exit 2 ;; esac
train_args=()
if [[ ${1:-} == --verify ]]; then train_args+=(--verify); fi
run_dir=$(mktemp -d "$VERL_DEV_STORAGE/runs/gsm8k-qwen3-8b-direct-cp${cp_size}-$(date -u +%Y%m%d-%H%M%S)-XXXXXX")
echo "Run directory: $run_dir"
echo 'Checking direct NIXL weight transfer between two Trainium cores.'
"${dev[@]}" env RUN_NEURON_NIXL_TESTS=1 OMP_NUM_THREADS=2 python -m pytest -q -s \
    /opt/verl/sources/verl-hardware-plugin/tests/accelerators/neuron/test_nixl_hardware.py \
    |& tee "$run_dir/transport.log"
"${dev[@]}" env RUN_DIR="/runs/${run_dir##*/}" CONTEXT_PARALLEL_SIZE="$cp_size" bash "$train" "${train_args[@]}"
python3 "$recipe/timings.py" "$run_dir/train.log" > "$run_dir/timings.csv.tmp"
mv "$run_dir/timings.csv.tmp" "$run_dir/timings.csv"
echo "Timings: $run_dir/timings.csv"
