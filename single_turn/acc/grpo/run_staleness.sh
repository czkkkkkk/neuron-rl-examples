#!/usr/bin/env bash
# Run the eight-arm Trn2 sweep or its shorter sizing probe.
set -euo pipefail
source "$(dirname "$0")/../../../docker/stages.sh"
mode=--staleness
case "${1:-}" in
    --staleness|--staleness-probe) mode=$1; shift ;;
esac
source "$experiment/settings.sh" --runtime trn2_1node "$@"
[[ $runtime == trn2_1node ]] || { echo "Select the Trn2 runtime for the sweep" >&2; exit 2; }
neuron_run_mounts train.parquet test.parquet
neuron_devices 16
exec docker run --rm --init "${devices[@]}" "${mounts[@]}" --network=host --shm-size=160g --ulimit memlock=-1:-1 \
    -e MODEL_DIR=/model -e DATA_DIR=/inputs -e STUDY_DIR=/runs \
    -e ACTOR_MICROBATCH="${ACTOR_MICROBATCH:-1}" -e LOGPROB_MICROBATCH="${LOGPROB_MICROBATCH:-1}" \
    -e ROLLOUT_MAX_SEQS="${ROLLOUT_MAX_SEQS:-8}" \
    "$image" bash staleness_trn2.sh "$mode" "${config[@]}" "${extra[@]}"
