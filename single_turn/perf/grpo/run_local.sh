#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../docker/stages.sh"
source "$experiment/settings.sh"
neuron_run_mounts train.parquet test.parquet
verify=()
if [[ ${extra[0]:-} == --verify ]]; then verify=(--verify); extra=("${extra[@]:1}"); fi
neuron_devices 16
echo "Checking NIXL transport"
docker run --rm --init "${devices[@]}" "${mounts[@]}" --shm-size=16g --ulimit memlock=-1:-1 \
    -e RUN_NEURON_NIXL_TESTS=1 -e OMP_NUM_THREADS=2 "$image" python -m pytest -q -s \
    /opt/verl/sources/verl-hardware-plugin/tests/accelerators/neuron/test_nixl_hardware.py |& tee "$run_dir/transport.log"
docker run --rm --init "${devices[@]}" "${mounts[@]}" --shm-size=16g --ulimit memlock=-1:-1 \
    -e MODEL_DIR=/model -e DATA_DIR=/inputs -e RUN_DIR=/runs -e CONTEXT_PARALLEL_SIZE \
    "$image" bash train.sh "${verify[@]}" "${config[@]}" "${extra[@]}"
"$experiment/evaluate.sh" --run-dir "$run_dir"
