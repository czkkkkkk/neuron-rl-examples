#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../docker/stages.sh"
source "$experiment/settings.sh"
neuron_run_mounts train.parquet test.parquet
verify=()
if [[ ${extra[0]:-} == --verify ]]; then verify=(--verify); extra=("${extra[@]:1}"); fi
echo "Checking NIXL transport"
exec_job "${mounts[@]}" \
    -e RUN_NEURON_NIXL_TESTS=1 -e OMP_NUM_THREADS=2 trn2-benchmark python -m pytest -q -s \
    /opt/verl/sources/verl-hardware-plugin/tests/accelerators/neuron/test_nixl_hardware.py |& tee "$run_dir/transport.log"
(exec_job "${mounts[@]}" \
    -e MODEL_DIR=/model -e DATA_DIR=/inputs -e RUN_DIR=/runs -e CONTEXT_PARALLEL_SIZE \
    trn2-benchmark bash train.sh "${verify[@]}" "${config[@]}" "${extra[@]}")
"$experiment/evaluate.sh" --run-dir "$run_dir"
