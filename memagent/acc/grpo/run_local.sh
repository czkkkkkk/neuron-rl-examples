#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../docker/stages.sh"
source "$experiment/settings.sh"
neuron_run_mounts hotpotqa_train_32k.parquet hotpotqa_dev.parquet
neuron_devices 16
exec docker run --rm --init "${devices[@]}" "${mounts[@]}" --network=host --shm-size=160g \
    --ulimit memlock=-1:-1 -e MODEL_DIR=/model -e DATA_DIR=/inputs -e RUN_DIR=/runs -e WANDB_API_KEY \
    "$image" bash run_grpo.sh "${config[@]}" "${extra[@]}"
