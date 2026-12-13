#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../docker/stages.sh"
source "$experiment/settings.sh"
neuron_run_mounts hotpotqa_train_32k.parquet hotpotqa_dev.parquet
exec_job "${mounts[@]}" -e MODEL_DIR=/model -e DATA_DIR=/inputs -e RUN_DIR=/runs -e WANDB_API_KEY \
    trn2-job bash run_grpo.sh "${config[@]}" "${extra[@]}"
