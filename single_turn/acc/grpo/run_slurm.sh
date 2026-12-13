#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../docker/stages.sh"
source "$experiment/settings.sh" --model Qwen3.8-27B "$@"
[[ $model == Qwen3.8-27B && $runtime == gpu_2node ]] || { echo "Use the two-node Qwen3.8-27B profile here" >&2; exit 2; }
new_run
export GPU_BASELINE_DIR="$experiment" GPU_BASELINE_IMAGE="$image" WORK_PATH="$storage"
export RUN_DIR="$run_dir" MODEL_PATH="$model_path" DATA_PATH="$data_path"
flags=(--output="$run_dir/slurm-%j.log")
if $wait_job; then flags+=(--wait); fi
exec sbatch "${flags[@]}" "$experiment/run_2node.sbatch" "recipes=$recipe" "runtime=$runtime" "${extra[@]}"
