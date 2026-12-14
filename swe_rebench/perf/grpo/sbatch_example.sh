#!/usr/bin/env bash
# Example Slurm wrapper: the first allocated node trains, the others serve rollouts.
#   sbatch -N 2 --exclusive sbatch_example.sh rl Qwen3-32B
#   sbatch -N 3 --exclusive sbatch_example.sh rl Qwen3.8-27B
#   sbatch -N 1 --exclusive sbatch_example.sh rollout Qwen3-32B --levels 32,64
# Set IMAGE (present on every node), WORK_PATH (shared by the nodes) and SWE_BENCH_DIR before submitting; sbatch
# exports them.
#SBATCH -J swe-rebench-bench
#SBATCH -t 24:00:00
set -euo pipefail
mode=${1:?rl|rollout} model=${2:?Qwen3-32B|Qwen3.8-27B}; shift 2
mapfile -t hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export NODE_EXEC="srun --overlap -N1 -n1 -w"
# sbatch runs a spooled copy of this script, so point at the checkout explicitly.
bench=${SWE_BENCH_DIR:?Set SWE_BENCH_DIR to swe_rebench/perf/grpo in your checkout}
if [[ $mode == rl ]]; then
    rollout=$(IFS=,; echo "${hosts[*]:1}")
    exec bash "$bench/run.sh" rl --model "$model" --actor "${hosts[0]}" --rollout "$rollout" "$@"
fi
exec bash "$bench/run.sh" "$mode" --model "$model" --nodes "$(IFS=,; echo "${hosts[*]}")" "$@"
