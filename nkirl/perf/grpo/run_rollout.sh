#!/usr/bin/env bash
# Run the NKIRL rollout alone, on the dataset's prompts, with the tool and the reward (nkirl_bench/agent_rollout.py).
#
#   RAY_ADDRESS=<head ip>:<port> RUN_DIR=<shared run directory> MODEL_DIR=... DATA_DIR=... PROFILER_REMOTE_URL=... \
#       [NKIRL_BENCH_PROMPTS=8] [NKIRL_BENCH_INFLIGHT=8] [NKIRL_BENCH_REWARD=1] \
#       bash /workspace/nkirl/perf/grpo/run_rollout.sh [--model ...] actor_rollout_ref.rollout.nnodes=1 [hydra overrides...]
#
# Call it where you would call run_ray.sh. It takes the same environment, options and overrides, and it
# starts only the rollout replicas: set actor_rollout_ref.rollout.nnodes to the nodes of the Ray cluster.
# It writes rollout.json, rollout.md, rollout.log, calls/ and telemetry/ in RUN_DIR.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../../../docker/stages.sh"
source "$experiment/settings.sh"
export RUN_DIR=${run_dir:?set RUN_DIR or --run-dir to shared storage}
python=${VERL_NEURON_PYTHON:-python3}
mkdir -p "$RUN_DIR/telemetry"

export NKIRL_BENCH_TRACE_DIR=${NKIRL_BENCH_TRACE_DIR:-$RUN_DIR/calls}
export PYTHONPATH="$here/hooks:$here${PYTHONPATH:+:$PYTHONPATH}"
export RAY_FORWARD_ENV="${RAY_FORWARD_ENV:-} NKIRL_BENCH_TRACE_DIR VLLM_NEURON_KV_ADMISSION"
export NKIRL_MAIN_MODULE=nkirl_bench.agent_rollout NKIRL_LOG_NAME=rollout.log

PYTHONPATH="$here" "$python" -m nkirl_bench.telemetry "$RUN_DIR/telemetry" --period "${MONITOR_PERIOD:-10s}" &
telemetry=$!
trap 'kill "$telemetry" 2>/dev/null || true' EXIT
bash "$here/run_ray.sh" "$@"
