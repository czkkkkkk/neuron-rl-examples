#!/usr/bin/env bash
# Run the NKIRL recipe as a benchmark: per-call tracing, per-node telemetry and a report at the end.
#
#   RAY_ADDRESS=<head ip>:<port> RUN_DIR=<shared run directory> MODEL_DIR=... DATA_DIR=... \
#       PROFILER_REMOTE_URL=... bash /workspace/nkirl/perf/grpo/run_profiled.sh [hydra overrides...]
#
# Call it where you would call run_ray.sh: in the head node's container, on a Ray cluster that
# is already up. It takes the same environment and overrides, and it writes these files in RUN_DIR:
#   calls/        one line per rollout generate call and per profiler request (nkirl_bench/call_trace.py)
#   telemetry/    neuron-monitor and host samples of every node, and the time of each metrics line
#   bench/        the model config, and NRT profiles when NKIRL_BENCH_PROFILE_STEPS is set
#   report.md     and report.json (nkirl_bench/analyze.py); rerun the analyzer at any time
#
# NRT profiles (README.md has the details):
#   NKIRL_BENCH_PROFILE_STEPS         training steps to profile, for example "2" or "2,3"; empty: no profile
#   NKIRL_BENCH_PROFILE_ROLES         "actor,rollout" (default), "actor" or "rollout"
#   NKIRL_BENCH_PROFILE_RANKS         profiled ranks of each role (default "0")
#   NKIRL_BENCH_PROFILE_DEVICE        1: also the device profile (hardware instructions, about 5 GB HBM per core)
#   NKIRL_BENCH_PROFILE_MINI_BATCHES  update mini-batches in the actor profile (default 1; empty: the whole update)
#   NKIRL_BENCH_PROFILE_DECODE_STEPS  "start:end" engine steps of each rollout profile (default "32:96")
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../../../docker/stages.sh"
source "$experiment/settings.sh"
export RUN_DIR=${run_dir:?set RUN_DIR or --run-dir to shared storage}
: "${MODEL_DIR:?set MODEL_DIR}"
python=${VERL_NEURON_PYTHON:-python3}
mkdir -p "$RUN_DIR/bench" "$RUN_DIR/telemetry"
exec > >(tee -a "$RUN_DIR/bench.log") 2>&1
echo "driver_start_epoch $(date +%s)"
cp "$MODEL_DIR/config.json" "$RUN_DIR/bench/model_config.json"

export NKIRL_BENCH_TRACE_DIR=${NKIRL_BENCH_TRACE_DIR:-$RUN_DIR/calls}
export PYTHONPATH="$here/hooks${PYTHONPATH:+:$PYTHONPATH}"
export RAY_FORWARD_ENV="${RAY_FORWARD_ENV:-} NKIRL_BENCH_TRACE_DIR"

PYTHONPATH="$here" "$python" -m nkirl_bench.telemetry "$RUN_DIR/telemetry" --period "${MONITOR_PERIOD:-10s}" &
telemetry=$!
# verl logs step durations only; stamp each metrics line with the wall-clock time it appeared.
touch "$RUN_DIR/metrics.jsonl"
(
    tail -n 0 -F "$RUN_DIR/metrics.jsonl" 2>/dev/null | while IFS= read -r line; do
        echo "$(date +%s.%N) ${line:0:24}"
    done >> "$RUN_DIR/telemetry/metrics_stamps.txt"
) &
stamps=$!
cleanup() {
    kill "$telemetry" 2>/dev/null || true
    pkill -P "$stamps" 2>/dev/null || true
    kill "$stamps" 2>/dev/null || true
}
trap cleanup EXIT

profile=()
if [ -n "${NKIRL_BENCH_PROFILE_STEPS:-}" ]; then
    contents=neuron
    [ "${NKIRL_BENCH_PROFILE_DEVICE:-0}" = 1 ] && contents=neuron_device
    roles=",${NKIRL_BENCH_PROFILE_ROLES:-actor,rollout},"
    actor=False rollout=False
    [[ $roles == *,actor,* ]] && actor=True
    [[ $roles == *,rollout,* ]] && rollout=True
    ranks="[${NKIRL_BENCH_PROFILE_RANKS:-0}]"
    decode=${NKIRL_BENCH_PROFILE_DECODE_STEPS:-32:96}
    profile=(
        global_profiler.tool=torch
        "global_profiler.steps=[${NKIRL_BENCH_PROFILE_STEPS}]"
        global_profiler.save_path="$RUN_DIR/bench/profile"
    )
    for role in actor rollout; do
        key=actor_rollout_ref.$role.profiler
        profile+=(
            "$key.enable=${!role}" "$key.ranks=$ranks"
            "$key.tool_config.torch.contents=[$contents,cpu]" "$key.tool_config.torch.discrete=True"
        )
    done
    if [ -n "${NKIRL_BENCH_PROFILE_MINI_BATCHES-1}" ]; then
        profile+=(
            actor_rollout_ref.actor.profiler.tool_config.torch.schedule.active="${NKIRL_BENCH_PROFILE_MINI_BATCHES-1}"
            actor_rollout_ref.actor.profiler.tool_config.torch.schedule.repeat=1
        )
    fi
    profile+=(
        actor_rollout_ref.rollout.profiler.tool_config.torch.profile_token_start="${decode%%:*}"
        actor_rollout_ref.rollout.profiler.tool_config.torch.profile_token_end="${decode##*:}"
    )
    echo "profiling: ${profile[*]}"
fi

rc=0
bash "$here/run_ray.sh" ${profile[@]+"${profile[@]}"} "$@" || rc=$?
cleanup
if [ -n "${NKIRL_BENCH_PROFILE_STEPS:-}" ]; then
    PYTHONPATH="$here" "$python" -m nkirl_bench.neuron_profile "$RUN_DIR/bench/profile" ||
        echo "the profile summary failed; rerun nkirl_bench.neuron_profile"
fi
PYTHONPATH="$here" "$python" -m nkirl_bench.analyze "$RUN_DIR" || echo "the report failed; rerun nkirl_bench.analyze"
exit "$rc"
