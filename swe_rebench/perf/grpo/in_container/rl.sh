#!/usr/bin/env bash
# RL benchmark entry on the Ray head node's container (after ray_node.sh on every node).
#   rl.sh <recipe> <runtime> [Hydra overrides...]
# Needs RUN_DIR, DATA_PATH, MODEL_DIR (container paths) and RAY_ADDRESS; REPLAY_DIR selects train-only mode. Writes train.log, stamps.txt
# (wall-clock time of the trainer's notable lines) and the file logger's metrics.jsonl into RUN_DIR.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
bench=$(dirname "$here")
source "$here/env.sh"
recipe=${1:?recipe} runtime=${2:?runtime}; shift 2
: "${RUN_DIR:?}" "${DATA_PATH:?}" "${MODEL_DIR:?}" "${RAY_ADDRESS:?}"
export TASK_CONFIG="$RUN_DIR/task_config.yaml"
value() { python "$bench/tools/bench_profile.py" "$recipe" "$runtime" "$1"; }
export SERVED_MODEL_NAME=$(value swe_bench.served_model_name)
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=$(value swe_bench.kv_cap_fraction)
order=$(value swe_bench.actor_core_order)
[[ $order != None ]] && export VERL_NEURON_ACTOR_CORE_ORDER=$order
export VERL_FILE_LOGGER_PATH="$RUN_DIR/metrics.jsonl"
python "$bench/tools/task_config.py" --recipe "$recipe" --runtime "$runtime" --run-id "$(basename "$RUN_DIR")" --out "$TASK_CONFIG" ${MAX_STEPS:+--max-steps $MAX_STEPS}
mapfile -t ray_env < <(python - <<'PY'
import json, sys
from contextlib import redirect_stdout
with redirect_stdout(sys.stderr):
    from verl_hardware_plugin.accelerators.neuron.runtime import public_runtime_env
    runtime = public_runtime_env()
print("ray_kwargs.ray_init.runtime_env.py_executable=" + json.dumps(runtime["py_executable"]))
for name, value in runtime["env_vars"].items():
    print("++ray_kwargs.ray_init.runtime_env.env_vars." + name + "=" + json.dumps(value))
PY
)
extra_env=()
# Ray workers on every node start from `ray start`, not from this shell: resolve the config's ${oc.env:...} paths
# here and export them to the workers too.
paths=("data.train_files=$DATA_PATH" "data.val_files=$DATA_PATH" "actor_rollout_ref.model.path=$MODEL_DIR"
    "actor_rollout_ref.rollout.custom.agent_framework.log_dir=$RUN_DIR/agent_logs"
    "actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.task_config_path=$TASK_CONFIG"
    "actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.model_name=$SERVED_MODEL_NAME")
for name in RUN_DIR DATA_PATH MODEL_DIR TASK_CONFIG SERVED_MODEL_NAME VERL_FILE_LOGGER_PATH VERL_NEURON_ACTOR_CORE_ORDER NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION NEURON_COMPILE_CACHE_URL TORCH_CACHING_PRECOMPILE VLLM_NEURON_DISABLE_PARALLEL_TRACE TORCH_NEURONX_NEFF_CACHE_DIR \
        TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT NKI_COMPILE_CACHE_URL HF_HUB_OFFLINE; do
    [[ -n ${!name:-} ]] || continue
    extra_env+=("++ray_kwargs.ray_init.runtime_env.env_vars.$name=\"${!name}\"")  # quoted: Ray needs strings
done
overrides=()
if [[ -n ${REPLAY_DIR:-} ]]; then  # train-only mode: recorded trajectories instead of agents (tools/replay.py)
    overrides+=("++actor_rollout_ref.rollout.custom.agent_framework.framework_class_fqn=replay.ReplayAgentFramework"
        "++ray_kwargs.ray_init.runtime_env.env_vars.REPLAY_DIR=\"$REPLAY_DIR\""
        "++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=\"$bench/tools\"")
fi
[[ -s $RUN_DIR/overrides.txt ]] && mapfile -t -O "${#overrides[@]}" overrides < "$RUN_DIR/overrides.txt"
cd "$RUN_DIR"
python -u -m verl.trainer.main_ppo --config-path "$bench" --config-name config "recipes=$recipe" "runtime=$runtime" \
    "++ray_kwargs.ray_init.address=$RAY_ADDRESS" trainer.default_local_dir="$RUN_DIR/checkpoints" \
    "${paths[@]}" "${ray_env[@]}" "${extra_env[@]}" "${overrides[@]}" "$@" 2>&1 | python -u "$bench/tools/stamp.py" "$RUN_DIR/stamps.txt" | tee "$RUN_DIR/train.log"
