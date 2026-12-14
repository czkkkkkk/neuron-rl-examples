#!/usr/bin/env bash
# SWE-rebench RL benchmark launcher (host side). See README.md.
#
#   run.sh prepare --model M [--recipe R] --nodes H1[,H2...]  workload data (once) + sandbox images on every node
#   run.sh rollout --model M --nodes H1[,H2] [--levels C1,C2] [--prompts P] [--replicas R] [--prefix-caching]
#                  [--max-steps T]
#   run.sh rl      --model M --actor H0 --rollout H1[,H2] [--steps N] [--max-steps T] [-- Hydra overrides...]
#                  (no --rollout: one node; split its cores with trainer/rollout n_gpus_per_node overrides)
#   run.sh train   --model M --actor H0 --rollout H1[,H2] --replay RUN_DIR [--steps N]
#   run.sh report  <run dir>
#   run.sh clean   --nodes H1[,H2...]                     remove leftover benchmark containers and sandboxes
#
# M is Qwen3-32B or Qwen3.8-27B; --recipe (recipes/) and --runtime (runtime/) default to the model's (settings.sh).
# The image is IMAGE (default: the tag ./prepare_env.sh builds) and must exist on every node. Nodes are reached with
# NODE_EXEC (ssh by default) and must share WORK_PATH at the same path. Use idle, exclusive trn2.48xlarge nodes: a
# run removes any leftover swe-bench containers on its nodes before it starts.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${WORK_PATH:?Set WORK_PATH to a directory shared by all nodes at the same path (data, cache, runs)}"
MODELS_PATH=${MODELS_PATH:-$WORK_PATH/models}
NODE_EXEC=${NODE_EXEC:-ssh}
SUDO=${SUDO:-}  # e.g. "sudo -n" where docker and fuser need root
DOCKER=${DOCKER:-${SUDO:+$SUDO }docker}
bench=/workspace/swe_rebench/perf/grpo

usage() { sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; }
on() {  # on HOST CMD...: run a shell command on a node
    local host=$1; shift
    case "$NODE_EXEC" in
        ssh) ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new "$host" "$*" ;;
        local) bash -c "$*" ;;
        *) $NODE_EXEC "$host" bash -c "$*" ;;
    esac
}
split() { tr ',' ' ' <<< "$1"; }
config_values() {  # config_values KEY...: read recipe + runtime keys with the image's OmegaConf, one per line
    on "$first" "$DOCKER run --rm ${SWE_BENCH_SRC:+--mount type=bind,src=$SWE_BENCH_SRC,dst=$bench,readonly} --entrypoint python $SWE_BENCH_IMAGE \
        $bench/tools/bench_profile.py $recipe $runtime $*"
}

cmd=${1:-}; shift || true
model="" recipe="" runtime="" nodes="" actor="" rollout_nodes="" levels="" prompts="" replicas="" prefix="" steps="" model_path=""
replay="" max_steps=""
hydra=()
while (( $# )); do
    case "$1" in
        --model) model=$2; shift 2 ;;
        --recipe) recipe=$2; shift 2 ;;
        --runtime) runtime=$2; shift 2 ;;
        --nodes) nodes=$2; shift 2 ;;
        --actor) actor=$2; shift 2 ;;
        --rollout) rollout_nodes=$2; shift 2 ;;
        --levels) levels=$2; shift 2 ;;
        --prompts) prompts=$2; shift 2 ;;
        --replicas) replicas=$2; shift 2 ;;
        --prefix-caching) prefix=1; shift ;;
        --steps) steps=$2; shift 2 ;;
        --model-path) model_path=$2; shift 2 ;;
        --replay) replay=$2; shift 2 ;;
        --max-steps) max_steps=$2; shift 2 ;;
        --) shift; hydra=("$@"); break ;;
        -h|--help) usage; exit 0 ;;
        *) [[ $cmd == report && -z ${run_dir:-} ]] && { run_dir=$1; shift; continue; }
           echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

source "$here/settings.sh"
SWE_BENCH_IMAGE=$image
if [[ $cmd == report ]]; then
    : "${run_dir:?run.sh report <run dir>}"
    first=$(hostname)
    NODE_EXEC=local
    $DOCKER run --rm -v "$(realpath "$run_dir"):/run_dir" --entrypoint python "$SWE_BENCH_IMAGE" \
        "$bench/tools/report.py" /run_dir
    exit 0
fi
[[ $cmd == rl || $cmd == train ]] && nodes="$actor${rollout_nodes:+,$rollout_nodes}"
if [[ $cmd == train ]]; then
    [[ -d ${replay:-} && -d $replay/agent_logs ]] || { echo "--replay must be an RL run directory with agent_logs/" >&2; exit 2; }
    replay_id=$(basename "$(realpath "$replay")")
fi
[[ -n $nodes ]] || { usage >&2; exit 2; }
read -ra all <<< "$(split "$nodes")"
first=${all[0]}

clean() {  # clean HOST [RUN]: benchmark containers and sandboxes (of one run, or all)
    local host=$1 run=${2:-}
    local label=${run:+=$run}
    on "$host" "ids=\$( ($DOCKER ps -aq --filter label=swe-bench-run$label; $DOCKER ps -aq --filter label=swe-bench-node$label; \
        $DOCKER ps -aq --filter name=^swe-bench-${run}) | sort -u); \
        [ -z \"\$ids\" ] || $DOCKER rm -f \$ids >/dev/null || true"  # a container already being removed is fine
}
if [[ $cmd == clean ]]; then
    for h in "${all[@]}"; do clean "$h"; echo "cleaned $h"; done
    exit 0
fi
[[ -n $model ]] || { echo "--model is required" >&2; exit 2; }
for f in "recipes/$recipe" "runtime/$runtime"; do
    [[ -f $here/$f.yaml ]] || { echo "Unknown selection: $f.yaml" >&2; exit 2; }
done
{ read -r checkpoint; read -r model_tag; read -r frame; } < <(config_values swe_bench.checkpoint swe_bench.model swe_bench.frame)
[[ $checkpoint == "$model" ]] || { echo "runtime/$runtime is for $checkpoint, not $model" >&2; exit 2; }
model_path=${model_path:-$MODELS_PATH/$checkpoint}
workload=$model_tag-$recipe  # the prepared data depends on the recipe and the model's tokenizer
data_dir=$WORK_PATH/data/swe_rebench/$workload

container_args() {  # docker run arguments shared by every benchmark container
    local run=$1
    printf '%s ' --init --network=host --shm-size=160g --ulimit memlock=-1:-1 --device /dev/infiniband
    for i in $(seq 0 15); do printf '%s ' --device "/dev/neuron$i"; done
    printf '%s ' -v /var/run/docker.sock:/var/run/docker.sock "--group-add \$(stat -c %g /var/run/docker.sock)" \
        --label "swe-bench-node=$run" \
        --mount "type=bind,src=$model_path,dst=/models/$checkpoint,readonly" \
        --mount "type=bind,src=$WORK_PATH/data,dst=/data" --mount "type=bind,src=$WORK_PATH/cache,dst=/cache" \
        --mount "type=bind,src=$WORK_PATH/runs,dst=/runs"
    # Development: SWE_BENCH_SRC (a shared copy of swe_rebench/perf/grpo) replaces the image's copy.
    [[ -n ${SWE_BENCH_SRC:-} ]] && printf '%s ' --mount "type=bind,src=$SWE_BENCH_SRC,dst=$bench,readonly"
    return 0
}

if [[ $cmd == prepare ]]; then
    mkdir -p "$WORK_PATH"/{data/swe_rebench,cache,runs}
    raw=$WORK_PATH/data/swe_rebench/swe_rebench_filtered.parquet
    if [[ ! -s $raw ]]; then
        on "$first" "$DOCKER run --rm -e HF_HUB_OFFLINE=0 --mount type=bind,src=$WORK_PATH/data,dst=/data \
            --mount type=bind,src=$WORK_PATH/cache,dst=/cache --entrypoint python $SWE_BENCH_IMAGE \
            -m uni_agent.tasks.swe_rebench.preprocess --local-save-dir /data/swe_rebench"
    fi
    on "$first" "$DOCKER run --rm --mount type=bind,src=$model_path,dst=/models/$checkpoint,readonly \
        --mount type=bind,src=$WORK_PATH/data,dst=/data ${SWE_BENCH_SRC:+--mount type=bind,src=$SWE_BENCH_SRC,dst=$bench,readonly} \
        --entrypoint python $SWE_BENCH_IMAGE $bench/tools/prepare.py --recipe $recipe --runtime $runtime \
        --raw /data/swe_rebench/swe_rebench_filtered.parquet --model-dir /models/$checkpoint --out /data/swe_rebench/$workload"
    for h in "${all[@]}"; do
        on "$h" "ok=0 fail=0; while read -r im; do $DOCKER image inspect \$im >/dev/null 2>&1 || \
            $DOCKER pull -q \$im >/dev/null 2>&1 || $DOCKER pull -q \$im >/dev/null 2>&1 && ok=\$((ok+1)) || \
            fail=\$((fail+1)); done < $data_dir/images.txt; echo \"\$(hostname -s): \$ok images ready, \$fail failed\"" &
    done
    wait
    exit 0
fi

[[ -s $data_dir/train.parquet ]] || { echo "Run 'run.sh prepare --model $model --recipe $recipe' first" >&2; exit 1; }
run_id="$cmd-${model_tag}_$frame-$(date -u +%Y%m%d-%H%M%S)-$RANDOM"
run_dir=$WORK_PATH/runs/$run_id
mkdir -p "$run_dir/bin" "$run_dir/host"
cp "$here/tools/host_monitor.sh" "$run_dir/bin/"
echo "Run directory: $run_dir"
started=()
teardown() {
    for h in "${all[@]}"; do
        on "$h" "pkill -f 'host_monitor.sh $run_dir' || true" || true
        clean "$h" "$run_id" || true
    done
}
trap teardown EXIT
image_ids=()
for h in "${all[@]}"; do
    clean "$h"
    # A previous run's processes can still hold the devices while they exit; Neuron init then fails.
    # The driver also resets released devices for a while after their processes exit; give it time to settle.
    on "$h" "for i in \$(seq 120); do $SUDO fuser -s /dev/neuron* 2>/dev/null || { sleep 60; exit 0; }; sleep 5; done; \
        echo \"\$(hostname -s): Neuron devices still in use\" >&2; exit 1"
    # Sandboxes need a working Docker bridge network on every node (a node once lost docker0 and every
    # sandbox start failed): start one sandbox container before the run.
    on "$h" "$DOCKER run --rm --entrypoint true \$(head -1 $data_dir/images.txt) >/dev/null 2>&1 || \
        { echo \"\$(hostname -s): cannot start a sandbox container (check the docker0 bridge)\" >&2; exit 1; }"
    on "$h" "nohup env DOCKER='$DOCKER' bash $run_dir/bin/host_monitor.sh $run_dir/host/\$(hostname -s).csv $run_id 10 \
        >/dev/null 2>&1 </dev/null &"
    on "$h" "$DOCKER run -d --name swe-bench-$run_id-\$(hostname -s) $(container_args "$run_id") \
        --entrypoint sleep $SWE_BENCH_IMAGE infinity >/dev/null"
    image_ids+=("$h=$(on "$h" "$DOCKER image inspect --format '{{.Id}}' $SWE_BENCH_IMAGE")")
done
exec_in() {  # exec_in HOST CMD...: run in the host's benchmark container
    local host=$1; shift
    on "$host" "$DOCKER exec swe-bench-$run_id-\$(hostname -s) $*"
}
python3 - "$run_dir/launch.json" "$cmd" "$model" "$recipe" "$runtime" "$nodes" "$actor" "$rollout_nodes" \
    "$SWE_BENCH_IMAGE" "$model_path" "${image_ids[*]}" "${hydra[*]:-}" <<'PY'
import json, sys, time
keys = ["path", "mode", "model", "recipe", "runtime", "nodes", "actor", "rollout_nodes", "image", "model_path",
        "image_ids", "hydra"]
info = dict(zip(keys, sys.argv[1:]))
info["launch_epoch"] = time.time()
json.dump(info, open(info.pop("path"), "w"), indent=1)
PY

if [[ $cmd == rollout ]]; then
    n=${#all[@]} i=0 pids=()
    for h in "${all[@]}"; do
        exec_in "$h" python -u "$bench/in_container/rollout.py" --recipe "$recipe" --runtime "$runtime" \
            --data "/data/swe_rebench/$workload/train.parquet" --model-dir "/models/$checkpoint" \
            --run-dir "/runs/$run_id" --run-id "$run_id" --node-index "$i" --node-count "$n" \
            ${levels:+--levels $levels} ${prompts:+--prompts $prompts} ${replicas:+--replicas $replicas} \
            ${prefix:+--prefix-caching} ${max_steps:+--max-steps $max_steps} > "$run_dir/rollout-node$i.log" 2>&1 &
        pids+=($!) i=$((i + 1))
    done
    rc=0
    for p in "${pids[@]}"; do wait "$p" || rc=$?; done
    (( rc == 0 )) || echo "A rollout node failed; see $run_dir/rollout-node*.log" >&2
elif [[ $cmd == rl || $cmd == train ]]; then
    ip() { on "$1" "hostname -I | awk '{print \$1}'"; }
    head_ip=$(ip "$actor")
    start_ray() {
        exec_in "$actor" bash "$bench/in_container/ray_node.sh" head "$head_ip" > "$run_dir/ray-head.log" 2>&1
        for h in $(split "$rollout_nodes"); do
            exec_in "$h" bash "$bench/in_container/ray_node.sh" worker "$(ip "$h")" "$head_ip" > "$run_dir/ray-$h.log" 2>&1
        done
        alive=0
        for _ in $(seq 60); do
            alive=$(exec_in "$actor" ray status 2>/dev/null | grep -c ' node_' || true)
            [[ $alive == "${#all[@]}" ]] && return 0
            sleep 5
        done
        echo "Ray has $alive of ${#all[@]} nodes" >&2
        return 1
    }
    start_ray || exit 1
    # Overrides travel in a file: Hydra syntax ([...], quotes) does not survive the remote shell.
    { [[ -n $steps ]] && echo "trainer.total_training_steps=$steps"
      printf '%s\n' "${hydra[@]}"; } \
        | sed '/^$/d' > "$run_dir/overrides.txt"
    # Start-up can race other processes for NeuronCores: on the actor ("Failed to initialize Neuron Runtime") or
    # on a rollout replica ("Logical Neuron Core(s) not available"), before the first step. Retry once on a fresh
    # Ray cluster; the failed attempt's log is kept.
    for attempt in 1 2; do
        rc=0
        exec_in "$actor" env RUN_DIR="/runs/$run_id" DATA_PATH="/data/swe_rebench/$workload/train.parquet" \
            MODEL_DIR="/models/$checkpoint" RAY_ADDRESS="$head_ip:6379" ${replay_id:+REPLAY_DIR=/runs/$replay_id/agent_logs} \
            ${max_steps:+MAX_STEPS=$max_steps} \
            bash "$bench/in_container/rl.sh" "$recipe" "$runtime" > "$run_dir/driver.log" 2>&1 || rc=$?
        (( rc != 0 && attempt == 1 )) \
            && grep -qE "Failed to initialize Neuron Runtime|Logical Neuron Core\(s\) not available" "$run_dir/driver.log" \
            && ! grep -qE "(^|\s)step:1 - " "$run_dir/driver.log" || break
        echo "Neuron Runtime start-up failed; retrying on a fresh Ray cluster" >&2
        mv "$run_dir/driver.log" "$run_dir/driver.attempt1.log"
        for f in train.log stamps.txt metrics.jsonl; do
            if [[ -e $run_dir/$f ]]; then mv "$run_dir/$f" "$run_dir/attempt1.$f"; fi
        done
        for h in "${all[@]}"; do exec_in "$h" ray stop --force > /dev/null 2>&1 || true; done
        sleep 60
        start_ray || exit 1
    done
    for h in "${all[@]}"; do  # worker logs (actor, rollout servers, runners) live in each node's Ray session
        mkdir -p "$run_dir/ray_logs/$h"
        exec_in "$h" bash -c "'cp -r /tmp/ray/session_latest/logs/. /runs/$run_id/ray_logs/$h/ 2>/dev/null || true'"
    done
    (( rc == 0 )) || echo "Training exited with $rc; see $run_dir/driver.log" >&2
else
    usage >&2; exit 2
fi
exec_in "$first" python "$bench/tools/report.py" "/runs/$run_id" > "$run_dir/report.log" 2>&1 \
    || echo "report.py failed; see $run_dir/report.log" >&2
echo "Report: $run_dir/report.md"
exit "${rc:-0}"
