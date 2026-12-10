#!/bin/bash
# Two eight-GPU nodes in one Ray cluster. The task launcher supplies paths, container environment and argv:
#   run_2node.sbatch <helper_dir> <run_prefix> <model_dir> <data_dir> <container_data_dir> [KEY=VALUE ...] -- <command ...>
# Optional: DOCKER, IMAGE_TAR (load a missing image), LOCAL_MODEL_ROOT (node-local checkpoint copy).
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH -t 24:00:00
set -euo pipefail
: "${GPU_BASELINE_IMAGE:?}" "${WORK_PATH:?}"
here=$1 prefix=$2 model=$3 data=$4 container_data=$5; shift 5
out=$WORK_PATH/runs/$prefix-$SLURM_JOB_ID; mkdir -p "$out"; mkdir -m 700 "$out/ray"
echo "Training output: $out"
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
[[ ${#nodes[@]} == 2 ]] || { echo "Expected exactly two nodes" >&2; exit 2; }
srun -N1 -n1 -w "${nodes[0]}" bash "$here/node.sh" head "$out" "$model" "$data" "$container_data" "" "$@" &
headpid=$!
for _ in $(seq 900); do [ -s "$out/ray/head_ready" ] && break; kill -0 $headpid 2>/dev/null || break; sleep 2; done
[ -s "$out/ray/head_ready" ] || { echo "ray head did not start" >&2; wait $headpid; exit 1; }
srun -N1 -n1 -w "${nodes[1]}" bash "$here/node.sh" worker "$out" "$model" "$data" "$container_data" \
  "$(cut -d: -f1 "$out/ray/head_ready")" "$@" &
workerpid=$!
# A worker that exits while the head is still running fails the job (rather than the head waiting out its timeouts).
while kill -0 $headpid 2>/dev/null; do
  kill -0 $workerpid 2>/dev/null || [ -e "$out/ray/done" ] || { echo "ray worker exited early" >&2; kill $headpid; break; }
  sleep 10
done
rc=0; wait $headpid || rc=$?
[ -e "$out/ray/done" ] || touch "$out/ray/done"
for _ in $(seq 30); do kill -0 $workerpid 2>/dev/null || break; sleep 2; done
kill $workerpid 2>/dev/null || true; wait $workerpid 2>/dev/null || true
exit $rc
