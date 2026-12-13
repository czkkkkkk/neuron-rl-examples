#!/bin/bash
# Qwen3.8-27B GPU baseline on two 8-GPU nodes (actor TP4 x FSDP2 on one, 8 x TP1 vLLM on the other) in one Ray
# cluster; the first node is the Ray head and runs the verl driver. Needs Docker Compose and the NVIDIA toolkit on both.
# Optional: IMAGE_TAR (docker load if the image is missing), LOCAL_MODEL_ROOT (node-local model copy).
#SBATCH -J gsm8k-4k-gpu2
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH -t 24:00:00
set -euo pipefail
: "${GPU_BASELINE_IMAGE:?}" "${WORK_PATH:?}" "${GPU_BASELINE_DIR:?Set to the experiment directory (sbatch runs a copy)}"
here=$GPU_BASELINE_DIR; model=${MODEL_PATH:?}
out=${RUN_DIR:?}; mkdir -p "$out"; mkdir -m 700 "$out/ray"
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
[[ ${#nodes[@]} == 2 ]] || { echo "Expected exactly two nodes" >&2; exit 2; }
task=(MODEL=27b "THINK=${THINK:-0}" "STEPS=${STEPS:-50}" QWEN38_TOKEN_MASK=1
      -- bash /workspace/single_turn/acc/grpo/run.sh "$@")
srun -N1 -n1 -w "${nodes[0]}" bash "$here/node.sh" head "$out" "$model" "$DATA_PATH" /data/gsm8k_4k "" "${task[@]}" &
headpid=$!
for _ in $(seq 900); do [ -s "$out/ray/head_ready" ] && break; kill -0 $headpid 2>/dev/null || break; sleep 2; done
[ -s "$out/ray/head_ready" ] || { echo "ray head did not start" >&2; wait $headpid; exit 1; }
srun -N1 -n1 -w "${nodes[1]}" bash "$here/node.sh" worker "$out" "$model" "$DATA_PATH" /data/gsm8k_4k "$(cut -d: -f1 "$out/ray/head_ready")" "${task[@]}" &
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
