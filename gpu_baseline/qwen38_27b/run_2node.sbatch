#!/bin/bash
# Qwen3.8-27B GPU baseline on two 8-GPU nodes (actor TP4 x FSDP2 on one, 8 x TP1 vLLM on the other) in one Ray
# cluster; the first node is the Ray head and runs the verl driver. Needs Docker with the NVIDIA toolkit on both.
#   GPU_BASELINE_IMAGE=... WORK_PATH=... GPU_BASELINE_DIR=$PWD/gpu_baseline/qwen38_27b \
#     sbatch -N2 -o <log> --export=ALL,THINK=0|1,STEPS=50 gpu_baseline/qwen38_27b/run_2node.sbatch [hydra overrides]
# Optional: IMAGE_TAR (docker load if the image is missing), LOCAL_MODEL_ROOT (node-local model copy).
#SBATCH -J gsm8k-4k-gpu2
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH -t 24:00:00
set -euo pipefail
: "${GPU_BASELINE_IMAGE:?}" "${WORK_PATH:?}" "${GPU_BASELINE_DIR:?Set to the gpu_baseline/qwen38_27b directory (sbatch runs a copy)}"
here=$GPU_BASELINE_DIR; export DATA_PATH=$WORK_PATH/gsm8k_4k; model=$WORK_PATH/models/Qwen3.8-27B
out=$WORK_PATH/runs/gpu-27b-think${THINK:-0}-$SLURM_JOB_ID; mkdir -p "$out"; mkdir -m 700 "$out/ray"
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
srun -N1 -n1 -w "${nodes[0]}" bash "$here/node.sh" head "$out" "$model" "$@" &
headpid=$!
for _ in $(seq 900); do [ -s "$out/ray/head_ready" ] && break; kill -0 $headpid 2>/dev/null || break; sleep 2; done
[ -s "$out/ray/head_ready" ] || { echo "ray head did not start" >&2; wait $headpid; exit 1; }
srun -N1 -n1 -w "${nodes[1]}" bash "$here/node.sh" worker "$out" "$model" "$(cut -d: -f1 "$out/ray/head_ready")" &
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
