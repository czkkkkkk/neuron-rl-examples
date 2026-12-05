#!/bin/bash
# Host side of one node of run_2node.sbatch: start this node's container running ray_entry.sh. Environment that
# Ray actors need is set on both containers: verl may place its TaskRunner and rollout servers on either node.
#   node.sh head|worker <run_dir> <model_dir> [head_ip | hydra overrides]
set -euo pipefail
role=$1 out=$2 model=$3; shift 3
img=${GPU_BASELINE_IMAGE:?}
read -ra docker <<< "${DOCKER:-docker}"  # e.g. DOCKER="sudo -n docker"
iface=$(ip route get 1.1.1.1 | awk '{for (i = 1; i < NF; i++) if ($i == "dev") print $(i + 1)}')
ip=$(ip route get 1.1.1.1 | awk '{for (i = 1; i < NF; i++) if ($i == "src") print $(i + 1)}')
# Ray listens on this address with token authentication; refuse anything but a private network.
case "$ip" in 10.*|172.1[6-9].*|172.2[0-9].*|172.3[01].*|192.168.*) ;; *) echo "refusing non-private node IP $ip" >&2; exit 2 ;; esac
"${docker[@]}" image inspect "$img" >/dev/null 2>&1 || { [ -n "${IMAGE_TAR:-}" ] && "${docker[@]}" load -i "$IMAGE_TAR"; }
# Optional: copy the checkpoint to node-local disk once, so the actor and every vLLM replica avoid shared storage.
[ -n "${LOCAL_MODEL_ROOT:-}" ] && model=$(bash "$(dirname "$0")/stage_model.sh" "$model" "$LOCAL_MODEL_ROOT")
echo "$role $(hostname) $ip $iface $model $("${docker[@]}" image inspect --format '{{.Id}}' "$img")" | tee -a "$out/hosts"
cname=gsm8k-4k-gpu-${SLURM_JOB_ID:-$$}-$role
trap '"${docker[@]}" rm -f "$cname" >/dev/null 2>&1 || true' EXIT
trap 'exit 143' TERM INT
"${docker[@]}" run --name "$cname" --init --rm --gpus all --network=host --ipc=host --shm-size=128g --ulimit memlock=-1:-1 \
  -v "$(realpath "$DATA_PATH"):/data/gsm8k_4k:ro" -v "$model:/model:ro" -v "$out:/runs" -v "$out/ray:/ray" \
  -e MODEL=27b -e THINK="${THINK:-0}" -e STEPS="${STEPS:-50}" -e MODEL_DIR=/model -e DATA_DIR=/data/gsm8k_4k \
  -e RUN_DIR=/runs -e EXPERIMENT_NAME="$(basename "$out")" \
  -e VERL_FILE_LOGGER_PATH=/runs/metrics.jsonl -e QWEN38_TOKEN_MASK=1 \
  -e NCCL_SOCKET_IFNAME="$iface" -e GLOO_SOCKET_IFNAME="$iface" -e VLLM_HOST_IP="$ip" \
  --entrypoint bash "$img" /opt/gpu_baseline/ray_entry.sh "$role" "$ip" "$@" &
wait $!
