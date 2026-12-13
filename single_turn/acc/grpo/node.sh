#!/bin/bash
# Host side of one node of run_2node.sbatch: start this node's container running ray_entry.sh. Environment that
# Ray actors need is set on both containers: verl may place its TaskRunner and rollout servers on either node.
#   node.sh head|worker <run_dir> <model_dir> <data_dir> <container_data_dir> <head_ip_or_empty>
#     [KEY=VALUE ...] -- <training command ...>
set -euo pipefail
role=$1 out=$2 model=$3 data=$4 container_data=$5 head=$6; shift 6
env_args=()
while [[ ${1:-} != -- ]]; do
  [[ $# -gt 0 && $1 == *=* ]] || { echo "Expected KEY=VALUE arguments followed by -- and a command" >&2; exit 2; }
  env_args+=(-e "$1"); shift
done
shift
[[ $# -gt 0 ]] || { echo "Missing training command" >&2; exit 2; }
case "$role" in
  head) command=("$@") ;;
  worker) command=("$head") ;;
  *) echo "Expected head or worker" >&2; exit 2 ;;
esac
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
if [[ $role == head ]]; then
  "${docker[@]}" image inspect --format '{{.Id}}' "$img" > "$out/metadata/image-id"
fi
config_mounts=()
for entry in config.yaml recipes runtime; do
  config_mounts+=(--mount "type=bind,src=$GPU_BASELINE_DIR/$entry,dst=/workspace/single_turn/acc/grpo/$entry,readonly")
done
cname=gpu-baseline-${SLURM_JOB_ID:-$$}-$role
trap '"${docker[@]}" rm -f "$cname" >/dev/null 2>&1 || true' EXIT
trap 'exit 143' TERM INT
"${docker[@]}" run --name "$cname" --init --rm --gpus all --network=host --ipc=host --shm-size=128g --ulimit memlock=-1:-1 \
  "${config_mounts[@]}" -v "$(realpath "$data"):$container_data:ro" -v "$model:/model:ro" -v "$out:/runs" -v "$out/ray:/ray" \
  "${env_args[@]}" -e MODEL_DIR=/model -e DATA_DIR="$container_data" \
  -e RUN_DIR=/runs -e EXPERIMENT_NAME="$(basename "$out")" \
  -e VERL_FILE_LOGGER_PATH=/runs/metrics.jsonl \
  -e NCCL_SOCKET_IFNAME="$iface" -e GLOO_SOCKET_IFNAME="$iface" -e VLLM_HOST_IP="$ip" \
  --entrypoint bash "$img" /workspace/single_turn/acc/grpo/ray_entry.sh "$role" "$ip" "${command[@]}" &
wait $!
