#!/bin/bash
# In-container entry for the two-node Qwen3.8-27B run (run_2node.sbatch): a Ray head that also runs the verl
# driver (run.sh), or a Ray worker that serves until the head marks the run done. Ray listens on the node's private IP with Ray's own token
# auth (RAY_AUTH_MODE=token); no dashboard. Shared state lives in /ray (the run's ray/ dir, mode 700).
#   ray_entry.sh head <my_ip> [hydra overrides]  |  ray_entry.sh worker <my_ip> <head_ip>
set -euo pipefail
role=$1 ip=$2; shift 2
export HOME=/tmp/rayhome RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH=/ray/auth_token
mkdir -p "$HOME"
common=(--node-ip-address="$ip" --num-gpus=8 --disable-usage-stats)
if [ "$role" = head ]; then
  (umask 077; env -u RAY_AUTH_TOKEN_PATH ray get-auth-token --generate >/dev/null; cp "$HOME/.ray/auth_token" /ray/auth_token)
  ray start --head --port=6379 --include-dashboard=false "${common[@]}"
  echo "$ip:6379" > /ray/head_ready
  python3 - <<'EOF'
import time, ray
ray.init(address="auto")
for _ in range(600):
    if ray.cluster_resources().get("GPU", 0) >= 16:
        break
    time.sleep(2)
else:
    raise SystemExit(f"worker never joined: {ray.cluster_resources()}")
print("ray cluster ready", ray.cluster_resources().get("GPU"), "GPUs", flush=True)
EOF
  export RAY_ADDRESS=$ip:6379
  rc=0
  bash /opt/gpu_baseline/run.sh "$@" || rc=$?
  touch /ray/done; ray stop --force || true
  exit $rc
fi
head=$1
for _ in $(seq 600); do [ -s /ray/head_ready ] && [ -s /ray/auth_token ] && break; sleep 2; done
ray start --address="$head:6379" "${common[@]}"
until [ -e /ray/done ]; do sleep 10; done
ray stop --force || true
