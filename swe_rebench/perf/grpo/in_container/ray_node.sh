#!/usr/bin/env bash
# Start this node's Ray daemon for a multi-node run.
#   ray_node.sh head <node ip>                  Ray head (GCS on <node ip>:6379, dashboard on 127.0.0.1)
#   ray_node.sh worker <node ip> <head ip>      join the head
# Ray detects the node's NeuronCores itself. Its ports stay on the cluster's private network (host networking);
# nothing is published and the dashboard is reachable only through an SSH tunnel.
set -euo pipefail
source "$(dirname "$0")/env.sh"
role=$1 ip=$2
mkdir -p /cache/neff /cache/neff_local /cache/nki
common=(--node-ip-address="$ip" --disable-usage-stats --num-gpus=0)
case "$role" in
    head) exec ray start --head --port=6379 --dashboard-host=127.0.0.1 "${common[@]}" ;;
    worker) exec ray start --address="${3:?head ip}:6379" "${common[@]}" ;;
    *) echo "usage: ray_node.sh head|worker <ip> [head ip]" >&2; exit 2 ;;
esac
