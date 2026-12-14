#!/usr/bin/env bash
# Sample this host every INTERVAL seconds until killed: CPU busy %, memory, load and sandbox containers.
#   host_monitor.sh <out.csv> <run id> [interval]
# Runs on the host (not in the benchmark container) so it sees the sandboxes the episodes start.
set -uo pipefail
out=$1 run=$2 interval=${3:-10}
[[ -s $out ]] || echo "epoch,host,cpu_busy_pct,mem_used_gb,mem_avail_gb,load1,sandboxes" > "$out"
read -r _ a b c d e f g h _ < /proc/stat; prev_idle=$((d + e)); prev_total=$((a + b + c + d + e + f + g + h))
while sleep "$interval"; do
    read -r _ a b c d e f g h _ < /proc/stat; idle=$((d + e)); total=$((a + b + c + d + e + f + g + h))
    busy=$(( (100 * ((total - prev_total) - (idle - prev_idle))) / ((total - prev_total) > 0 ? (total - prev_total) : 1) ))
    prev_idle=$idle prev_total=$total
    mem=$(awk '/MemTotal/{t=$2}/MemAvailable/{a=$2}END{printf "%.1f,%.1f", (t-a)/1048576, a/1048576}' /proc/meminfo)
    sandboxes=$(${DOCKER:-docker} ps -q --filter "label=swe-bench-run=$run" 2>/dev/null | wc -l)
    echo "$(date +%s),$(hostname -s),$busy,$mem,$(cut -d' ' -f1 /proc/loadavg),$sandboxes" >> "$out"
done
