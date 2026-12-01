#!/usr/bin/env bash
# watch.sh <notable events already seen> [seconds between polls] [iteration milestone]
# Polls the queue on the server and returns when something needs attention:
#   exit 0  a new notable event, the runner ended, the session is complete/incomplete,
#           or every running training has passed the milestone (if one is given)
#   exit 2  the status file has not been refreshed for 15 minutes
#   exit 3  the server could not be reached for six polls in a row
OPS="$(cd "$(dirname "$0")" && pwd)"; R="$OPS/../20261126-confirm-ops/r.sh"
Q=/workspace/starss23-confirm/outputs/experiments/20261128-ops
seen=${1:-0}; every=${2:-300}; mark=${3:-0}; miss=0
while :; do
  out=$(bash "$R" "export PATH=/usr/local/miniconda3/envs/py312/bin:\$PATH; python -B $Q/cn_queue.py status; free -g | sed -n 2p | awk '{print \"  mem used/avail GiB:\", \$3, \$7}'; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/  gpu: /'" < /dev/null 2>&1); rc=$?
  head=$(printf '%s\n' "$out" | grep -m1 '^NOTABLE=')
  if [ $rc -ne 0 ] || [ -z "$head" ]; then
    miss=$((miss+1))
    if [ $miss -ge 6 ]; then echo "UNREACHABLE for $miss polls"; printf '%s\n' "$out" | tail -5; exit 3; fi
  else
    miss=0; n=${head#NOTABLE=}; n=${n%% *}; age=$(printf '%s' "$head" | sed 's/.*AGE=\(-\{0,1\}[0-9]*\).*/\1/')
    case "$head" in *RUNNER=dead*|*STATE=complete*|*STATE=incomplete*) date "+%F %T local"; echo "$out"; exit 0;; esac
    if [ "$n" -gt "$seen" ]; then date "+%F %T local"; echo "$out"; exit 0; fi
    if [ "${age:-0}" -gt 900 ]; then echo "STALE HEARTBEAT"; echo "$out"; exit 2; fi
    if [ "$mark" -gt 0 ]; then
      low=$(printf '%s\n' "$out" | grep '^  running .*/20000 ' | sed 's#^  running [^:]*: ##; s#/20000 .*##' | sort -n | head -1)
      if [ -n "$low" ] && [ "$low" -ge "$mark" ]; then date "+%F %T local"; echo "MILESTONE $mark passed"; echo "$out"; exit 0; fi
    fi
  fi
  sleep "$every"
done
