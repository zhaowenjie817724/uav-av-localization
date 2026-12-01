#!/usr/bin/env bash
# Protect the three primary-baseline jobs: stop N_s0 if available memory drops below 5 GiB.
while sleep 5; do a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ "$a" -lt 5 ]; then pkill -f "models/[N]_s0"; tmux kill-session -t T_N_s0; echo "$(date -u +%T) stopped N_s0, available ${a} GiB" >> /workspace/starss23-confirm/guard.log; exit; fi; done
