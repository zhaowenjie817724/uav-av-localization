#!/usr/bin/env bash
# Memory-aware queue for the remaining inference jobs (frozen server.py functions through shard.py).
R=/workspace/starss23-confirm; J=$R/jobs4; mkdir -p $J
export PATH=/usr/local/miniconda3/envs/py312/bin:$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
run(){ name=$(echo "$*" | tr ' ' '_')
  for try in 1 2 3 4; do echo "$(date -u +%T) start $name try $try" >> $J/status
    if [ "$1" = snr ]; then python -B $R/snr_baseline.py infer $2 $3 > $J/$name.log 2>&1; else python -B $R/shard.py "$@" > $J/$name.log 2>&1; fi; rc=$?
    echo "$(date -u +%T) rc=$rc $name" >> $J/status
    grep -q "List changed" $J/$name.log || break; cp $J/$name.log $J/$name.list-race-$try.log; sleep $((RANDOM % 20 + 5)); done; }
last=0
while read -r line; do
  while :; do avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); now=$(date +%s)
    recent=$(( now - last < 200 ? 1 : 0 )); n=$(pgrep -fc "run_quick.py|run_baseline.py")
    [ $((avail - 8 * recent)) -ge 17 ] && [ $n -lt 7 ] && [ $((now - last)) -ge 45 ] && break; sleep 5; done
  run $line & last=$(date +%s)
done <<'Q'
infer eval A 1
infer eval B 0
infer development A 2
infer development B 1
infer development B 2
infer development B 0
snr A 0
snr B 0
snr A 1
snr B 1
snr A 2
snr B 2
recheck
Q
wait; echo "$(date -u +%T) ALL DONE" >> $J/status
