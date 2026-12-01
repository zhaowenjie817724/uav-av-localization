#!/usr/bin/env bash
# Memory-aware queue; never killed: create $R/STOPQ to stop it from launching more jobs.
R=/workspace/starss23-confirm; J=$R/jobs6; mkdir -p $J
export PATH=/usr/local/miniconda3/envs/py312/bin:$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
run(){ name=$(echo "$*" | tr ' ' '_')
  for try in 1 2 3 4; do echo "$(date -u +%T) start $name try $try" >> $J/status
    if [ "$1" = snr ]; then python -B $R/snr_baseline.py infer $2 $3 > $J/$name.log 2>&1; else python -B $R/shard.py "$@" > $J/$name.log 2>&1; fi; rc=$?
    echo "$(date -u +%T) rc=$rc $name" >> $J/status
    grep -q "List changed" $J/$name.log || break; cp $J/$name.log $J/$name.list-race-$try.log; sleep $((RANDOM % 20 + 5)); done; }
starts=()
while read -r line; do
  while :; do [ -e $R/STOPQ ] && { echo "$(date -u +%T) stopped by STOPQ before: $line" >> $J/status; wait; exit; }
    now=$(date +%s); recent=0; for s in "${starts[@]}"; do [ $((now - s)) -lt 240 ] && recent=$((recent + 1)); done
    avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); n=$(pgrep -fc "run_quick.py|run_baseline.py")
    [ $((avail - 7 * recent)) -ge 16 ] && [ $n -lt 7 ] && break; sleep 5; done
  run $line & starts+=($(date +%s)); sleep 40
done <<'Q'
recheck
infer development B 1
infer development B 2
infer development A 2
infer development B 0
snr A 0
snr B 0
snr A 1
snr B 1
snr A 2
snr B 2
Q
wait; echo "$(date -u +%T) ALL DONE" >> $J/status
