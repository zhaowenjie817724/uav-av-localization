#!/usr/bin/env bash
R=/workspace/starss23-confirm; D=$R/outputs/experiments/20261126-confirm; W=$D/server-work
[ -e $R/aborted/C_s0-stopped-for-time ] && exit 9
tmux kill-session -t T_C_s0; tmux kill-session -t T_C_s2; sleep 2; pkill -f "run_baseline.py -train"; sleep 4
for t in C_s0 C_s2; do tail -c 110 $W/logs/train-$t.log | tr '\r' '\n' | tail -1; mv $D/returned/models/$t $R/aborted/$t-stopped-for-time; mv $W/logs/train-$t.log $R/aborted/train-$t-stopped-for-time.log; rm -f $W/logs/train-$t.*json; done
printf "%s\n" "- 18:19 UTC: C_s0 and C_s2 stopped near 1800 of 20000 iterations. With the other stages running they had slowed to 1.3 s per iteration (about 6.5 h remaining), past the 22:30 UTC shutdown. No C or N model was completed in this session; all six trainings remain to be done. Measured: about 1.2 iterations/s per job when up to four jobs run alone, about 10 GB of RAM per C job and 20 GB per N job." >> $R/run-notes.md
ls $D/returned/models | tr '\n' ' '; free -g | sed -n 2p
