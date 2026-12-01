#!/usr/bin/env bash
set -e; R=/workspace/starss23-confirm; D=$R/outputs/experiments/20261126-confirm; W=$D/server-work
[ -e $R/aborted ] && exit 9
mkdir -p $R/aborted; mv $D/returned/models/C_s0 $R/aborted/C_s0-sequential-attempt; mv $W/logs/train-C_s0.log $R/aborted/
P=/usr/local/miniconda3/envs/py312/bin
for t in "C 0" "C 1" "C 2" "N 0" "N 1" "N 2"; do n=T_${t/ /_s}; tmux new-session -d -s $n "export PATH=$P:\$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; python -B $R/train_one.py $t > $R/$n.log 2>&1"; sleep 5; done
printf "%s\n" "- 17:11 UTC: the sequential train() attempt (C_s0, started 16:53 after writing the augmentation set) was stopped at about 400 of 20000 iterations: 1.2 it/s means 4.6 h per job, above the 7200 s job timeout and about 27 h for six sequential jobs. Its folder and log are kept in /workspace/starss23-confirm/aborted. The six jobs were restarted concurrently through train_one.py, which calls the frozen server.py helpers with the same argv, lists, seeds and hyper-parameters; only scheduling and the per-job timeout (21000 s) differ. No model output had been looked at." >> $R/run-notes.md
date -u +%T; tmux ls
