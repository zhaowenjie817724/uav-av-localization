#!/usr/bin/env bash
R=/workspace/starss23-confirm; D=$R/outputs/experiments/20261126-confirm; W=$D/server-work; A=$R/aborted/eval-occlusion-killed-with-queue
[ -e $A ] && exit 9; mkdir -p $A
for t in A_s1 B_s0; do d=$(ls -d $D/returned/models/$t/*/pred_E_occlusion_0020000_speech); echo "$t $(ls $d | wc -l)"; mkdir -p $A/$t; mv ${d%_speech}* $A/$t/; mv $W/logs/infer-$t-E_occlusion.* $A/$t/; done
printf "%s\n" "- 19:53 UTC: stopping the queue also killed its two running evaluation jobs (A_s1 and B_s0, occlusion condition, 17 of 79 files each). Partial outputs and logs are in aborted/eval-occlusion-killed-with-queue; both were restarted at 19:56 as separate sessions." >> $R/run-notes.md
P="export PATH=/usr/local/miniconda3/envs/py312/bin:\$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2"; mkdir -p $R/jobs5
tmux new-session -d -s EA1 "$P; python -B $R/shard.py infer eval A 1 > $R/jobs5/infer_eval_A_1.log 2>&1"
sleep 25
tmux new-session -d -s EB0 "$P; python -B $R/shard.py infer eval B 0 > $R/jobs5/infer_eval_B_0.log 2>&1"
sleep 20; tmux ls | cut -d: -f1 | tr '\n' ' '; tail -1 $R/jobs5/*.log; free -g | sed -n 2p
