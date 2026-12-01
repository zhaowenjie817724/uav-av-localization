#!/usr/bin/env bash
R=/workspace/starss23-confirm; D=$R/outputs/experiments/20261126-confirm; W=$D/server-work
[ -e $R/aborted/infer-B_s0-PB_both-memory-stop ] && exit 9
pkill -f "xargs -P 3"; pkill -f "shard.py infer development B 0"; pkill -f "evalwt .*PB_both.txt"; sleep 3
mkdir -p $R/aborted/infer-B_s0-PB_both-memory-stop
mv $D/returned/models/B_s0/*/pred_PB_both_0020000* $R/aborted/infer-B_s0-PB_both-memory-stop/ 2>/dev/null
mv $W/logs/infer-B_s0-PB_both.* $R/aborted/infer-B_s0-PB_both-memory-stop/
printf "%s\n" "- 19:15 UTC: nine concurrent inference processes (about 6.5 to 7 GB each) left 6 GB available. To avoid a second out-of-memory restart, the development-inference queue was stopped and the B_s0 PB_both job (partly written) was killed; its partial output and log are in aborted/. Remaining development inference is queued after the evaluation inference. Note: the exit=0 values in jobs/status are not exit codes (shell bug: they report the status of date); a job is complete only if its log ends with the word finished." >> $R/run-notes.md
free -g | sed -n 2p; ps aux | grep -c "[r]un_quick.py"
echo ---; tr "\r" "\n" < $W/logs/yolox-eval.log | grep -v "^\s*$" | tail -22
