#!/usr/bin/env bash
R=/workspace/starss23-confirm; D=$R/outputs/experiments/20261126-confirm; W=$D/server-work; A=$R/aborted/memory-stop-1953
[ -e $A ] && exit 9; mkdir -p $A
kill -9 $(pgrep -o -f "bash $R/q.sh"); tmux kill-session -t PAUSE; tmux kill-session -t YD
pkill -9 -f "yolox_shard.py [0-9] 5 --stage development"
pkill -f "shard.py infer development"; sleep 1; pkill -f "lists/P[AB]_.*txt"; sleep 4
mv $D/returned/yolox/dev $A/yolox-dev-partial; mv $W/logs/yolox-development.* $A/ 2>/dev/null
for t in A_s0 A_s1 A_s2 B_s0 B_s1 B_s2; do f=${t%_*}; for c in noise occlusion both; do d=$(ls -d $D/returned/models/$t/*/pred_P${f}_${c}_0020000_speech 2>/dev/null); [ -z "$d" ] && continue
  if [ "$(ls $d | wc -l)" -ne 78 ]; then mkdir -p $A/$t; mv ${d%_speech}* $A/$t/; mv $W/logs/infer-$t-P${f}_$c.* $A/$t/ 2>/dev/null; echo "moved partial $t $c"; fi; done; done
printf "%s\n" "- 19:53 UTC: available memory fell to 4 GB. The q.sh queue was stopped and all development-stage jobs were killed so that the evaluation-set inference and YOLOX export could finish: partial development inference outputs and the 7 development YOLOX files are in aborted/memory-stop-1953. Separately, the frozen export_yolox.py cannot complete the development stage as written: it selects recordings by n_single_speech_frames>0 (157), but 10 room21 recordings have no video and no feature cache, so it stops with an unpacking error at the first of them." >> $R/run-notes.md
free -g | sed -n 2p; pgrep -fc "run_quick.py"; pgrep -fa "shard.py" | awk '{print $(NF-3),$(NF-2),$(NF-1),$NF}'
