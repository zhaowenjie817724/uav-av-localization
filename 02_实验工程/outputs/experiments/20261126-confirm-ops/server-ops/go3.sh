#!/usr/bin/env bash
set -u; R=/workspace/starss23-confirm; D=$R/outputs/experiments/20261126-confirm; W=$D/server-work
[ -e $R/jobs ] && { echo already; exit 9; }
tmux kill-session -t B2 2>/dev/null; tmux kill-session -t guard 2>/dev/null; sleep 4
pkill -f "server.py render"; pkill -f "resize_one.py"; sleep 4; pgrep -fa ffmpeg | cut -c1-80
mkdir -p $R/aborted/render-inflight
for f in $W/video-original/*.mp4; do rec=$(basename $f .mp4); [ -f $W/media/eval/manifests/$rec.json ] && continue
  echo "in-flight $rec"; mv $W/logs/resize-$rec.* $R/aborted/render-inflight/ 2>/dev/null
  rm -f $f $W/video360/$rec.mp4 $W/video360/$rec.partial.mp4 $W/media/eval/*/mic/$rec.wav $W/media/eval/*/video_360x180/$rec.*; done
if [ -d $D/returned/models/N_s0 ]; then mv $D/returned/models/N_s0 $R/aborted/N_s0-stopped-for-time; mv $W/logs/train-N_s0.log $R/aborted/train-N_s0-stopped-for-time.log; rm -f $W/logs/train-N_s0.*json; fi
printf "%s\n" "- 18:05 UTC: N_s0 stopped at 1031 of 20000 iterations: it could not finish before the 22:30 UTC shutdown and its 20 GB of RAM were needed for the remaining stages. C_s0 and C_s2 continue." "- 18:15 UTC: the sequential evaluation rendering (3 of 79 recordings done, 40 to 150 s each) was stopped; the unfinished recording's partial files were deleted and its resize log moved to aborted/render-inflight. The remaining phase-1 stages run through shard.py/orch.sh: evaluation rendering in 4 disjoint subsets followed by one full frozen pass that re-checks every hash, then inference per model, YOLOX export, recheck, and the filter timing last. All calls use the frozen server.py functions." >> $R/run-notes.md
tmux new-session -d -s ORCH "bash $R/orch.sh > $R/orch.log 2>&1"
sleep 60; date -u +%T; cat $R/jobs/status; tail -2 $R/jobs/*.log | cut -c1-200; ls $W/media/eval/manifests | wc -l
