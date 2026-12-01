#!/usr/bin/env bash
# End-of-session cleanup. Keeps everything the next session needs (rendered development and evaluation media,
# evaluation archives, returned/, logs, aborted/ evidence). Removes only re-creatable scratch data.
R=/workspace/starss23-confirm; W=$R/outputs/experiments/20261126-confirm/server-work
pgrep -fa "run_quick|run_baseline|yolox_shard|shard.py|snr_baseline" | cut -c1-80
tmux kill-server 2>/dev/null
df -h /workspace | tail -1
du -sh $R/explore-snr/media /workspace/pull /workspace/dl $W/video-original 2>/dev/null
rm -rf $R/explore-snr/media /workspace/pull /workspace/dl $W/video-original
find $R/aborted -type d -name "pred_*" -prune -exec rm -rf {} +
printf "%s\n" "- 22:02 UTC: session closed. returned/ (7994 files) was exported, copied to the workstation and verified there against SHA256SUMS. Removed on the server: explore-snr/media (re-creatable noise-level audio), /workspace/pull (transfer archives), /workspace/dl, server-work/video-original (full-resolution evaluation videos already resized), partial prediction folders under aborted/ (their logs are kept). Kept: rendered development and evaluation media, evaluation media archives, augmentation audio, returned/, all logs. NOT done in this session: the six C and N trainings and their evaluation inference; therefore no evaluation scoring." >> $R/run-notes.md
df -h /workspace | tail -1; du -sh $R /workspace/starss23 2>/dev/null; du -sh $W/media/* 2>/dev/null; ls /workspace; nvidia-smi --query-gpu=memory.used --format=csv,noheader; ls $R/data/archives/STARSS23-eval
