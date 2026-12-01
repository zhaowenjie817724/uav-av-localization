#!/usr/bin/env bash
R=/workspace/starss23-confirm; D=$R/outputs/experiments/20261126-confirm
[ -e $R/aborted/yolox-dev-stopped-for-time ] && exit 9
pkill -f "xargs -P 4 -I{} bash -c yjob"; pkill -f "yolox_shard.py [0-9] 4 --stage development"; sleep 4
mkdir -p $R/aborted/yolox-dev-stopped-for-time; ls $D/returned/yolox/dev/occlusion | wc -l
mv $D/returned/yolox/dev $R/aborted/yolox-dev-stopped-for-time/; rm -f $D/returned/yolox-development-timing.json
printf "%s\n" "- 20:29 UTC: development YOLOX export stopped after 8 of 147 recordings: at 1.6 recordings per minute it would have ended after the shutdown margin and it slowed the remaining inference. Files in aborted/yolox-dev-stopped-for-time. The development-stage YOLOX control (yolox_multi, stack_yolox on development and formal rooms) is therefore NOT available from this session; the evaluation-stage export is complete." >> $R/run-notes.md
ls $D/returned/yolox; ls $D/returned | tr '\n' ' '
