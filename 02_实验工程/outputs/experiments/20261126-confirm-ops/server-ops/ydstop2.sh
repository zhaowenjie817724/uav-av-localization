#!/usr/bin/env bash
R=/workspace/starss23-confirm; D=$R/outputs/experiments/20261126-confirm
[ -e $R/aborted/yolox-dev-third-attempt ] && exit 9
pkill -f "xargs -P 5 -I{} bash -c yjob"; pkill -f "yolox_shard.py [0-9] 5 --stage development"; sleep 4
mkdir -p $R/aborted/yolox-dev-third-attempt; ls $D/returned/yolox/dev/occlusion | wc -l
mv $D/returned/yolox/dev $R/aborted/yolox-dev-third-attempt/; rm -f $D/returned/yolox-development-timing.json
printf "%s\n" "- 20:55 UTC: third attempt of the development YOLOX export (5 shards, started 20:44) ended: one shard hit the frozen 60 s ffprobe limit on a lossless occluded video while the disk was busy, so the set could no longer be completed (19 of 147 recordings). All shards stopped, files in aborted/yolox-dev-third-attempt. Conclusion for the next session: run the YOLOX export alone on an idle machine. The development-stage YOLOX control is NOT available from this session." "- The exploratory noise-level inference only applies to family A: all 20 tuning recordings belong to fold 4, which family B was trained on, so the snr_B_* jobs had an empty list and ended with an error by design." >> $R/run-notes.md
ls $D/returned/yolox; free -g | sed -n 2p
