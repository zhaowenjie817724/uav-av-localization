#!/usr/bin/env bash
R=/workspace/starss23-confirm; D=$R/outputs/experiments/20261126-confirm; W=$D/server-work; J=$R/jobs8
[ -e $J ] && exit 9; mkdir -p $J; export R J D W OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENCV_FFMPEG_THREADS=1
touch $R/yd2.stop; pkill -f "xargs -P 5 -I{} bash -c yjob"; pkill -f "yolox_shard.py [0-9] 5 --stage development"; sleep 4
mkdir -p $R/aborted/yolox-dev-unbounded-threads; mv $D/returned/yolox/dev $R/aborted/yolox-dev-unbounded-threads/ 2>/dev/null; rm -f $D/returned/yolox-development-timing.json
printf "%s\n" "- 20:22 UTC: the development YOLOX shards started at 20:10 ran without a thread limit (load average 40, 5 recordings in 9 minutes) and were stopped; their files are in aborted/yolox-dev-unbounded-threads. Restarted in 4 shards with 2 threads each." >> $R/run-notes.md
yjob(){ i=$1; name=yolox_development_$i; echo "$(date -u +%T) start $name" >> $J/status
  ( cd $W/avseld && /usr/local/miniconda3/envs/avseld/bin/python $R/yolox_shard.py $i 4 --stage development --work $W --project $D/../20261125-4090/project --returned $D/returned --checkpoint /workspace/starss23/runs/20261125-avseld/avseld/mmdetection/yolox_tiny_8x8_300e_coco_20211124_171234-b4047906.pth > $J/$name.log 2>&1 ); rc=$?; echo "$(date -u +%T) rc=$rc $name" >> $J/status; }
export -f yjob
printf '%s\n' 0 1 2 3 | xargs -P 4 -I{} bash -c 'yjob {}'; echo "$(date -u +%T) ALL DONE" >> $J/status
