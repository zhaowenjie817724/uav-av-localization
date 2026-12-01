#!/usr/bin/env bash
# Third attempt of the development YOLOX export: 5 shards x 2 threads, started once the evaluation inference has ended.
R=/workspace/starss23-confirm; D=$R/outputs/experiments/20261126-confirm; W=$D/server-work; J=$R/jobs9
[ -e $J ] && exit 9; mkdir -p $J; export R J D W OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENCV_FFMPEG_THREADS=1
while pgrep -f "shard.py infer eval" > /dev/null; do sleep 10; done
[ -e $D/returned/yolox/dev ] && exit 8
yjob(){ i=$1; name=yolox_development_$i; echo "$(date -u +%T) start $name" >> $J/status
  ( cd $W/avseld && /usr/local/miniconda3/envs/avseld/bin/python $R/yolox_shard.py $i 5 --stage development --work $W --project $D/../20261125-4090/project --returned $D/returned --checkpoint /workspace/starss23/runs/20261125-avseld/avseld/mmdetection/yolox_tiny_8x8_300e_coco_20211124_171234-b4047906.pth > $J/$name.log 2>&1 ); rc=$?; echo "$(date -u +%T) rc=$rc $name" >> $J/status; }
export -f yjob
printf '%s\n' 0 1 2 3 4 | xargs -P 5 -I{} bash -c 'yjob {}'; echo "$(date -u +%T) ALL DONE" >> $J/status
