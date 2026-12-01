#!/usr/bin/env bash
# Development YOLOX export in 4 shards with the correct --project (orch2.sh passed a wrong project path for
# this stage; its development shards stop at once on the missing index and write nothing).
R=/workspace/starss23-confirm; J=$R/jobs3; D=$R/outputs/experiments/20261126-confirm; W=$D/server-work
[ -e $J ] && exit 9; mkdir -p $J
export R J D W
while pgrep -f "yolox_shard.py" > /dev/null || ! grep -q "yolox_eval_3" $R/jobs2/status; do sleep 10; done
sleep 30; while pgrep -f "yolox_shard.py" > /dev/null; do sleep 5; done
[ -e $D/returned/yolox/dev ] && { mkdir -p $R/aborted/yolox-dev-wrong-project; mv $D/returned/yolox/dev $R/aborted/yolox-dev-wrong-project/; }
yjob(){ i=$1; name=yolox_development_$i; echo "$(date -u +%T) start $name" >> $J/status
  ( cd $W/avseld && OPENCV_FFMPEG_THREADS=1 /usr/local/miniconda3/envs/avseld/bin/python $R/yolox_shard.py $i 4 --stage development --work $W --project $D/../20261125-4090/project --returned $D/returned --checkpoint /workspace/starss23/runs/20261125-avseld/avseld/mmdetection/yolox_tiny_8x8_300e_coco_20211124_171234-b4047906.pth > $J/$name.log 2>&1 ); rc=$?; echo "$(date -u +%T) rc=$rc $name" >> $J/status; }
export -f yjob
printf '%s\n' 0 1 2 3 | xargs -P 4 -I{} bash -c 'yjob {}'
echo "$(date -u +%T) ALL DONE" >> $J/status
