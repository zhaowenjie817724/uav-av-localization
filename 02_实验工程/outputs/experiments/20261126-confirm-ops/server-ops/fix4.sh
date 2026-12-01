#!/usr/bin/env bash
R=/workspace/starss23-confirm; D=$R/outputs/experiments/20261126-confirm; W=$D/server-work
[ -e $R/jobs4 ] && exit 9
for p in $(pgrep -f "orch2.sh"); do pgrep -P $p -x sleep > /dev/null && kill $p; done
tmux kill-session -t ORCH3; rm -rf $R/jobs3
printf "%s\n" "- 19:10 UTC: evaluation inference of A_s1 and B_s0 stopped before starting the noise condition with List changed: E_noise.txt, a race between processes writing the same (identical) list file at the same moment; nothing was written. They are re-queued. From 19:33 the remaining inference runs through q.sh, which starts a job only when enough memory is available and retries the list race. Development YOLOX export runs in 5 shards from 19:33." >> $R/run-notes.md
tmux new-session -d -s Q "bash $R/q.sh > $R/q.log 2>&1"
J=$R/jobs3; mkdir -p $J; export R J D W
yjob(){ i=$1; name=yolox_development_$i; echo "$(date -u +%T) start $name" >> $J/status
  ( cd $W/avseld && OPENCV_FFMPEG_THREADS=1 /usr/local/miniconda3/envs/avseld/bin/python $R/yolox_shard.py $i 5 --stage development --work $W --project $D/../20261125-4090/project --returned $D/returned --checkpoint /workspace/starss23/runs/20261125-avseld/avseld/mmdetection/yolox_tiny_8x8_300e_coco_20211124_171234-b4047906.pth > $J/$name.log 2>&1 ); rc=$?; echo "$(date -u +%T) rc=$rc $name" >> $J/status; }
export -f yjob
tmux new-session -d -s YD "printf '%s\n' 0 1 2 3 4 | xargs -P 5 -I{} bash -c 'yjob {}'; echo done >> $J/status"
