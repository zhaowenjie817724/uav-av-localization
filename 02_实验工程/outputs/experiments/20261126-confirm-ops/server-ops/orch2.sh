#!/usr/bin/env bash
R=/workspace/starss23-confirm; J=$R/jobs2; D=$R/outputs/experiments/20261126-confirm; W=$D/server-work
[ -e $J ] && exit 9; mkdir -p $J
export PATH=/usr/local/miniconda3/envs/py312/bin:$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 R J D W
mkdir -p $R/aborted/yolox-eval-ffprobe-timeout; mv $D/returned/yolox/eval $R/aborted/yolox-eval-ffprobe-timeout/; mv $W/logs/yolox-eval.* $R/aborted/yolox-eval-ffprobe-timeout/
printf "%s\n" "- 19:05 UTC: the first YOLOX evaluation export stopped at the fourth recording: ffprobe exceeded the script's 60 s limit while memory was nearly exhausted. Its 7 partial files and log are in aborted/yolox-eval-ffprobe-timeout. The export was restarted from the beginning in 4 disjoint shards through yolox_shard.py (same frozen export_yolox.py; only the recording list per process is reduced). yolox-*-timing.json from sharded runs is not a valid detector timing." >> $R/run-notes.md
job(){ name=$(echo "$*" | tr ' ' '_'); echo "$(date -u +%T) start $name" >> $J/status; python -B $R/shard.py "$@" > $J/$name.log 2>&1; rc=$?; echo "$(date -u +%T) rc=$rc $name" >> $J/status; }
yjob(){ stage=$1; i=$2; name=yolox_${stage}_$i; echo "$(date -u +%T) start $name" >> $J/status
  ( cd $W/avseld && OPENCV_FFMPEG_THREADS=1 /usr/local/miniconda3/envs/avseld/bin/python $R/yolox_shard.py $i 4 --stage $stage --work $W --project /workspace/starss23-confirm --returned $D/returned --checkpoint $(python -c "import json;print(json.load(open('$R/server-config.json'))['yolox_checkpoint'])") > $J/$name.log 2>&1 ); rc=$?; echo "$(date -u +%T) rc=$rc $name" >> $J/status; }
sjob(){ name=snr_$1_$2; echo "$(date -u +%T) start $name" >> $J/status; python -B $R/snr_baseline.py infer $1 $2 > $J/$name.log 2>&1; rc=$?; echo "$(date -u +%T) rc=$rc $name" >> $J/status; }
export -f job yjob sjob
( printf '%s\n' 0 1 2 3 | xargs -P 4 -I{} bash -c 'yjob eval {}'; printf '%s\n' 0 1 2 3 | xargs -P 4 -I{} bash -c 'yjob development {}' ) &
( while pgrep -f "shard.py infer" > /dev/null; do sleep 10; done
  printf '%s\n' "A 2" "B 0" "B 1" "B 2" "A 0" "A 1" | xargs -P 6 -L 1 bash -c 'job infer development $0 $1'
  printf '%s\n' "A 0" "B 0" "A 1" "B 1" "A 2" "B 2" | xargs -P 3 -L 1 bash -c 'sjob $0 $1'
  job recheck ) &
wait
echo "$(date -u +%T) ALL DONE" >> $J/status
