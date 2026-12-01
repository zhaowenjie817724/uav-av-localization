#!/usr/bin/env bash
# usage: train.sh <direction A|B> <seed>
set -euo pipefail
run=/workspace/starss23/runs/20261125-avseld
d=$1; s=$2; tag=${d}_s${s}
cd "$run/avseld"
mkdir "$run/models/$tag"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENCV_FFMPEG_THREADS=1
PY=/usr/local/miniconda3/envs/avseld/bin/python
trap 'echo "$?" > "$run/logs/train-$tag.exit"' EXIT
date -u
# upstream builds its validator even without -val and then fails; the monitor reads two training recordings
head -2 "$run/lists/${d}_train.txt" > "$run/models/$tag/monitor.txt"
$PY run_baseline.py -train -val -m "$run/models/$tag" -rs "$s" \
    -twt "$run/lists/${d}_train.txt" -valwt "$run/models/$tag/monitor.txt" -b 16 -s 5000 -i 20000
model=$(ls "$run/models/$tag"/*/params_*_0020000.pth)
$PY run_baseline.py -eval -rs "$s" -evalwt "$run/lists/${d}_test.txt" -em "$model"
if [[ $d == A ]]; then
    $PY run_baseline.py -eval -rs "$s" -evalwt "$run/lists/official_devtest.txt" -em "$model"
fi
date -u
