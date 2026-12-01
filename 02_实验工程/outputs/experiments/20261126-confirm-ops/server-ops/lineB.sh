#!/usr/bin/env bash
# Line B: phase-1 stages that need the evaluation media. Frozen code and settings; started once the download is verified.
set -euo pipefail
export PATH=/usr/local/miniconda3/envs/py312/bin:$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
until grep -q "^DONE" /workspace/dl/get.log 2>/dev/null; do sleep 20; done
cat /workspace/dl/get.log
grep -q FAILED /workspace/dl/get.log && exit 3
E=/workspace/starss23-confirm/data/archives/STARSS23-eval
[ "$(md5sum < /workspace/dl/mic_eval.zip | cut -d" " -f1)" = 904dde7a7bff1a2b81527f16e4f26625 ]
[ "$(md5sum < /workspace/dl/video_eval.zip | cut -d" " -f1)" = 646f6678af32e4205f45a3d77d4eaa29 ]
mv /workspace/dl/mic_eval.zip /workspace/dl/video_eval.zip $E/; rm -rf /workspace/dl/parts
cd /workspace/starss23-confirm/outputs/experiments/20261126-confirm
C=/workspace/starss23-confirm/server-config.json
for s in "prepare" "extract" "render --stage eval" "infer --stage development" "infer --stage eval --families A B" \
         "yolox --stage development" "yolox --stage eval" "benchmark" "recheck"; do
  echo "== $(date -u +%T) $s"; python -B server.py $s --config $C; done
echo "== $(date -u +%T) LINE B DONE"
