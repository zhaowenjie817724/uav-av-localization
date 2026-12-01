#!/usr/bin/env bash
# Line B resumed after the restart. Frozen code and settings; completed outputs are re-verified by hash and reused.
set -euo pipefail
export PATH=/usr/local/miniconda3/envs/py312/bin:$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /workspace/starss23-confirm/outputs/experiments/20261126-confirm
C=/workspace/starss23-confirm/server-config.json
for s in "extract" "render --stage eval" "infer --stage development" "infer --stage eval --families A B" \
         "yolox --stage development" "yolox --stage eval" "benchmark" "recheck"; do
  echo "== $(date -u +%T) $s"; python -B server.py $s --config $C; done
echo "== $(date -u +%T) LINE B DONE"
