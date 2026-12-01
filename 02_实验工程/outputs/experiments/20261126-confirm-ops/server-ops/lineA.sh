#!/usr/bin/env bash
# Line A: stages that need no evaluation media. Same frozen code and settings as server.sh; only the order differs.
set -euo pipefail
export PATH=/usr/local/miniconda3/envs/py312/bin:$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /workspace/starss23-confirm/outputs/experiments/20261126-confirm
C=/workspace/starss23-confirm/server-config.json
for s in "preflight" "render --stage development" "train"; do echo "== $(date -u +%T) $s"; python -B server.py $s --config $C; done
echo "== $(date -u +%T) LINE A DONE"
