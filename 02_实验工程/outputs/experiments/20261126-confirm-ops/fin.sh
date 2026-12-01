#!/usr/bin/env bash
# Idle-machine filter timing, then the frozen export step.
R=/workspace/starss23-confirm; export PATH=/usr/local/miniconda3/envs/py312/bin:$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
uptime; pgrep -fc "run_quick.py|run_baseline.py|yolox_shard.py"
python -B $R/shard.py benchmark > $R/benchmark.log 2>&1; echo "benchmark rc=$?"; uptime
python -B $R/shard.py export > $R/export.log 2>&1; echo "export rc=$?"; tail -2 $R/export.log
