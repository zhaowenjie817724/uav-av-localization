#!/usr/bin/env bash
R=/workspace/starss23-confirm; J=$R/jobs11; [ -e $J ] && exit 9; mkdir -p $J
export PATH=/usr/local/miniconda3/envs/py312/bin:$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "$(date -u +%T) render" >> $J/status
ionice -c3 nice python -B $R/snr_baseline2.py render > $J/render.log 2>&1; echo "$(date -u +%T) render rc=$?" >> $J/status
for s in 0 1 2; do ( python -B $R/snr_baseline2.py infer A $s > $J/infer_A_$s.log 2>&1; echo "$(date -u +%T) rc=$? infer A $s" >> $J/status ) & sleep 30; done
wait; echo "$(date -u +%T) ALL DONE" >> $J/status
