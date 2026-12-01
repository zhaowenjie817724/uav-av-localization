#!/usr/bin/env bash
R=/workspace/starss23-confirm; J=$R/jobs; mkdir -p $J
export PATH=/usr/local/miniconda3/envs/py312/bin:$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 R J
job(){ sleep $1; shift; name=$(echo "$*" | tr ' ' '_'); echo "$(date -u +%T) start $name" >> $J/status
  python -B $R/shard.py "$@" > $J/$name.log 2>&1; echo "$(date -u +%T) exit=$? $name" >> $J/status; }
export -f job
( printf '%s\n' "0 render 0 4" "1 render 1 4" "2 render 2 4" "3 render 3 4" | xargs -P 4 -L 1 bash -c 'job $0 $@'
  job 0 render 0 1
  printf '%s\n' "0 infer eval A 0" "20 infer eval B 0" "40 infer eval A 1" "60 infer eval B 1" "80 infer eval A 2" "100 infer eval B 2" "5 yolox eval" | xargs -P 7 -L 1 bash -c 'job $0 $@' ) &
( printf '%s\n' "0 infer development A 0" "20 infer development B 0" "40 infer development A 1" "0 infer development B 1" "0 infer development A 2" "0 infer development B 2" "0 yolox development" "0 recheck" | xargs -P 3 -L 1 bash -c 'job $0 $@' ) &
wait
true           
echo "$(date -u +%T) ALL DONE" >> $J/status
