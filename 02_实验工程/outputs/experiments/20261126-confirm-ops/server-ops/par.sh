#!/usr/bin/env bash
# One frozen server.py stage per tmux session, so that independent stages run side by side.
# usage: par.sh <session> <server.py arguments...>
R=/workspace/starss23-confirm; n=$1; shift
tmux new-session -d -s $n "export PATH=/usr/local/miniconda3/envs/py312/bin:\$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; cd $R/outputs/experiments/20261126-confirm; echo \"== \$(date -u +%T) $*\" > $R/$n.log; python -B server.py $* --config $R/server-config.json >> $R/$n.log 2>&1; echo \"== \$(date -u +%T) exit \$?\" >> $R/$n.log"
