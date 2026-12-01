#!/usr/bin/env bash
# Run in a persistent tmux session. The deadline covers the whole phase, including subprocesses.
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
phase=${1:?usage: server.sh phase1|phase2 config.json}
config=${2:?provide the server configuration file}
case "$phase" in
  phase1) limit=12600 ;;
  phase2) limit=21600 ;;
  *) exit 2 ;;
esac
if [[ ${CONFIRM_BOUNDED:-0} != 1 ]]; then
  export CONFIRM_BOUNDED=1
  exec timeout --signal=INT --kill-after=60s "${limit}s" bash "$0" "$phase" "$config"
fi
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ $phase == phase1 ]]; then
  python -B server.py prepare --config "$config"
  python -B server.py preflight --config "$config"
  python -B server.py extract --config "$config"
  python -B server.py render --stage development --config "$config"
  python -B server.py render --stage eval --config "$config"
  python -B server.py infer --stage development --config "$config"
  python -B server.py infer --stage eval --families A B --config "$config"
  python -B server.py yolox --stage development --config "$config"
  python -B server.py yolox --stage eval --config "$config"
  python -B server.py benchmark --config "$config"
  python -B server.py recheck --config "$config"
else
  python -B server.py train --config "$config"
  python -B server.py infer --stage eval --families C N --config "$config"
fi
python -B server.py export --config "$config"
