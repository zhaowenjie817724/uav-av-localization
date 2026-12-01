#!/usr/bin/env bash
# push.sh: copy the two frozen queue files and the session runner to the server, then compare hashes.
# Password comes from $SSHPW through ../20261126-confirm-ops/r.sh, as in the session of 2026-11-26.
# Refuses while a queue is running there: the runner keeps its code in memory, but every worker is
# started from the file on disk, so replacing it mid-session changes the jobs that start later.
set -euo pipefail
OPS="$(cd "$(dirname "$0")" && pwd)"; W="$(cd "$OPS/../../.." && pwd)"; R="$OPS/../20261126-confirm-ops/r.sh"
Q=/workspace/starss23-confirm/outputs/experiments/20261128-ops
F="outputs/experiments/20261127-optimize/gpu_queue.py outputs/experiments/20261127-local/safe_queue.py outputs/experiments/20261128-ops/cn_queue.py"
state=$(bash "$R" "export PATH=/usr/local/miniconda3/envs/py312/bin:\$PATH; [ -f $Q/cn_queue.py ] && python -B $Q/cn_queue.py status --brief | head -1 || echo NOTABLE=0 RUNNER=none" < /dev/null)
case "$state" in *RUNNER=alive*) echo "REFUSED: a queue is running on the server ($state)"; exit 2;; esac
( cd "$W" && sha256sum $F ) | awk '{sub(/^\*/,"",$2); print $1, $2}' > "$OPS/push.local.sha256"
( cd "$W" && tar -cf - $F ) | bash "$R" "cd /workspace/starss23-confirm && tar -xf - --no-same-owner && sha256sum $F" \
  | awk 'NF==2 && length($1)==64 {sub(/^\*/,"",$2); print $1, $2}' > "$OPS/push.remote.sha256"
if diff "$OPS/push.local.sha256" "$OPS/push.remote.sha256" > /dev/null; then echo "PUSH OK: 3 files, hashes match"; cat "$OPS/push.remote.sha256"
else echo "PUSH MISMATCH"; cat "$OPS/push.local.sha256" "$OPS/push.remote.sha256"; exit 1; fi
