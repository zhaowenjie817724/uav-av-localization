#!/usr/bin/env bash
set -euo pipefail
run_dir=$(cd "$(dirname "$0")" && pwd)
cd "$run_dir/project"
stage=${1:?supply dev, observations, or formal}
export PATH=/usr/local/miniconda3/envs/py312/bin:$PATH
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENCV_FFMPEG_THREADS=2
logdir="$run_dir/logs/$stage"
mkdir "$logdir"
exec >"$logdir/driver.log" 2>&1
trap 'printf "%s\n" "$?" > "$logdir/exit-code"' EXIT
date -u
printf 'stage=%s pid=%s\n' "$stage" "$$"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
run_shards() {
    local command=$1 cfg=$2 count=$3 limit=$4
    local -a pids=()
    local i failed=0
    for ((i=0; i<count; i++)); do
        local -a cmd=(timeout "$limit" python -m scripts.experiment "$command" --config "$cfg" --shard "$i/$count")
        if [[ "$command" == run ]]; then cmd+=(--device cpu); fi
        printf '%q ' "${cmd[@]}"
        printf '\n'
        "${cmd[@]}" > "$logdir/$command-$i.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    return "$failed"
}
case "$stage" in
    dev)
        run_shards extract configs/dev.json 2 6h
        run_shards run configs/dev.json 3 6h
        python -m scripts.experiment summary --config configs/dev.json
        ;;
    observations)
        run_shards extract configs/formal.json 2 16h
        ;;
    formal)
        test -f "$run_dir/frozen/protocol.md"
        sha256sum --quiet -c "$run_dir/frozen/formal-SHA256SUMS"
        python -m scripts.experiment plan --config configs/formal.json
        run_shards run configs/formal.json 3 12h
        python -m scripts.experiment summary --config configs/formal.json
        ;;
    *) exit 64 ;;
esac
date -u
