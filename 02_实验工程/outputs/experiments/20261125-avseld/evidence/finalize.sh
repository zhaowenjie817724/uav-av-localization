#!/usr/bin/env bash
# Waits for the six jobs, then scores them on the frozen grid. Runs unattended on the server.
set -uo pipefail
run=/workspace/starss23/runs/20261125-avseld
cd "$run"
for t in A_s0 A_s1 A_s2 B_s0 B_s1 B_s2; do
    until [[ -f logs/train-$t.exit ]]; do sleep 30; done
done
date -u
cat logs/train-*.exit | tr '\n' ' '; echo
/usr/local/miniconda3/envs/avseld/bin/python score.py --formal /workspace/starss23/runs/20261125-4090 \
    --models models --out scores
echo "score exit=$?"
for f in models/A_s*/*/result_official_devtest_0020000.txt; do echo "$f"; sed -n 1,3p "$f"; done
find . -type f \( -path ./avseld/data_dcase2023_task3 -prune -o -name '*.pth' -o -name '*.csv' -o -name '*.npy' \
    -o -name '*.txt' -o -name '*.log' -o -name '*.md' -o -name '*.py' -o -name '*.sh' -o -name '*.json' \) \
    -not -path './avseld/data_dcase2023_task3/*' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
wc -l SHA256SUMS
date -u
echo done > logs/finalize.done
