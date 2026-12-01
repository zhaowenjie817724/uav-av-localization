#!/usr/bin/env bash
R=/workspace/starss23-confirm; D=$R/outputs/experiments/20261126-confirm; W=$D/server-work
date -u +%T; echo "exits:"; grep exit $R/jobs/status | tail -12; grep -c start $R/jobs/status
echo "eval manifests: $(ls $W/media/eval/manifests | wc -l)/79"
for d in $D/returned/models/[AB]_s*/*/pred_P*_speech $D/returned/models/*/*/pred_E_*_speech; do [ -d "$d" ] && echo "$(echo $d | sed 's#.*models/##; s#/.*/pred_# #; s#_0020000_speech##') $(ls $d | wc -l)"; done | column -c 160
grep -l "Traceback" $R/jobs/*.log 2>/dev/null
for f in $W/logs/train-*.log; do echo "$(basename $f): $(tail -c 110 $f | tr '\r' '\n' | tail -1)"; done
free -g | sed -n 2p | awk '{print "mem used/avail GB:", $3, $7}'; uptime | sed 's/.*load/load/'; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -h /workspace | tail -1 | awk '{print "disk free", $4}'
