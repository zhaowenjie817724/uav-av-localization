#!/usr/bin/env bash
R=/workspace/starss23-confirm; D=$R/outputs/experiments/20261126-confirm
date -u +%T; echo "jobs4:"; grep rc= $R/jobs4/status 2>/dev/null | tr '\n' ';'; echo; grep -c start $R/jobs4/status
echo "yolox eval done: $(ls $D/returned/yolox/eval/occlusion 2>/dev/null | wc -l)/79  dev done: $(ls $D/returned/yolox/dev/occlusion 2>/dev/null | wc -l)/147"; grep rc= $R/jobs2/status $R/jobs3/status 2>/dev/null | tr '\n' ';'; echo
for d in $D/returned/models/*/*/pred_*_speech; do echo "$(echo $d | sed 's#.*models/##; s#/.*/pred_# #; s#_0020000_speech##') $(ls $d | wc -l)"; done | awk '{k=$2; a[k]=a[k]" "$1":"$3} END{for(k in a) print k, a[k]}' | sort
ls $R/explore-snr/models/*/*/ 2>/dev/null | grep -c speech
grep -l "Traceback" $R/jobs2/*.log $R/jobs3/*.log $R/jobs4/*.log 2>/dev/null | tr '\n' ' '; echo
free -g | sed -n 2p | awk '{print "mem used/avail GB:", $3, $7}'; uptime | sed 's/.*load/load/'; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -h /workspace | tail -1 | awk '{print "disk free", $4}'
