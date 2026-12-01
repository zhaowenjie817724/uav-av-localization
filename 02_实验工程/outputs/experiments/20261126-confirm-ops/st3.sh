#!/usr/bin/env bash
R=/workspace/starss23-confirm; D=$R/outputs/experiments/20261126-confirm
date -u +%T; echo "queue:"; cat $R/jobs6/status 2>/dev/null | grep "rc=\|STOP\|ALL" | tr '\n' ';'; echo; grep start $R/jobs6/status 2>/dev/null | tail -2 | tr '\n' ';'; echo
echo "yolox eval: $(ls $D/returned/yolox/eval/occlusion 2>/dev/null | wc -l)/79  dev: $(ls $D/returned/yolox/dev/occlusion 2>/dev/null | wc -l)/147"; cat $R/jobs2/status $R/jobs7/status 2>/dev/null | grep "rc=" | tr '\n' ';'; echo
for d in $D/returned/models/*/*/pred_*_speech; do echo "$(echo $d | sed 's#.*models/##; s#/.*/pred_# #; s#_0020000_speech##') $(ls $d | wc -l)"; done | awk '{k=$2; a[k]=a[k]" "$1":"$3} END{for(k in a) print k, a[k]}' | sort
echo "snr pred dirs: $(ls -d $R/explore-snr/models/*/*/pred_*_speech 2>/dev/null | wc -l)/36"
tail -n 1 $R/jobs5/*.log $R/jobs/infer_eval_*.log 2>/dev/null | grep -B1 "finished\|Error" | grep -v "^--" | tr '\n' ' '; echo
grep -l "Traceback" $R/jobs5/*.log $R/jobs6/*.log $R/jobs7/*.log $R/jobs2/yolox_eval*.log 2>/dev/null | tr '\n' ' '; echo
free -g | sed -n 2p | awk '{print "mem used/avail GB:", $3, $7}'; uptime | sed 's/.*load/load/'; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -h /workspace | tail -1 | awk '{print "disk free", $4}'
