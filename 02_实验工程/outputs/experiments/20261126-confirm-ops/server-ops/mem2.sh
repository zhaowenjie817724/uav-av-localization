#!/usr/bin/env bash
R=/workspace/starss23-confirm; D=$R/outputs/experiments/20261126-confirm; W=$D/server-work
[ -e $R/aborted/infer-A_s2-PA_occlusion-memory-stop ] && exit 9
pkill -f "shard.py infer development A 2"; sleep 1; pkill -f "PA_occlusion.txt -em .*A_s2"; sleep 3
mkdir -p $R/aborted/infer-A_s2-PA_occlusion-memory-stop
mv $D/returned/models/A_s2/*/pred_PA_occlusion_0020000* $R/aborted/infer-A_s2-PA_occlusion-memory-stop/ 2>/dev/null
mv $W/logs/infer-A_s2-PA_occlusion.* $R/aborted/infer-A_s2-PA_occlusion-memory-stop/
printf "%s\n" "- 19:51 UTC: available memory fell to 5 GB with eight inference processes; the newest one (development A_s2, occlusion, 30 s of CPU) and its shard were stopped, partial output and log in aborted/. A_s2 development occlusion and both remain to be run." >> $R/run-notes.md
free -g | sed -n 2p; pgrep -fc "run_quick.py"
echo ---; grep -v "^\s*$" $R/jobs3/yolox_development_4.log | tail -3 | cut -c1-300
