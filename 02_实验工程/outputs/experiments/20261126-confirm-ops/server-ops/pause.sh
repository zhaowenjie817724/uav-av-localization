#!/usr/bin/env bash
# Give the evaluation-set jobs priority: pause the development YOLOX shards until the evaluation YOLOX shards end.
R=/workspace/starss23-confirm
pkill -STOP -f "yolox_shard.py [0-9] 5 --stage development"
echo "$(date -u +%T) paused development YOLOX" >> $R/jobs3/status
while pgrep -f "yolox_shard.py [0-9] 4 --stage eval" > /dev/null; do sleep 10; done
pkill -CONT -f "yolox_shard.py [0-9] 5 --stage development"
echo "$(date -u +%T) resumed development YOLOX" >> $R/jobs3/status
