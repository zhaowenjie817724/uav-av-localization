#!/usr/bin/env bash
# Start the evaluation-set stages as soon as all 79 evaluation recordings are rendered.
R=/workspace/starss23-confirm; M=$R/outputs/experiments/20261126-confirm/server-work/media/eval/manifests
until [ "$(ls $M 2>/dev/null | wc -l)" -ge 79 ] && ! pgrep -f "server.py render --stage eval" >/dev/null; do sleep 15; done
bash $R/par.sh EA infer --stage eval --families A; sleep 20
bash $R/par.sh EB infer --stage eval --families B; sleep 5
bash $R/par.sh YE yolox --stage eval
