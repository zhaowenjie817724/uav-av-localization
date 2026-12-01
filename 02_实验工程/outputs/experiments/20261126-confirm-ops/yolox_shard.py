"""Run the frozen export_yolox.py on recordings i, i+k, ... of its index, so that shards run side by side.
The detector, thresholds, frame selection and output files are those of the frozen script; only the list of
recordings handled by this process is reduced. For the development stage, recordings without a video file are
dropped first: the frozen script selects them (n_single_speech_frames>0) although they have neither video nor
feature cache (10 room21 recordings) and stops there. The yolox-<stage>-timing.json it writes is per shard, under
load, and is NOT a valid timing of the detector."""
import csv, runpy, sys
i, k = int(sys.argv[1]), int(sys.argv[2])
del sys.argv[1:3]
real = csv.DictReader
def reader(*a, **kw):
    rows = [r for r in real(*a, **kw) if "video_member" not in r or r["video_member"]]
    return rows[i::k]
csv.DictReader = reader
sys.argv[0] = "/workspace/starss23-confirm/outputs/experiments/20261126-confirm/export_yolox.py"
runpy.run_path(sys.argv[0], run_name="__main__")
print("finished yolox shard", i, k, flush=True)
