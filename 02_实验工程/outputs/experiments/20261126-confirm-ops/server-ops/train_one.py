"""Run ONE training job exactly as server.train() would, so that the six jobs can run concurrently.
Uses the frozen server.py helpers for lists, command, environment and checkpoint check. Only the
scheduling (parallel instead of sequential) and the per-job timeout differ."""
import os, sys
HERE = "/workspace/starss23-confirm/outputs/experiments/20261126-confirm"
os.chdir(HERE); sys.path.insert(0, HERE)
import frozen, server
family, seed = sys.argv[1], int(sys.argv[2])
frozen.verify_freeze()
cfg = server.config("/workspace/starss23-confirm/server-config.json")
server.assert_no_eval_labels(cfg); server.bootstrap(cfg)
target = server.WORK / "media/development"
records = server.media_records("development")
assert len(records) == 156 and seed in frozen.SEEDS and family in ("C", "N")
clean = [target / "clean/mic" / f"{rec}.wav" for rec in records]
augmented = [target / "augmentation/mic" / f"{rec}.wav" for rec in records]
listing = server.write_list(f"{family}_train", clean if family == "C" else clean + augmented)
monitor = server.write_list(f"{family}_monitor", [cfg["baseline_data"] / records[rec]["audio_member"] for rec in list(records)[:2]])
tag = f"{family}_s{seed}"
folder = frozen.RETURNED / "models" / tag
folder.mkdir(parents=True)
server.command([cfg["python_avseld"], frozen.HERE / "profile_baseline.py", "run_baseline.py", "-train", "-val", "-m", folder, "-rs", seed,
                "-twt", listing, "-valwt", monitor, "-b", "16", "-s", "5000", "-i", "20000"], server.WORK / "avseld",
               server.WORK / "logs" / f"train-{tag}.log", 21000)
print("checkpoint", server.checkpoint(tag), flush=True)
