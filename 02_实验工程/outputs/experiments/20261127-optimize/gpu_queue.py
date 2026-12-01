"""Bounded C/N queue: preserve the frozen training recipe, fix resource scheduling.

Default is a dry run. --execute is for the existing Linux GPU workspace only.
No provisioning, instance shutdown, credential access or evaluation-label download.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
JOB_SECONDS = 21600
QUEUE_SECONDS = 79200
MEMORY_GIB = {"C": 12, "N": 22}
HEADROOM_GIB = 8


def concurrency(family, available_gib):
    if family not in MEMORY_GIB:
        raise ValueError("Expected C or N")
    return min(3, max(0, math.floor((available_gib - HEADROOM_GIB) / MEMORY_GIB[family])))


def plan(available_gib):
    result = []
    for family in ("C", "N"):
        count = concurrency(family, available_gib)
        if not count:
            raise ValueError(f"Insufficient memory for one {family} training plus headroom")
        result.append(dict(family=family, simultaneous=count, jobs=3,
                           estimated_training_hours=5 * math.ceil(3 / count),
                           estimated_memory_gib=count * MEMORY_GIB[family], reserve_gib=HEADROOM_GIB))
    return result


def available_memory():
    lines = Path("/proc/meminfo").read_text().splitlines()
    return next(int(line.split()[1]) / 1024 ** 2 for line in lines if line.startswith("MemAvailable:"))


def context(config):
    sys.path.insert(0, str(HERE.parent / "20261126-confirm"))
    import frozen
    import server
    frozen.verify_freeze()
    cfg = server.config(config)
    server.assert_no_eval_labels(cfg)
    server.bootstrap(cfg)
    return frozen, server, cfg


def worker(config, family, seed):
    frozen, server, cfg = context(config)
    records = server.media_records("development")
    if len(records) != 156 or seed not in frozen.SEEDS:
        raise ValueError("Training requires 156 paired development recordings and a fixed seed")
    target = server.WORK / "media/development"
    clean = [target / "clean/mic" / f"{rec}.wav" for rec in records]
    augmented = [target / "augmentation/mic" / f"{rec}.wav" for rec in records]
    listing = server.write_list(f"{family}_train", clean if family == "C" else clean + augmented)
    monitor = server.write_list(f"{family}_monitor", [cfg["baseline_data"] / records[rec]["audio_member"] for rec in list(records)[:2]])
    tag = f"{family}_s{seed}"
    folder = frozen.RETURNED / "models" / tag
    complete = list(folder.glob("*/params_*_0020000.pth"))
    if len(complete) == 1:
        print(f"already complete: {tag}", flush=True)
        return
    if len(complete) > 1:
        raise ValueError(f"Ambiguous final checkpoint: {tag}")
    # Prior partial runs remain intact. This is a fresh attempt, never a claimed resume.
    folder.mkdir(parents=True, exist_ok=True)
    attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    server.command([cfg["python_avseld"], frozen.HERE / "profile_baseline.py", "run_baseline.py",
        "-train", "-val", "-m", folder, "-rs", seed, "-twt", listing, "-valwt", monitor,
        "-b", "16", "-s", "5000", "-i", "20000"], server.WORK / "avseld",
        server.WORK / "logs" / f"train-{tag}-v3-{attempt}.log", JOB_SECONDS)
    print(f"completed: {server.checkpoint(tag)}", flush=True)


def execute(config):
    if os.name != "posix":
        raise RuntimeError("Execute on the existing Linux GPU server; local default is dry-run")
    import signal
    frozen, server, cfg = context(config)
    running = subprocess.check_output(["pgrep", "-af", "run_baseline.py|run_quick.py"], text=True) if subprocess.run(
        ["pgrep", "-f", "run_baseline.py|run_quick.py"], stdout=subprocess.DEVNULL).returncode == 0 else ""
    if running.strip():
        raise RuntimeError("Existing training/inference processes detected; inspect before starting this queue")
    before = available_memory()
    schedule = plan(before)
    logdir = HERE / "gpu-logs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    logdir.mkdir(parents=True, exist_ok=False)
    (logdir / "schedule.json").write_text(json.dumps(dict(available_gib=before, schedule=schedule,
        job_timeout_seconds=JOB_SECONDS, queue_timeout_seconds=QUEUE_SECONDS), indent=2))
    started = time.monotonic()
    active = []
    try:
        for row in schedule:
            pending = list(frozen.SEEDS)
            while pending or active:
                if time.monotonic() - started > QUEUE_SECONDS:
                    raise TimeoutError("22-hour queue budget exhausted")
                if pending and len(active) < row["simultaneous"]:
                    if available_memory() >= MEMORY_GIB[row["family"]] + HEADROOM_GIB:
                        seed = pending.pop(0)
                        handle = (logdir / f'{row["family"]}_s{seed}.log').open("x")
                        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--config", str(config),
                            "--worker", row["family"], "--seed", str(seed)], stdout=handle, stderr=subprocess.STDOUT,
                            start_new_session=True, env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
                        active.append((process, handle, time.monotonic()))
                        print(f'started {row["family"]}_s{seed} pid={process.pid}', flush=True)
                for item in list(active):
                    process, handle, start = item
                    if process.poll() is not None:
                        handle.close()
                        active.remove(item)
                        if process.returncode:
                            raise RuntimeError(f"Training worker failed, exit={process.returncode}; see {handle.name}")
                    elif time.monotonic() - start > JOB_SECONDS + 120:
                        raise TimeoutError(f"Training worker {process.pid} exceeded budget")
                time.sleep(5)
        # Inference is sequential after training, so it never competes for training RAM.
        infer_cfg = {**cfg, "stage_timeout_seconds": min(14400, QUEUE_SECONDS - (time.monotonic() - started)),
                     "job_timeout_seconds": 3600}
        server.infer(infer_cfg, "eval", ("C", "N"))
        server.export(cfg)
        (logdir / "complete.json").write_text(json.dumps(dict(elapsed_seconds=time.monotonic()-started)))
    finally:
        for process, handle, _ in active:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            handle.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--available-gib", type=float, default=56)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", choices=("C", "N"))
    parser.add_argument("--seed", type=int, choices=(0, 1, 2))
    args = parser.parse_args()
    if (args.worker or args.execute) and args.config is None:
        parser.error("--config is required for execution")
    if args.worker:
        worker(args.config, args.worker, args.seed)
    elif args.execute:
        execute(args.config)
    else:
        print(json.dumps(dict(schedule=plan(args.available_gib),
            total_training_hours=sum(p["estimated_training_hours"] for p in plan(args.available_gib)),
            extra_inference_hours="1-4; measured on restart", starts_training=False), indent=2))
