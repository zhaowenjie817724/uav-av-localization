"""Command line for a recording-based STARSS23 experiment. Run from the project root."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .dataset import (DEVELOPMENT_NOISE, EVALUATION_NOISE, RELEASE, RESERVED_ROOMS,
                      audit, fingerprint, make_folds, save_json, write_file)


ROOT = Path(__file__).resolve().parents[1]
SOURCE_NAMES = ("dataset", "cache", "acoustics", "features", "learning", "evaluation", "run_job", "experiment")
# pilot: seven fixed recordings as a smoke test. dev: leave-one-room-out rehearsal on the
# reserved rooms, where every setting is fixed. formal: the thirteen held-out rooms.
STAGES = {"pilot": "pilot", "dev": "dev", "formal": "main"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sources():
    names = list(SOURCE_NAMES)
    if (ROOT / "scripts/detector.py").is_file():
        names.append("detector")
    return {name: hashlib.sha256((ROOT / "scripts" / (name + ".py")).read_text(
        encoding="utf-8").encode()).hexdigest() for name in names}


def config(path):
    cfg = read_json(path)
    stage = cfg["stage"]
    if stage not in STAGES:
        raise ValueError("stage must be pilot, dev or formal")
    allowed = EVALUATION_NOISE if stage == "formal" else DEVELOPMENT_NOISE
    if not cfg["noise_ids"] or not set(cfg["noise_ids"]) <= set(allowed):
        raise ValueError(f"{stage} must use its own AVQ sources: {allowed}")
    if "noise_id" in cfg["features"]:
        raise ValueError("Use the stage-specific noise_ids list to assign AVQ recordings")
    seeds = cfg["seeds"]
    if not seeds or not all(type(s) is int and s >= 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique nonnegative integers")
    if cfg["step_frames"] < 1 or type(cfg["step_frames"]) is not int:
        raise ValueError("step_frames must be a positive integer")
    pairs = [(m["method"], m["head"]) for m in cfg["models"]]
    if (len(pairs) != len(set(pairs)) or ("fedavg", "nig") not in pairs
            or len(set(cfg["conditions"])) != len(cfg["conditions"]) or "clean" not in cfg["conditions"]):
        raise ValueError("A unique clean FedAvg/NIG primary comparison is required")
    return cfg


def shard(text):
    """Parse I/N: this process takes every N-th item, starting with item I."""
    try:
        index, total = (int(part) for part in text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError("a shard looks like 0/2") from None
    if not 0 <= index < total:
        raise argparse.ArgumentTypeError("a shard needs 0 <= index < total")
    return index, total


def experiment_path(root, cfg, folds):
    identity = {"config": cfg, "folds": folds, "source_sha256": sources(), "archives": RELEASE}
    return root / "outputs" / STAGES[cfg["stage"]] / fingerprint(identity)[:16]


def head_device(requested):
    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
    if torch.device(device).type not in ("cpu", "cuda"):
        raise ValueError("Training device must be cpu, cuda or cuda:N")
    torch.empty(1, device=device)
    return device


def preflight(archives, cfg, device):
    """Check a rental image without decoding data or opening a run."""
    import cv2
    import numpy as np
    import torch
    import torchvision
    from .detector import WEIGHT_NAME, coco_candidates, weight_digest
    from .features import DEFAULTS, _make_detector

    missing = [str(archives / name) for name in RELEASE if not (archives / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing release files: " + ", ".join(missing))
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise FileNotFoundError("ffprobe was not found on PATH. Install FFmpeg in the server image.")
    if not cv2.videoio_registry.hasBackend(cv2.CAP_FFMPEG):
        raise RuntimeError("This OpenCV build cannot decode video through FFmpeg. Install opencv-python-headless.")
    options = DEFAULTS | cfg["features"]
    gpus = [f"{torch.cuda.get_device_name(i)}, {torch.cuda.get_device_properties(i).total_memory / 2**30:.0f} GiB"
            for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []
    report = {
        "python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
        "head_device": head_device(device), "detector": options["detector"], "archives": str(archives.resolve()),
        "ffprobe": subprocess.check_output([ffprobe, "-version"], text=True).splitlines()[0],
        "workspace_free_gib": round(shutil.disk_usage(ROOT).free / 2**30, 1),
        "cpu_count": os.cpu_count(), "visible_gpus": gpus,
    }
    if options["detector"] == "torchvision":
        det_device = options["detector_device"]
        weights = archives.parent / "weights" / WEIGHT_NAME
        if not weights.is_file():
            raise FileNotFoundError(f"Missing {weights}. Use python -m scripts.detector --fetch --weights-dir \"{weights.parent}\"")
        report.update(detector_device=det_device, weight_sha256=weight_digest(weights))
        try:
            boxes = torch.tensor([[0., 0., 1., 1.]], device=det_device)
            kept = torchvision.ops.nms(boxes, boxes.new_ones(1), 0.5)
            if kept.tolist() != [0]:
                raise RuntimeError("NMS failed its one-box check")
        except (RuntimeError, AssertionError) as exc:
            raise RuntimeError(f"Torchvision NMS failed on {det_device}. Install compatible torch and "
                               "torchvision builds for that device, or set features.detector_device to cpu.") from exc
        # One blank panorama through the whole detector at the configured input size. It
        # exercises every device operator and gives a lower bound for the per-frame cost.
        width = options["visual_width"]
        model = _make_detector(archives, options)
        frame = np.zeros((width // 2, width, 3), dtype=np.uint8)
        coco_candidates(model, frame, det_device, options["coco_min_score"])
        started = time.perf_counter()
        for _ in range(5):
            coco_candidates(model, frame, det_device, options["coco_min_score"])
        report.update(detector_input=list(model.transform.min_size) + [model.transform.max_size],
                      detector_ms_per_blank_frame=round((time.perf_counter() - started) * 200, 1))
    return report


def plan(path, folds, cfg):
    save_json(path / "protocol.json", {"config": cfg, "reserved_rooms": RESERVED_ROOMS,
              "folds": folds, "archive_md5": RELEASE, "source_sha256": sources(),
              "unit": "original recording", "primary": "clean/fedavg/nig; calibrated minus raw paired MAE (deg)"})
    for room, fold in folds.items():
        save_json(path / "folds" / f"{room}.json", fold)


def completed(job_dir):
    for attempt in sorted(job_dir.glob("*/DONE.json"), reverse=True):
        info = read_json(attempt)
        if all((attempt.parent / p).is_file() and (attempt.parent / p).stat().st_size > 0
               for p in info["files"]):
            return attempt.parent
    return None


def extract(observations, needs, part):
    """Fill the feature cache once, so that later jobs never decode media.

    A failed recording is reported and skipped; the caller exits non-zero with the list.
    """
    index, total = part
    todo = list(needs.items())[index::total]
    failures, seconds = [], []
    for done, (recording, conditions) in enumerate(todo, 1):
        before, started = observations.extracted, time.perf_counter()
        try:
            observations(recording, conditions)
        except Exception:
            traceback.print_exc()
            failures.append(recording)
            continue
        elapsed = time.perf_counter() - started
        fresh = observations.extracted > before
        if fresh:
            seconds.append(elapsed)
        remaining = (len(todo) - done) * sum(seconds) / len(seconds) / 60 if seconds else 0.0
        print(f"[{done}/{len(todo)}] {recording} {'extracted' if fresh else 'cached'} in {elapsed:.1f} s; "
              f"at most {remaining:.1f} min left", flush=True)
    return failures


def run_attempt(job, cfg, room, fold, seedspec, device, observations, rerun):
    import cv2
    import numpy as np
    import scipy
    import torch
    import torchvision
    from .detector import WEIGHT_NAME, weight_digest
    from .run_job import run_job

    previous = completed(job)
    if previous and not rerun:
        print(f"Completed: {previous} (use --rerun for another attempt)", flush=True)
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    attempt = job / (stamp + "-" + uuid4().hex[:8])
    attempt.mkdir(parents=True)
    print(f"Start {cfg['stage']} {room} seed={seedspec} device={device}: {attempt}", flush=True)
    save_json(attempt / "config.json", cfg)
    save_json(attempt / "split.json", fold)
    env = {"python": platform.python_version(), "system": platform.platform(), "torch": torch.__version__,
           "torchvision": torchvision.__version__, "feature_settings": observations.settings(fold["test"][0]),
           "numpy": np.__version__, "scipy": scipy.__version__, "opencv": cv2.__version__,
           "device": device, "cuda_runtime": torch.version.cuda, "command": sys.argv,
           "gpu": torch.cuda.get_device_name(torch.device(device)) if device.startswith("cuda") else None,
           "source_sha256": sources(), "archive_md5": RELEASE, "room": room, "seed": seedspec,
           "ffprobe": subprocess.check_output(["ffprobe", "-version"], text=True).splitlines()[0]}
    started = time.perf_counter()
    hits, extracted = observations.cache_hits, observations.extracted
    try:
        if env["feature_settings"]["detector"] == "torchvision":
            env["detector_weight_sha256"] = weight_digest(observations.archives.parent / "weights" / WEIGHT_NAME)
        save_json(attempt / "environment.json", env)
        result = run_job(attempt, cfg=cfg, fold=fold, records=observations.records,
                         load_record=observations, seed=seedspec, device=device)
        summary = result["summary"]
        files = ["metrics.csv", "history.csv", "calibration.csv", "costs.csv",
                 "summary.json", "sample_counts.csv", "split.json", "config.json", "environment.json",
                 "predictions.csv.gz", *summary["checkpoint_paths"]]
        if not all((attempt / p).is_file() and (attempt / p).stat().st_size for p in files):
            raise RuntimeError("A required run artifact is missing or empty")
        save_json(attempt / "DONE.json", {"files": files, "seconds": time.perf_counter() - started,
                  "cache_hits": observations.cache_hits - hits,
                  "extracted_recording_conditions": observations.extracted - extracted})
        print(f"Finished {attempt} ({time.perf_counter()-started:.1f} s)", flush=True)
    except BaseException:
        write_file(attempt / "error.txt", lambda f: f.write(traceback.format_exc()))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for cmd, desc in (("audit", "verify release hashes, labels, pairing and noise files"),
                      ("preflight", "check server dependencies, archives and detector device without running an experiment"),
                      ("plan", "write recording-disjoint folds and a versioned experiment protocol"),
                      ("extract", "decode media once and cache the observations every fold will request"),
                      ("baseline", "plot untrained sensor observations on the pilot recording"),
                      ("run", "fit, calibrate and score the selected rooms and seeds"),
                      ("summary", "aggregate completed jobs in the same versioned protocol")):
        sub = subs.add_parser(cmd, help=desc)
        sub.add_argument("--archives", type=Path, default=ROOT / "data/archives")
        if cmd != "audit":
            sub.add_argument("--config", type=Path, default=ROOT / "configs/pilot.json")
        if cmd in ("run", "preflight"):
            sub.add_argument("--device", default="auto", help="training device: auto, cpu, cuda or cuda:N")
        if cmd in ("run", "extract"):
            sub.add_argument("--shard", type=shard, default=(0, 1), metavar="I/N",
                             help="take every N-th item starting with item I, e.g. 0/2 and 1/2 in two terminals")
        if cmd == "run":
            sub.add_argument("--room", help="evaluate only this predeclared held-out room")
            sub.add_argument("--seed", type=int, help="run one predeclared seed")
            sub.add_argument("--rerun", action="store_true", help="create a fresh attempt for completed jobs")
        if cmd == "summary":
            sub.add_argument("--partial", action="store_true", help="explicitly allow an incomplete set of jobs")
    args = parser.parse_args(argv)
    if args.command == "preflight":
        try:
            print(json.dumps(preflight(args.archives, config(args.config), args.device), indent=2))
        except (OSError, ValueError, RuntimeError, ImportError, AssertionError) as exc:
            parser.error(str(exc))
        return
    rows, report = audit(args.archives, ROOT, force=args.command == "audit")
    print(f"STARSS23 {report['paired']} A/V pairs, {report['eligible']} with single-speaker labels, "
          f"{report['rooms']} rooms; AVQ {len(report['avq'])} noise recordings", flush=True)
    if args.command == "audit":
        print(ROOT / "outputs/audit/archives.json")
        return
    cfg = config(args.config)
    folds = make_folds(rows, cfg)
    directory = experiment_path(ROOT, cfg, folds)
    records = {r["recording"]: r for r in rows}
    if args.command == "plan":
        plan(directory, folds, cfg)
        print(f"{len(folds)} folds x {len(cfg['seeds'])} seeds; {directory / 'protocol.json'}")
        return
    if args.command == "summary":
        from .summary import summarize
        jobs = [directory / "jobs" / room / f"seed{s}" for room in folds for s in cfg["seeds"]]
        attempts = [p for job in jobs if (p := completed(job))]
        if not attempts or (len(attempts) != len(jobs) and not args.partial):
            parser.error(f"{len(attempts)}/{len(jobs)} jobs complete for {directory}; use --partial to inspect progress")
        destination = directory / ("tables" if len(attempts) == len(jobs) else "partial_tables")
        summarize(attempts, destination, expected_jobs=len(jobs), partial=len(attempts) != len(jobs))
        print(destination / "primary.csv")
        return
    from .cache import Observations, required_conditions
    observations = Observations(args.archives, ROOT, records, cfg)
    if args.command == "extract":
        failures = extract(observations, required_conditions(folds, cfg), args.shard)
        if failures:
            sys.exit("Extraction failed for: " + ", ".join(failures))
        return
    if args.command == "baseline":
        if cfg["stage"] != "pilot":
            parser.error("baseline is a development-room diagnostic; use the pilot configuration")
        from .pilot_baseline import baseline
        baseline(directory / "baseline", cfg, folds[cfg["pilot_room"]]["test"][0], observations)
        print(directory / "baseline")
        return
    import torch
    if args.room is not None and args.room not in folds:
        parser.error(f"room must be one of {sorted(folds)}")
    if args.seed is not None and args.seed not in cfg["seeds"]:
        parser.error(f"seed must be one of {cfg['seeds']}")
    device = head_device(args.device)
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    plan(directory, folds, cfg)
    jobs = [(room, seed) for room in folds for seed in cfg["seeds"]
            if args.room in (None, room) and args.seed in (None, seed)]
    index, total = args.shard
    failures = []
    for room, seed in jobs[index::total]:
        try:
            run_attempt(directory / "jobs" / room / f"seed{seed}", cfg, room, folds[room], seed,
                        device, observations, args.rerun)
        except Exception as exc:
            # The attempt keeps the traceback in error.txt. Folds are independent, so the
            # rest of the batch continues and the command still exits non-zero.
            failures.append(f"{room} seed={seed}: {exc}")
            print(f"FAILED {failures[-1]}", file=sys.stderr, flush=True)
    if failures:
        sys.exit("Failed jobs:\n" + "\n".join(failures))


if __name__ == "__main__":
    main()
