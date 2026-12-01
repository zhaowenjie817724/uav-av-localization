"""Memory-packed C/N queue for the next GPU rental. gpu_queue.py stays frozen and untouched.

Why a second scheduler: gpu_queue.py runs the 24 evaluation inferences serially under one stage
budget of at most 4 h, but the 24 A/B evaluation inferences already measured on the same server
took 29,407 s (8.2 h; 572-1,699 s each). That stage would time out, and serial inference plus 15 h
of training also exceeds the 22 h queue limit. The training recipe, seeds, lists, iteration count,
perturbations and the per-job limits of protocol v3 are unchanged; only scheduling differs:
  - training jobs are admitted one by one against declared memory and live MemAvailable, instead
    of fixed waves (C 12 GiB, N 22 GiB, 8 GiB headroom, at most 3 at once, 6 h each);
  - inference still starts only after all training has finished, but each of the 24 jobs has its
    own 3,600 s limit and they may run a few at a time. The first one runs alone and its measured
    peak memory replaces the assumed figure;
  - a failed or timed-out job stops new admissions; running jobs finish; the queue then exits 1.
Default is a dry run. --execute is for the existing Linux GPU workspace only. No provisioning,
instance shutdown, credential access or evaluation-label download.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
QUEUE = HERE.parent / "20261127-optimize"
sys.path.insert(0, str(QUEUE))
import gpu_queue  # noqa: E402  frozen: memory figures, limits, context() and the training worker

HEADROOM_GIB = gpu_queue.HEADROOM_GIB
TRAIN_HOURS = 5.0                       # same throughput estimate as gpu_queue.plan
INFER_SECONDS = 29407 / 24              # measured mean of the 24 A/B evaluation inferences
INFER_LIMIT = 3600                      # job_timeout_seconds of the frozen server configuration
INFER_GIB = 8.0                         # assumption until the first inference reports its peak
SEEDS = (0, 1, 2)
CONDITIONS = ("clean", "noise", "occlusion", "both")


def jobs():
    train = [dict(name=f"{f}_s{s}", kind="train", family=f, seed=s, gib=float(gpu_queue.MEMORY_GIB[f]),
                  seconds=TRAIN_HOURS * 3600, limit=gpu_queue.JOB_SECONDS + 120) for f in ("N", "C") for s in SEEDS]
    infer = [dict(name=f"{f}_s{s}:E_{c}", kind="infer", family=f, seed=s, condition=c, gib=INFER_GIB,
                  seconds=INFER_SECONDS, limit=INFER_LIMIT + 120) for f in ("C", "N") for s in SEEDS for c in CONDITIONS]
    return train + infer


class Packer:
    """Admission rule shared by the dry run and the real queue."""

    def __init__(self, pending, budget_gib, infer_parallel):
        self.pending, self.running, self.done = list(pending), [], []
        self.budget, self.infer_parallel = budget_gib, infer_parallel
        self.halted = False
        self.infer_gib = None           # measured peak of the first inference, with margin

    def need(self, job):
        return self.infer_gib if job["kind"] == "infer" and self.infer_gib else job["gib"]

    def admit(self, available_gib):
        """Next job that may start now, or None. Larger jobs are tried first within a phase."""
        if self.halted:
            return None
        training_left = any(j["kind"] == "train" for j in self.pending + self.running)
        committed = sum(self.need(j) for j in self.running)
        for job in self.pending:
            if job["kind"] == "infer":
                if training_left:
                    continue            # protocol v3: inference only after training
                probing = self.infer_gib is None
                if len(self.running) >= (1 if probing else self.infer_parallel):
                    continue
            elif sum(j["kind"] == "train" for j in self.running) >= 3:
                continue
            need = self.need(job)
            if committed + need + HEADROOM_GIB <= self.budget and available_gib >= need + HEADROOM_GIB:
                self.pending.remove(job)
                self.running.append(job)
                return job
        return None

    def finish(self, job, ok=True, peak_gib=None):
        self.running.remove(job)
        self.done.append(job)
        if not ok:
            self.halted = True
        if job["kind"] == "infer" and peak_gib and self.infer_gib is None:
            self.infer_gib = max(2.0, 1.25 * peak_gib)

    @property
    def idle(self):
        return not self.running and (self.halted or not self.pending)


def simulate(available_gib, infer_parallel, infer_peak_gib=INFER_GIB / 1.25):
    """Event-driven dry run with the estimated durations. Returns the timeline and total seconds."""
    packer, now, ends, timeline = Packer(jobs(), available_gib, infer_parallel), 0.0, [], []
    while not packer.idle:
        while (job := packer.admit(available_gib - sum(packer.need(j) for j in packer.running))) is not None:
            ends.append((now + job["seconds"], job))
            timeline.append(dict(job=job["name"], start_h=round(now / 3600, 2), end_h=round((now + job["seconds"]) / 3600, 2),
                                 gib=packer.need(job)))
        if not ends:
            raise ValueError("Insufficient memory for the next job plus headroom")
        ends.sort(key=lambda item: item[0])
        now, job = ends.pop(0)
        packer.finish(job, peak_gib=infer_peak_gib)
    return timeline, now


def report(available_gib, infer_parallel):
    timeline, total = simulate(available_gib, infer_parallel)
    train_end = max(row["end_h"] for row in timeline if ":" not in row["job"])
    return dict(available_gib=available_gib, infer_parallel=infer_parallel, training_hours=train_end,
                inference_hours=round(total / 3600 - train_end, 2), total_hours=round(total / 3600, 2),
                queue_limit_hours=gpu_queue.QUEUE_SECONDS / 3600, fits_queue_limit=total <= gpu_queue.QUEUE_SECONDS,
                peak_committed_gib=peak(timeline), starts_training=False, timeline=timeline)


def peak(timeline):
    return max(sum(r["gib"] for r in timeline if r["start_h"] <= row["start_h"] < r["end_h"]) for row in timeline)


def infer_worker(config, family, seed, condition):
    """One evaluation inference, the same command as server.infer issues for this model and condition."""
    import resource
    frozen, server, cfg = gpu_queue.context(config)
    names = list(server.media_records("eval"))
    tag, key = f"{family}_s{seed}", f"E_{condition}"
    model = server.checkpoint(tag)
    listing = server.write_list(key, [server.WORK / "media/eval" / condition / "mic" / f"{rec}.wav" for rec in names])
    output = model.parent / f"pred_{key}_0020000_speech"
    if output.exists():
        if {p.stem for p in output.glob("*.npy")} != set(names):
            raise FileExistsError(f"Incomplete inference output: {output}")
        print(f"already complete: {tag} {key}", flush=True)
        return
    attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    server.command([cfg["python_avseld"], frozen.HERE / "profile_baseline.py", "run_quick.py", "-eval", "-rs", seed,
                    "-evalwt", listing, "-em", model], server.WORK / "avseld",
                   server.WORK / "logs" / f"infer-{tag}-{key}-packed-{attempt}.log", INFER_LIMIT)
    if {p.stem for p in output.glob("*.npy")} != set(names):
        raise ValueError(f"Missing predictions: {tag} {key}")
    print("PEAK_GIB", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024 ** 2, flush=True)


def execute(config, infer_parallel):
    if os.name != "posix":
        raise RuntimeError("Execute on the existing Linux GPU server; local default is dry-run")
    import signal
    frozen, server, cfg = gpu_queue.context(config)
    if subprocess.run(["pgrep", "-f", "run_baseline.py|run_quick.py"], stdout=subprocess.DEVNULL).returncode == 0:
        raise RuntimeError("Existing training/inference processes detected; inspect before starting this queue")
    budget = gpu_queue.available_memory()
    plan = report(budget, infer_parallel)                  # raises when a job cannot fit at all
    if not plan["fits_queue_limit"]:
        raise RuntimeError(f'Estimated {plan["total_hours"]} h exceeds the 22 h queue limit; raise --infer-parallel or stop')
    for condition in CONDITIONS:                           # lists are written once, before any parallel job
        server.write_list(f"E_{condition}", [server.WORK / "media/eval" / condition / "mic" / f"{rec}.wav"
                                             for rec in server.media_records("eval")])
    logdir = HERE / "gpu-logs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    logdir.mkdir(parents=True, exist_ok=False)
    packer, active, events, started = Packer(jobs(), budget, infer_parallel), [], [], time.monotonic()

    def save(status):
        (logdir / "queue-state.json").write_text(json.dumps(dict(status=status, budget_gib=budget, plan=plan,
            elapsed_seconds=time.monotonic() - started, infer_gib=packer.infer_gib, events=events,
            pending=[j["name"] for j in packer.pending]), indent=2))

    def note(job, what, **extra):
        events.append(dict(job=job["name"], event=what, at_seconds=round(time.monotonic() - started), **extra))
        print(job["name"], what, extra or "", flush=True)
        save("running")

    try:
        while not packer.idle:
            if time.monotonic() - started > gpu_queue.QUEUE_SECONDS:
                packer.halted = True
                raise TimeoutError("22-hour queue budget exhausted")
            while (job := packer.admit(gpu_queue.available_memory())) is not None:
                log = logdir / (job["name"].replace(":", "-") + ".log")
                argv = ([sys.executable, str(QUEUE / "gpu_queue.py"), "--config", str(config), "--worker", job["family"],
                         "--seed", str(job["seed"])] if job["kind"] == "train" else
                        [sys.executable, str(Path(__file__).resolve()), "--config", str(config), "--infer-job",
                         job["family"], str(job["seed"]), job["condition"]])
                handle = log.open("x")
                process = subprocess.Popen(argv, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
                                           env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
                active.append((job, process, handle, log, time.monotonic()))
                note(job, "started", pid=process.pid, need_gib=packer.need(job))
                time.sleep(30)                             # let the new job claim memory before the next admission
            for item in list(active):
                job, process, handle, log, start = item
                code = process.poll()
                if code is None and time.monotonic() - start > job["limit"]:
                    os.killpg(process.pid, signal.SIGTERM)
                    code = "timeout"
                if code is None:
                    continue
                handle.close()
                active.remove(item)
                text = log.read_text(errors="replace")
                peaks = [float(line.split()[1]) for line in text.splitlines() if line.startswith("PEAK_GIB")]
                packer.finish(job, ok=code == 0, peak_gib=peaks[-1] if peaks else None)
                note(job, "completed" if code == 0 else "failed", exit=code, seconds=round(time.monotonic() - start),
                     peak_gib=peaks[-1] if peaks else None)
            time.sleep(5)
        if packer.halted:
            save("halted")
            raise RuntimeError(f"Queue halted after a failed job; see {logdir / 'queue-state.json'}")
        server.export(cfg)
        save("complete")
    finally:
        for job, process, handle, _, _ in active:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            handle.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--available-gib", type=float, default=56)
    parser.add_argument("--infer-parallel", type=int, default=3, choices=(1, 2, 3, 4))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--infer-job", nargs=3, metavar=("FAMILY", "SEED", "CONDITION"))
    args = parser.parse_args()
    if (args.infer_job or args.execute) and args.config is None:
        parser.error("--config is required for execution")
    if args.infer_job:
        infer_worker(args.config, args.infer_job[0], int(args.infer_job[1]), args.infer_job[2])
    elif args.execute:
        execute(args.config, args.infer_parallel)
    else:
        print(json.dumps(report(args.available_gib, args.infer_parallel), indent=2))
