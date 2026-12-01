"""Session runner for the six C/N trainings and their 24 evaluation inferences. Operations only.

Used unchanged from the frozen files:
  20261127-optimize/gpu_queue.py   training worker (argv, lists, seeds, 20,000 iterations, 6 h limit), memory figures
  20261127-local/safe_queue.py     admission rule (Packer) and the evaluation-inference worker
Added here, because safe_queue.execute lacks them and that file is pinned by the version-4 freeze:
  - jobs whose final checkpoint or complete prediction folder already exists are skipped, so a later
    session continues with what is missing;
  - an optional session deadline: nothing is started that cannot finish before the instance stops;
  - a failed job gets one more attempt; a job that fails twice is given up and the others go on;
  - input lists are written once by this process and only compared by the workers (two workers
    rewriting the same list at the same moment stopped two jobs on 2026-11-26);
  - a last-resort guard stops the newest job if available memory stays under 3 GiB;
  - the SHA256SUMS of the first return is left as it is (its hash is part of the version-3 freeze);
    the new files get their own manifest and archive.
Training order is C, C, C, then N, so the primary baseline is complete after the first wave.
No provisioning, instance shutdown, credential access or evaluation-label download.

  python -B cn_queue.py preflight --config CFG
  python -B cn_queue.py smoke --config CFG       3 iterations and one validation on 2 recordings, scratch output
  python -B cn_queue.py run --config CFG [--deadline 2026-11-29T07:00:00+08:00] [--infer-parallel 4]
  python -B cn_queue.py status [--brief]
  python -B cn_queue.py pack --config CFG
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
sys.path[:0] = [str(EXPERIMENTS / "20261127-optimize"), str(EXPERIMENTS / "20261127-local")]
import gpu_queue    # noqa: E402  frozen
import safe_queue   # noqa: E402  frozen

TRAIN_ESTIMATE = 5.4 * 3600     # 12 min of loading, 20,000 iterations at 1.15/s, four validations (rates of 2026-11-26)
INFER_ESTIMATE = 1500.0         # until one is measured; the 24 A/B jobs took 572-1,699 s on a loaded machine
END_MARGIN = 900.0              # manifest and archive of the new files
STAGGER = {"train": 60.0, "infer": 15.0}
ATTEMPTS = 2
GUARD_GIB, GUARD_CHECKS = 3.0, 3
INFER_FLOOR_GIB = safe_queue.INFER_GIB / 1.25   # a measured peak may miss helper processes: never below the assumption
STALL_SECONDS = 1800.0
SESSIONS = HERE / "sessions"


def ordered_jobs():
    """The 30 jobs of safe_queue, with the three C trainings before the three N trainings."""
    jobs = safe_queue.jobs()
    train = sorted((job for job in jobs if job["kind"] == "train"), key=lambda job: (job["family"] != "C", job["seed"]))
    return train + [job for job in jobs if job["kind"] == "infer"]


def tag_of(name):
    return name.partition(":")[0]


class Queue:
    """One session. Whatever touches the machine comes in through clock, available and launcher."""

    def __init__(self, pending, budget_gib, infer_parallel, *, clock, available, launcher, deadline=None, note=None):
        self.packer = safe_queue.Packer(pending, budget_gib, infer_parallel)
        self.clock, self.available, self.launcher, self.deadline = clock, available, launcher, deadline
        self.note = note or (lambda text, notable=False: None)
        self.active, self.attempts, self.durations = {}, Counter(), {"train": [], "infer": []}
        self.done, self.given_up, self.late, self.dropped, self.guarded = [], [], [], [], set()
        self.last_start, self.stagger, self.low, self.idle_since, self.stalled = float("-inf"), 0.0, 0, None, False

    @property
    def finished(self):
        return self.stalled or (not self.active and not self.packer.pending)

    @property
    def phase(self):
        left = [job["kind"] for job in self.packer.pending] + [run["job"]["kind"] for run in self.active.values()]
        return "train" if "train" in left else "infer" if "infer" in left else "end"

    def expected(self, job):
        seen = self.durations[job["kind"]]
        return 1.1 * max(seen) if seen else TRAIN_ESTIMATE if job["kind"] == "train" else INFER_ESTIMATE

    def fits(self, job, now):
        return self.deadline is None or now + self.expected(job) + END_MARGIN <= self.deadline

    def drop_inference_of(self, tag, reason):
        """A model that will not exist in this session has no inference to run."""
        for job in [job for job in self.packer.pending if job["kind"] == "infer" and tag_of(job["name"]) == tag]:
            self.packer.pending.remove(job)
            self.dropped.append(job["name"])
        self.note(f"{tag}: {reason}; its inference jobs are not run in this session", True)

    def step(self):
        now = self.clock()
        self._reap(now)
        self._guard()
        self._admit(now)
        if self.active or not self.packer.pending:
            self.idle_since = None
        elif self.idle_since is None:
            self.idle_since = now
        elif now - self.idle_since > STALL_SECONDS:
            self.stalled = True
            self.note("stalled: jobs are pending but none could be started for 30 minutes", True)

    def _reap(self, now):
        for name, run in list(self.active.items()):
            job = run["job"]
            code = self.launcher.poll(run["handle"])
            if code is None and now - run["started"] > job["limit"]:
                self.launcher.kill(run["handle"])
                code = "time limit"
            if code is None:
                continue
            del self.active[name]
            seconds = now - run["started"]
            peak = self.launcher.peak(run["handle"])
            # ok=True on purpose: one failure must not stop the admission of the other jobs.
            self.packer.finish(job, ok=True, peak_gib=max(peak or 0.0, INFER_FLOOR_GIB) if code == 0 else None)
            if code == 0:
                self.done.append(name)
                self.durations[job["kind"]].append(seconds)
                self.note(f"{name}: completed in {seconds / 3600:.2f} h" + (f", peak {peak:.1f} GiB" if peak else ""),
                          job["kind"] == "train")
            elif self.attempts[name] < ATTEMPTS:
                if name in self.guarded:
                    self.packer.pending.append(job)          # after the others: memory was short
                else:
                    self.packer.pending.insert(0, job)
                self.note(f"{name}: failed ({code}) after {seconds / 60:.0f} min; one more attempt", True)
            else:
                self.given_up.append(name)
                self.note(f"{name}: failed ({code}) after {seconds / 60:.0f} min; given up after {ATTEMPTS} attempts", True)
                if job["kind"] == "train":
                    self.drop_inference_of(name, "no final checkpoint")

    def _guard(self):
        self.low = self.low + 1 if self.available() < GUARD_GIB else 0
        if self.low >= GUARD_CHECKS and self.active:
            name, run = max(self.active.items(), key=lambda item: item[1]["started"])
            self.launcher.kill(run["handle"])
            self.guarded.add(name)
            self.low = 0
            self.note(f"memory guard: under {GUARD_GIB} GiB available, stopped the newest job {name}", True)

    def _admit(self, now):
        if now - self.last_start < self.stagger:
            return
        while True:
            job = self.packer.admit(self.available())
            if job is None:
                return
            name = job["name"]
            if not self.fits(job, now):
                self.packer.running.remove(job)
                self.late.append(name)
                self.note(f"{name}: not started, it cannot finish before the session deadline", True)
                if job["kind"] == "train":
                    self.drop_inference_of(name, "not trained in this session")
                continue
            self.attempts[name] += 1
            try:
                handle = self.launcher.start(job, self.attempts[name])
            except Exception as error:                      # not started: it must not stay in packer.running
                self.packer.running.remove(job)
                self.last_start, self.stagger = now, STAGGER[job["kind"]]
                if self.attempts[name] < ATTEMPTS:
                    self.packer.pending.append(job)
                    self.note(f"{name}: could not be started ({error!r}); one more attempt", True)
                else:
                    self.given_up.append(name)
                    self.note(f"{name}: could not be started ({error!r}); given up after {ATTEMPTS} attempts", True)
                    if job["kind"] == "train":
                        self.drop_inference_of(name, "no final checkpoint")
                return
            self.active[name] = dict(job=job, started=now, handle=handle)
            self.last_start, self.stagger = now, STAGGER[job["kind"]]
            self.note(f"{name}: started, attempt {self.attempts[name]}, declared {self.packer.need(job):.1f} GiB")
            return


# ---------------------------------------------------------------------------- machine side (Linux server)

def compare_only(server):
    """Stand-in for server.write_list inside a worker: same text, same checks, but the file is never rewritten."""
    def write_list(name, paths):
        target = server.WORK / "lists" / f"{name}.txt"
        if not paths or any(not Path(p).is_file() for p in paths):
            raise ValueError(f"Incomplete input list: {name}")
        if target.read_text() != "".join(str(Path(p).resolve()) + "\n" for p in paths):
            raise ValueError(f"List changed: {target}")
        return target
    return write_list


def worker(config, name):
    frozen, server, cfg = gpu_queue.context(config)
    server.write_list = compare_only(server)
    tag, _, key = name.partition(":")
    family, seed = tag[0], int(tag[3:])
    if key:
        safe_queue.infer_worker(config, family, seed, key[2:])
    else:
        gpu_queue.worker(config, family, seed)


def write_lists(frozen, server, cfg):
    """All lists the workers read, written by this single process with the frozen function."""
    records = server.media_records("development")
    if len(records) != 156:
        raise ValueError("Training requires 156 paired development recordings")
    target = server.WORK / "media/development"
    clean = [target / "clean/mic" / f"{rec}.wav" for rec in records]
    augmented = [target / "augmentation/mic" / f"{rec}.wav" for rec in records]
    monitor = [cfg["baseline_data"] / records[rec]["audio_member"] for rec in list(records)[:2]]
    made = {}
    for family, paths in (("C", clean), ("N", clean + augmented)):
        made[f"{family}_train"] = server.write_list(f"{family}_train", paths)
        made[f"{family}_monitor"] = server.write_list(f"{family}_monitor", monitor)
    for condition in safe_queue.CONDITIONS:
        made[f"E_{condition}"] = server.write_list(f"E_{condition}", [
            server.WORK / "media/eval" / condition / "mic" / f"{rec}.wav" for rec in server.media_records("eval")])
    return made, records, monitor


def final_checkpoints(frozen, tag):
    return list((frozen.RETURNED / "models" / tag).glob("*/params_*_0020000.pth"))


def prediction_folder(frozen, name):
    """Output folder of an inference job, or None while its model has no final checkpoint."""
    tag, _, key = name.partition(":")
    found = final_checkpoints(frozen, tag)
    return found[0].parent / f"pred_{key}_0020000_speech" if len(found) == 1 else None


def remaining(frozen, server):
    """Jobs still to run, and the names already complete. Partial inference folders stop the start."""
    names = set(server.media_records("eval"))
    todo, complete = [], []
    for job in ordered_jobs():
        found = final_checkpoints(frozen, tag_of(job["name"]))
        if len(found) > 1:
            raise ValueError(f"Ambiguous final checkpoint: {job['name']}")
        if job["kind"] == "train":
            finished = len(found) == 1
        else:
            folder = prediction_folder(frozen, job["name"])
            have = {p.stem for p in folder.glob("*.npy")} if folder and folder.exists() else None
            if have is not None and have != names:
                raise FileExistsError(f"Incomplete inference output, move it aside first: {folder}")
            finished = have == names
        (complete if finished else todo).append(job if not finished else job["name"])
    return todo, complete


def busy():
    return subprocess.run(["pgrep", "-f", "run_baseline.py|run_quick.py"], stdout=subprocess.DEVNULL).returncode == 0


class Launcher:
    def __init__(self, config, session, frozen, server):
        self.config, self.session, self.frozen, self.server = config, session, frozen, server

    def start(self, job, attempt):
        if job["kind"] == "infer" and attempt > 1:
            self.set_aside(job, attempt)
        log = self.session / f'{job["name"].replace(":", "-")}.attempt{attempt}.log'
        handle = log.open("x")
        process = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "worker", "--config",
                                    str(self.config), "--job", job["name"]], stdout=handle, stderr=subprocess.STDOUT,
                                   start_new_session=True,
                                   env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
        return dict(process=process, stream=handle, log=log, job=job)

    def set_aside(self, job, attempt):
        """A killed inference leaves a partial folder that the frozen worker refuses; keep it, out of the way."""
        folder = prediction_folder(self.frozen, job["name"])
        if folder is None:
            return
        target = self.session / "aborted" / f'{job["name"].replace(":", "-")}.attempt{attempt - 1}'
        for path in (folder, folder.with_name(folder.name[:-len("_speech")])):
            if path.exists():
                target.mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), str(target / path.name))

    def poll(self, handle):
        code = handle["process"].poll()
        if code is not None and not handle["stream"].closed:
            handle["stream"].close()
        return code

    def kill(self, handle):
        """SIGTERM, then SIGKILL, to the whole process group: the job itself may outlive its wrapper."""
        import signal
        process = handle["process"]
        if process.poll() is None:
            for sign, wait in ((signal.SIGTERM, 20), (signal.SIGKILL, 10)):
                try:
                    os.killpg(process.pid, sign)
                except ProcessLookupError:
                    break
                try:
                    process.wait(wait)
                except subprocess.TimeoutExpired:
                    pass
                time.sleep(2)
        if not handle["stream"].closed:
            handle["stream"].close()

    def peak(self, handle):
        try:
            lines = [line for line in handle["log"].read_text(errors="replace").splitlines() if line.startswith("PEAK_GIB")]
            return float(lines[-1].split()[1]) if lines else None
        except (OSError, ValueError, IndexError):
            return None

    def progress(self, job):
        """(done, total, per second) from the tqdm line of the stage log; None when it cannot be read."""
        try:
            tag, _, key = job["name"].partition(":")
            pattern = f"infer-{tag}-{key}-packed-*.log" if key else f"train-{tag}-v3-*.log"
            logs = sorted((self.server.WORK / "logs").glob(pattern), key=lambda p: p.stat().st_mtime)
            if not logs:
                return None
            with logs[-1].open("rb") as stream:
                stream.seek(max(0, logs[-1].stat().st_size - 6000))
                tail = stream.read().decode("utf-8", "replace")
            return parse_progress(tail, "Val" if key else "Train")
        except OSError:
            return None


def parse_progress(text, label):
    found = re.findall(r"\[" + label + r"\]:[^\r\n]*?\| *(\d+)/(\d+) \[[\d:]+<[\d:?]+, *([\d.]+)(s/it|it/s)", text)
    if not found:
        return None
    done, total, value, unit = found[-1]
    rate = float(value) if unit == "it/s" else 1 / float(value) if float(value) else 0.0
    return int(done), int(total), rate


def session_dir():
    path = SESSIONS / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path.mkdir(parents=True, exist_ok=False)
    return path


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def run(config, deadline, infer_parallel):
    if os.name != "posix":
        raise RuntimeError("Run on the existing Linux GPU server")
    frozen, server, cfg = gpu_queue.context(config)
    if busy():
        raise RuntimeError("Training or inference processes are already running; inspect before starting")
    write_lists(frozen, server, cfg)
    todo, complete = remaining(frozen, server)
    session = session_dir()
    notable, started = [], time.time()

    def note(text, important=False):
        line = f"{utc()} {text}"
        with (session / "events.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print(line, flush=True)
        if important:
            notable.append(line)

    budget = gpu_queue.available_memory()
    queue = Queue(todo, budget, infer_parallel, clock=time.time, available=gpu_queue.available_memory,
                  launcher=Launcher(config, session, frozen, server), deadline=deadline, note=note)
    note(f"session start: {len(todo)} jobs to run, {len(complete)} already complete, {budget:.1f} GiB available, "
         f"deadline {'none' if deadline is None else datetime.fromtimestamp(deadline, timezone.utc).isoformat()}")

    def status(state):
        running = []
        for name, item in queue.active.items():
            found = queue.launcher.progress(item["job"])
            row = dict(name=name, attempt=queue.attempts[name], minutes=round((time.time() - item["started"]) / 60, 1))
            if found:
                done, total, rate = found
                row.update(done=done, total=total, per_second=round(rate, 3),
                           eta_minutes=round((total - done) / rate / 60, 1) if rate else None)
            running.append(row)
        write_json(session / "status.json", dict(
            state=state, phase=queue.phase, updated_utc=utc(), updated=time.time(), runner_pid=os.getpid(),
            started_utc=datetime.fromtimestamp(started, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            available_gib=round(gpu_queue.available_memory(), 1), budget_gib=round(budget, 1),
            infer_gib=queue.packer.infer_gib, running=running, pending=[job["name"] for job in queue.packer.pending],
            done=queue.done, complete_before=complete, given_up=queue.given_up, late=queue.late,
            dropped=queue.dropped, notable=notable))

    phase, beat, faults = queue.phase, 0.0, set()
    while not queue.finished:
        try:
            queue.step()
        except Exception as error:                          # running jobs are never stopped because of a fault here
            if repr(error) not in faults:
                faults.add(repr(error))
                note(f"queue step fault, continuing: {error!r}", True)
        if queue.phase != phase:
            phase = queue.phase
            note(f"phase: {phase}", True)
        if time.time() - beat >= 60:
            beat = time.time()
            try:
                status("running")
            except Exception as error:                      # reporting must never stop the queue
                print(f"{utc()} status not written: {error!r}", flush=True)
        time.sleep(5)
    def final_status(state):                               # a reporting fault must not skip packing or the exit code
        try:
            status(state)
        except Exception as error:
            print(f"{utc()} status not written: {error!r}", flush=True)

    final_status("packing")
    packed = True
    try:
        report = pack(config)
        note(f"packed {report['files']} new files into {report['folder']}", True)
    except Exception as error:
        packed = False
        note(f"packing failed: {error!r}", True)
    unfinished = queue.given_up + queue.late + queue.dropped + [job["name"] for job in queue.packer.pending]
    note("session end: " + ("all jobs complete" if not unfinished else f"{len(unfinished)} jobs not complete")
         + ("" if packed else "; NOT packed"), True)
    final_status("complete" if not unfinished and packed else "incomplete")
    if unfinished or not packed:
        raise SystemExit(1)


def pack(config):
    """Manifest and archive of every returned file that the first return's SHA256SUMS does not list."""
    import tarfile
    frozen, server, cfg = gpu_queue.context(config)
    root = frozen.RETURNED
    shutil.copytree(server.WORK / "logs", root / "server-evidence/logs", dirs_exist_ok=True)
    listed = dict(reversed(line.split(maxsplit=1)) for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines())
    changed = sorted(name for name, digest in listed.items()
                     if not (root / name).is_file() or frozen.sha256(root / name) != digest)
    new = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS"
                 and p.relative_to(root).as_posix() not in listed)
    folder = HERE / "pull" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder.mkdir(parents=True, exist_ok=False)
    lines = [f"{frozen.sha256(p)}  returned/{p.relative_to(root).as_posix()}\n" for p in new]
    (folder / "cn-additions.SHA256SUMS").write_text("".join(lines), encoding="utf-8")
    with tarfile.open(folder / "cn-additions.tar", "x") as archive:
        for path in new:
            archive.add(path, arcname="returned/" + path.relative_to(root).as_posix(), recursive=False)
    with tarfile.open(folder / "ops.tar", "x") as archive:
        for path in sorted(p for p in HERE.rglob("*") if p.is_file() and "pull" not in p.relative_to(HERE).parts
                           and "__pycache__" not in p.parts):
            archive.add(path, arcname="20261128-ops/" + path.relative_to(HERE).as_posix(), recursive=False)
    report = dict(folder=str(folder), files=len(new), first_return_listed=len(listed), first_return_changed=changed,
                  sizes={p.name: p.stat().st_size for p in folder.iterdir()},
                  sha256={p.name: frozen.sha256(p) for p in folder.iterdir()})
    write_json(folder / "report.json", report)
    return report


def preflight(config):
    frozen, server, cfg = gpu_queue.context(config)
    made, records, monitor = write_lists(frozen, server, cfg)
    problems = []
    target = server.WORK / "media/development"
    for rec in records:                                   # the loader derives these two paths from the wav path
        for kind in ("clean", "augmentation"):
            for sub, ext in (("video_360x180", "mp4"), ("metadata", "csv")):
                if not (target / kind / sub / f"{rec}.{ext}").is_file():
                    problems.append(f"missing {kind}/{sub}/{rec}.{ext}")
    for wav in monitor:
        for old, new, ext in (("mic", "video_360x180", ".mp4"), ("mic", "metadata", ".csv")):
            if not Path(str(wav).replace(old, new).replace(".wav", ext)).is_file():
                problems.append(f"missing monitor file for {wav.name}: {new}")
    for condition in safe_queue.CONDITIONS:
        for rec in server.media_records("eval"):
            if not (server.WORK / "media/eval" / condition / "video_360x180" / f"{rec}.mp4").is_file():
                problems.append(f"missing eval/{condition}/video_360x180/{rec}.mp4")
    todo, complete = remaining(frozen, server)
    probe = subprocess.run([str(cfg["python_avseld"]), "-c",
                            "import torch, mmdet; print(torch.__version__, mmdet.__version__, torch.cuda.is_available(), "
                            "torch.cuda.get_device_name(0), round(torch.cuda.mem_get_info()[0] / 2**30, 1))"],
                           capture_output=True, text=True, timeout=300)
    if probe.returncode or " True " not in probe.stdout:
        problems.append("baseline environment or CUDA unavailable: " + (probe.stdout + probe.stderr)[-400:])
    free_disk = shutil.disk_usage(server.WORK).free / 2 ** 30
    if free_disk < 10:
        problems.append(f"only {free_disk:.1f} GiB of disk free")
    if busy():
        problems.append("training or inference processes are already running")
    available = gpu_queue.available_memory()
    partial = sorted(str(p.relative_to(frozen.RETURNED)) for p in (frozen.RETURNED / "models").glob("[CN]_s*/*"))
    plan = safe_queue.report(available, 4)
    print(json.dumps(dict(
        problems=problems[:20], problem_count=len(problems), to_run=[job["name"] for job in todo], complete=complete,
        existing_c_n_folders=partial, available_gib=round(available, 1), free_disk_gib=round(free_disk, 1),
        baseline_environment=probe.stdout.strip(), lists={name: str(path) for name, path in made.items()},
        plan_hours=dict(training=plan["training_hours"], inference=plan["inference_hours"], total=plan["total_hours"]),
        evaluation_labels_present=False), indent=2))
    if problems:
        raise SystemExit(1)


def smoke(config):
    """End-to-end check of one save-and-validate step: 3 iterations on 2 recordings, output in a scratch folder."""
    frozen, server, cfg = gpu_queue.context(config)
    made, _, _ = write_lists(frozen, server, cfg)
    scratch = HERE / "smoke" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    scratch.mkdir(parents=True, exist_ok=False)
    listing = scratch / "two_recordings.txt"
    listing.write_text("".join(made["C_train"].read_text().splitlines(keepends=True)[:2]), encoding="utf-8")
    start = time.monotonic()
    with (scratch / "smoke.log").open("x") as stream:
        result = subprocess.run([str(cfg["python_avseld"]), "run_baseline.py", "-train", "-val", "-m", str(scratch / "model"),
                                 "-rs", "0", "-twt", str(listing), "-valwt", str(made["C_monitor"]),
                                 "-b", "16", "-s", "3", "-i", "3"], cwd=server.WORK / "avseld", stdout=stream,
                                stderr=subprocess.STDOUT, timeout=1800,
                                env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                                     "PYTHONUNBUFFERED": "1", "OPENCV_FFMPEG_THREADS": "1"})
    saved = list((scratch / "model").glob("*/params_*_0000003.pth"))
    text = (scratch / "smoke.log").read_text(errors="replace")
    ok = result.returncode == 0 and len(saved) == 1 and "[Val]" in text
    print(json.dumps(dict(ok=ok, returncode=result.returncode, seconds=round(time.monotonic() - start),
                          checkpoint=[str(p) for p in saved], validated="[Val]" in text, log=str(scratch / "smoke.log")), indent=2))
    if not ok:
        print(text[-3000:])
        raise SystemExit(1)


def show_status(brief):
    sessions = sorted(p for p in SESSIONS.glob("*") if (p / "status.json").is_file()) if SESSIONS.is_dir() else []
    if not sessions:
        print("NOTABLE=0 PHASE=none AGE=0 RUNNER=none STATE=none")
        return
    data = json.loads((sessions[-1] / "status.json").read_text(encoding="utf-8"))
    try:
        os.kill(data["runner_pid"], 0)
        alive = "alive"
    except OSError:
        alive = "dead"
    print(f'NOTABLE={len(data["notable"])} PHASE={data["phase"]} AGE={round(time.time() - data["updated"])} '
          f'RUNNER={alive} STATE={data["state"]}')
    for row in data["running"]:
        extra = (f'{row["done"]}/{row["total"]} at {row["per_second"]}/s, about {row["eta_minutes"]} min left'
                 if "done" in row else "starting")
        print(f'  running {row["name"]} (attempt {row["attempt"]}, {row["minutes"]} min): {extra}')
    print(f'  done {len(data["done"])}: {" ".join(data["done"])}')
    print(f'  pending {len(data["pending"])} | given up {data["given_up"]} | late {data["late"]} | dropped {len(data["dropped"])}'
          f' | available {data["available_gib"]} GiB | session {sessions[-1].name}')
    if not brief:
        for line in data["notable"]:
            print("  !", line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("preflight", "smoke", "run", "worker", "status", "pack"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--job")
    parser.add_argument("--deadline", type=datetime.fromisoformat, help="ISO time with offset; nothing is started that would end later")
    parser.add_argument("--infer-parallel", type=int, default=4, choices=(1, 2, 3, 4))
    parser.add_argument("--brief", action="store_true")
    args = parser.parse_args()
    if args.command != "status" and args.config is None:
        parser.error("--config is required")
    if args.deadline is not None and args.deadline.tzinfo is None:
        parser.error("--deadline needs a UTC offset, for example 2026-11-29T07:00:00+08:00")
    if args.command == "worker": worker(args.config, args.job)
    elif args.command == "run": run(args.config, args.deadline.timestamp() if args.deadline else None, args.infer_parallel)
    elif args.command == "preflight": preflight(args.config)
    elif args.command == "smoke": smoke(args.config)
    elif args.command == "pack": print(json.dumps(pack(args.config), indent=2))
    else: show_status(args.brief)
