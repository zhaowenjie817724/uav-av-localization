import pytest

import cn_queue
from cn_queue import Queue, ordered_jobs, parse_progress

HOUR = 3600.0
USE = {"C": 10.0, "N": 20.0}            # measured steady state per training job, GiB
TOTAL = 62.0


class Machine:
    """Fake clock, memory and launcher. Jobs last their estimated time unless a script says otherwise."""

    def __init__(self, fail=(), peak=7.0, train_hours=5.2, infer_seconds=800.0, leak=0.0):
        self.now, self.running, self.started, self.killed = 0.0, [], [], []
        self.fail, self.peak_gib, self.train, self.infer, self.leak = dict(fail), peak, train_hours * HOUR, infer_seconds, leak
        self.max_used, self.max_train, self.max_infer = 0.0, 0, 0

    def clock(self):
        return self.now

    def used(self):
        return self.leak + sum(USE[h["job"]["family"]] if h["job"]["kind"] == "train" else 7.0 for h in self.running)

    def available(self):
        return TOTAL - self.used()

    def start(self, job, attempt):
        outcome = self.fail.get((job["name"], attempt))            # (seconds until it ends, exit code)
        length, code = outcome or ((self.train if job["kind"] == "train" else self.infer), 0)
        handle = dict(job=job, end=self.now + length, code=code, attempt=attempt)
        self.running.append(handle)
        self.started.append((self.now, job["name"], attempt))
        self.max_used = max(self.max_used, self.used())
        self.max_train = max(self.max_train, sum(h["job"]["kind"] == "train" for h in self.running))
        self.max_infer = max(self.max_infer, sum(h["job"]["kind"] == "infer" for h in self.running))
        return handle

    def poll(self, handle):
        if handle in self.running and self.now >= handle["end"]:
            self.running.remove(handle)
            return handle["code"]
        return None if handle in self.running else handle["code"]

    def kill(self, handle):
        self.killed.append(handle["job"]["name"])
        handle["end"], handle["code"] = self.now, -15

    def peak(self, handle):
        return self.peak_gib if handle["job"]["kind"] == "infer" and handle["code"] == 0 else None


def drive(machine, jobs=None, deadline=None, budget=60.0, parallel=4, limit=40 * HOUR):
    notes = []
    queue = Queue(jobs if jobs is not None else ordered_jobs(), budget, parallel, clock=machine.clock,
                  available=machine.available, launcher=machine, deadline=deadline,
                  note=lambda text, notable=False: notes.append((machine.now, text, notable)))
    while not queue.finished and machine.now < limit:
        queue.step()
        machine.now += 5
    assert queue.finished, "the queue did not end"
    return queue, notes


def test_three_waves_c_first_then_inference():
    machine = Machine()
    queue, _ = drive(machine)
    assert len(queue.done) == 30 and not queue.given_up and not queue.late and not queue.dropped
    first = [name for at, name, _ in machine.started if at < 600]
    assert first == ["C_s0", "C_s1", "C_s2"]
    second = [name for at, name, _ in machine.started if 5 * HOUR < at < 6 * HOUR]
    assert second == ["N_s0", "N_s1"]
    train_end = max(at for at, name, _ in machine.started if ":" not in name) + machine.train
    assert min(at for at, name, _ in machine.started if ":" in name) >= train_end
    assert machine.max_train == 3 and machine.max_infer == 4
    assert machine.max_used <= TOTAL - 8                      # real use never eats the headroom
    assert 15.5 * HOUR < machine.now < 18.5 * HOUR


def test_first_inference_runs_alone_and_floor_keeps_the_assumption():
    machine = Machine(peak=2.0)                                # an implausibly small measurement
    queue, _ = drive(machine, jobs=[job for job in ordered_jobs() if job["kind"] == "infer"])
    starts = [at for at, _, _ in machine.started]
    assert starts[1] - starts[0] >= machine.infer             # the second waits for the first to finish
    assert queue.packer.infer_gib == pytest.approx(cn_queue.safe_queue.INFER_GIB)


def test_deadline_starts_only_what_can_finish():
    machine = Machine()
    queue, notes = drive(machine, deadline=6.5 * HOUR)
    assert {"C_s0", "C_s1", "C_s2"} <= set(queue.done)
    assert set(queue.late) >= {"N_s0", "N_s1", "N_s2"}
    assert all(not name.startswith("N_") for _, name, _ in machine.started)
    assert all(at + (machine.train if ":" not in name else machine.infer) <= 6.5 * HOUR for at, name, _ in machine.started)
    assert any("cannot finish before the session deadline" in text for _, text, _ in notes)
    assert sum(name.startswith("N_") for name in queue.dropped) == 12


def test_one_failure_is_retried_and_the_rest_goes_on():
    machine = Machine(fail={("C_s1", 1): (700.0, 1)})
    queue, notes = drive(machine)
    assert len(queue.done) == 30 and queue.attempts["C_s1"] == 2
    assert [name for _, name, attempt in machine.started if attempt == 2] == ["C_s1"]
    assert any("one more attempt" in text and notable for _, text, notable in notes)


def test_two_failures_give_up_one_model_only():
    machine = Machine(fail={("N_s2", 1): (900.0, 1), ("N_s2", 2): (900.0, 1)})
    queue, _ = drive(machine)
    assert queue.given_up == ["N_s2"] and len(queue.dropped) == 4 and len(queue.done) == 25
    assert all(tag != "N_s2" for tag in (name.split(":")[0] for name in queue.done))


def test_memory_guard_stops_the_newest_job_and_requeues_it_last():
    machine = Machine()
    queue = Queue(ordered_jobs()[:3], 60.0, 4, clock=machine.clock, available=machine.available, launcher=machine)
    while len(queue.active) < 3:
        queue.step()
        machine.now += 5
    machine.leak = 31.0                                        # something else takes the memory
    for _ in range(cn_queue.GUARD_CHECKS + 1):
        queue.step()
        machine.now += 5
    assert machine.killed == ["C_s2"] and "C_s2" not in queue.active
    assert [job["name"] for job in queue.packer.pending] == ["C_s2"]
    machine.leak = 0.0
    while not queue.finished:
        queue.step()
        machine.now += 5
    assert sorted(queue.done) == ["C_s0", "C_s1", "C_s2"] and queue.attempts["C_s2"] == 2


def test_stall_is_reported_instead_of_waiting_forever():
    machine = Machine(leak=50.0)                               # never enough memory for any job
    queue, notes = drive(machine, jobs=ordered_jobs()[:1], limit=2 * HOUR)
    assert queue.stalled and not machine.started
    assert any("stalled" in text for _, text, _ in notes)


def test_time_limit_kills_and_counts_as_failure():
    machine = Machine(fail={("C_s0", 1): (9 * HOUR, 0), ("C_s0", 2): (9 * HOUR, 0)})
    queue, _ = drive(machine, jobs=ordered_jobs()[:1])
    assert machine.killed == ["C_s0", "C_s0"] and queue.given_up == ["C_s0"]


def test_progress_is_read_from_the_last_tqdm_update():
    text = ("[Val initial setup]: 100%|##########| 2/2 [07:35<00:00, 201.80s/it]\n"
            "[Train]:   0%|          | 1/20000 [02:34<858:34:10, 154.55s/it, loss=0.0496]\r"
            "[Train]:  25%|##5       | 5000/20000 [1:09:26<3:28:20,  1.20it/s, loss=0.0101]\r")
    assert parse_progress(text, "Train") == (5000, 20000, 1.2)
    assert parse_progress("[Val]:  12%|#2        | 10/79 [00:30<03:27,  3.00s/it]", "Val") == (10, 79, pytest.approx(1 / 3))
    assert parse_progress("[Train]:   0%|          | 0/20000 [00:00<?, ?it/s]", "Train") is None


# ---- server-side helpers that do not need Linux, on a temporary tree

class FakeFrozen:
    def __init__(self, root):
        self.RETURNED = root / "returned"

    @staticmethod
    def sha256(path):
        import hashlib
        return hashlib.sha256(path.read_bytes()).hexdigest()


class FakeServer:
    def __init__(self, root, names):
        self.WORK, self._names = root / "server-work", names

    def media_records(self, stage):
        return {name: {} for name in self._names}


def make_tree(tmp_path, monkeypatch):
    names = ["mix001", "mix002", "mix003"]
    frozen, server = FakeFrozen(tmp_path), FakeServer(tmp_path, names)
    first = {"models/A_s0/1/params_1_0020000.pth": b"a", "server-evidence/logs/old.log": b"old"}
    for name, data in first.items():
        path = frozen.RETURNED / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (frozen.RETURNED / "SHA256SUMS").write_text(
        "".join(f"{frozen.sha256(frozen.RETURNED / name)}  {name}\n" for name in first), encoding="utf-8")
    (server.WORK / "logs").mkdir(parents=True)
    (server.WORK / "logs/old.log").write_bytes(b"old")
    monkeypatch.setattr(cn_queue.gpu_queue, "context", lambda config: (frozen, server, {}))
    monkeypatch.setattr(cn_queue, "HERE", tmp_path / "ops")
    (tmp_path / "ops/sessions/s1").mkdir(parents=True)
    (tmp_path / "ops/sessions/s1/events.log").write_text("event\n", encoding="utf-8")
    return frozen, server, names


def add_model(frozen, tag, names=(), conditions=(), stamp="9"):
    folder = frozen.RETURNED / "models" / tag / stamp
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"params_{stamp}_0020000.pth").write_bytes(tag.encode())
    for condition in conditions:
        out = folder / f"pred_E_{condition}_0020000_speech"
        out.mkdir()
        for name in names:
            (out / f"{name}.npy").write_bytes(f"{tag}{condition}{name}".encode())
    return folder


def test_remaining_skips_what_is_complete(tmp_path, monkeypatch):
    frozen, server, names = make_tree(tmp_path, monkeypatch)
    todo, complete = cn_queue.remaining(frozen, server)
    assert len(todo) == 30 and not complete and [job["name"] for job in todo[:6]] == ["C_s0", "C_s1", "C_s2", "N_s0", "N_s1", "N_s2"]
    add_model(frozen, "C_s0", names, ("clean", "noise"))
    add_model(frozen, "N_s1")
    todo, complete = cn_queue.remaining(frozen, server)
    assert sorted(complete) == ["C_s0", "C_s0:E_clean", "C_s0:E_noise", "N_s1"]
    assert len(todo) == 26 and "C_s0:E_both" in [job["name"] for job in todo]


def test_remaining_stops_on_partial_or_ambiguous_output(tmp_path, monkeypatch):
    frozen, server, names = make_tree(tmp_path, monkeypatch)
    folder = add_model(frozen, "C_s1", names[:2], ("clean",))
    with pytest.raises(FileExistsError, match="Incomplete inference output"):
        cn_queue.remaining(frozen, server)
    import shutil
    shutil.rmtree(folder / "pred_E_clean_0020000_speech")
    add_model(frozen, "C_s1", stamp="10")
    with pytest.raises(ValueError, match="Ambiguous final checkpoint"):
        cn_queue.remaining(frozen, server)


def test_pack_lists_only_new_files_and_keeps_the_first_manifest(tmp_path, monkeypatch):
    import tarfile
    frozen, server, names = make_tree(tmp_path, monkeypatch)
    before = (frozen.RETURNED / "SHA256SUMS").read_bytes()
    add_model(frozen, "C_s0", names, ("clean",))
    (server.WORK / "logs/train-C_s0-v3-x.log").write_bytes(b"new log")
    report = cn_queue.pack("config")
    folder = cn_queue.Path(report["folder"])
    listed = [line.split(maxsplit=1)[1] for line in (folder / "cn-additions.SHA256SUMS").read_text().splitlines()]
    assert sorted(listed) == sorted(
        ["returned/models/C_s0/9/params_9_0020000.pth", "returned/server-evidence/logs/train-C_s0-v3-x.log"]
        + [f"returned/models/C_s0/9/pred_E_clean_0020000_speech/{name}.npy" for name in names])
    with tarfile.open(folder / "cn-additions.tar") as archive:
        assert sorted(archive.getnames()) == sorted(listed)
    with tarfile.open(folder / "ops.tar") as archive:
        assert "20261128-ops/sessions/s1/events.log" in archive.getnames()
    assert report["files"] == len(listed) and report["first_return_changed"] == [] and report["first_return_listed"] == 2
    assert (frozen.RETURNED / "SHA256SUMS").read_bytes() == before
    assert set(report["sha256"]) == {"cn-additions.tar", "cn-additions.SHA256SUMS", "ops.tar"}
    (frozen.RETURNED / "models/A_s0/1/params_1_0020000.pth").write_bytes(b"tampered")
    import time
    time.sleep(1.1)                                            # pack folders are named to the second
    assert cn_queue.pack("config")["first_return_changed"] == ["models/A_s0/1/params_1_0020000.pth"]


def test_pack_output_is_accepted_by_integrate(tmp_path, monkeypatch):
    import integrate
    frozen, server, _ = make_tree(tmp_path, monkeypatch)
    names = ["mix001", "mix002"]
    for tag in integrate.TAGS:
        add_model(frozen, tag, names, integrate.CONDITIONS)
    report = cn_queue.pack("config")
    confirm = tmp_path / "workstation"
    (confirm / "returned").mkdir(parents=True)
    (confirm / "returned/SHA256SUMS").write_bytes((frozen.RETURNED / "SHA256SUMS").read_bytes())
    (confirm / "returned/eval-index.csv").write_text("recording,a,b\n" + "".join(f"{n},x,y\n" for n in names), encoding="utf-8")
    result = integrate.integrate(report["folder"], confirm)
    assert not result["incomplete"] and result["written"] == report["files"]


def test_a_job_that_cannot_be_started_does_not_block_the_queue():
    class Failing(Machine):
        def start(self, job, attempt):
            if job["name"] == "C_s1" and attempt == 1:
                raise OSError("no space left on device")
            if job["name"] == "N_s0":
                raise OSError("cannot fork")
            return super().start(job, attempt)

    machine = Failing()
    queue, notes = drive(machine)
    assert "C_s1" in queue.done and queue.attempts["C_s1"] == 2          # second attempt started and finished
    assert queue.given_up == ["N_s0"] and len(queue.dropped) == 4        # never started twice: given up, its inference dropped
    assert len(queue.done) == 25 and not queue.packer.running            # nothing is left behind as running
    assert sum("could not be started" in text for _, text, _ in notes) == 3
