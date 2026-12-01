import argparse
import json

import pytest

from scripts.cache import required_conditions
from scripts.experiment import STAGES, config, experiment_path, extract, shard


FOLDS = {
    "r1": {"train": ["b1"], "val": ["b2"], "cal": ["b3"], "test": ["a1", "a2"]},
    "r2": {"train": ["a1"], "val": ["a2"], "cal": ["b3"], "test": ["b1", "b2"]},
}
CFG = {"conditions": ["clean", "noise", "occlusion", "both"]}


def test_shard_parser_and_job_partition():
    assert shard("1/3") == (1, 3)
    for bad in ("3/3", "-1/2", "a/b", "1"):
        with pytest.raises(argparse.ArgumentTypeError):
            shard(bad)
    items = list(range(7))
    parts = [items[index::3] for index in range(3)]
    assert sorted(sum(parts, [])) == items and all(parts)


def test_each_recording_is_decoded_once_for_everything_any_fold_requests():
    needs = required_conditions(FOLDS, CFG)
    # Tested somewhere: all perturbations in configured order. Never tested: clean only.
    assert needs == {"a1": CFG["conditions"], "a2": CFG["conditions"], "b1": CFG["conditions"],
                     "b2": CFG["conditions"], "b3": ["clean"]}
    assert list(needs) == sorted(needs)


class _Loader:
    def __init__(self, broken=(), cached=()):
        self.broken, self.cached, self.extracted, self.calls = set(broken), set(cached), 0, []

    def __call__(self, recording, conditions):
        self.calls.append((recording, tuple(conditions)))
        if recording in self.broken:
            raise ValueError("unreadable media")
        self.extracted += recording not in self.cached


def test_extract_reports_failures_and_finishes_its_shard(capsys):
    needs = required_conditions(FOLDS, CFG)
    loader = _Loader(broken={"a2"}, cached={"b1"})
    assert extract(loader, needs, (0, 1)) == ["a2"]
    assert [rec for rec, _ in loader.calls] == list(needs)
    printed = capsys.readouterr()
    assert "[3/5] b1 cached" in printed.out and "[5/5] b3 extracted" in printed.out
    assert "unreadable media" in printed.err
    halves = [_Loader(), _Loader()]
    for index, half in enumerate(halves):
        assert extract(half, needs, (index, 2)) == []
    seen = [rec for half in halves for rec, _ in half.calls]
    assert sorted(seen) == list(needs) and len(set(seen)) == len(seen)


def _write(tmp_path, **changes):
    cfg = {"stage": "dev", "split_seed": 1, "seeds": [11], "step_frames": 2, "max_seconds": None,
           "noise_ids": ["n116"], "features": {}, "conditions": ["clean"],
           "models": [{"method": "fedavg", "head": "nig"}], "training": {}, "tracking": {}} | changes
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def test_stage_owns_its_noise_recordings_and_output_tree(tmp_path):
    assert config(_write(tmp_path))["stage"] == "dev"
    # Development stages may not touch the two evaluation noise recordings, and vice versa.
    for stage, noise in (("dev", "n121"), ("pilot", "n122"), ("formal", "n116"), ("final", "n116")):
        with pytest.raises(ValueError):
            config(_write(tmp_path, stage=stage, noise_ids=[noise]))
    paths = {stage: experiment_path(tmp_path, {"stage": stage}, {}) for stage in STAGES}
    assert {stage: path.parent.name for stage, path in paths.items()} == {
        "pilot": "pilot", "dev": "dev", "formal": "main"}
