import csv
import gzip
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.learning import ResidualHead, predict
from scripts.evaluation import evaluate_recording
from scripts.run_job import _TRAJECTORY_COLUMNS, _trajectory_rows, run_job


def _data(recording, condition, n=8):
    seed = sum(ord(c) for c in recording)
    rng = np.random.default_rng(seed)
    frame = np.arange(n, dtype=np.int64)
    geom = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    target = geom + 0.02 * rng.normal(size=n).astype(np.float32)
    target = (target + np.pi) % (2 * np.pi) - np.pi
    x = rng.normal(size=(n, 3)).astype(np.float32)
    audio = geom + 0.03 * rng.normal(size=n)
    return {
        "x": x, "frame": frame, "audio": audio.astype(np.float64),
        "geom": geom.astype(np.float64), "target": target.astype(np.float64),
    }


def test_acoustic_control_is_serialized_without_fitting():
    data = _data("example", "clean", n=3)
    data["audio"][0] = np.nan
    ones = np.ones(3)
    prediction = dict(mu=data["geom"], variance=ones, scale2=ones, df=np.full(3, np.inf))
    tracks, metrics = evaluate_recording(data, prediction, scale=1, settings={})
    identity = ("pilot", 11, "fedavg", "nig", "global", "room", "example", "clean")
    rows = [dict(zip(_TRAJECTORY_COLUMNS, row, strict=True)) for row in _trajectory_rows(tracks, identity)]
    assert np.isnan(rows[0]["audio_kf"]) and rows[0]["paired"] and not rows[0]["paired_audio_kf"]
    assert rows[1]["paired_audio_kf"] and rows[1]["audio_kf_used_audio"]
    acoustic = next(row for row in metrics if row["variant"] == "audio_kf")
    assert acoustic["n_paired_audio_kf"] == 2
    assert acoustic["paired_delta_vs_audio_kf_deg"] == 0


def test_run_job_defers_test_and_writes_artifacts(tmp_path: Path):
    records = {
        rec: {"room": room}
        for room, recs in {"room1": ["a", "b", "c"], "room2": ["d", "e", "f"], "room3": ["g"]}.items()
        for rec in recs
    }
    fold = {"train": ["a", "d"], "val": ["b", "e"], "cal": ["c", "f"], "test": ["g"]}
    calls = []

    def load_record(recording, conditions):
        calls.append((recording, tuple(conditions)))
        result = {condition: _data(recording, condition) for condition in conditions}
        for item in result.values():
            # Two stored proposals per frame: one on the accepted bearing, one far away.
            item["cand_geom"] = np.stack([item["geom"], item["geom"] + 2.0], axis=1)
            item["cand_geom"][0] = np.nan
            item["concurrent_event"] = np.arange(8) < 3
            item["feature_key"] = "abc123"
        return result

    result = run_job(
        tmp_path,
        cfg={
            "stage": "formal", "models": [{"method": "fedavg", "head": "gaussian"}],
            "training": {"rounds": 1, "local_epochs": 1, "batch_size": 8, "hidden": 4, "lr": 0.001},
            "tracking": {}, "scales": [0.5, 1.0], "conditions": ["clean", "noise"],
        },
        fold=fold, records=records, load_record=load_record, seed=7, device="cpu",
    )
    assert calls[:-1] == [(r, ("clean",)) for r in ("a", "d", "b", "e", "c", "f")]
    assert calls[-1] == ("g", ("clean", "noise"))
    assert result["summary"]["loaded_test_after_model_selection"]
    for name in ("history.csv", "calibration.csv", "metrics.csv", "sample_counts.csv", "costs.csv", "summary.json"):
        assert (tmp_path / name).is_file()
    assert (tmp_path / "checkpoints" / "fedavg_gaussian_global.pt").is_file()
    with gzip.open(tmp_path / "predictions.csv.gz", "rt", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows and {row["condition"] for row in rows} == {"clean", "noise"}
    assert all(row["recording"] == "g" for row in rows)
    assert all(row["method"] == "fedavg" and row["head"] == "gaussian" for row in rows)
    with (tmp_path / "metrics.csv").open(newline="") as stream:
        metrics = list(csv.DictReader(stream))
    assert metrics and {row["condition"] for row in metrics} == {"clean", "noise"}
    assert all(row["stage"] == "formal" and row["seed"] == "7" for row in metrics)
    clean = [row for row in rows if row['condition'] == 'clean']
    # Label-derived strata travel with every prediction row and into the scores.
    assert [row['concurrent_event'] for row in clean[:8]] == ['1'] * 3 + ['0'] * 5
    assert {row['target_masked'] for row in rows} == {'0'}
    with (tmp_path / "sample_counts.csv").open(newline="") as stream:
        counted = list(csv.DictReader(stream))
    assert all(row['feature_key'] == 'abc123' and float(row['hit_tolerance_deg']) == 15 for row in counted)
    assert all((row['n_target_audio_hit'], row['n_target_selected_hit'], row['n_target_candidate_hit'])
               == ('8', '8', '7') for row in counted)
    truth = np.array([float(r['target']) for r in clean])
    trajectory = np.array([float(r['calibrated']) for r in clean])
    recomputed = np.degrees(np.abs((trajectory - truth + np.pi) % (2*np.pi) - np.pi)).mean()
    metric = next(r for r in metrics if r['condition'] == 'clean' and r['variant'] == 'calibrated')
    assert float(metric['mae_deg']) == pytest.approx(recomputed)
    quiet = np.degrees(np.abs((trajectory - truth + np.pi) % (2*np.pi) - np.pi))[3:]
    assert int(metric['n_speech_only']) == 5 and float(metric['mae_speech_only_deg']) == pytest.approx(quiet.mean())
    ckpt = torch.load(tmp_path / result['summary']['checkpoint_paths'][0], weights_only=True)
    restored = ResidualHead(ckpt['input_dim'], ckpt['head'], ckpt['hidden'])
    restored.load_state_dict(ckpt['state_dict'])
    np.testing.assert_allclose(predict(restored, _data('g', 'clean'))['mu'],
                               [float(row['vision']) for row in clean])


def test_local_calibration_uses_only_owner_room(tmp_path: Path):
    records = {rec: {"room": room} for room, rec in
               [("room1", "a"), ("room1", "b"), ("room1", "c"),
                ("room2", "d"), ("room2", "e"), ("room2", "f"), ("room3", "g")]}
    fold = {"train": ["a", "d"], "val": ["b", "e"], "cal": ["c", "f"], "test": ["g"]}
    def load_record(recording, conditions):
        return {condition: _data(recording, condition, n=6) for condition in conditions}

    result = run_job(
        tmp_path,
        cfg={"stage": "pilot", "models": [{"method": "local", "head": "nig"}],
             "training": {"rounds": 1, "hidden": 3, "batch_size": 4},
             "tracking": {}, "conditions": ["clean"]},
        fold=fold, records=records, load_record=load_record, seed=4, device="cpu",
    )
    owners = {row["owner"] for row in result["calibration"]}
    assert owners == {"room1", "room2"}
    for owner in owners:
        rooms = {row["room"] for row in result["calibration"] if row["owner"] == owner}
        assert rooms == {owner}
    assert len(list((tmp_path / "checkpoints").glob("local_nig_*.pt"))) == 2


def test_loader_shape_error_is_actionable(tmp_path: Path):
    records = {rec: {"room": room} for room, rec in
               [("r1", "a"), ("r1", "b"), ("r1", "c"), ("r2", "d")]}
    fold = {"train": ["a"], "val": ["b"], "cal": ["c"], "test": ["d"]}
    def bad_loader(recording, conditions):
        value = _data(recording, conditions[0])
        del value["target"]
        return {conditions[0]: value}
    try:
        run_job(tmp_path, cfg={"stage": "pilot", "models": [{"method": "fedavg", "head": "gaussian"}],
                               "training": {}}, fold=fold, records=records,
                load_record=bad_loader, seed=1, device="cpu")
    except ValueError as exc:
        assert "missing fields" in str(exc)
    else:
        raise AssertionError("expected loader shape error")


def test_empty_client_removed_from_all_models_and_empty_tests_retained(tmp_path):
    roles = ("train", "val", "cal")
    fold = {role: [role + r for r in ("1", "2", "3")] for role in roles}
    fold['test'] = ['blind', 'silent']
    records = {rec: {'room': 'r' + (rec[-1] if role != 'test' else '4')} for role in fold for rec in fold[role]}
    def loader(rec, conditions):
        if rec in fold['test']:
            assert (tmp_path / 'calibration.csv').exists()
            assert len(list((tmp_path / 'checkpoints').glob('*.pt'))) == 3
        result = {}
        for condition in conditions:
            data = _data(rec, condition)
            if rec in {'cal3', 'blind'}:
                data['geom'][:] = np.nan
            if rec == 'silent':
                data['target'][:] = np.nan
            result[condition] = data
        return result
    result = run_job(tmp_path, cfg={'stage': 'formal', 'models': [{'method': 'local', 'head': 'nig'},
                              {'method': 'fedavg', 'head': 'gaussian'}], 'training': {'rounds': 1}},
                     fold=fold, records=records, load_record=loader, seed=1, device='cpu')
    assert result['summary']['active_clients'] == ['r1', 'r2']
    assert result['summary']['excluded_clients'] == {'r3': 'zero supervised pairs in cal'}
    rows = result['metrics']
    assert any(r['recording']=='blind' and r['variant']=='vision' and r['no_output_rate']==1 for r in rows)
    assert any(r['recording']=='blind' and r['variant']=='audio' and r['n_scored']==8 for r in rows)
    assert all(r['n_target']==0 for r in rows if r['recording']=='silent')


def test_insufficient_clients_write_counts_before_first_test_load(tmp_path):
    fold = {'train':['a','d'], 'val':['b','e'], 'cal':['c','f'], 'test':['g']}
    records = {rec: {'room': 'r1' if rec in 'abc' else 'r2' if rec in 'def' else 'r3'} for rec in 'abcdefg'}
    def loader(rec, conditions):
        assert rec != 'g'
        data = _data(rec, 'clean')
        if rec=='e':
            data['geom'][:] = np.nan
        return {'clean': data}
    with pytest.raises(ValueError, match='at least two clients'):
        run_job(tmp_path, cfg={'stage':'pilot','models':[{'method':'fedavg','head':'nig'}], 'training':{}},
                fold=fold, records=records, load_record=loader, seed=1, device='cpu')
    with (tmp_path/'sample_counts.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert all(row['participating_client']=='False' for row in rows if row['room']=='r2')
    assert all(row['exclusion_reason']=='zero supervised pairs in val' for row in rows if row['room']=='r2')
