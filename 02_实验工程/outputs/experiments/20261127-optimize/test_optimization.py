import math
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest
import optimization as opt
from whitening import WhitenedScan


def test_softmax_limits_missing_and_permutation():
    c = np.array([[0., 1., np.nan], [np.nan, np.nan, np.nan], [-1., 2., 0.]])
    s = np.array([[3., 2., 1.], [np.nan, 0., 2.], [np.nan, np.nan, np.nan]])
    np.testing.assert_allclose(opt.soft_visual(c, s, np.inf), opt.methods.visual(c))
    np.testing.assert_allclose(opt.soft_visual(c[:1], s[:1], 1e-6), opt.methods.visual(c[:1, :1]))
    np.testing.assert_allclose(opt.soft_visual(c[2:], s[2:], .05), opt.methods.visual(c[2:]))
    np.testing.assert_allclose(opt.soft_visual(c, s, .05), opt.soft_visual(c[:, ::-1], s[:, ::-1], .05))
    assert np.isfinite(opt.soft_visual(c, s, .05)).all()
    with pytest.raises(ValueError): opt.soft_visual(c, s, 0)


def test_posterior_preserves_frozen_estimate_and_causality():
    rng = np.random.default_rng(26)
    frame = np.cumsum(rng.choice([2, 4, 6], 80))
    audio = rng.uniform(-np.pi, np.pi, 80)
    audio[[0, 1, 10]] = np.nan
    density = opt.methods.acoustic(audio)
    point, posterior = opt.posterior_filter(frame, audio, density)
    np.testing.assert_array_equal(point, opt.methods.estimate(frame, audio, density, opt.methods.RESET_RATE))
    short, short_p = opt.posterior_filter(frame[:40], audio[:40], density[:40])
    np.testing.assert_array_equal(point[:40], short)
    np.testing.assert_array_equal(posterior[:40], short_p)
    np.testing.assert_allclose(posterior[2:].sum(axis=1), 1)
    assert np.isnan(posterior[:2]).all()
    with pytest.raises(ValueError): opt.posterior_filter(frame[::-1], audio, density)


def test_circular_arc_includes_grid_cells_and_seam():
    posterior = np.zeros((1, 120))
    posterior[0, [0, 119]] = .5
    radius = opt.credible_radius(np.array([-np.pi]), posterior, (.5, .9))
    np.testing.assert_allclose(np.rad2deg(radius), [[1.5, 4.5]])
    assert abs(opt.difference(np.deg2rad(179), -np.pi)) <= radius[0, 1]
    uniform = opt.credible_radius(np.array([0.]), np.ones((1, 120)) / 120)
    assert np.all(np.diff(uniform[0]) >= 0)
    assert uniform[0, -1] <= np.pi


def test_conformal_rank_does_not_treat_frames_as_rooms():
    assert math.isinf(opt.room_conformal_quantile([1., 2., 3.], .9))
    assert opt.room_conformal_quantile([1., 2., 3.], .5) == 2
    assert opt.room_conformal_quantile(np.arange(1., 10.), .9) == 9
    assert opt.weighted_quantile([1., 9., 10.], [.8, .1, .1], .5) == 1


def test_whitening_steering_sign_and_scaling():
    from scripts.features import _plane_waves
    rng = np.random.default_rng(48)
    source = rng.normal(0, .1, (1, 48000)).astype(np.float32)
    wave = _plane_waves(source, np.deg2rad([52]), 0., 24000)
    plain = WhitenedScan(None)
    angle, _ = plain.estimate(wave[:4800])
    assert abs(np.rad2deg(opt.difference(angle, np.deg2rad(52)))) <= 4
    noise = rng.normal(0, .03, (48000, 4))
    a, b = WhitenedScan(noise), WhitenedScan(noise * 7)
    aa, _ = a.estimate(wave[:4800])
    bb, _ = b.estimate(wave[:4800])
    assert abs(np.rad2deg(opt.difference(aa, np.deg2rad(52)))) <= 4
    assert aa == bb
    with pytest.raises(ValueError): WhitenedScan(np.zeros((48000, 4)))


def test_hash_guard_detects_changed_file(tmp_path, monkeypatch):
    monkeypatch.setattr(opt, "HERE", tmp_path)
    source = tmp_path / "method.py"
    source.write_text("before")
    opt.write_json(tmp_path / "freeze.json", {"files": {"method.py": opt.frozen.sha256(source)}})
    opt.verify()
    source.write_text("after")
    with pytest.raises(ValueError, match="Changed after"):
        opt.verify()


def test_temperature_objective_excludes_duplicate_noise_condition():
    import pandas as pd
    rows = []
    for room in opt.DEV_ROOMS:
        for temperature in opt.TEMPERATURES:
            for setting in ("clean", "noise", "snr+15"):
                rows.append(dict(room=room, estimator=f"weighted_T{temperature}", setting=setting,
                    mae_deg=(10 if temperature == .02 else 11) if setting != "snr+15" else (0 if temperature == .05 else 100)))
    chosen, _ = opt.select_temperature(pd.DataFrame(rows))
    assert chosen == .02


def test_complete_confirmation_scoring_and_single_use(tmp_path, monkeypatch):
    """Synthetic fixtures exercise time alignment, all C/N seeds, room units and the one-shot guard."""
    import pandas as pd
    monkeypatch.setattr(opt, "HERE", tmp_path)
    records = {f"mock{i}": {"recording": f"mock{i}"} for i in range(7)}
    monkeypatch.setattr(opt.frozen, "recordings", lambda stage: records)
    monkeypatch.setattr(opt.frozen, "rooms", lambda stage: {rec: f"room{i}" for i, rec in enumerate(records)})
    monkeypatch.setattr(opt.frozen, "labels", lambda stage, row: ({f: (0, 0.) for f in (1, 3, 5)}, set()))
    opt.write_json(tmp_path / "freeze.json", {"files": {}})
    manifests = {"eval": {"files": {}}, "eval-models": {"files": {}}}
    for directory in manifests:
        (tmp_path / directory).mkdir()
    for rec in records:
        initial, extra = {}, {}
        for condition in opt.frozen.CONDITIONS:
            p = condition + "/"
            initial[p + "frame"] = extra[p + "frame"] = np.array([1, 3, 5])
            initial.update({p + name: np.full(3, value) for name, value in
                {"weighted": .1, "grid_multi": .2, "grid_top1": .3, "grid_audio": .4}.items()})
            for kind in ("raw", "empirical"):
                initial[p + "radius_" + kind] = np.tile([.15, .2, .3, .4], (3, 1))
            for family in ("C", "N"):
                for seed in (0, 1, 2):
                    for name, value in {"baseline": .4, "weighted": .1, "stack_multi": .2}.items():
                        extra[p + f"{family}_s{seed}/" + name] = np.full(3, value + seed * .01)
        for folder, values in (("eval", initial), ("eval-models", extra)):
            path = tmp_path / folder / f"{rec}.npz"
            np.savez_compressed(path, **values)
            manifests[folder]["files"][path.name] = opt.frozen.sha256(path)
    opt.write_json(tmp_path / "eval/tracks.json", manifests["eval"])
    manifests["eval-models"]["base_manifest_sha256"] = opt.frozen.sha256(tmp_path / "eval/tracks.json")
    opt.write_json(tmp_path / "eval-models/tracks.json", manifests["eval-models"])
    evidence = tmp_path / "unavailable.txt"
    evidence.write_text("synthetic test fixture only")
    opt.write_json(tmp_path / "eval/strong-model-status.json", {"status": "unavailable_with_evidence", "reason": "fixture",
        "evidence": [{"file": evidence.name, "sha256": opt.frozen.sha256(evidence)}]})
    opt.ready_for_labels()
    opt.score_stage("eval")
    effects = pd.read_csv(tmp_path / "eval/effects.csv")
    primary = effects[effects.status == "confirmatory"]
    assert len(primary) == 5
    assert (primary.rooms == 7).all() and (primary.recordings == 7).all()
    assert (primary.p == 2 / 128).all()
    with pytest.raises(RuntimeError, match="already started"):
        opt.score_stage("eval")
    # Changing even one model array's file invalidates readiness.
    model = tmp_path / "eval-models/mock0.npz"
    model.write_bytes(model.read_bytes() + b"modified")
    with pytest.raises(ValueError, match="hash mismatch"):
        opt.ready_for_labels()
