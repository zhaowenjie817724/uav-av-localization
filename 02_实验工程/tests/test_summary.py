import csv
import json
import math

import numpy as np
import pytest

from scripts.summary import RESAMPLES, RNG_SEED, summarize


def _row(room, rec, seed, owner, value, *, method="local", variant="calibrated", condition="clean"):
    n = 7 if math.isfinite(value) else 0
    return dict(stage="pilot", room=room, recording=rec, seed=seed, owner=owner, method=method,
                head="nig", variant=variant, condition=condition, n_target=17, n_scored=n, n_paired=n,
                mae_deg=value, paired_mae_deg=value, no_output_rate=1 - n / 17)


def _attempt(root, name, rows):
    path = root / name
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"stage": "pilot"}), encoding="utf-8")
    with (path / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    return path


def _table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_owner_then_seed_then_recording_weight_and_missing_outputs(tmp_path):
    jobs = []
    for seed, owners, scores in ((11, ["a"], [10]), (22, ["a", "b", "c"], [30, 50, 70])):
        rows = [_row("r1", "rec1", seed, k, x) for k, x in zip(owners, scores)]
        jobs.append(_attempt(tmp_path, f"r1_{seed}", rows))
        rows = [
            _row("r2", rec, seed, k, value) for rec, value in (("rec2", 0), ("rec3", 90), ("empty", math.nan))
            for k in owners
        ]
        jobs.append(_attempt(tmp_path, f"r2_{seed}", rows))
    dest = tmp_path / "summary"
    meta = summarize(jobs, dest, expected_jobs=4, partial=False)
    assert meta["scope"] == "pilot" and meta["n_recordings"] == 4
    by_rec = {r["recording"]: r for r in _table(dest / "recording_results.csv")}
    assert float(by_rec["rec1"]["mae_deg"]) == 30  # (10 + (30+50+70)/3) / 2
    assert int(by_rec["rec1"]["n_seeds"]) == 2 and int(by_rec["rec1"]["n_owner_seed_rows"]) == 4
    assert math.isnan(float(by_rec["empty"]["mae_deg"]))
    assert float(by_rec["empty"]["no_output_rate"]) == 1
    overall, = _table(dest / "results.csv")
    assert float(overall["mae_deg"]) == 40  # Per-room equal weights would yield 37.5.
    assert int(overall["n_recordings"]) == 4 and int(overall["n_recordings_mae"]) == 3
    primary, = _table(dest / "primary.csv")
    assert math.isnan(float(primary["delta_deg"])) and int(primary["n_recordings_paired"]) == 0


def test_primary_ci_resamples_rooms_and_weights_recordings(tmp_path):
    room_values = {"A": [1], "B": [2, 2, 2], "C": [-4, -4], "D": [10, 10, 10, 10]}
    jobs = []
    for room, deltas in room_values.items():
        for seed in (11, 42):
            rows = []
            for index, delta in enumerate(deltas):
                for variant in ("raw", "calibrated"):
                    score = 110 if variant == "raw" else 110 + delta
                    rows.append(_row(room, f"{room}{index}", seed, "global", score,
                                     method="fedavg", variant=variant))
            jobs.append(_attempt(tmp_path, f"{room}{seed}", rows))
    dest = tmp_path / "summary"
    meta = summarize(jobs, dest, expected_jobs=8, partial=False)
    ref = [x for array in room_values.values() for x in array]
    assert meta["primary_delta_deg"] == pytest.approx(np.mean(ref))
    primary, = _table(dest / "primary.csv")
    assert int(primary["n_room_recording_seed_pairs"]) == 20 and int(primary["n_recordings_paired"]) == len(ref)
    rng = np.random.default_rng(RNG_SEED)
    room_list = list(room_values)
    samples = [np.mean([v for index in draw for v in room_values[room_list[index]]])
               for draw in rng.integers(0, len(room_list), size=(RESAMPLES, len(room_list)))]
    assert [float(primary[k]) for k in ("ci_low_deg", "ci_high_deg")] == pytest.approx(np.percentile(samples, [2.5, 97.5]))
    assert "descriptive" in primary["ci_scope"]


def test_unequal_seed_pairs_missingness_single_room_and_partial_status(tmp_path):
    jobs = []
    for seed in (11, 22):
        rows = [_row("r1", "rec", seed, "global", 100 if seed == 11 else 40, method="fedavg", variant="raw")]
        # A missing variant in a partially assembled result must not bias the contrast.
        if seed == 22:
            rows.append(_row("r1", "rec", seed, "global", 38, method="fedavg", variant="calibrated"))
        jobs.append(_attempt(tmp_path, f"a{seed}", rows))
    dest = tmp_path / "tables"
    result = summarize(jobs, dest, expected_jobs=3, partial=True)
    assert result["scope"] == "partial_pilot" and result["primary_delta_deg"] == -2
    row, = _table(dest / "primary.csv")
    assert int(row["n_room_recording_seed_pairs"]) == 1 and math.isnan(float(row["ci_low_deg"]))
    assert int(row["completed_jobs"]) == 2 and int(row["expected_jobs"]) == 3
    cal = next(r for r in _table(dest / "recording_results.csv") if r["variant"] == "calibrated")
    assert int(cal["n_seeds"]) == 2 and int(cal["n_seeds_with_rows"]) == 1
    with pytest.raises(ValueError, match="multiple completed attempts"):
        summarize(jobs + [jobs[0]], dest, expected_jobs=3, partial=False)


def test_contrasts_pool_recordings_and_resample_rooms_in_every_condition(tmp_path):
    # Room -> per-recording "fused minus acoustic-only" differences; two seeds straddle each value.
    room_values = {"A": [-6], "B": [-2, -2, -2], "C": [4, 4]}
    jobs = []
    for room, deltas in room_values.items():
        for seed, shift in ((11, -1), (42, 1)):
            rows = []
            for index, delta in enumerate(deltas):
                for condition, extra in (("clean", 0), ("noise", -10)):
                    for variant in ("raw", "calibrated"):
                        score = 50.5 if variant == "calibrated" else 50
                        row = _row(room, f"{room}{index}", seed, "global", score, method="fedavg",
                                   variant=variant, condition=condition)
                        row["paired_delta_vs_audio_kf_deg"] = delta + extra + shift
                        if variant == "calibrated":
                            row["paired_delta_vs_raw_deg"] = 0.5
                        rows.append(row)
                # Another model must not leak into the primary-model contrasts.
                other = _row(room, f"{room}{index}", seed, "global", 50, method="fedprox", variant="calibrated")
                other["paired_delta_vs_audio_kf_deg"] = 999
                rows.append(other)
            jobs.append(_attempt(tmp_path, f"{room}{seed}", rows))
    dest = tmp_path / "summary"
    summarize(jobs, dest, expected_jobs=6, partial=False)
    table = {(r["condition"], r["contrast"]): r for r in _table(dest / "contrasts.csv")}
    assert len(table) == 2 * 4
    ref = [x for values in room_values.values() for x in values]
    rng = np.random.default_rng(RNG_SEED)
    names = list(room_values)
    samples = [np.mean([v for i in draw for v in room_values[names[i]]])
               for draw in rng.integers(0, len(names), size=(RESAMPLES, len(names)))]
    for condition, extra in (("clean", 0), ("noise", -10)):
        row = table[(condition, "calibrated_minus_audio_kf_paired_mae_deg")]
        assert float(row["delta_deg"]) == pytest.approx(np.mean(ref) + extra)
        assert (int(row["n_recordings_paired"]), int(row["n_rooms_paired"])) == (6, 3)
        assert [float(row[k]) for k in ("ci_low_deg", "ci_high_deg")] == pytest.approx(
            np.percentile(samples, [2.5, 97.5]) + extra)
        assert float(table[(condition, "calibrated_minus_raw_paired_mae_deg")]["delta_deg"]) == pytest.approx(0.5)
        # The fixed-variance rows were never written, so that contrast is reported as empty.
        empty = table[(condition, "fixed_minus_audio_kf_paired_mae_deg")]
        assert int(empty["n_recordings_paired"]) == 0 and math.isnan(float(empty["delta_deg"]))
        assert empty["ci_method"] == "fewer_than_two_paired_rooms"


def test_empty_scope_tables_and_coverage_plot(tmp_path):
    dest = tmp_path / "tables"
    empty = summarize([], dest, expected_jobs=5, partial=False)
    assert empty["scope"] == "partial_unspecified" and empty["primary_delta_deg"] is None
    assert _table(dest / "results.csv") == []
    assert _table(dest / "contrasts.csv") == []
    assert int(_table(dest / "primary.csv")[0]["n_rooms_paired"]) == 0
    rows = []
    for variant in ("raw", "calibrated"):
        row = _row("r", "rec", 11, "global", 2, method="fedavg", variant=variant)
        for level in (50, 80, 90):
            row[f"coverage_{level}"] = level / 100
            row[f"width_{level}_deg"] = level
        row["visual_nll"] = 0.4
        rows.append(row)
    summarize([_attempt(tmp_path, "fold", rows)], dest, expected_jobs=1, partial=False)
    assert (dest / "coverage_width.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_acoustic_pair_columns_keep_legacy_missing_values(tmp_path):
    recent = _row("r", "with_audio", 11, "global", 12)
    recent.update(n_paired_audio_kf=4, mae_on_audio_kf_pairs_deg=13, paired_delta_vs_audio_kf_deg=-2)
    older = _row("r", "legacy", 11, "global", 8)
    dest = tmp_path / "tables"
    summarize([_attempt(tmp_path, "fold", [recent, older])], dest, expected_jobs=1, partial=False)
    row, = _table(dest / "results.csv")
    assert int(row["n_recordings_paired_audio_kf"]) == 1
    assert float(row["paired_delta_vs_audio_kf_deg"]) == -2
    assert float(row["mae_on_audio_kf_pairs_deg"]) == 13
