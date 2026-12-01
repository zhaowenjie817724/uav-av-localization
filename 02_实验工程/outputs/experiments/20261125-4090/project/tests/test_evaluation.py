import math

import numpy as np
import pytest
from scipy import stats

from scripts.evaluation import FILTERS, choose_scale, evaluate_recording


def _pred(mu, scale2=0.04, df=math.inf):
    mu = np.asarray(mu, dtype=float)
    df = np.broadcast_to(df, mu.shape).astype(float)
    scale2 = np.broadcast_to(scale2, mu.shape).astype(float)
    variance = scale2.copy()
    t = np.isfinite(df)
    variance[t] *= df[t] / (df[t] - 2)
    return {"mu": mu, "variance": variance, "scale2": scale2, "df": df}


def _run(audio_deg, vision_deg, target_deg, *, scale=1.0, settings=None, **kwargs):
    audio, vision, target = [np.deg2rad(values) for values in (audio_deg, vision_deg, target_deg)]
    data = {"frame": np.arange(len(target)), "audio": audio, "geom": vision, "target": target}
    tracks, rows = evaluate_recording(data, _pred(vision, **kwargs), scale=scale, settings=settings or {})
    return tracks, {r["variant"]: r for r in rows}


def test_wrap_missingness_and_matched_filters():
    tracks, rows = _run(
        [np.nan, 179, np.nan, np.nan], [np.nan, -179, np.nan, -178], [12, 179, -179, np.nan],
    )
    assert rows["vision"]["mae_deg"] == pytest.approx(2.0)
    assert abs(np.rad2deg(tracks["fixed_weight"][1])) == pytest.approx(180.0)
    assert tracks["fixed_weight"][3] == pytest.approx(np.deg2rad(-178.0))
    assert np.isnan(tracks["fixed_weight"][2])
    np.testing.assert_array_equal(tracks["paired"], [False, True, True, False])
    for variant in FILTERS:
        assert rows[variant]["n_paired"] == rows[variant]["n_scored"] == 2
        assert rows[variant]["n_prediction_only"] == 1
        assert rows[variant]["no_output_rate"] == pytest.approx(1.0 / 3.0)
    np.testing.assert_allclose(tracks["raw"], tracks["calibrated"], equal_nan=True)
    assert rows["calibrated"]["paired_delta_vs_raw_deg"] == 0


def test_labels_have_no_influence_on_inference_and_filter_resets():
    audio, vision = [15, 150, np.nan, -178], [np.nan, -179, 179, -168]
    a, _ = _run(audio, vision, [1, 2, 3, np.nan])
    b, _ = _run(audio, vision, [np.nan, -20, 45, 11])
    for key in set(a) - {"target", "paired", "paired_audio_kf"}:
        np.testing.assert_allclose(a[key], b[key], equal_nan=True)
    c, rate = _run([np.nan, np.nan], [np.nan, np.nan], [-5, 12])
    assert np.isnan(c["calibrated"]).all()
    assert rate["calibrated"]["no_output_rate"] == 1
    assert rate["raw"]["visual_n"] == 0
    assert np.isnan(rate["calibrated"]["paired_mae_deg"])
    _, none = _run([1, 3], [1, 3], [np.nan, np.nan])
    assert none["fixed"]["n_target"] == 0 and np.isnan(none["fixed"]["no_output_rate"])


@pytest.mark.parametrize("dof,distribution", [(math.inf, stats.norm), (3.4, stats.t(3.4))])
def test_nll_and_arc_intervals_match_truncated_reference(dof, distribution):
    sd, scale = 2.1, 3.4
    tracks, rows = _run([5], [-179], [179], df=dof, scale2=sd**2, scale=scale)
    e = math.radians(2)
    for key, factor in (("raw", 1.0), ("calibrated", scale)):
        sigma = sd * math.sqrt(factor)
        mass = 2 * distribution.cdf(math.pi / sigma) - 1
        wanted_nll = -distribution.logpdf(e / sigma) + math.log(sigma * mass)
        assert rows[key]["visual_nll"] == pytest.approx(wanted_nll)
        for level in (50, 80, 90):
            arc = 2 * sigma * distribution.ppf((1 + level / 100 * mass) / 2)
            assert rows[key][f"width_{level}_deg"] == pytest.approx(math.degrees(arc))
            assert rows[key][f"coverage_{level}"] == 1
    assert tracks["vision"][0] == pytest.approx(math.radians(-179))


@pytest.mark.parametrize("dof", [math.inf, 3.1])
def test_broad_predictive_distribution_converges_to_uniform_circle(dof):
    _, rows = _run([0], [0], [0], scale2=1e36, df=dof)
    assert rows["raw"]["visual_nll"] == pytest.approx(math.log(math.tau))
    assert rows["raw"]["width_80_deg"] == pytest.approx(360 * 0.8)


def test_calibration_equal_weights_rooms_and_logs_unusable_room():
    def example(errors):
        return {"target": np.array(errors)}, _pred(np.zeros(len(errors)), scale2=0.01)

    by_room = {"big": example([0.0] * 200), "small": example([0.4]), "empty": example([np.nan])}
    chosen, rows = choose_scale(by_room, [1.0, 4.0])
    assert chosen == 4.0
    selected = [r for r in rows if r["selected"]]
    assert len(selected) == 3 and all(r["n_active_rooms"] == 2 for r in selected)
    assert sum(r["n_valid"] for r in selected) == 201
    assert selected[0]["mean_room_nll"] == pytest.approx(
        np.mean([r["room_nll"] for r in selected if r["n_valid"]])
    )
    pooled, _ = choose_scale({"one": example([0.0] * 200 + [0.4])}, [1, 4])
    assert pooled == 1.0
    with pytest.raises(ValueError, match="no paired"):
        choose_scale({"missing": example([np.nan])}, [1])


def test_gate_uses_common_prior_for_audio_and_vision():
    tracks, rows = _run([0, 40], [0, 44], [0, 0], settings={"nis_threshold": 1.0})
    np.testing.assert_array_equal(tracks["fixed_used_audio"], [True, True])
    np.testing.assert_array_equal(tracks["fixed_used_vision"], [True, False])
    assert rows["fixed"]["n_vision_rejected"] == 1


def test_acoustic_filter_independence_and_comparison_support():
    audio = [np.nan, 179, np.nan, -176, np.nan]
    target = [35, 179, -179, np.nan, -175]
    tracks, rows = _run(audio, [35, 80, -30, -90, 70], target)
    missing = [np.nan] * len(audio)
    reference, _ = _run(audio, missing, target, scale=4.0)
    np.testing.assert_allclose(tracks["audio_kf"], reference["fixed"], equal_nan=True)
    np.testing.assert_array_equal(tracks["audio_kf_used_audio"], [False, True, False, True, False])
    np.testing.assert_array_equal(tracks["paired_audio_kf"], [False, True, True, False, True])
    assert rows["audio_kf"]["n_prediction_only"] == 2
    assert rows["audio_kf"]["no_output_rate"] == pytest.approx(0.25)
    assert rows["calibrated"]["n_paired"] == 4
    assert rows["calibrated"]["n_paired_audio_kf"] == 3
    pairs = tracks["paired_audio_kf"]
    def error(name):
        delta = tracks[name][pairs] - tracks["target"][pairs]
        return np.rad2deg(np.abs(np.angle(np.exp(1j * delta))))
    assert rows["calibrated"]["paired_delta_vs_audio_kf_deg"] == pytest.approx(
        np.mean(error("calibrated") - error("audio_kf")))
    _, silent = _run(missing, [30] * len(audio), target)
    assert silent["audio_kf"]["no_output_rate"] == 1
    assert silent["calibrated"]["n_paired"] == 4
    assert silent["calibrated"]["n_paired_audio_kf"] == 0
    assert np.isnan(silent["calibrated"]["paired_delta_vs_audio_kf_deg"])


def test_restart_lets_a_gated_filter_follow_a_talker_change():
    audio = [0, 0, 0, 0, 100, 100, 100, 100]
    missing = [np.nan] * len(audio)
    gated = {"nis_threshold": 3.84}
    stuck, held = _run(audio, missing, audio, settings=gated)
    moved, rows = _run(audio, missing, audio, settings=gated | {"restart_after": 2})
    # Without a restart every bearing of the new talker is rejected against the old track.
    assert held["audio_kf"]["n_audio_rejected"] == 4
    assert abs(np.rad2deg(stuck["audio_kf"][-1])) < 5
    # The second consecutive rejection restarts the track on that acoustic bearing.
    np.testing.assert_array_equal(moved["audio_kf_used_audio"], [1, 1, 1, 1, 0, 1, 1, 1])
    assert np.rad2deg(moved["audio_kf"][5:]) == pytest.approx([100, 100, 100])
    assert rows["audio_kf"]["n_audio_rejected"] == 1
    np.testing.assert_allclose(moved["fixed"], moved["audio_kf"])
    # An isolated outlier is still rejected and does not move the track.
    outlier, _ = _run([0, 0, 0, 100, 0, 0], [np.nan] * 6, [0] * 6, settings=gated | {"restart_after": 2})
    assert np.abs(np.rad2deg(outlier["audio_kf"])).max() < 1e-9
    for bad in ({"restart_after": 2}, gated | {"restart_after": 1.5}, gated | {"restart_after": 0}):
        with pytest.raises(ValueError):
            _run(audio, missing, audio, settings=bad)


def test_strata_follow_label_flags_without_touching_estimates():
    audio = np.deg2rad([0.0, 10, 20, 30, 40])
    target = np.deg2rad([0.0, 0, 0, 0, np.nan])
    data = {"frame": np.arange(5), "audio": audio, "geom": np.full(5, np.nan), "target": target}
    flags = {"concurrent_event": np.array([0, 1, 0, 1, 1], dtype=bool),
             "target_masked": np.array([0, 0, 1, 1, 1], dtype=bool)}
    plain, base = evaluate_recording(data, _pred([np.nan] * 5), scale=1.0, settings={})
    tracks, rows = evaluate_recording(data | flags, _pred([np.nan] * 5), scale=1.0, settings={})
    acoustic = next(r for r in rows if r["variant"] == "audio")
    assert acoustic["mae_deg"] == pytest.approx(15)
    assert (acoustic["n_speech_only"], acoustic["n_target_masked"]) == (2, 2)
    assert acoustic["mae_speech_only_deg"] == pytest.approx(10)   # frames 0 and 2
    assert acoustic["mae_target_masked_deg"] == pytest.approx(25)  # frames 2 and 3
    np.testing.assert_array_equal(tracks["concurrent_event"], flags["concurrent_event"])
    np.testing.assert_array_equal(tracks["fixed"], plain["fixed"])
    unflagged = next(r for r in base if r["variant"] == "audio")
    assert unflagged["mae_speech_only_deg"] == unflagged["mae_deg"] and unflagged["n_target_masked"] == 0
    assert np.isnan(unflagged["mae_target_masked_deg"])
    with pytest.raises(ValueError, match="per frame"):
        evaluate_recording(data | {"target_masked": np.zeros(4, dtype=bool)}, _pred([np.nan] * 5),
                           scale=1.0, settings={})


def test_time_axis_and_variance_validation():
    data = {"frame": np.array([1, 1]), "audio": [0, 0], "geom": [0, 0], "target": [0, 0]}
    pred = _pred([0, 0])
    with pytest.raises(ValueError, match="strictly increasing"):
        evaluate_recording(data, pred, scale=1.0, settings={})
    data["frame"] = np.array([1, 2])
    pred["variance"][1] = 0
    with pytest.raises(ValueError, match="variance"):
        evaluate_recording(data, pred, scale=1.0, settings={})
