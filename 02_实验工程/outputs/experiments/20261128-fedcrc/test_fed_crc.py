import numpy as np
import pytest

import fed_crc as fc


def test_crc_select_exact_finite_sample_rule():
    grid = np.array([1.0, 2.0, 3.0, 4.0])
    # K = 4 rooms; (sum L + 1) / 5 <= 0.25 => sum L <= 0.25
    curves = np.array([
        [0.45, 0.20, 0.05, 0.00],
        [0.35, 0.15, 0.05, 0.00],
        [0.25, 0.10, 0.05, 0.00],
        [0.15, 0.05, 0.05, 0.00],
    ])
    # Mean at idx=0 is 0.30 > 0.25; mean at idx=1 is 0.125 <= 0.25, so empirical picks 2.0.
    lam_emp, idx_emp, sat_emp = fc.crc_select(curves, alpha=0.25, grid=grid, finite_sample=False)
    assert (lam_emp, idx_emp, sat_emp) == (2.0, 1, False)
    # CRC risk at idx=1 is (0.5 + 1)/5 = 0.30 > 0.25; at idx=2 is (0.2 + 1)/5 = 0.24 <= 0.25 -> picks 3.0.
    lam_crc, idx_crc, sat_crc = fc.crc_select(curves, alpha=0.25, grid=grid, finite_sample=True)
    assert (lam_crc, idx_crc, sat_crc) == (3.0, 2, False)


def test_crc_select_saturates_when_impossible():
    grid = np.array([1.0, 2.0, 3.0])
    # K = 3, alpha = 0.10: even with zero empirical loss, (0 + 1)/(3 + 1) = 0.25 > 0.10.
    curves = np.zeros((3, 3))
    lam, idx, sat = fc.crc_select(curves, alpha=0.10, grid=grid, finite_sample=True)
    assert (lam, idx, sat) == (3.0, 2, True)


def test_crc_select_matches_empirical_exchangeability_bound_in_simulation():
    rng = np.random.default_rng(2026)
    grid = np.linspace(1.0, 10.0, 91)
    k_rooms, alpha = 16, 0.20
    # Simulate K+1 exchangeable rooms with heterogeneous error scales
    trials = 600
    test_losses = []
    for _ in range(trials):
        scales = rng.lognormal(mean=0.0, sigma=0.4, size=k_rooms + 1)
        # Monotone loss curve L_k(lam) = exp(-lam / scale_k) in [0, 1]
        curves = np.exp(-grid[None, :] / scales[:, None])
        _, idx, _ = fc.crc_select(curves[:k_rooms], alpha=alpha, grid=grid, finite_sample=True)
        test_losses.append(curves[k_rooms, idx])
    assert np.mean(test_losses) <= alpha + 0.01


def test_client_curves_are_monotone_and_balanced_across_conditions():
    grid = np.array([1.0, 2.0, 4.0])
    # Condition A has 2 recordings, Condition B has 1 recording; both conditions should weigh 0.5 each.
    rad = np.full((2, len(fc.LEVELS)), 0.1)
    recs = [
        ("clean", np.array([0.05, 0.15]), rad),       # loss at [1,2,4]: [0.5, 0.0, 0.0]
        ("clean", np.array([0.05, 0.15]), rad),       # loss at [1,2,4]: [0.5, 0.0, 0.0]
        ("noise", np.array([0.25, 0.35]), rad),       # loss at [1,2,4]: [1.0, 1.0, 0.0]
    ]
    loss, width = fc.client_curves(recs, grid=grid)
    assert loss.shape == (len(fc.LEVELS), len(grid))
    assert (np.diff(loss, axis=1) <= 1e-12).all()
    assert (np.diff(width, axis=1) >= -1e-12).all()
    np.testing.assert_allclose(loss[0], [0.75, 0.5, 0.0])


def test_estimator_arcs_match_sealed_point_estimates():
    rec = next(iter(fc.frozen.recordings("dev")))
    rule = fc.strong_readout_rule()
    cache = fc.frozen.cached("dev", rec, ("clean",))["clean"]
    f1, p1, r1 = fc.estimator_arcs("grid_multi", cache, "dev", "clean", rec, rule)
    np.testing.assert_array_equal(p1, fc.methods.frozen_filters(f1, cache["audio"], cache["cand_geom"])["grid_multi"])
    seen = np.isfinite(p1)
    assert seen.any() and (np.diff(r1[seen], axis=1) >= 0).all()

    f2, p2, r2 = fc.estimator_arcs("S/stack_multi", cache, "dev", "clean", rec, rule)
    az = fc.strong.readout(fc.raw_strong("dev", "clean", rec), f2, rule)
    np.testing.assert_array_equal(p2, fc.methods.stacked(f2, az, cache["cand_geom"])["stack_multi"])
    seen2 = np.isfinite(p2)
    assert seen2.any() and (np.diff(r2[seen2], axis=1) >= 0).all()
