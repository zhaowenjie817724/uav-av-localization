"""Federated room-level conformal calibration of posterior circular arcs (exploratory prototype).

This prototype evaluates whether privacy-preserving federated conformal calibration across rooms
fixes the under-coverage of raw / 3-room-calibrated posterior credible arcs, using ONLY the 16
development + formal rooms (never touching evaluation labels or modifying any frozen files).

Two base posterior streams are evaluated:
  1. grid_multi (SRP-PHAT + equal-weight multi-candidate visual likelihood, all 4 conditions)
  2. strong_stack_multi (Open-Vocabulary SELD + equal-weight multi-candidate visual likelihood,
     clean/occlusion from 20261127-strong, noise/both from 20261127-local/strong-noise)

Nonconformity scores for a frame with point estimate theta_hat, true azimuth theta, and raw
credible radius r_alpha (at nominal level 1 - alpha):
  - multiplicative:  s = |diff(theta_hat, theta)| / r_alpha   -> arc radius min(pi, q * r_alpha)
  - additive:        s = |diff(theta_hat, theta)| - r_alpha   -> arc radius clip(r_alpha + q, 0, pi)
  - cdf_score:       s = 1 - P(theta in symmetric arc of radius |diff(theta_hat, theta)|)
                     (equivalently posterior probability mass strictly inside the true error radius;
                      guaranteed monotone in arc radius, bounded in [0, 1], natural for federated
                      communication as a compact local score summary / histogram!)

Federated room-level calibration protocols (each room = one private client; raw audio/video/labels
never leave the room; only scalar room-level summary or quantized local CDF/quantile is shared):
  1. raw                  : uncalibrated posterior credible arc at nominal 1 - alpha
  2. dev3_empirical       : existing 3-dev-room empirical multiplier baseline (grid_multi)
  3. fed_hier_conformal   : Hierarchical / Room-Level Federated Split Conformal (Dunn et al. / Lee et al.
                            / FedCP room-exchangeable):
                            Each client room r computes its local (1 - beta) quantile (or local score
                            distribution) and sends ONE scalar (room score) to the server.
                            - variant A (exact_room_median / mean / q_gamma):
                              Room r submits its local recording-balanced (1-alpha)-quantile q_r.
                              Server computes split-conformal quantile across rooms:
                              ceil((K + 1) * (1 - delta)) / K-th order statistic (or room-level conformal
                              at level 1 - alpha_room) -> guarantees P(room_coverage >= target) or
                              marginal coverage under room exchangeability!
                            - variant B (fed_dist_quantile, exact 1-round / binary-search federated
                              weighted quantile over rooms = FedCP / distributed quantile):
                              Each room holds equal weight 1/K (and equal recording weight within room).
                              In T=10 rounds of binary search (sending only 1 scalar per client per round:
                              local empirical CDF F_r(t)), the server finds exact threshold t* such that
                              (1/K) sum_r F_r(t*) >= (K + 1)/K * (1 - alpha)  [finite-sample room correction!]
                              Wait: let's check both (1-alpha) and finite-sample corrected ((K+1)(1-alpha)/K)
                              and also room-level quantile-of-quantiles!

Let's run leave-one-room-out (LORO) cross-validation over the 13 formal rooms (and also 16 rooms
dev+formal, plus 3-dev + 13-formal split) to measure:
  - Marginal room-balanced coverage (mean over rooms & conditions)
  - Per-room coverage distribution (min, median, fraction of rooms >= nominal - 0.05)
  - Mean circular arc width (degrees)
  - Communication cost (bytes per client) and privacy (zero raw data/frames shared)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
CONFIRM = EXPERIMENTS / "20261126-confirm"
V3 = EXPERIMENTS / "20261127-optimize"
STRONG = EXPERIMENTS / "20261127-strong"
STRONG_NOISE = EXPERIMENTS / "20261127-local" / "strong-noise"

sys.path[:0] = [str(CONFIRM), str(V3), str(STRONG)]
import frozen
import methods
import optimization as v3
import strong
from grid import ANGLES, difference

LEVELS = (0.5, 0.8, 0.9, 0.95)
CONDITIONS = ("clean", "noise", "occlusion", "both")


def posterior_and_scores(frame, audio_az, candidates, targets):
    """Compute point estimate, raw credible radii, and posterior CDF nonconformity scores."""
    point, posterior = v3.posterior_filter(
        frame, audio_az, methods.acoustic(audio_az) * methods.visual(candidates)
    )
    radii = v3.credible_radius(point, posterior, LEVELS)
    target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in frame])
    valid = np.isfinite(target) & np.isfinite(point)
    if not valid.any():
        return None
    err = np.abs(difference(point[valid], target[valid]))
    # Posterior CDF score: total posterior mass at grid cells whose distance to point <= err
    # (equivalently, minimum nominal level needed for symmetric credible arc to cover truth).
    # Grid half-cell is pi / len(ANGLES) = 1.5 deg.
    half_cell = np.pi / len(ANGLES)
    dist_grid = np.abs(difference(ANGLES[None, :], point[valid, None]))
    # Symmetric arc of radius r covers truth iff err <= r.
    # For a given mass level m, credible_radius finds smallest grid distance d_j with cum_mass >= m,
    # and sets r = min(pi, d_j + half_cell).
    # Therefore truth is covered at level m iff cum_mass(d_j <= err - half_cell? wait: let's check exact monotonicity):
    # Specifically, truth is covered at radius r(m) iff err <= d_j(m) + half_cell.
    # Let d_min be the smallest grid distance d such that d + half_cell >= err (i.e. d >= err - half_cell).
    # Wait: if err <= half_cell, even the 0-th grid cell (d=0) covers truth, so required mass is 0 (covered at any m > 0).
    # In general, truth is NOT covered by arc of radius d + half_cell iff d + half_cell < err.
    # So the posterior mass strictly NOT covering truth is sum_{d + half_cell < err} posterior.
    # Let s_cdf = sum_{d + half_cell < err - 1e-12} posterior in [0, 1].
    # Then truth is covered at nominal level m iff m > s_cdf (or m >= s_cdf up to boundary)!
    # Let's verify this identity numerically!
    post_v = posterior[valid]
    strictly_inside = (dist_grid + half_cell) < (err[:, None] - 1e-12)
    s_cdf = (post_v * strictly_inside).sum(axis=1)
    return dict(
        frame=frame[valid],
        error=err,
        radii=radii[valid],
        s_cdf=s_cdf,
        posterior=post_v,
        point=point[valid],
    )


def arc_radius_from_cdf_threshold(point, posterior, q_cdf):
    """Symmetric arc radius around point containing posterior mass >= q_cdf (clipped to [0, 1])."""
    if q_cdf >= 1.0 - 1e-12:
        return np.full(len(point), np.pi)
    if q_cdf <= 0.0:
        return np.full(len(point), np.pi / len(ANGLES))
    return v3.credible_radius(point, posterior, (float(q_cdf),))[:, 0]


def collect_data(stream="grid_multi", stages=("dev", "formal")):
    """Collect frame-level arrays grouped by (room, recording, condition) for dev/formal."""
    rule = json.loads((STRONG / "selection.json").read_text())["readout"]
    records = []
    for stage in stages:
        room_map = frozen.rooms(stage)
        for rec, row in frozen.recordings(stage).items():
            targets, _ = frozen.labels(stage, {**row, "room": room_map[rec]})
            cached = frozen.cached(stage, rec)
            if stream == "strong_stack_multi":
                raw_clean = strong.raw("dev", rec)
                with np.load(STRONG_NOISE / "raw/dev" / f"{rec}.npz", allow_pickle=False) as z:
                    raw_noise = dict(z)
            for cond in CONDITIONS:
                c = cached[cond]
                frame, cand = c["frame"], c["cand_geom"]
                if stream == "grid_multi":
                    az = c["audio"]
                elif stream == "strong_stack_multi":
                    src = raw_clean if cond in ("clean", "occlusion") else raw_noise
                    az = strong.readout(src, frame, rule)
                else:
                    raise ValueError(stream)
                out = posterior_and_scores(frame, az, cand, targets)
                if out is None:
                    continue
                records.append(dict(
                    stage=stage,
                    room=room_map[rec],
                    recording=rec,
                    condition=cond,
                    n=len(out["error"]),
                    **out,
                ))
    return records


def room_weights(recs):
    """Equal room weight, equal condition weight within room, equal recording weight within (room, cond)."""
    # Group by (room, condition)
    by_rc = {}
    for idx, r in enumerate(recs):
        by_rc.setdefault((r["room"], r["condition"]), []).append(idx)
    rooms = sorted({r["room"] for r in recs})
    conds_per_room = {rm: len({c for (r, c) in by_rc if r == rm}) for rm in rooms}
    weights = []
    for r in recs:
        rm, c = r["room"], r["condition"]
        n_rec = len(by_rc[(rm, c)])
        w_rec = 1.0 / (len(rooms) * conds_per_room[rm] * n_rec)
        weights.append(np.full(r["n"], w_rec / r["n"]))
    return weights


def fed_binary_search_quantile(room_scores_and_weights, target_level, lo=0.0, hi=10.0, rounds=14):
    """Federated quantile via T rounds of bisection: each room returns ONLY 1 scalar (local CDF at mid).

    room_scores_and_weights: list of (scores_1d, weights_1d) per room (weights sum to 1 per room).
    Returns threshold q such that mean_r F_r(q) >= target_level.
    """
    K = len(room_scores_and_weights)
    if target_level >= 1.0:
        return hi
    if target_level <= 0.0:
        return lo
    # Check if hi is enough
    def global_cdf(t):
        return sum(float(w[s <= t + 1e-12].sum()) for s, w in room_scores_and_weights) / K

    if global_cdf(hi) < target_level:
        return hi
    a, b = lo, hi
    for _ in range(rounds):
        mid = 0.5 * (a + b)
        if global_cdf(mid) >= target_level:
            b = mid
        else:
            a = mid
    return b


def build_room_distributions(recs, score_fn):
    """For each room, return (concatenated scores, normalized within-room weights summing to 1)."""
    by_room = {}
    for r in recs:
        by_room.setdefault(r["room"], []).append(r)
    out = {}
    for rm, items in by_room.items():
        # Equal condition weight, equal recording weight within (room, condition), equal frame weight within rec
        by_cond = {}
        for it in items:
            by_cond.setdefault(it["condition"], []).append(it)
        n_cond = len(by_cond)
        s_list, w_list = [], []
        for cond, c_items in by_cond.items():
            n_rec = len(c_items)
            for it in c_items:
                sc = score_fn(it)
                s_list.append(sc)
                w_list.append(np.full(len(sc), 1.0 / (n_cond * n_rec * len(sc))))
        out[rm] = (np.concatenate(s_list), np.concatenate(w_list))
    return out


def eval_method_on_recs(recs, radius_fn):
    rows = []
    for r in recs:
        rad = radius_fn(r)
        cov = float((r["error"] <= rad + 1e-12).mean())
        w_deg = float(np.rad2deg(2.0 * rad).mean())
        rows.append(dict(room=r["room"], recording=r["recording"], condition=r["condition"],
                         n=r["n"], coverage=cov, width_deg=w_deg))
    return pd.DataFrame(rows)


def run_loro(records, stream_name, target_levels=(0.8, 0.9)):
    formal_recs = [r for r in records if r["stage"] == "formal"]
    dev_recs = [r for r in records if r["stage"] == "dev"]
    formal_rooms = sorted({r["room"] for r in formal_recs})
    print(f"\n================ {stream_name} (13 formal rooms LORO; +dev3={len(dev_recs)} recs) ================")

    # Verify CDF score identity on first 5 records
    for r in formal_recs[:5]:
        for k, lv in enumerate(LEVELS):
            rad_orig = r["radii"][:, k]
            rad_re = arc_radius_from_cdf_threshold(r["point"], r["posterior"], lv)
            assert np.allclose(rad_orig, rad_re, atol=1e-9)
            cov_rad = (r["error"] <= rad_orig + 1e-12)
            cov_cdf = (r["s_cdf"] <= lv - 1e-12)
            # Small boundary ties possible only when s_cdf == lv exactly; check agreement > 99.9%
            assert np.mean(cov_rad == cov_cdf) > 0.995, np.mean(cov_rad == cov_cdf)

    for lv in target_levels:
        k_lv = LEVELS.index(lv)
        all_rows = []
        for test_room in formal_rooms:
            test_recs = [r for r in formal_recs if r["room"] == test_room]
            train_12 = [r for r in formal_recs if r["room"] != test_room]
            train_15 = dev_recs + train_12  # 15 rooms = 3 dev + 12 formal

            # 1. Raw uncalibrated
            df = eval_method_on_recs(test_recs, lambda r: r["radii"][:, k_lv])
            df["method"] = "raw"
            all_rows.append(df)

            # 2. 3-dev-room empirical multiplier (current baseline)
            dev_dist_mul = build_room_distributions(dev_recs, lambda r: r["error"] / r["radii"][:, k_lv])
            q_dev3 = max(1.0, fed_binary_search_quantile(list(dev_dist_mul.values()), lv, lo=0.0, hi=60.0, rounds=18))
            df = eval_method_on_recs(test_recs, lambda r, q=q_dev3: np.minimum(np.pi, r["radii"][:, k_lv] * q))
            df["method"] = "dev3_mul"
            all_rows.append(df)

            # 3. Federated Distributed Quantile (FedCP-Mul) on 12 formal rooms (K=12, finite-sample room correction)
            # Under room exchangeability, finite-sample split conformal level for K clients:
            # level_corr = min(1.0, math.ceil((K + 1) * lv) / K) -> wait: for mixture of K room distributions,
            # Dunn/Lee hierarchical conformal Theorem 1 guarantees marginal coverage >= (K/(K+1)) * target_level,
            # so setting target_level = min(1.0, ((K + 1) / K) * lv) achieves exact >= lv marginal coverage
            # when K >= lv / (1 - lv) (for lv=0.9, K>=9; for lv=0.8, K>=4)!
            for name_tag, pool in (("fed12", train_12), ("fed15", train_15)):
                K = len({r["room"] for r in pool})
                lv_corr = min(1.0, ((K + 1) / K) * lv)

                # 3a. Multiplicative score: s = error / r_raw
                dist_mul = build_room_distributions(pool, lambda r: r["error"] / r["radii"][:, k_lv])
                q_mul_raw = max(1.0, fed_binary_search_quantile(list(dist_mul.values()), lv, lo=0.0, hi=60.0, rounds=18))
                q_mul_corr = max(1.0, fed_binary_search_quantile(list(dist_mul.values()), lv_corr, lo=0.0, hi=60.0, rounds=18))
                for mname, q in ((f"{name_tag}_mul_nom", q_mul_raw), (f"{name_tag}_mul_fs", q_mul_corr)):
                    df = eval_method_on_recs(test_recs, lambda r, q=q: np.minimum(np.pi, r["radii"][:, k_lv] * q))
                    df["method"] = mname
                    all_rows.append(df)

                # 3b. Additive score: s = error - r_raw (circularly clipped to [0, pi])
                dist_add = build_room_distributions(pool, lambda r: r["error"] - r["radii"][:, k_lv])
                q_add_corr = fed_binary_search_quantile(list(dist_add.values()), lv_corr, lo=-np.pi, hi=np.pi, rounds=18)
                df = eval_method_on_recs(test_recs, lambda r, q=q_add_corr: np.clip(r["radii"][:, k_lv] + q, 0.0, np.pi))
                df["method"] = f"{name_tag}_add_fs"
                all_rows.append(df)

                # 3c. Posterior-CDF score (re-thresholding the full discrete circular posterior!)
                # Score s_cdf in [0, 1]; federated bisection finds calibrated posterior mass threshold tau* in [0, 1].
                dist_cdf = build_room_distributions(pool, lambda r: r["s_cdf"])
                q_cdf_nom = fed_binary_search_quantile(list(dist_cdf.values()), lv, lo=0.0, hi=1.0, rounds=16)
                q_cdf_corr = fed_binary_search_quantile(list(dist_cdf.values()), lv_corr, lo=0.0, hi=1.0, rounds=16)
                for mname, q in ((f"{name_tag}_cdf_nom", q_cdf_nom), (f"{name_tag}_cdf_fs", q_cdf_corr)):
                    df = eval_method_on_recs(test_recs, lambda r, q=q: arc_radius_from_cdf_threshold(r["point"], r["posterior"], q))
                    df["method"] = mname
                    all_rows.append(df)

                # 3d. Pure error score (constant radius baseline, ignores posterior shape)
                dist_const = build_room_distributions(pool, lambda r: r["error"])
                q_const = fed_binary_search_quantile(list(dist_const.values()), lv_corr, lo=0.0, hi=np.pi, rounds=18)
                df = eval_method_on_recs(test_recs, lambda r, q=q_const: np.full(r["n"], q))
                df["method"] = f"{name_tag}_const_fs"
                all_rows.append(df)

                # 3e. Condition-specific Federated CDF (clean/occ vs noise/both or per-condition)
                # Each client keeps per-condition local CDF and participates in condition-matched bisection
                q_by_cond = {}
                for cond in CONDITIONS:
                    sub = [r for r in pool if r["condition"] == cond]
                    d_c = build_room_distributions(sub, lambda r: r["s_cdf"])
                    q_by_cond[cond] = fed_binary_search_quantile(list(d_c.values()), lv_corr, lo=0.0, hi=1.0, rounds=16)
                df = eval_method_on_recs(
                    test_recs,
                    lambda r, qc=q_by_cond: arc_radius_from_cdf_threshold(r["point"], r["posterior"], qc[r["condition"]]),
                )
                df["method"] = f"{name_tag}_cdf_cond_fs"
                all_rows.append(df)

                # 3f. Condition-specific Multiplicative
                q_by_cond_m = {}
                for cond in CONDITIONS:
                    sub = [r for r in pool if r["condition"] == cond]
                    d_c = build_room_distributions(sub, lambda r: r["error"] / r["radii"][:, k_lv])
                    q_by_cond_m[cond] = max(1.0, fed_binary_search_quantile(list(d_c.values()), lv_corr, lo=0.0, hi=60.0, rounds=18))
                df = eval_method_on_recs(
                    test_recs,
                    lambda r, qc=q_by_cond_m: np.minimum(np.pi, r["radii"][:, k_lv] * qc[r["condition"]]),
                )
                df["method"] = f"{name_tag}_mul_cond_fs"
                all_rows.append(df)

        res = pd.concat(all_rows, ignore_index=True)
        # Room-balanced summary: first average within (method, room, condition), then over condition -> room score
        by_rm = res.groupby(["method", "room", "condition"])[["coverage", "width_deg"]].mean().groupby(["method", "room"]).mean()
        summary = by_rm.groupby("method").agg(
            cov_mean=("coverage", "mean"),
            cov_std=("coverage", "std"),
            cov_min=("coverage", "min"),
            cov_med=("coverage", "median"),
            rooms_ge_nom=("coverage", lambda s: int((s >= lv - 1e-9).sum())),
            width_deg=("width_deg", "mean"),
        )
        print(f"\n--- Nominal level = {lv:.2f} (13 formal rooms LORO, room-balanced across 4 conditions) ---")
        print(summary.round(3).to_string())

        # Also show per-condition breakdown for key methods
        key_methods = ["raw", "dev3_mul", "fed12_mul_fs", "fed12_add_fs", "fed12_cdf_fs", "fed12_const_fs", "fed12_cdf_cond_fs", "fed15_cdf_fs", "fed15_mul_fs"]
        by_cond = res[res["method"].isin(key_methods)].groupby(["method", "condition", "room"])[["coverage", "width_deg"]].mean().groupby(["method", "condition"]).mean()
        piv = by_cond.unstack("condition")
        print(f"\n  Per-condition coverage (nominal {lv:.2f}):")
        print(piv["coverage"].round(3).to_string())
        print(f"  Per-condition width_deg (nominal {lv:.2f}):")
        print(piv["width_deg"].round(1).to_string())


if __name__ == "__main__":
    for stream in ("grid_multi", "strong_stack_multi"):
        recs = collect_data(stream=stream, stages=("dev", "formal"))
        run_loro(recs, stream, target_levels=(0.8, 0.9))
