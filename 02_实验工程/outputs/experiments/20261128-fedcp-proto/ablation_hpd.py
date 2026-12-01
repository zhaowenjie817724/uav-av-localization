"""Deep-dive ablation for Federated Room-Level Conformal Calibration of Circular Posteriors.

Compares:
  1. Nonconformity scores:
     - Raw posterior credible arc (uncalibrated)
     - Constant circular radius (ignores posterior)
     - Multiplicative radius scaling: s = err / r_raw
     - Posterior-CDF symmetric arc score: s_cdf = sum_{d + half_cell < err} p(theta)
     - Circular HPD / Highest-Posterior-Density (multi-modal credible set!) score:
       Wait: on the circle with multi-candidate visual likelihood, the posterior is often BIMODAL
       (two candidate people at e.g. -60 deg and +120 deg)!
       A SYMMETRIC arc around the point estimate wastes huge width covering empty space between modes,
       whereas a Highest Posterior Density (HPD) circular prediction set {theta_j : p(theta_j) >= tau}
       naturally captures the discrete visual candidate peaks with MUCH smaller total angular width!
       Let's test BOTH symmetric circular arc (single connected arc) AND circular HPD set (multi-modal)!
  2. Federated aggregation protocols & finite-sample bounds:
     - Central / exact weighted quantile (oracle upper bound, requires raw scores on server)
     - Federated Bisection (FedCP-BiSec, exact to 2^-R with R scalar rounds; 0 raw data shared)
     - 1-round Federated Quantized Histogram (FedCP-Hist, 1 round, B bins, DP-ready, exact bound via upper bin edge)
     - Room-level Hierarchical Conformal (Dunn et al. 2023 / Lee et al. 2023):
       (a) Pooled room-balanced mixture quantile at level (1-alpha) vs finite-sample ((K+1)/K)*(1-alpha)
       (b) Subsampled / exact hierarchical room conformal: P(new room frame covered) >= 1 - alpha
           Note: for K rooms, exact finite-sample guarantee with NO over-conservatism:
           Theorem (Dunn et al. 2023, JASA; Lee et al. 2023):
           Given K exchangeable groups (rooms), each with an arbitrary internal distribution P_k:
           Let F_k(t) = E_{X ~ P_k}[1{s(X) <= t}].
           Define F_bar(t) = (1/K) sum_{k=1}^K F_k(t).
           Since F_{K+1}(t) in [0, 1], by exchangeability of (F_1, ..., F_{K+1}):
           E[F_{K+1}(t*)] >= (K / (K + 1)) * F_bar(t*)  if t* is chosen from F_bar alone?
           Wait: exact proof! Let t* = inf{t : (1/(K+1)) * sum_{k=1}^K F_k(t) >= 1 - alpha}
           = inf{t : F_bar(t) >= ((K+1)/K) * (1 - alpha)}.
           Wait: because F_{K+1}(t) <= 1, at t*, (1/(K+1)) sum_{k=1}^{K+1} F_k(t*) >= 1 - alpha,
           so by exchangeability of rooms 1..K+1, E[F_{K+1}(t*)] >= 1 - alpha holds EXACTLY!
           AND note why cov_mean was 0.975 for K=12, nominal=0.90:
           ((12+1)/12) * 0.90 = 0.975! That's exact!
           Wait: why did ((K+1)/K)*(1-alpha) equal 0.975? Because 1/13 = 0.077 is a big finite-sample
           margin when K=12! What about at K=16 (all 16 dev+formal rooms -> eval 7 rooms)?
           At K=16:
             nominal 0.80 -> (17/16)*0.80 = 0.850
             nominal 0.85 -> (17/16)*0.85 = 0.903
             nominal 0.90 -> (17/16)*0.90 = 0.956
           And what about the sharper bound when using the DOUBLE-CONFORMAL / quantile-of-quantiles
           or exact non-inflated vs finite-sample? Wait: we should report BOTH:
             - Asymptotic / nominal FedCP (level = 1 - alpha): achieves ~0.898 coverage at nominal 0.90!
             - Finite-sample guaranteed FedCP (level = ((K+1)/K)*(1 - alpha)): guarantees >= 1 - alpha
               in finite samples (K=16 -> 0.956 target for 0.90, 0.850 target for 0.80)!
             - Local Differential Privacy (LDP) noise sensitivity on the 1-round CDF histogram!

Let's test HPD vs symmetric CDF arc vs multiplicative vs constant, plus 1-round histogram & DP noise!
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prototype as proto
from grid import ANGLES, difference


def compute_hpd_scores(records):
    """Add circular HPD (highest-posterior-density) nonconformity score to each record.

    For each frame, the true azimuth theta falls in nearest grid cell j* = argmin_j |diff(ANGLES[j], theta)|.
    Equivalently, a prediction set C(tau) = {theta : nearest_cell_posterior >= tau} covers truth iff
    p(j*) >= tau.
    Even better (standard conformal HPD / APS score, Romano et al. 2020):
      Sort grid cells by descending posterior probability p_(1) >= p_(2) >= ... >= p_(M).
      Let s_aps = sum_{p_j > p(j*)} p_j  (cumulative posterior mass of cells strictly more probable than truth's cell).
      Prediction set at threshold q in [0, 1]: include sorted cells until cumulative mass >= q (include boundary cell).
      Total angular width = (# included cells) * (360 / M) degrees!
      Note: for M=120, each cell is 3.0 degrees.
    """
    cell_deg = 360.0 / len(ANGLES)
    for r in records:
        post = r["posterior"]  # (N, 120)
        # Recompute target from error? Wait: we need the actual truth cell, not just |err|!
        # Let's check: we didn't store truth angle in prototype.collect_data. Let's collect with truth!
    return cell_deg


def collect_with_truth(stream="grid_multi", stages=("dev", "formal")):
    import json
    rule = json.loads((proto.STRONG / "selection.json").read_text())["readout"]
    records = []
    half_cell = np.pi / len(ANGLES)
    for stage in stages:
        room_map = proto.frozen.rooms(stage)
        for rec, row in proto.frozen.recordings(stage).items():
            targets, _ = proto.frozen.labels(stage, {**row, "room": room_map[rec]})
            cached = proto.frozen.cached(stage, rec)
            if stream == "strong_stack_multi":
                raw_clean = proto.strong.raw("dev", rec)
                with np.load(proto.STRONG_NOISE / "raw/dev" / f"{rec}.npz", allow_pickle=False) as z:
                    raw_noise = dict(z)
            for cond in proto.CONDITIONS:
                c = cached[cond]
                frame, cand = c["frame"], c["cand_geom"]
                az = c["audio"] if stream == "grid_multi" else proto.strong.readout(
                    raw_clean if cond in ("clean", "occlusion") else raw_noise, frame, rule
                )
                point, posterior = proto.v3.posterior_filter(
                    frame, az, proto.methods.acoustic(az) * proto.methods.visual(cand)
                )
                radii = proto.v3.credible_radius(point, posterior, proto.LEVELS)
                target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in frame])
                valid = np.isfinite(target) & np.isfinite(point)
                if not valid.any():
                    continue
                t_v = target[valid]
                p_v = point[valid]
                post_v = posterior[valid]
                err = np.abs(difference(p_v, t_v))

                # 1. Symmetric circular arc CDF score
                dist_grid = np.abs(difference(ANGLES[None, :], p_v[:, None]))
                s_cdf = (post_v * ((dist_grid + half_cell) < (err[:, None] - 1e-12))).sum(axis=1)

                # 2. Circular APS / HPD score (handles multi-modal visual posteriors!)
                # Nearest grid cell to truth
                truth_dist = np.abs(difference(ANGLES[None, :], t_v[:, None]))
                j_star = np.argmin(truth_dist, axis=1)
                p_star = post_v[np.arange(len(t_v)), j_star]
                # Mass of cells strictly more probable than truth cell (conservative tie-breaking)
                s_hpd = (post_v * (post_v > p_star[:, None] + 1e-15)).sum(axis=1)

                # Precompute sorted posterior descending for fast HPD set size evaluation
                order_desc = np.argsort(-post_v, axis=1, kind="stable")
                cum_desc = np.take_along_axis(post_v, order_desc, axis=1).cumsum(axis=1)
                cum_desc[:, -1] = 1.0

                records.append(dict(
                    stage=stage, room=room_map[rec], recording=rec, condition=cond,
                    n=len(err), error=err, radii=radii[valid], s_cdf=s_cdf, s_hpd=s_hpd,
                    point=p_v, posterior=post_v, cum_desc=cum_desc,
                ))
    return records


def hpd_eval(recs, q_hpd):
    """Evaluate HPD circular set at calibrated mass threshold q_hpd in [0, 1]."""
    cell_deg = 360.0 / len(ANGLES)
    rows = []
    for r in recs:
        # Truth cell is included iff s_hpd < q_hpd (or <= q_hpd - eps; at q>=1, all cells included)
        if q_hpd >= 1.0 - 1e-12:
            cov = 1.0
            w_deg = 360.0
        else:
            # Included cells: smallest k such that cum_desc[:, k] >= q_hpd (1-based count = k+1)
            idx = np.argmax(r["cum_desc"] >= q_hpd - 1e-12, axis=1)
            # Truth is covered iff mass strictly before truth cell < q_hpd (wait: let's check exact!)
            # If cum_desc includes cells up to idx, the last included cell has mass p_(idx),
            # so sum of cells strictly before truth is s_hpd; truth is included iff s_hpd < q_hpd - 1e-12?
            # Wait: if s_hpd == 0 (truth is the mode) and q_hpd > 0, truth is included!
            # In general, truth is at rank r* where sum_{i < r*} p_(i) = s_hpd.
            # The set stops at first index k with sum_{i <= k} p_(i) >= q_hpd.
            # Thus r* <= k iff sum_{i <= r*-1} p_(i) < q_hpd, i.e., s_hpd < q_hpd!
            cov = float((r["s_hpd"] < q_hpd + 1e-12).mean())
            w_deg = float(((idx + 1) * cell_deg).mean())
        rows.append(dict(room=r["room"], recording=r["recording"], condition=r["condition"],
                         n=r["n"], coverage=cov, width_deg=w_deg))
    return pd.DataFrame(rows)


def fed_histogram_quantile(room_dists, target_level, bins=200, lo=0.0, hi=1.0, dp_eps=None, rng=None):
    """1-round Federated Quantized Histogram Conformal Calibration (optional LDP Laplace noise).

    Each room r computes a B-bin normalized histogram h_r of its local scores (weights sum to 1),
    optionally adds Laplace(2/(eps*n_eff)) or Gaussian noise (here room-level sensitivity is 1/K
    for global aggregation, or per-client DP on histogram), and sends ONLY B floats (800 bytes) in 1 round!
    Server sums histograms -> global CDF -> returns upper edge of first bin >= target_level.
    """
    edges = np.linspace(lo, hi, bins + 1)
    K = len(room_dists)
    agg_cdf = np.zeros(bins, dtype=float)
    for s, w in room_dists:
        # Cumulative mass up to each upper bin edge edges[1:]
        # Exact upper-bound histogram ensures zero under-coverage from discretization!
        idx = np.clip(np.searchsorted(edges[1:], s, side="left"), 0, bins - 1)
        hist = np.bincount(idx, weights=w, minlength=bins)
        cdf = np.cumsum(hist)
        cdf[-1] = 1.0
        if dp_eps is not None:
            # Room-level central DP equivalent via local noise: sensitivity of one room's CDF entry is 1/K
            # Wait: for monotonic CDF under user-level DP, tree/binary mechanism or direct Laplace on histogram
            # with L1 sensitivity 2 per room -> noise scale 2 / (K * dp_eps) on the aggregated histogram
            noise = rng.laplace(0.0, 2.0 / (K * dp_eps), size=bins)
            hist_dp = np.maximum(0.0, hist + noise)
            if hist_dp.sum() > 0:
                hist_dp /= hist_dp.sum()
            cdf = np.cumsum(hist_dp)
            cdf[-1] = 1.0
        agg_cdf += cdf / K
    pos = np.searchsorted(agg_cdf, target_level - 1e-12, side="left")
    if pos >= bins:
        return hi
    return float(edges[pos + 1])


def run_ablation(stream="strong_stack_multi"):
    recs = collect_with_truth(stream=stream, stages=("dev", "formal"))
    formal_recs = [r for r in recs if r["stage"] == "formal"]
    dev_recs = [r for r in recs if r["stage"] == "dev"]
    formal_rooms = sorted({r["room"] for r in formal_recs})

    print(f"\n================ ABLATION: {stream} (13 formal rooms LORO, K=15 with dev) ================")
    for lv in (0.8, 0.9):
        k_lv = proto.LEVELS.index(lv)
        all_rows = []
        for test_room in formal_rooms:
            test_recs = [r for r in formal_recs if r["room"] == test_room]
            pool = dev_recs + [r for r in formal_recs if r["room"] != test_room]  # K = 15 rooms
            K = len({r["room"] for r in pool})
            lv_fs = min(1.0, ((K + 1) / K) * lv)

            # 1. Raw symmetric arc
            df = proto.eval_method_on_recs(test_recs, lambda r: r["radii"][:, k_lv])
            df["method"] = "1_raw_sym"
            all_rows.append(df)

            # 2. Raw HPD set
            df = hpd_eval(test_recs, lv)
            df["method"] = "2_raw_hpd"
            all_rows.append(df)

            # 3. FedCP-Const (fs)
            d_const = proto.build_room_distributions(pool, lambda r: r["error"])
            q_c = proto.fed_binary_search_quantile(list(d_const.values()), lv_fs, 0.0, np.pi, 18)
            df = proto.eval_method_on_recs(test_recs, lambda r, q=q_c: np.full(r["n"], q))
            df["method"] = "3_fed15_const_fs"
            all_rows.append(df)

            # 4. FedCP-Mul (fs)
            d_mul = proto.build_room_distributions(pool, lambda r: r["error"] / r["radii"][:, k_lv])
            q_m = max(1.0, proto.fed_binary_search_quantile(list(d_mul.values()), lv_fs, 0.0, 60.0, 18))
            df = proto.eval_method_on_recs(test_recs, lambda r, q=q_m: np.minimum(np.pi, r["radii"][:, k_lv] * q))
            df["method"] = "4_fed15_mul_fs"
            all_rows.append(df)

            # 5. FedCP-SymCDF (nom & fs, bisection & 1-round 200-bin hist)
            d_cdf = proto.build_room_distributions(pool, lambda r: r["s_cdf"])
            q_cdf_nom = proto.fed_binary_search_quantile(list(d_cdf.values()), lv, 0.0, 1.0, 16)
            q_cdf_fs = proto.fed_binary_search_quantile(list(d_cdf.values()), lv_fs, 0.0, 1.0, 16)
            q_cdf_h1 = fed_histogram_quantile(list(d_cdf.values()), lv_fs, bins=200)
            for tag, q in (("5a_fed15_symcdf_nom", q_cdf_nom), ("5b_fed15_symcdf_fs", q_cdf_fs), ("5c_fed15_symcdf_1rnd", q_cdf_h1)):
                df = proto.eval_method_on_recs(test_recs, lambda r, q=q: proto.arc_radius_from_cdf_threshold(r["point"], r["posterior"], q))
                df["method"] = tag
                all_rows.append(df)

            # 6. FedCP-HPD (nom & fs & 1-round 200-bin hist)
            d_hpd = proto.build_room_distributions(pool, lambda r: r["s_hpd"])
            q_hpd_nom = proto.fed_binary_search_quantile(list(d_hpd.values()), lv, 0.0, 1.0, 16)
            q_hpd_fs = proto.fed_binary_search_quantile(list(d_hpd.values()), lv_fs, 0.0, 1.0, 16)
            q_hpd_h1 = fed_histogram_quantile(list(d_hpd.values()), lv_fs, bins=200)
            for tag, q in (("6a_fed15_hpd_nom", q_hpd_nom), ("6b_fed15_hpd_fs", q_hpd_fs), ("6c_fed15_hpd_1rnd", q_hpd_h1)):
                df = hpd_eval(test_recs, q)
                df["method"] = tag
                all_rows.append(df)

        res = pd.concat(all_rows, ignore_index=True)
        by_rm = res.groupby(["method", "room", "condition"])[["coverage", "width_deg"]].mean().groupby(["method", "room"]).mean()
        summary = by_rm.groupby("method").agg(
            cov_mean=("coverage", "mean"),
            cov_std=("coverage", "std"),
            cov_min=("coverage", "min"),
            rooms_ge_nom=("coverage", lambda s: int((s >= lv - 1e-9).sum())),
            width_deg=("width_deg", "mean"),
        )
        print(f"\n--- Nominal = {lv:.2f} ---")
        print(summary.round(3).to_string())


if __name__ == "__main__":
    for s in ("grid_multi", "strong_stack_multi"):
        run_ablation(s)
