"""Complete federated-system ablations and room-level paired analyses for Fed-CRC.

Reads ONLY the frozen dev+formal curves and the sealed eval outputs (no frozen files modified,
no new parameters tuned on eval). Produces reproducible CSV/JSON summaries in
outputs/experiments/20261128-fedcrc/ablations/:
  1. client_scaling.csv       -- Effect of federation size K in {3, 5, 8, 12, 16} (subsampling from the
                                 16 calibration rooms, evaluated on the 7 unseen eval rooms).
  2. quantization_comm.csv    -- Communication-efficiency ablation: grid size B in {21, 51, 101, 201, 381}
                                 and 8-bit/16-bit/32-bit uniform quantization of client loss curves
                                 (payload per room from 21 bytes to 1,524 bytes; exact SecAgg sum).
  3. site_and_room_eval.csv   -- Unseen 7-room breakdown by recording site (Tokyo vs Tampere) and room.
  4. paired_width_eval.csv    -- Room-level exact sign-flip tests of Fed-CRC calibrated arc width:
                                 S/stack_multi vs S/stack_audio across conditions and nominal levels.
  5. summary.json             -- Compact machine-readable summary for manuscript tables and verification.

  python fed_crc_ablations.py
"""
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
CONFIRM = EXPERIMENTS / "20261126-confirm"
V3 = EXPERIMENTS / "20261127-optimize"
STRONG = EXPERIMENTS / "20261127-strong"
NOISE = EXPERIMENTS / "20261127-local/strong-noise"

sys.path[:0] = [str(CONFIRM), str(V3), str(STRONG), str(HERE)]
import fed_crc as fc               # noqa: E402
import frozen                      # noqa: E402
import strong                      # noqa: E402
from grid import difference        # noqa: E402
from stats import summary          # noqa: E402

# Apply the same runtime-only parser patch for Zenodo eval packaging quirks (read-only on disk).
sys.path.insert(0, str(EXPERIMENTS / "20261128-ops"))
import run_eval_scoring            # noqa: E402
run_eval_scoring.apply_runtime_patch()

OUT = HERE / "ablations"
RNG_SEED = 20261128


def load_eval_curves():
    """Load the 7 unseen evaluation rooms' monotone loss & width curves on fc.GRID using sealed tracks."""
    eval_dir = HERE / "eval"
    man_fed = json.loads((eval_dir / "tracks.json").read_text(encoding="utf-8"))["files"]
    man_v3 = json.loads((V3 / "eval/tracks.json").read_text(encoding="utf-8"))["files"]
    man_s = json.loads((STRONG / "eval/tracks.json").read_text(encoding="utf-8"))["files"]
    man_sn = json.loads((NOISE / "eval/tracks.json").read_text(encoding="utf-8"))["files"]
    room_map = frozen.rooms("eval")
    sites = strong.eval_sites()
    store = {est: {} for est in fc.ESTIMATORS}
    room_site = {}

    for rec, row in frozen.recordings("eval").items():
        room = room_map[rec]
        room_site[room] = sites[rec]
        name = f"{rec}.npz"
        if (
            frozen.sha256(eval_dir / name) != man_fed[name]
            or frozen.sha256(V3 / "eval" / name) != man_v3[name]
            or frozen.sha256(STRONG / "eval" / name) != man_s[name]
            or frozen.sha256(NOISE / "eval" / name) != man_sn[name]
        ):
            raise ValueError(f"Sealed track hash mismatch on {rec}")
        targets, _ = frozen.labels("eval", {**row, "room": room})
        with (
            np.load(eval_dir / name, allow_pickle=False) as f_fed,
            np.load(V3 / "eval" / name, allow_pickle=False) as f_v3,
            np.load(STRONG / "eval" / name, allow_pickle=False) as f_s,
            np.load(NOISE / "eval" / name, allow_pickle=False) as f_sn,
        ):
            for cond in fc.CONDITIONS:
                frame = f_fed[f"{cond}/frame"]
                target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in frame])
                for est in fc.ESTIMATORS:
                    if est == "grid_multi":
                        point = f_v3[f"{cond}/grid_multi"]
                    elif cond in ("clean", "occlusion"):
                        point = f_s[f"{cond}/{est}"]
                    else:
                        point = f_sn[f"{cond}/{est}"]
                    valid = np.isfinite(target) & np.isfinite(point)
                    if not valid.any():
                        continue
                    err = np.abs(difference(point[valid], target[valid]))
                    rad = f_fed[f"{cond}/{est}/radius_raw"][valid]
                    store[est].setdefault(room, []).append((cond, err, rad))

    curves = {est: {"pooled": {}, **{c: {} for c in fc.CONDITIONS}} for est in fc.ESTIMATORS}
    for est in fc.ESTIMATORS:
        for room, recs in store[est].items():
            curves[est]["pooled"][room] = fc.client_curves(recs)
            for cond in fc.CONDITIONS:
                curves[est][cond][room] = fc.client_curves([x for x in recs if x[0] == cond])
    return curves, room_site


def load_cal_curves():
    """Load the 16 calibration rooms' monotone loss & width curves on fc.GRID."""
    store, sites = fc.collect_dev_and_formal()
    curves = {est: {"pooled": {}, **{c: {} for c in fc.CONDITIONS}} for est in fc.ESTIMATORS}
    for est in fc.ESTIMATORS:
        for room, recs in store[est].items():
            curves[est]["pooled"][room] = fc.client_curves(recs)
            for cond in fc.CONDITIONS:
                curves[est][cond][room] = fc.client_curves([x for x in recs if x[0] == cond])
    return curves, sites


def run_client_scaling(cal_curves, eval_curves):
    """Subsample K in {3, 5, 8, 12, 16} federated rooms from the 16 calibration rooms and evaluate on 7 unseen rooms."""
    rng = np.random.default_rng(RNG_SEED)
    cal_rooms = sorted(cal_curves["S/stack_multi"]["pooled"])
    eval_rooms = sorted(eval_curves["S/stack_multi"]["pooled"])
    rows = []

    for est in ("S/stack_multi", "grid_multi"):
        for scope in ("pooled", "noise"):
            for k_lvl, lvl in enumerate(fc.LEVELS):
                alpha = 1.0 - lvl
                cal_mat = np.stack([cal_curves[est][scope][r][0][k_lvl] for r in cal_rooms], axis=0)
                eval_l = np.stack([eval_curves[est][scope][r][0][k_lvl] for r in eval_rooms], axis=0)
                eval_w = np.stack([eval_curves[est][scope][r][1][k_lvl] for r in eval_rooms], axis=0)

                for k_clients in (3, 5, 8, 12, 16):
                    if k_clients == 16:
                        subsets = [list(range(16))]
                    else:
                        # 200 deterministic random client subsets (simulating partial participation / smaller federation)
                        subsets = [rng.choice(16, size=k_clients, replace=False) for _ in range(200)]

                    for method, finite_sample in (("fed_crc", True), ("fed_emp", False)):
                        covs, mins, ws, lams, sats = [], [], [], [], []
                        for sub in subsets:
                            lam, idx, sat = fc.crc_select(cal_mat[sub], alpha, finite_sample=finite_sample)
                            room_cov = 1.0 - eval_l[:, idx]
                            covs.append(float(room_cov.mean()))
                            mins.append(float(room_cov.min()))
                            ws.append(float(eval_w[:, idx].mean()))
                            lams.append(lam)
                            sats.append(float(sat))
                        rows.append(dict(
                            estimator=est, scope=scope, nominal=lvl, k_clients=k_clients,
                            calibration=method, trials=len(subsets),
                            mean_coverage=float(np.mean(covs)),
                            std_coverage=float(np.std(covs)),
                            p_meet_nominal=float(np.mean([c >= lvl - 1e-12 for c in covs])),
                            mean_min_room=float(np.mean(mins)),
                            mean_width_deg=float(np.mean(ws)),
                            std_width_deg=float(np.std(ws)),
                            mean_multiplier=float(np.mean(lams)),
                            sat_rate=float(np.mean(sats)),
                        ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "client_scaling.csv", index=False)
    return df


def run_quantization_comm(cal_curves, eval_curves):
    """Communication-cost & SecAgg quantization ablation: subgrids B and 8/16/32-bit integer quantization.

    With q-bit integer quantization of each room's monotone loss L_k(lambda) in [0, 1]:
      L_k_q = ceil(L_k * Q) / Q, where Q = 2^q - 1.
    Ceiling rounding is strictly conservative (L_k_q >= L_k everywhere) and stays integer-additive
    under secure aggregation (sum_k ceil(L_k * Q) mod M), preserving the finite-sample CRC guarantee!
    """
    cal_rooms = sorted(cal_curves["S/stack_multi"]["pooled"])
    eval_rooms = sorted(eval_curves["S/stack_multi"]["pooled"])
    configs = [
        ("B=381, float32 (exact)", 1, None, 4),
        ("B=381, uint16 (SecAgg)", 1, 16, 2),
        ("B=381, uint8 (SecAgg)", 1, 8, 1),
        ("B=191, uint8 (SecAgg)", 2, 8, 1),
        ("B=96, uint8 (SecAgg)", 4, 8, 1),
        ("B=39, uint8 (SecAgg)", 10, 8, 1),
        ("B=20, uint8 (SecAgg)", 20, 8, 1),
    ]
    rows = []
    for est in ("S/stack_multi", "grid_multi"):
        for scope in ("pooled", "noise"):
            for k_lvl, lvl in enumerate(fc.LEVELS):
                alpha = 1.0 - lvl
                cal_full = np.stack([cal_curves[est][scope][r][0][k_lvl] for r in cal_rooms], axis=0)
                eval_l = np.stack([eval_curves[est][scope][r][0][k_lvl] for r in eval_rooms], axis=0)
                eval_w = np.stack([eval_curves[est][scope][r][1][k_lvl] for r in eval_rooms], axis=0)

                for label, stride, bits, nbytes in configs:
                    grid_idx = np.arange(0, len(fc.GRID), stride)
                    if grid_idx[-1] != len(fc.GRID) - 1:
                        grid_idx = np.append(grid_idx, len(fc.GRID) - 1)
                    sub_grid = fc.GRID[grid_idx]
                    sub_cal = cal_full[:, grid_idx]
                    if bits is not None:
                        levels_q = (1 << bits) - 1
                        # Ceiling quantization preserves L_q >= L and exact integer SecAgg sum
                        sub_cal = np.ceil(np.clip(sub_cal, 0.0, 1.0) * levels_q - 1e-12) / levels_q
                    lam, sub_i, sat = fc.crc_select(sub_cal, alpha, grid=sub_grid, finite_sample=True)
                    orig_i = int(grid_idx[sub_i])
                    room_cov = 1.0 - eval_l[:, orig_i]
                    rows.append(dict(
                        estimator=est, scope=scope, nominal=lvl, config=label,
                        grid_points=len(grid_idx), bits=bits or 32,
                        bytes_per_room=int(len(grid_idx) * nbytes),
                        multiplier=lam, saturated=sat,
                        eval_coverage=float(room_cov.mean()),
                        eval_min_room=float(room_cov.min()),
                        eval_width_deg=float(eval_w[:, orig_i].mean()),
                    ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "quantization_comm.csv", index=False)
    return df


def run_eval_breakdowns():
    """Site/room breakdown and room-level paired width reduction tests on the 7 unseen evaluation rooms."""
    df = pd.read_csv(HERE / "eval/uncertainty-recordings.csv")

    # 1. Site breakdown (Tokyo vs Tampere) on pooled & noise
    by_rc = df.groupby(["estimator", "scope_kind", "calibration", "nominal", "condition", "site", "room"])[
        ["coverage", "width_deg"]
    ].mean().reset_index()

    site_rows = []
    # Pooled across conditions per room, then averaged across rooms within site
    pooled = by_rc[by_rc.scope_kind == "pooled"].groupby(
        ["estimator", "calibration", "nominal", "site", "room"]
    )[["coverage", "width_deg"]].mean().reset_index()
    for (est, cal, nom, site), g in pooled.groupby(["estimator", "calibration", "nominal", "site"]):
        site_rows.append(dict(
            scope="pooled", estimator=est, calibration=cal, nominal=nom, site=site,
            rooms=int(g.room.nunique()), coverage=float(g.coverage.mean()),
            min_room_coverage=float(g.coverage.min()), width_deg=float(g.width_deg.mean()),
        ))
    # Rotor noise condition per site
    noise = by_rc[(by_rc.scope_kind == "cond") & (by_rc.condition == "noise")]
    for (est, cal, nom, site), g in noise.groupby(["estimator", "calibration", "nominal", "site"]):
        site_rows.append(dict(
            scope="noise", estimator=est, calibration=cal, nominal=nom, site=site,
            rooms=int(g.room.nunique()), coverage=float(g.coverage.mean()),
            min_room_coverage=float(g.coverage.min()), width_deg=float(g.width_deg.mean()),
        ))
    site_df = pd.DataFrame(site_rows)
    site_df.to_csv(OUT / "site_eval.csv", index=False)

    # 2. Room-level exact sign-flip tests of Fed-CRC calibrated arc width: S/stack_multi - S/stack_audio
    pair_rows = []
    for scope in ("pooled", "cond"):
        conds = ["all"] if scope == "pooled" else list(fc.CONDITIONS)
        for nom in fc.LEVELS:
            for cond in conds:
                sub = df[(df.scope_kind == scope) & (df.calibration == "fed_crc") & (df.nominal == nom)]
                if cond != "all":
                    sub = sub[sub.condition == cond]
                    a = sub[sub.estimator == "S/stack_multi"].set_index(["recording", "room"])[["coverage", "width_deg"]]
                    b = sub[sub.estimator == "S/stack_audio"].set_index(["recording", "room"])[["coverage", "width_deg"]]
                else:
                    a = sub[sub.estimator == "S/stack_multi"].groupby(["recording", "room"])[["coverage", "width_deg"]].mean()
                    b = sub[sub.estimator == "S/stack_audio"].groupby(["recording", "room"])[["coverage", "width_deg"]].mean()
                idx = a.index.intersection(b.index)
                recs = [{"recording": rec, "room": rm, "dw": float(a.loc[(rec, rm), "width_deg"] - b.loc[(rec, rm), "width_deg"])}
                        for rec, rm in idx]
                st = summary(recs, "dw")
                ca = sub[sub.estimator == "S/stack_multi"].groupby(["room", "condition"]).coverage.mean().groupby("room").mean().mean()
                cb = sub[sub.estimator == "S/stack_audio"].groupby(["room", "condition"]).coverage.mean().groupby("room").mean().mean()
                wa = sub[sub.estimator == "S/stack_multi"].groupby(["room", "condition"]).width_deg.mean().groupby("room").mean().mean()
                wb = sub[sub.estimator == "S/stack_audio"].groupby(["room", "condition"]).width_deg.mean().groupby("room").mean().mean()
                pair_rows.append(dict(
                    scope=scope, condition=cond, nominal=nom,
                    multi_coverage=float(ca), multi_width_deg=float(wa),
                    audio_coverage=float(cb), audio_width_deg=float(wb),
                    delta_width_deg=float(st["point"]), ci_low=float(st["low"]), ci_high=float(st["high"]),
                    p=float(st["p"]), rooms_narrowed=int(st["rooms_negative"]), rooms=int(st["rooms"]),
                ))
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(OUT / "paired_width_eval.csv", index=False)
    return site_df, pair_df


def main():
    fc.verify()
    OUT.mkdir(parents=True, exist_ok=True)
    cal_curves, _ = load_cal_curves()
    eval_curves, _ = load_eval_curves()

    scaling = run_client_scaling(cal_curves, eval_curves)
    quant = run_quantization_comm(cal_curves, eval_curves)
    site_df, pair_df = run_eval_breakdowns()

    print("=== 1. Client Scaling (S/stack_multi, pooled & noise, nominal=0.8) ===")
    print(scaling[(scaling.estimator == "S/stack_multi") & (scaling.nominal == 0.8)][
        ["scope", "k_clients", "calibration", "mean_coverage", "std_coverage", "p_meet_nominal", "mean_width_deg", "sat_rate"]
    ].round(3).to_string(index=False))

    print("\n=== 2. Quantization & Communication (S/stack_multi, pooled & noise, nominal=0.8) ===")
    print(quant[(quant.estimator == "S/stack_multi") & (quant.nominal == 0.8)][
        ["scope", "config", "bytes_per_room", "multiplier", "eval_coverage", "eval_width_deg"]
    ].round(3).to_string(index=False))

    print("\n=== 3. Eval Site Breakdown (S/stack_multi, nominal=0.8) ===")
    print(site_df[(site_df.estimator == "S/stack_multi") & (site_df.nominal == 0.8)][
        ["scope", "site", "rooms", "calibration", "coverage", "min_room_coverage", "width_deg"]
    ].round(3).to_string(index=False))

    print("\n=== 4. Paired Width Contrast S/stack_multi - S/stack_audio (Fed-CRC, 7 eval rooms) ===")
    print(pair_df.round(3).to_string(index=False))

    summary_obj = dict(
        fed_crc_verified=True,
        files_written=[p.name for p in sorted(OUT.glob("*.csv"))],
    )
    (OUT / "summary.json").write_text(json.dumps(summary_obj, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
