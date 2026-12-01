"""Federated room-level conformal risk control (Fed-CRC) for circular posterior credible arcs.

Supplementary uncertainty calibration for the same training-free circular posterior filter used in
protocol v4. No trajectory, point estimate, or confirmatory step is altered.

Each room acts as one privacy-preserving client: it evaluates its own monotone miscoverage curve
L_k(lambda) on a shared multiplier grid and shares only that 1-D vector (compatible with secure
aggregation; no raw audio, video, or frame-level labels leave the room). The coordinator selects

    lambda_hat = inf { lambda in G : (sum_{k=1}^K L_k(lambda) + 1) / (K + 1) <= alpha },

which guarantees E[L_{K+1}(lambda_hat)] <= alpha for an exchangeable unseen room under room-level
conformal risk control (Angelopoulos et al., 2024), without frame-level pseudo-replication.

  python fed_crc.py develop                 16 dev+formal rooms: LORO diagnostic, site split, K=16 fit
  python fed_crc.py freeze | verify         local pre-label hash record
  python fed_crc.py tracks --stage eval     seal label-free raw and Fed-CRC arcs on 79 eval clips
  python fed_crc.py score --stage eval      evaluate on 7 unseen eval rooms (after v4 scoring starts)
"""
import argparse
from datetime import datetime, timezone
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
V3 = EXPERIMENTS / "20261127-optimize"
V4 = EXPERIMENTS / "20261128-v4"
STRONG = EXPERIMENTS / "20261127-strong"
NOISE = EXPERIMENTS / "20261127-local/strong-noise"
COV = EXPERIMENTS / "20261128-coverage"

sys.path[:0] = [str(EXPERIMENTS / "20261126-confirm"), str(V3), str(STRONG)]
import frozen                                    # noqa: E402
import methods                                   # noqa: E402
import optimization as v3                        # noqa: E402
import strong                                    # noqa: E402
from grid import difference                      # noqa: E402

LEVELS = (0.5, 0.8, 0.9)                         # 0.95 is omitted: 1/(16+1) = 0.0588 > 0.05 makes K=16 vacuous
GRID = np.round(np.linspace(1.0, 20.0, 381), 6)  # 0.05 steps, 381 floats (~1.5 KB per room per curve)
ESTIMATORS = ("S/stack_multi", "S/stack_audio", "grid_multi")
CONDITIONS = frozen.CONDITIONS


def labels_present():
    return any((frozen.EVAL_ARCHIVES / name).exists() for name in frozen.EVAL_MD5)


def strong_readout_rule():
    return json.loads((STRONG / "selection.json").read_text(encoding="utf-8"))["readout"]


def raw_strong(split, condition, recording):
    folder = STRONG / "raw" / split if condition in ("clean", "occlusion") else NOISE / "raw" / split
    with np.load(folder / f"{recording}.npz", allow_pickle=False) as archive:
        return dict(archive)


def estimator_arcs(estimator, cache, split, condition, recording, rule):
    """Point estimate and raw symmetric credible radii at LEVELS for one recording and condition."""
    frame, cand = cache["frame"], cache["cand_geom"]
    if estimator == "grid_multi":
        az = cache["audio"]
        density = methods.acoustic(az) * methods.visual(cand)
    elif estimator == "S/stack_multi":
        az = strong.readout(raw_strong(split, condition, recording), frame, rule)
        density = methods.acoustic(az) * methods.visual(cand)
    elif estimator == "S/stack_audio":
        az = strong.readout(raw_strong(split, condition, recording), frame, rule)
        density = methods.acoustic(az)
    else:
        raise ValueError(f"Unknown estimator: {estimator}")
    point, posterior = v3.posterior_filter(frame, az, density)
    return frame, point, v3.credible_radius(point, posterior, levels=LEVELS)


def client_curves(records, grid=GRID):
    """Compute one room's monotone miscoverage and width curves for each level (local client step).

    records: list of (condition, error_rad, radius_raw_matrix) for recordings in this room.
    Each condition has equal weight, and each recording within a condition has equal weight.
    Returns (loss_by_level, width_by_level) of shape (len(LEVELS), len(grid)).
    """
    by_cond = {}
    for condition, error, radius in records:
        by_cond.setdefault(condition, []).append((error, radius))
    cond_losses, cond_widths = [], []
    for condition in sorted(by_cond):
        rec_losses, rec_widths = [], []
        for error, radius in by_cond[condition]:
            # shape: (len(LEVELS), len(grid))
            lvl_l, lvl_w = [], []
            for k in range(len(LEVELS)):
                r_cal = np.minimum(np.pi, radius[:, k:k + 1] * grid[None, :])
                lvl_l.append((error[:, None] > r_cal + 1e-12).mean(axis=0))
                lvl_w.append(np.rad2deg(2.0 * r_cal).mean(axis=0))
            rec_losses.append(np.stack(lvl_l, axis=0))
            rec_widths.append(np.stack(lvl_w, axis=0))
        cond_losses.append(np.mean(rec_losses, axis=0))
        cond_widths.append(np.mean(rec_widths, axis=0))
    return np.mean(cond_losses, axis=0), np.mean(cond_widths, axis=0)


def crc_select(room_losses, alpha, grid=GRID, finite_sample=True):
    """Server-side aggregation over K client curves; returns (multiplier, grid_index, saturated).

    room_losses: array of shape (K, len(grid)) with values in [0, 1], monotone non-increasing along grid.
    With finite_sample=True, selects inf{lambda: (sum L_k(lambda) + 1) / (K + 1) <= alpha}.
    With finite_sample=False, selects inf{lambda: mean L_k(lambda) <= alpha} (empirical FedAvg baseline).
    """
    curves = np.asarray(room_losses, dtype=float)
    if curves.ndim != 2 or curves.shape[0] == 0 or curves.shape[1] != len(grid):
        raise ValueError("room_losses must have shape (K, len(grid)) with K >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    k_rooms = curves.shape[0]
    risk = (curves.sum(axis=0) + 1.0) / (k_rooms + 1.0) if finite_sample else curves.mean(axis=0)
    feasible = np.flatnonzero(risk <= alpha + 1e-12)
    if len(feasible):
        idx = int(feasible[0])
        return float(grid[idx]), idx, False
    return float(grid[-1]), len(grid) - 1, True


def collect_dev_and_formal():
    """Load all 16 dev+formal rooms (no eval data touched) and verify points match sealed trajectories."""
    rule = strong_readout_rule()
    index = frozen.index()
    store = {est: {} for est in ESTIMATORS}
    sites = {}
    for stage in ("dev", "formal"):
        room_map = frozen.rooms(stage)
        for rec, row in frozen.recordings(stage).items():
            room = room_map[rec]
            sites[room] = index[rec]["site"]
            targets, _ = frozen.labels(stage, {**row, "room": room})
            sealed_v3 = np.load(V3 / stage / f"{rec}.npz", allow_pickle=False) if stage == "formal" else None
            sealed_s = np.load(STRONG / stage / f"{rec}.npz", allow_pickle=False) if stage == "formal" else None
            sealed_sn = np.load(NOISE / stage / f"{rec}.npz", allow_pickle=False) if stage == "formal" else None
            try:
                for cond, cache in frozen.cached(stage, rec).items():
                    frame = cache["frame"]
                    target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in frame])
                    for est in ESTIMATORS:
                        f_est, point, rad = estimator_arcs(est, cache, "dev", cond, rec, rule)
                        np.testing.assert_array_equal(f_est, frame)
                        if stage == "formal":
                            if est == "grid_multi":
                                np.testing.assert_array_equal(point, sealed_v3[f"{cond}/grid_multi"])
                            elif cond in ("clean", "occlusion"):
                                np.testing.assert_array_equal(point, sealed_s[f"{cond}/{est}"])
                            else:
                                np.testing.assert_array_equal(point, sealed_sn[f"{cond}/{est}"])
                        valid = np.isfinite(target) & np.isfinite(point)
                        if not valid.any():
                            continue
                        err = np.abs(difference(point[valid], target[valid]))
                        store[est].setdefault(room, []).append((cond, err, rad[valid]))
            finally:
                for handle in (sealed_v3, sealed_s, sealed_sn):
                    if handle is not None:
                        handle.close()
    return store, sites


def develop():
    if (HERE / "freeze.json").exists():
        raise RuntimeError("Development is closed after freezing")
    out = HERE / "dev"
    out.mkdir(parents=True, exist_ok=True)
    store, sites = collect_dev_and_formal()
    rooms_all = sorted(sites)
    formal_rooms = [r for r in rooms_all if r not in v3.DEV_ROOMS]
    dev_rooms = sorted(v3.DEV_ROOMS)
    if len(rooms_all) != 16 or len(formal_rooms) != 13:
        raise ValueError(f"Expected 16 total (13 formal) rooms, got {len(rooms_all)} ({len(formal_rooms)})")

    # Compute client curves per (estimator, scope, room), where scope is 'pooled' or each condition
    scopes = ("pooled",) + CONDITIONS
    loro_rows = []
    cross_site_rows = []
    fitted = {
        "levels": list(LEVELS),
        "grid": {"min": float(GRID[0]), "max": float(GRID[-1]), "step": float(GRID[1] - GRID[0]), "size": len(GRID)},
        "communication_bytes_per_room_per_level": int(len(GRID) * 4),
        "calibration_rooms": rooms_all,
        "calibration_room_count": len(rooms_all),
        "guarantee": "E[L_{K+1}(lambda_hat)] <= alpha for an exchangeable unseen room (K=16); "
                     "13 formal rooms were inspected during v4 development, so eval (7 new rooms) is the unseen test.",
        "multipliers": {},
    }

    for est in ESTIMATORS:
        fitted["multipliers"][est] = {}
        for scope in scopes:
            losses, widths = {}, {}
            for room in rooms_all:
                recs = store[est][room] if scope == "pooled" else [x for x in store[est][room] if x[0] == scope]
                losses[room], widths[room] = client_curves(recs)

            fitted["multipliers"][est][scope] = {}
            for k, lvl in enumerate(LEVELS):
                alpha = 1.0 - lvl
                # Full K=16 fit (to be frozen for unseen 7 eval rooms)
                all_curves = np.stack([losses[r][k] for r in rooms_all], axis=0)
                lam_crc, _, sat_crc = crc_select(all_curves, alpha, finite_sample=True)
                lam_emp, _, sat_emp = crc_select(all_curves, alpha, finite_sample=False)
                dev3_curves = np.stack([losses[r][k] for r in dev_rooms], axis=0)
                lam_d3, idx_d3, _ = crc_select(dev3_curves, alpha, finite_sample=False)
                fitted["multipliers"][est][scope][str(lvl)] = {
                    "fed_crc": lam_crc,
                    "fed_crc_saturated": sat_crc,
                    "fed_emp": lam_emp,
                    "fed_emp_saturated": sat_emp,
                    "dev3_emp": lam_d3,
                }

                # LORO diagnostic over the 13 formal rooms (calibrating on the other K=15 rooms)
                for room in formal_rooms:
                    cal = [r for r in rooms_all if r != room]
                    cal_curves = np.stack([losses[r][k] for r in cal], axis=0)
                    lam_c, idx_c, _ = crc_select(cal_curves, alpha, finite_sample=True)
                    lam_e, idx_e, _ = crc_select(cal_curves, alpha, finite_sample=False)
                    for method_name, idx, lam in (
                        ("raw", 0, 1.0),
                        ("dev3_emp", idx_d3, lam_d3),
                        ("fed_emp", idx_e, lam_e),
                        ("fed_crc", idx_c, lam_c),
                    ):
                        loro_rows.append(dict(
                            estimator=est, scope=scope, nominal=lvl, room=room, site=sites[room],
                            calibration=method_name, multiplier=lam,
                            coverage=float(1.0 - losses[room][k, idx]),
                            width_deg=float(widths[room][k, idx]),
                        ))

                # Cross-site boundary check (pooled only, to keep reporting concise)
                if scope == "pooled":
                    tau = [r for r in rooms_all if sites[r] == "tau"]
                    sony = [r for r in rooms_all if sites[r] == "sony"]
                    for label, cal_r, test_r in (("tau_to_sony", tau, sony), ("sony_to_tau", sony, tau)):
                        cal_curves = np.stack([losses[r][k] for r in cal_r], axis=0)
                        lam_c, idx_c, sat_c = crc_select(cal_curves, alpha, finite_sample=True)
                        cross_site_rows.append(dict(
                            estimator=est, transfer=label, cal_rooms=len(cal_r), test_rooms=len(test_r),
                            nominal=lvl, multiplier=lam_c, saturated=sat_c,
                            raw_coverage=float(np.mean([1.0 - losses[r][k, 0] for r in test_r])),
                            fed_crc_coverage=float(np.mean([1.0 - losses[r][k, idx_c] for r in test_r])),
                            fed_crc_min_room=float(np.min([1.0 - losses[r][k, idx_c] for r in test_r])),
                            fed_crc_width_deg=float(np.mean([widths[r][k, idx_c] for r in test_r])),
                        ))

    v3.write_json(out / "calibration.json", fitted)
    loro = pd.DataFrame(loro_rows)
    loro.to_csv(out / "loro-rooms.csv", index=False)
    summary = loro.groupby(["estimator", "scope", "nominal", "calibration"]).agg(
        coverage=("coverage", "mean"),
        min_room_coverage=("coverage", "min"),
        rooms_meeting_nominal=("coverage", lambda s: int((s >= loro.loc[s.index, "nominal"] - 1e-12).sum())),
        width_deg=("width_deg", "mean"),
        mean_multiplier=("multiplier", "mean"),
    ).reset_index()
    summary.to_csv(out / "loro-summary.csv", index=False)
    cross = pd.DataFrame(cross_site_rows)
    cross.to_csv(out / "cross-site.csv", index=False)

    print("Pooled LORO summary (13 formal rooms, K=15 cal rooms):")
    print(summary[summary.scope == "pooled"].to_string(index=False))
    print("\nCross-site transfer (pooled):")
    print(cross.to_string(index=False))


def freeze():
    if (HERE / "freeze.json").exists():
        raise FileExistsError("Already frozen")
    if labels_present():
        raise RuntimeError("Evaluation labels already exist; cannot claim a pre-label freeze")
    v3.verify()
    v4_spec = json.loads((V4 / "freeze.json").read_text(encoding="utf-8"))
    for name, digest in v4_spec["files"].items():
        if frozen.sha256(V4 / name) != digest:
            raise ValueError(f"Version-4 file changed: {name}")
    v3.write_json(HERE / "freeze.json", dict(
        frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        registration="local hash record; supplementary federated room-level conformal calibration, outside the v4 confirmatory family",
        evaluation_labels_present=False,
        v3_freeze_sha256=frozen.sha256(V3 / "freeze.json"),
        v4_freeze_sha256=frozen.sha256(V4 / "freeze.json"),
        files={name: frozen.sha256(HERE / name) for name in (
            "fed_crc.py", "test_fed_crc.py", "dev/calibration.json", "dev/loro-rooms.csv", "dev/cross-site.csv"
        )},
    ))
    verify()
    print("Fed-CRC supplement frozen and verified")


def verify():
    v3.verify()
    spec = json.loads((HERE / "freeze.json").read_text(encoding="utf-8"))
    for name, digest in spec["files"].items():
        if frozen.sha256(HERE / name) != digest:
            raise ValueError(f"Changed after the Fed-CRC freeze: {name}")
    return spec


def tracks(stage):
    verify()
    if stage != "eval":
        raise ValueError("Tracks command is for the unseen evaluation stage")
    if labels_present():
        raise RuntimeError("Label-free generation must precede evaluation metadata download")
    out = HERE / stage
    out.mkdir(exist_ok=True)
    if (out / "tracks.json").exists():
        raise FileExistsError("Tracks already sealed")

    cal = json.loads((HERE / "dev/calibration.json").read_text(encoding="utf-8"))["multipliers"]
    rule = strong_readout_rule()
    man_v3 = json.loads((V3 / stage / "tracks.json").read_text(encoding="utf-8"))["files"]
    man_s = json.loads((STRONG / stage / "tracks.json").read_text(encoding="utf-8"))["files"]
    man_sn = json.loads((NOISE / stage / "tracks.json").read_text(encoding="utf-8"))["files"]
    raw_s = json.loads((STRONG / "raw-manifest.json").read_text(encoding="utf-8"))["eval"]
    raw_sn = json.loads((NOISE / "raw-manifest.json").read_text(encoding="utf-8"))["eval"]

    entries = {}
    names = frozen.recordings(stage)
    for number, rec in enumerate(names, 1):
        path = out / f"{rec}.npz"
        if path.exists():
            raise FileExistsError(f"Partial output exists: {path}")
        if frozen.sha256(V3 / stage / f"{rec}.npz") != man_v3[f"{rec}.npz"]:
            raise ValueError(f"Version-3 eval track hash mismatch: {rec}")
        if frozen.sha256(STRONG / stage / f"{rec}.npz") != man_s[f"{rec}.npz"]:
            raise ValueError(f"Strong eval track hash mismatch: {rec}")
        if frozen.sha256(NOISE / stage / f"{rec}.npz") != man_sn[f"{rec}.npz"]:
            raise ValueError(f"Strong-noise eval track hash mismatch: {rec}")
        if frozen.sha256(STRONG / "raw/eval" / f"{rec}.npz") != raw_s[f"{rec}.npz"]:
            raise ValueError(f"Strong raw eval hash mismatch: {rec}")
        if frozen.sha256(NOISE / "raw/eval" / f"{rec}.npz") != raw_sn[f"{rec}.npz"]:
            raise ValueError(f"Strong-noise raw eval hash mismatch: {rec}")

        arrays = {}
        with (
            np.load(V3 / stage / f"{rec}.npz", allow_pickle=False) as f_v3,
            np.load(STRONG / stage / f"{rec}.npz", allow_pickle=False) as f_s,
            np.load(NOISE / stage / f"{rec}.npz", allow_pickle=False) as f_sn,
        ):
            for cond, cache in frozen.cached(stage, rec).items():
                arrays[f"{cond}/frame"] = cache["frame"]
                for est in ESTIMATORS:
                    frame, point, raw_rad = estimator_arcs(est, cache, "eval", cond, rec, rule)
                    np.testing.assert_array_equal(frame, cache["frame"])
                    if est == "grid_multi":
                        np.testing.assert_array_equal(point, f_v3[f"{cond}/grid_multi"])
                    elif cond in ("clean", "occlusion"):
                        np.testing.assert_array_equal(point, f_s[f"{cond}/{est}"])
                    else:
                        np.testing.assert_array_equal(point, f_sn[f"{cond}/{est}"])

                    prefix = f"{cond}/{est}/"
                    arrays[prefix + "radius_raw"] = raw_rad
                    for scope_tag, scope_key in (("pooled", "pooled"), ("cond", cond)):
                        for method_key in ("dev3_emp", "fed_emp", "fed_crc"):
                            scales = np.array([cal[est][scope_key][str(lvl)][method_key] for lvl in LEVELS])
                            arrays[f"{prefix}radius_{scope_tag}_{method_key}"] = np.minimum(np.pi, raw_rad * scales[None, :])
        np.savez_compressed(path, **arrays)
        entries[path.name] = frozen.sha256(path)
        print(f"{stage} fed-crc arcs {number}/{len(names)}", flush=True)

    v3.write_json(out / "tracks.json", dict(
        stage=stage,
        estimators=list(ESTIMATORS),
        levels=list(LEVELS),
        files=entries,
        labels_used=False,
        freeze_sha256=frozen.sha256(HERE / "freeze.json"),
        sealed_at_utc=datetime.now(timezone.utc).isoformat(),
    ))
    print(f"Sealed {len(entries)} {stage} Fed-CRC arc files")


def score(stage):
    verify()
    if stage != "eval":
        raise ValueError("Score command is for the unseen evaluation stage")
    out = HERE / stage
    if (out / "uncertainty-recordings.csv").exists():
        raise FileExistsError("This stage was already scored")
    if not (V4 / "eval/score-started.json").exists():
        raise RuntimeError("The confirmatory scoring of version 4 comes first")

    manifest = json.loads((out / "tracks.json").read_text(encoding="utf-8"))["files"]
    man_v3 = json.loads((V3 / stage / "tracks.json").read_text(encoding="utf-8"))["files"]
    man_s = json.loads((STRONG / stage / "tracks.json").read_text(encoding="utf-8"))["files"]
    man_sn = json.loads((NOISE / stage / "tracks.json").read_text(encoding="utf-8"))["files"]
    room_map = frozen.rooms(stage)
    sites = strong.eval_sites()
    methods_to_score = (
        ("raw", "raw", "pooled"),
        ("pooled_dev3_emp", "dev3_emp", "pooled"),
        ("pooled_fed_emp", "fed_emp", "pooled"),
        ("pooled_fed_crc", "fed_crc", "pooled"),
        ("cond_dev3_emp", "dev3_emp", "cond"),
        ("cond_fed_emp", "fed_emp", "cond"),
        ("cond_fed_crc", "fed_crc", "cond"),
    )

    rows = []
    for rec, row in frozen.recordings(stage).items():
        path = out / f"{rec}.npz"
        if (
            frozen.sha256(path) != manifest[path.name]
            or frozen.sha256(V3 / stage / path.name) != man_v3[path.name]
            or frozen.sha256(STRONG / stage / path.name) != man_s[path.name]
            or frozen.sha256(NOISE / stage / path.name) != man_sn[path.name]
        ):
            raise ValueError(f"Trajectory hash mismatch: {rec}")
        targets, _ = frozen.labels(stage, {**row, "room": room_map[rec]})
        with (
            np.load(path, allow_pickle=False) as mine,
            np.load(V3 / stage / path.name, allow_pickle=False) as f_v3,
            np.load(STRONG / stage / path.name, allow_pickle=False) as f_s,
            np.load(NOISE / stage / path.name, allow_pickle=False) as f_sn,
        ):
            for cond in CONDITIONS:
                frame = mine[f"{cond}/frame"]
                target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in frame])
                for est in ESTIMATORS:
                    if est == "grid_multi":
                        point = f_v3[f"{cond}/grid_multi"]
                    elif cond in ("clean", "occlusion"):
                        point = f_s[f"{cond}/{est}"]
                    else:
                        point = f_sn[f"{cond}/{est}"]
                    valid = np.isfinite(target) & np.isfinite(point)
                    if not valid.any():
                        continue
                    error = np.abs(difference(point[valid], target[valid]))
                    for key, cal_name, scope_kind in methods_to_score:
                        radius = mine[f"{cond}/{est}/radius_{key}"][valid]
                        for k, lvl in enumerate(LEVELS):
                            rows.append(dict(
                                recording=rec, room=room_map[rec], site=sites[rec],
                                condition=cond, estimator=est, scope_kind=scope_kind,
                                calibration=cal_name, nominal=lvl, n=int(valid.sum()),
                                coverage=float((error <= radius[:, k] + 1e-12).mean()),
                                width_deg=float(np.rad2deg(2.0 * radius[:, k]).mean()),
                            ))

    table = pd.DataFrame(rows)
    table.to_csv(out / "uncertainty-recordings.csv", index=False)

    # Room-level summary: equal recordings per (room, condition), then equal rooms (and equal conditions for pooled)
    by_room_cond = table.groupby(["estimator", "scope_kind", "calibration", "nominal", "condition", "room"])[
        ["coverage", "width_deg"]
    ].mean().reset_index()
    by_room_cond.to_csv(out / "uncertainty-room-condition.csv", index=False)

    cond_summary = by_room_cond.groupby(["estimator", "scope_kind", "calibration", "nominal", "condition"]).agg(
        rooms=("room", "nunique"),
        coverage=("coverage", "mean"),
        min_room_coverage=("coverage", "min"),
        width_deg=("width_deg", "mean"),
    ).reset_index()
    cond_summary.to_csv(out / "uncertainty-by-condition.csv", index=False)

    pooled_room = by_room_cond[by_room_cond.scope_kind == "pooled"].groupby(
        ["estimator", "calibration", "nominal", "room"]
    )[["coverage", "width_deg"]].mean().reset_index()
    pooled_summary = pooled_room.groupby(["estimator", "calibration", "nominal"]).agg(
        rooms=("room", "nunique"),
        coverage=("coverage", "mean"),
        min_room_coverage=("coverage", "min"),
        width_deg=("width_deg", "mean"),
    ).reset_index()
    pooled_summary.to_csv(out / "uncertainty-summary.csv", index=False)
    print(pooled_summary.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("develop", "freeze", "verify", "tracks", "score"))
    parser.add_argument("--stage", choices=("eval",), default="eval")
    args = parser.parse_args()
    if args.command == "develop":
        develop()
    elif args.command == "freeze":
        freeze()
    elif args.command == "verify":
        verify()
        print("verified")
    elif args.command == "tracks":
        tracks(args.stage)
    else:
        score(args.stage)
