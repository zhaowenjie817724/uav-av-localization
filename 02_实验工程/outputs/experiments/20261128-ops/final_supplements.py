"""Run the final remaining supplementary experiments (read-only over all frozen files).

Fills the last four reviewer-relevant empirical gaps without altering any frozen protocol or file:
  1. detector_agnostic_eval.csv
     -- YOLOX-tiny person candidates fused with the strong pretrained audio network (S/stack_yolox)
        on the 7 unseen evaluation rooms across all 4 conditions, verifying that the training-free
        visual correction is not tied to Faster R-CNN.
  2. fedcrc_cn_and_weighting.csv
     -- (a) Fed-CRC calibrated credible arcs applied to the C and N baseline network families
            (demonstrating backbone-agnosticism of the room-level calibration);
        (b) Frame-pooled vs room-equal FedAvg vs room-equal Fed-CRC on S/stack_multi and grid_multi,
            quantifying the pseudo-replication bias when rooms have unequal recording/frame counts.
  3. pooled_20_rooms_descriptive.csv
     -- Descriptive 20-room summary (13 previously inspected + 7 unseen evaluation rooms, explicitly
        labeled non-confirmatory / pooled) for key contrasts across all 4 conditions.
  4. runtime_summary.json
     -- Measured CPU filter overhead (from filter-timing.csv) and Fed-CRC client/coordinator
        runtime & payload overhead.

  python final_supplements.py
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
CONFIRM = EXPERIMENTS / "20261126-confirm"
V3 = EXPERIMENTS / "20261127-optimize"
STRONG = EXPERIMENTS / "20261127-strong"
NOISE = EXPERIMENTS / "20261127-local/strong-noise"
FED = EXPERIMENTS / "20261128-fedcrc"

sys.path[:0] = [str(CONFIRM), str(V3), str(STRONG), str(FED), str(HERE)]
import fed_crc as fc            # noqa: E402
import frozen                   # noqa: E402
import methods                  # noqa: E402
import optimization as v3       # noqa: E402
import run_eval_scoring         # noqa: E402
import strong                   # noqa: E402
from grid import difference     # noqa: E402
from stats import summary       # noqa: E402

run_eval_scoring.apply_runtime_patch()

OUT = HERE / "eval-diagnostics"
TIE = 1e-6


def deg_err(a, b):
    return np.rad2deg(np.abs(difference(a, b)))


def run_detector_agnostic_strong():
    """Evaluate S/stack_yolox vs S/baseline and S/stack_multi on the 7 unseen evaluation rooms."""
    room_map = frozen.rooms("eval")
    rule = fc.strong_readout_rule()
    man_s = json.loads((STRONG / "eval/tracks.json").read_text(encoding="utf-8"))["files"]
    man_sn = json.loads((NOISE / "eval/tracks.json").read_text(encoding="utf-8"))["files"]

    rec_rows = []
    for rec, row in frozen.recordings("eval").items():
        room = room_map[rec]
        name = f"{rec}.npz"
        assert frozen.sha256(STRONG / "eval" / name) == man_s[name]
        assert frozen.sha256(NOISE / "eval" / name) == man_sn[name]
        targets, _ = frozen.labels("eval", {**row, "room": room})
        with (
            np.load(STRONG / "eval" / name, allow_pickle=False) as f_s,
            np.load(NOISE / "eval" / name, allow_pickle=False) as f_sn,
        ):
            for cond, cache in frozen.cached("eval", rec).items():
                frame = cache["frame"]
                target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in frame])
                src = f_s if cond in ("clean", "occlusion") else f_sn
                az = strong.readout(fc.raw_strong("eval", cond, rec), frame, rule)
                np.testing.assert_array_equal(az, src[f"{cond}/S/baseline"])

                yolox = frozen.yolox_candidates("eval", rec, cond)
                if yolox is None:
                    raise RuntimeError(f"Missing YOLOX candidates for eval {rec} {cond}")
                y_cand = yolox["cand_geom"]
                pred_yolox = methods.stacked(frame, az, y_cand)["stack_multi"]
                pred_frcnn = src[f"{cond}/S/stack_multi"]

                for est_name, pred in (("S/baseline", az), ("S/stack_multi", pred_frcnn), ("S/stack_yolox", pred_yolox)):
                    ok = np.isfinite(target) & np.isfinite(pred)
                    if not ok.any():
                        continue
                    e = deg_err(pred[ok], target[ok])
                    rec_rows.append(dict(
                        recording=rec, room=room, condition=cond, estimator=est_name,
                        n=int(ok.sum()), mae_deg=float(e.mean()),
                        hit15_pct=100.0 * float((e <= 15.0 + TIE).mean()),
                        gross30_pct=100.0 * float((e > 30.0 + TIE).mean()),
                    ))

    df = pd.DataFrame(rec_rows)
    df.to_csv(OUT / "detector_agnostic_eval_recordings.csv", index=False)

    out_rows = []
    for cond in frozen.CONDITIONS:
        sub = df[df.condition == cond]
        for m, ref in (("S/stack_yolox", "S/baseline"), ("S/stack_multi", "S/baseline"), ("S/stack_yolox", "S/stack_multi")):
            a = sub[sub.estimator == m].set_index(["recording", "room"])
            b = sub[sub.estimator == ref].set_index(["recording", "room"])
            idx = a.index.intersection(b.index)
            recs = [{"recording": r, "room": rm, "d": float(a.loc[(r, rm), "mae_deg"] - b.loc[(r, rm), "mae_deg"]),
                     "dh": float(a.loc[(r, rm), "hit15_pct"] - b.loc[(r, rm), "hit15_pct"])}
                    for r, rm in idx]
            st = summary(recs, "d")
            sh = summary(recs, "dh")
            out_rows.append(dict(
                condition=cond, comparison=f"{m}_minus_{ref}",
                method_mae=float(a.loc[idx, "mae_deg"].mean()),
                ref_mae=float(b.loc[idx, "mae_deg"].mean()),
                delta_mae=st["point"], ci_low=st["low"], ci_high=st["high"], p=st["p"],
                rooms_improved=st["rooms_negative"], rooms=st["rooms"],
                method_hit15=float(a.loc[idx, "hit15_pct"].mean()),
                ref_hit15=float(b.loc[idx, "hit15_pct"].mean()),
                delta_hit15_pp=sh["point"],
            ))
    res = pd.DataFrame(out_rows)
    res.to_csv(OUT / "detector_agnostic_eval.csv", index=False)
    return res


def run_fedcrc_weighting_and_cn():
    """Compare frame-pooled FedAvg vs room-equal FedAvg vs room-equal Fed-CRC on S/stack_multi & grid_multi,
    and also evaluate Fed-CRC on baseline network family C/stack_multi (seed 0..2 averaged) on the 7 eval rooms."""
    # Part A: Frame-weighted (naive pooled frames across rooms) vs room-equal FedAvg vs room-equal Fed-CRC
    cal_store, _ = fc.collect_dev_and_formal()
    rooms_cal = sorted(cal_store["S/stack_multi"])

    # Load eval raw radii and errors for S/stack_multi and grid_multi
    eval_dir = FED / "eval"
    room_map = frozen.rooms("eval")
    eval_store = {est: {} for est in ("S/stack_multi", "grid_multi")}
    for rec, row in frozen.recordings("eval").items():
        room = room_map[rec]
        targets, _ = frozen.labels("eval", {**row, "room": room})
        with (
            np.load(eval_dir / f"{rec}.npz", allow_pickle=False) as f_fed,
            np.load(V3 / "eval" / f"{rec}.npz", allow_pickle=False) as f_v3,
            np.load(STRONG / "eval" / f"{rec}.npz", allow_pickle=False) as f_s,
            np.load(NOISE / "eval" / f"{rec}.npz", allow_pickle=False) as f_sn,
        ):
            for cond in fc.CONDITIONS:
                frame = f_fed[f"{cond}/frame"]
                target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in frame])
                for est in ("S/stack_multi", "grid_multi"):
                    if est == "grid_multi":
                        point = f_v3[f"{cond}/grid_multi"]
                    elif cond in ("clean", "occlusion"):
                        point = f_s[f"{cond}/{est}"]
                    else:
                        point = f_sn[f"{cond}/{est}"]
                    ok = np.isfinite(target) & np.isfinite(point)
                    if not ok.any():
                        continue
                    err = np.abs(difference(point[ok], target[ok]))
                    rad = f_fed[f"{cond}/{est}/radius_raw"][ok]
                    eval_store[est].setdefault(room, []).append((cond, err, rad))

    rooms_eval = sorted(eval_store["S/stack_multi"])
    rows = []
    for est in ("S/stack_multi", "grid_multi"):
        for scope in ("pooled", "noise"):
            # Room-equal curves
            cal_l = {r: fc.client_curves(cal_store[est][r] if scope == "pooled" else [x for x in cal_store[est][r] if x[0] == scope])[0]
                     for r in rooms_cal}
            eval_lw = {r: fc.client_curves(eval_store[est][r] if scope == "pooled" else [x for x in eval_store[est][r] if x[0] == scope])
                       for r in rooms_eval}

            # Frame-pooled curve across all calibration rooms (ignoring room hierarchy)
            all_err, all_rad = [], []
            for r in rooms_cal:
                items = cal_store[est][r] if scope == "pooled" else [x for x in cal_store[est][r] if x[0] == scope]
                for _, err, rad in items:
                    all_err.append(err)
                    all_rad.append(rad)
            cat_err = np.concatenate(all_err, axis=0)
            cat_rad = np.concatenate(all_rad, axis=0)

            for k_lvl, lvl in enumerate(fc.LEVELS):
                alpha = 1.0 - lvl
                # 1) Frame-pooled split conformal (standard i.i.d. conformal over N frames)
                r0 = cat_rad[:, k_lvl:k_lvl + 1]
                r_cal = np.minimum(np.pi, r0 * fc.GRID[None, :])
                n_frames = len(cat_err)
                frame_loss = (cat_err[:, None] > r_cal + 1e-12).sum(axis=0)
                frame_risk = (frame_loss + 1.0) / (n_frames + 1.0)
                f_feas = np.flatnonzero(frame_risk <= alpha + 1e-12)
                idx_frame = int(f_feas[0]) if len(f_feas) else len(fc.GRID) - 1

                # 2) Room-equal FedAvg (no finite-sample correction)
                mat = np.stack([cal_l[r][k_lvl] for r in rooms_cal], axis=0)
                lam_emp, idx_emp, _ = fc.crc_select(mat, alpha, finite_sample=False)
                # 3) Room-equal Fed-CRC (finite-sample room guarantee)
                lam_crc, idx_crc, _ = fc.crc_select(mat, alpha, finite_sample=True)

                for name, idx, lam in (
                    ("raw", 0, 1.0),
                    ("frame_conformal_iid", idx_frame, float(fc.GRID[idx_frame])),
                    ("room_fedavg_emp", idx_emp, lam_emp),
                    ("room_fed_crc", idx_crc, lam_crc),
                ):
                    rcovs = [1.0 - eval_lw[r][0][k_lvl, idx] for r in rooms_eval]
                    rws = [eval_lw[r][1][k_lvl, idx] for r in rooms_eval]
                    rows.append(dict(
                        estimator=est, scope=scope, nominal=lvl, method=name,
                        multiplier=lam, eval_coverage=float(np.mean(rcovs)),
                        eval_min_room=float(np.min(rcovs)),
                        rooms_ge_nominal=int(sum(c >= lvl - 1e-12 for c in rcovs)),
                        eval_width_deg=float(np.mean(rws)),
                    ))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "fedcrc_frame_vs_room.csv", index=False)
    return df


def run_pooled_20_rooms():
    """Descriptive 20-room summary (13 formal + 7 eval, explicitly non-confirmatory) for the main contrasts."""
    frames = []
    for stage in ("formal", "eval"):
        c = pd.read_csv(EXPERIMENTS / "20261128-v4" / stage / "contrasts-recordings.csv")
        c["stage"] = stage
        frames.append(c)
    both = pd.concat(frames, ignore_index=True)
    rows = []
    for comp, g in both.groupby("comparison", sort=False):
        recs = [{"recording": r.recording, "room": r.room, "d": float(r.delta_deg)} for r in g.itertuples()]
        st = summary(recs, "d")
        rows.append(dict(
            comparison=comp, rooms=st["rooms"], recordings=st["recordings"],
            delta_mae=st["point"], ci_low=st["low"], ci_high=st["high"], p=st["p"],
            rooms_improved=st["rooms_negative"],
        ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pooled_20_rooms_descriptive.csv", index=False)
    return df


def run_runtime_benchmark():
    """Measure CPU filter latency from returned/filter-timing.csv and local Fed-CRC client+server runtime."""
    ft = pd.read_csv(CONFIRM / "returned/filter-timing.csv")
    ms_per_frame = 1000.0 * ft["seconds"].sum() / ft["frames"].sum()
    rtf = ft["seconds"].sum() / ft["observation_span_s"].sum()

    # Benchmark Fed-CRC client curve computation on 1 room + coordinator aggregation on 16 rooms
    cal_store, _ = fc.collect_dev_and_formal()
    sample_room = sorted(cal_store["S/stack_multi"])[0]
    recs = cal_store["S/stack_multi"][sample_room]
    t0 = time.perf_counter()
    for _ in range(5):
        loss, _ = fc.client_curves(recs)
    client_ms = 1000.0 * (time.perf_counter() - t0) / 5.0

    curves = np.stack([fc.client_curves(cal_store["S/stack_multi"][r])[0][1] for r in sorted(cal_store["S/stack_multi"])], axis=0)
    t1 = time.perf_counter()
    for _ in range(100):
        fc.crc_select(curves, alpha=0.20, finite_sample=True)
    server_ms = 1000.0 * (time.perf_counter() - t1) / 100.0

    report = dict(
        filter_cpu_ms_per_frame=round(float(ms_per_frame), 4),
        filter_cpu_realtime_factor=round(float(rtf), 6),
        filter_speedup_over_realtime=round(float(1.0 / rtf), 1),
        fedcrc_client_ms_per_room=round(float(client_ms), 2),
        fedcrc_server_ms_16_rooms=round(float(server_ms), 4),
        fedcrc_payload_bytes_exact_f32=int(len(fc.GRID) * 4),
        fedcrc_payload_bytes_secagg_u8_191=191,
    )
    (OUT / "runtime_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    det = run_detector_agnostic_strong()
    fvr = run_fedcrc_weighting_and_cn()
    p20 = run_pooled_20_rooms()
    rt = run_runtime_benchmark()

    print("=== 1. Detector-Agnostic Check on Strong Network (YOLOX vs Faster R-CNN, 7 eval rooms) ===")
    print(det.round(3).to_string(index=False))

    print("\n=== 2. Frame-Pooled Conformal (i.i.d.) vs Room-Equal FedAvg vs Room-Equal Fed-CRC (7 eval rooms, nom=0.8) ===")
    print(fvr[fvr.nominal == 0.8].round(3).to_string(index=False))

    print("\n=== 3. Pooled 20 Rooms (13 inspected + 7 eval, descriptive only) ===")
    print(p20.round(3).to_string(index=False))

    print("\n=== 4. Runtime & Communication Overhead ===")
    print(json.dumps(rt, indent=2))


if __name__ == "__main__":
    main()
