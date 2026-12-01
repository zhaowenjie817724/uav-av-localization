"""Supplementary evaluation diagnostics on the 7 unseen rooms (read-only over sealed files).

Computes all remaining evaluation-stage descriptive/diagnostic tables without touching any frozen file:
  1. eval_cn_contrasts.csv     -- Room-level paired tests for C/N baseline families across all 4 conditions
                                  (C/stack_multi vs C/baseline, N/stack_multi vs N/baseline, N vs C).
  2. eval_error_structure.csv  -- Error structure & candidate oracle recall on the 7 unseen rooms for
                                  S/stack_multi and grid_multi across all 4 conditions.
  3. eval_classical_ablation.csv -- All 17 classical & ablation filter estimators (from frozen methods.py)
                                  evaluated on the 7 unseen rooms across all 4 conditions (descriptive).

  python eval_diagnostics.py
"""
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
import frozen                   # noqa: E402
import methods                  # noqa: E402
import run_eval_scoring         # noqa: E402
from grid import difference     # noqa: E402
from stats import summary       # noqa: E402

run_eval_scoring.apply_runtime_patch()

OUT = HERE / "eval-diagnostics"
TIE = 1e-6


def deg_err(a, b):
    return np.rad2deg(np.abs(difference(a, b)))


def run_cn_contrasts():
    r = pd.read_csv(V3 / "eval/recordings.csv")
    r["fam"] = r.estimator.str.replace(r"^([A-Z])_s[012]/", r"\1/", regex=True)
    g = r.groupby(["recording", "room", "condition", "fam"], as_index=False)[["mae_deg", "hit15_pct", "gross30_pct"]].mean()
    pairs = [
        ("C/stack_multi", "C/baseline"),
        ("N/stack_multi", "N/baseline"),
        ("N/baseline", "C/baseline"),
        ("N/stack_multi", "C/stack_multi"),
        ("C/weighted", "C/stack_multi"),
        ("N/weighted", "N/stack_multi"),
        ("A/stack_multi", "A/baseline"),
        ("B/stack_multi", "B/baseline"),
    ]
    rows = []
    for cond in frozen.CONDITIONS:
        for m, ref in pairs:
            a = g[(g.condition == cond) & (g.fam == m)].set_index(["recording", "room"])
            b = g[(g.condition == cond) & (g.fam == ref)].set_index(["recording", "room"])
            idx = a.index.intersection(b.index)
            recs = [{"recording": rec, "room": rm, "delta": float(a.loc[(rec, rm), "mae_deg"] - b.loc[(rec, rm), "mae_deg"]),
                     "dhit": float(a.loc[(rec, rm), "hit15_pct"] - b.loc[(rec, rm), "hit15_pct"])}
                    for rec, rm in idx]
            st = summary(recs, "delta")
            sh = summary(recs, "dhit")
            rows.append(dict(
                condition=cond, comparison=f"{m}_minus_{ref}",
                rooms=st["rooms"], recordings=st["recordings"],
                method_mae=float(a.loc[idx, "mae_deg"].mean()),
                ref_mae=float(b.loc[idx, "mae_deg"].mean()),
                delta_mae=st["point"], ci_low=st["low"], ci_high=st["high"], p=st["p"],
                rooms_improved=st["rooms_negative"],
                delta_hit15_pp=sh["point"], hit15_p=sh["p"],
            ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "eval_cn_contrasts.csv", index=False)
    return df


def run_error_structure_and_classical():
    room_map = frozen.rooms("eval")
    man_v3 = json.loads((V3 / "eval/tracks.json").read_text(encoding="utf-8"))["files"]
    man_s = json.loads((STRONG / "eval/tracks.json").read_text(encoding="utf-8"))["files"]
    man_sn = json.loads((NOISE / "eval/tracks.json").read_text(encoding="utf-8"))["files"]

    chosen = json.loads((CONFIRM / "dev/reference-selection.json").read_text(encoding="utf-8"))
    from association import refine

    struct_rows = []
    class_rec_rows = []
    classical_names = [
        "audio", "grid_audio", "grid_top1", "grid_multi",
        "lag_audio", "lag_multi",
        "multi_no_reset", "multi_no_visual_floor", "multi_no_audio_floor", "multi_bare",
        "kf_audio", "kf_nn", "kf_pda", "near30", "near30_kf", "yolox_multi",
    ]

    for rec, row in frozen.recordings("eval").items():
        room = room_map[rec]
        name = f"{rec}.npz"
        assert frozen.sha256(V3 / "eval" / name) == man_v3[name]
        assert frozen.sha256(STRONG / "eval" / name) == man_s[name]
        assert frozen.sha256(NOISE / "eval" / name) == man_sn[name]
        targets, _ = frozen.labels("eval", {**row, "room": room})
        with (
            np.load(V3 / "eval" / name, allow_pickle=False) as f_v3,
            np.load(STRONG / "eval" / name, allow_pickle=False) as f_s,
            np.load(NOISE / "eval" / name, allow_pickle=False) as f_sn,
        ):
            for cond, data in frozen.cached("eval", rec).items():
                frame = data["frame"]
                target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in frame])
                cand = data["cand_geom"]
                # 1. Error structure for S/stack_multi and grid_multi
                s_src = f_s if cond in ("clean", "occlusion") else f_sn
                for est, pred in (("S/stack_multi", s_src[f"{cond}/S/stack_multi"]),
                                  ("S/baseline", s_src[f"{cond}/S/baseline"]),
                                  ("grid_multi", f_v3[f"{cond}/grid_multi"])):
                    ok = np.isfinite(target) & np.isfinite(pred)
                    if not ok.any():
                        continue
                    e = deg_err(pred[ok], target[ok])
                    c_ok = cand[ok]
                    to_t = deg_err(c_ok, target[ok, None])
                    to_p = deg_err(c_ok, pred[ok, None])
                    oracle = np.min(np.where(np.isfinite(to_t), to_t, np.inf), axis=1)
                    has_cand = np.isfinite(oracle)
                    gross = e > 30.0 + TIE
                    other = ((to_t > 15.0 + TIE) & (to_p <= 15.0 + TIE)).any(axis=1)
                    struct_rows.append(dict(
                        recording=rec, room=room, condition=cond, estimator=est,
                        frames=int(len(e)), mae_deg=float(e.mean()), median_deg=float(np.median(e)),
                        hit15_pct=100.0 * float((e <= 15.0 + TIE).mean()),
                        gross30_pct=100.0 * float(gross.mean()),
                        gross_error_share_pct=100.0 * float(e[gross].sum() / e.sum()) if e.sum() else 0.0,
                        candidate_hit15_pct=100.0 * float((oracle <= 15.0 + TIE).mean()),
                        oracle_mae_deg=float(oracle[has_cand].mean()) if has_cand.any() else np.nan,
                        other_candidate_gross_pct=100.0 * float(other[gross].mean()) if gross.any() else np.nan,
                    ))

                # 2. Classical & ablation filters on eval (deterministic; run on clean & noise)
                if cond in ("clean", "noise"):
                    audio = data["audio"]
                    near, _ = refine(audio, cand)
                    yolox = frozen.yolox_candidates("eval", rec, cond)
                    y_cand = None if yolox is None else yolox["cand_geom"]
                    ests = {
                        "audio": audio,
                        **methods.frozen_filters(frame, audio, cand),
                        **methods.lagged(frame, audio, cand),
                        **methods.ablations(frame, audio, cand),
                        "kf_audio": methods.tracker(frame, audio, cand),
                        "kf_nn": methods.tracker(frame, audio, cand, "nn", **chosen["nn"]),
                        "kf_pda": methods.tracker(frame, audio, cand, "pda", **chosen["pda"]),
                        "near30": near,
                        "near30_kf": methods.tracker(frame, near, cand),
                        "yolox_multi": np.full(len(frame), np.nan) if y_cand is None else methods.estimate(
                            frame, audio, methods.acoustic(audio) * methods.visual(y_cand), methods.RESET_RATE
                        ),
                    }
                    # Sanity check: grid_multi matches sealed v3 track bit for bit
                    np.testing.assert_array_equal(ests["grid_multi"], f_v3[f"{cond}/grid_multi"])
                    for est_name in classical_names:
                        pred = ests[est_name]
                        ok = np.isfinite(target) & np.isfinite(pred)
                        if not ok.any():
                            continue
                        e = deg_err(pred[ok], target[ok])
                        class_rec_rows.append(dict(
                            recording=rec, room=room, condition=cond, estimator=est_name,
                            frames=int(len(e)), mae_deg=float(e.mean()),
                            hit15_pct=100.0 * float((e <= 15.0 + TIE).mean()),
                            gross30_pct=100.0 * float((e > 30.0 + TIE).mean()),
                        ))

    s_df = pd.DataFrame(struct_rows)
    s_df.to_csv(OUT / "eval_error_structure_recordings.csv", index=False)
    s_sum = s_df.groupby(["condition", "estimator"]).mean(numeric_only=True).reset_index()
    s_sum.to_csv(OUT / "eval_error_structure.csv", index=False)

    c_df = pd.DataFrame(class_rec_rows)
    c_df.to_csv(OUT / "eval_classical_recordings.csv", index=False)
    # Paired contrast of grid_multi vs each classical/ablation estimator
    c_rows = []
    for cond in ("clean", "noise"):
        sub = c_df[c_df.condition == cond]
        gm = sub[sub.estimator == "grid_multi"].set_index(["recording", "room"])
        for est_name in classical_names:
            es = sub[sub.estimator == est_name].set_index(["recording", "room"])
            idx = gm.index.intersection(es.index)
            recs = [{"recording": rec, "room": rm, "delta": float(gm.loc[(rec, rm), "mae_deg"] - es.loc[(rec, rm), "mae_deg"])}
                    for rec, rm in idx]
            st = summary(recs, "delta") if est_name != "grid_multi" else dict(point=0.0, low=0.0, high=0.0, p=1.0, rooms_negative=0, rooms=7)
            c_rows.append(dict(
                condition=cond, estimator=est_name,
                mae_deg=float(es.loc[idx, "mae_deg"].mean()),
                hit15_pct=float(es.loc[idx, "hit15_pct"].mean()),
                gross30_pct=float(es.loc[idx, "gross30_pct"].mean()),
                grid_multi_minus_est=st["point"], ci_low=st["low"], ci_high=st["high"], p=st["p"],
                rooms_grid_multi_better=st["rooms_negative"],
            ))
    c_sum = pd.DataFrame(c_rows)
    c_sum.to_csv(OUT / "eval_classical_ablation.csv", index=False)
    return s_sum, c_sum


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cn = run_cn_contrasts()
    s_sum, c_sum = run_error_structure_and_classical()
    print("=== 1. C/N Baseline Contrasts (7 eval rooms) ===")
    print(cn[cn.comparison.isin(["C/stack_multi_minus_C/baseline", "N/stack_multi_minus_N/baseline", "N/baseline_minus_C/baseline"])][
        ["condition", "comparison", "method_mae", "ref_mae", "delta_mae", "ci_low", "ci_high", "p", "rooms_improved", "delta_hit15_pp"]
    ].round(2).to_string(index=False))

    print("\n=== 2. Error Structure on 7 Eval Rooms ===")
    print(s_sum[["condition", "estimator", "mae_deg", "median_deg", "hit15_pct", "gross30_pct", "gross_error_share_pct", "candidate_hit15_pct", "other_candidate_gross_pct"]].round(2).to_string(index=False))

    print("\n=== 3. Classical & Ablation Estimators on 7 Eval Rooms (clean) ===")
    print(c_sum[c_sum.condition == "clean"][["estimator", "mae_deg", "hit15_pct", "gross30_pct", "grid_multi_minus_est", "p", "rooms_grid_multi_better"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
