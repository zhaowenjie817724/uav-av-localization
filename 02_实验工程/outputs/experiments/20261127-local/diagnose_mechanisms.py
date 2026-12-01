"""Phase 1 local diagnostics: soft-weighting negative transfer & room2 strong-model offset.

Read-only over dev (3 rooms) and formal (13 previously-inspected rooms). Never reads eval labels.
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import stft

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "outputs" / "experiments"
OUT = Path(__file__).resolve().parent / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXP / "20261125-4090"))
sys.path.insert(0, str(EXP / "20261126-confirm"))
sys.path.insert(0, str(EXP / "20261127-optimize"))
sys.path.insert(0, str(EXP / "20261127-strong"))
import frozen
import grid as grid_mod
import optimization as v3
import strong


def wrap_deg(rad):
    return np.rad2deg(np.arctan2(np.sin(rad), np.cos(rad)))


def diagnose_soft_weighting():
    """Decompose soft_filter - equal_filter MAE delta by candidate motion-margin regime."""
    rows = []
    for stage in ("dev", "formal"):
        for rec, info in frozen.recordings(stage).items():
            cache = frozen.cached(stage, rec, ("clean",))["clean"]
            targets, _ = frozen.labels(stage, info)
            frame = cache["frame"]
            tgt = np.array([targets.get(int(f), (-1, np.nan))[1] for f in frame])

            cand_geom = cache["cand_geom"]
            cand_assoc = cache["cand_association"]
            audio = cache["audio"]

            # Recompute exact frozen equal_filter and soft_filter (T=0.02)
            audio_lik = v3.methods.acoustic(audio)
            eq_vis = v3.soft_visual(cand_geom, cand_assoc, float("inf"))
            sw_vis = v3.soft_visual(cand_geom, cand_assoc, 0.02)
            p_eq, _ = v3.posterior_filter(frame, audio, audio_lik * eq_vis)
            p_sw, _ = v3.posterior_filter(frame, audio, audio_lik * sw_vis)

            for i in range(len(frame)):
                if not (np.isfinite(tgt[i]) and np.isfinite(p_eq[i]) and np.isfinite(p_sw[i])):
                    continue
                g, s = cand_geom[i], cand_assoc[i]
                ok = np.isfinite(g) & np.isfinite(s)
                if ok.sum() < 2:
                    cat = "single_or_none"
                    margin = np.nan
                    w_true = np.nan
                else:
                    errs = np.abs(wrap_deg(g[ok] - tgt[i]))
                    ss = s[ok]
                    best_g = int(np.argmin(errs))
                    if errs[best_g] > 15.0:
                        cat = "true_missing"
                        margin = np.nan
                        w_true = 0.0
                    else:
                        margin = float(ss[best_g] - np.max(np.delete(ss, best_g)))
                        ex = np.exp((ss - np.max(ss)) / 0.02)
                        w_true = float(ex[best_g] / ex.sum())
                        if margin > 0.02:
                            cat = "true_wins_gt002"
                        elif margin >= -0.02:
                            cat = "tie_within002"
                        else:
                            cat = "distractor_wins_gt002"
                e_eq = abs(float(wrap_deg(p_eq[i] - tgt[i])))
                e_sw = abs(float(wrap_deg(p_sw[i] - tgt[i])))
                rows.append((stage, info["room"], rec, cat, e_eq, e_sw, e_sw - e_eq, w_true))

    df = pd.DataFrame(rows, columns=["stage", "room", "recording", "cat", "e_eq", "e_sw", "delta", "w_true"])
    summaries = {}
    for st in ("dev", "formal"):
        sub = df[df["stage"] == st]
        # Recording-level then room-level equal weighting
        rec_tot = sub.groupby(["room", "recording"])["delta"].mean().groupby("room").mean()
        # Decomposition by category: contribution to room-equal delta
        cat_rows = []
        rooms = sorted(sub["room"].unique())
        for cat in ("true_wins_gt002", "tie_within002", "distractor_wins_gt002", "true_missing", "single_or_none"):
            room_contribs, room_shares, room_mean_d, room_w = [], [], [], []
            for rm in rooms:
                rm_df = sub[sub["room"] == rm]
                rec_c, rec_s, rec_m = [], [], []
                for _, r_df in rm_df.groupby("recording"):
                    c_df = r_df[r_df["cat"] == cat]
                    rec_s.append(len(c_df) / len(r_df))
                    rec_c.append(c_df["delta"].sum() / len(r_df))
                    if len(c_df):
                        rec_m.append(c_df["delta"].mean())
                room_shares.append(float(np.mean(rec_s)))
                room_contribs.append(float(np.mean(rec_c)))
                if rec_m:
                    room_mean_d.append(float(np.mean(rec_m)))
                w_vals = rm_df.loc[rm_df["cat"] == cat, "w_true"].dropna()
                if len(w_vals):
                    room_w.append(float(w_vals.mean()))
            cat_rows.append(dict(
                stage=st, category=cat,
                room_share_pct=100.0 * np.mean(room_shares),
                mean_delta_deg=float(np.mean(room_mean_d)) if room_mean_d else np.nan,
                contrib_to_room_mae_deg=float(np.mean(room_contribs)),
                mean_w_true=float(np.mean(room_w)) if room_w else np.nan,
            ))
        cdf = pd.DataFrame(cat_rows)
        summaries[st] = dict(room_equal_delta=float(rec_tot.mean()), table=cdf)
        print()
        print(f"=== SOFT WEIGHTING DECOMPOSITION: {st.upper()} (room-equal delta = {rec_tot.mean():+.3f} deg) ===")
        print(cdf.round(3).to_string(index=False))

    pd.concat([summaries["dev"]["table"], summaries["formal"]["table"]], ignore_index=True).to_csv(
        OUT / "soft_weighting_decomposition.csv", index=False
    )
    return summaries


def diagnose_room2_foa():
    """Diagnose why Open-Vocab SELD and FOA intensity behave anomalously in room2."""
    foa_zip = ROOT / "data" / "archives" / "STARSS23" / "foa_dev.zip"
    rows = []
    with zipfile.ZipFile(foa_zip, "r") as zf:
        names = {Path(n).stem: n for n in zf.namelist() if n.endswith(".wav")}
        recs = [
            "fold4_room2_mix001", "fold4_room2_mix002", "fold4_room2_mix003",
            "fold4_room2_mix004", "fold4_room2_mix005", "fold4_room2_mix006",
            "fold4_room8_mix001", "fold4_room15_mix005",
        ]
        for rec in recs:
            info = frozen.recordings("dev")[rec]
            cache = frozen.cached("dev", rec, ("clean",))["clean"]
            targets, _ = frozen.labels("dev", info)
            frame = cache["frame"]
            tgt = np.array([targets.get(int(f), (-1, np.nan))[1] for f in frame])

            wav, sr = sf.read(io.BytesIO(zf.read(names[rec])), dtype="float32")
            W, Y, Z, X = wav[:, 0], wav[:, 1], wav[:, 2], wav[:, 3]
            f_s, t_s, SW = stft(W, fs=sr, nperseg=512, noverlap=256)
            _, _, SY = stft(Y, fs=sr, nperseg=512, noverlap=256)
            _, _, SX = stft(X, fs=sr, nperseg=512, noverlap=256)

            sp_band = (f_s >= 300) & (f_s <= 3500)
            lo_band = (f_s > 0) & (f_s < 300)

            ix_sp = np.real(np.conj(SW[sp_band]) * SX[sp_band]).sum(axis=0)
            iy_sp = np.real(np.conj(SW[sp_band]) * SY[sp_band]).sum(axis=0)
            ix_lo = np.real(np.conj(SW[lo_band]) * SX[lo_band]).sum(axis=0)
            iy_lo = np.real(np.conj(SW[lo_band]) * SY[lo_band]).sum(axis=0)

            iv_sp = np.full(len(frame), np.nan)
            iv_lo = np.full(len(frame), np.nan)
            for i, fr in enumerate(frame):
                tc = (fr + 0.5) * 0.1
                m = np.abs(t_s - tc) <= 0.1
                if m.any():
                    iv_sp[i] = np.arctan2(iy_sp[m].mean(), ix_sp[m].mean())
                    iv_lo[i] = np.arctan2(iy_lo[m].mean(), ix_lo[m].mean())

            s_data = np.load(EXP / "20261127-strong/raw/dev" / f"{rec}.npz")
            s_az = strong.readout(s_data, frame, "speech_similarity")
            srp_az = cache["audio"]

            ok = np.isfinite(tgt) & np.isfinite(iv_sp) & np.isfinite(s_az) & np.isfinite(srp_az)

            # Active speech vs silent frames energy ratio in FOA W channel
            speech_mask = np.zeros(len(t_s), dtype=bool)
            for fr in targets:
                speech_mask |= np.abs(t_s - (fr + 0.5) * 0.1) <= 0.1
            sp_energy_active = float(np.mean(np.abs(SW[sp_band][:, speech_mask]) ** 2))
            sp_energy_quiet = float(np.mean(np.abs(SW[sp_band][:, ~speech_mask]) ** 2)) if (~speech_mask).any() else np.nan
            lo_energy_all = float(np.mean(np.abs(SW[lo_band]) ** 2))
            sp_energy_all = float(np.mean(np.abs(SW[sp_band]) ** 2))

            # Strong model activity stats
            s_err = wrap_deg(s_az[ok] - tgt[ok])
            iv_sp_err = wrap_deg(iv_sp[ok] - tgt[ok])
            srp_err = wrap_deg(srp_az[ok] - tgt[ok])

            rows.append(dict(
                rec=rec, room=info["room"], n=int(ok.sum()),
                low_to_sp_db=10.0 * np.log10(lo_energy_all / max(sp_energy_all, 1e-12)),
                speech_snr_est_db=10.0 * np.log10(sp_energy_active / max(sp_energy_quiet, 1e-12)) if np.isfinite(sp_energy_quiet) else np.nan,
                iv_sp_mae=float(np.abs(iv_sp_err).mean()),
                iv_sp_bias=float(np.rad2deg(np.arctan2(np.sin(np.deg2rad(iv_sp_err)).mean(), np.cos(np.deg2rad(iv_sp_err)).mean()))),
                iv_lo_dir=float(np.rad2deg(np.arctan2(np.sin(iv_lo[ok]).mean(), np.cos(iv_lo[ok]).mean()))),
                strong_mae=float(np.abs(s_err).mean()),
                strong_bias=float(np.rad2deg(np.arctan2(np.sin(np.deg2rad(s_err)).mean(), np.cos(np.deg2rad(s_err)).mean()))),
                srp_mae=float(np.abs(srp_err).mean()),
                srp_bias=float(np.rad2deg(np.arctan2(np.sin(np.deg2rad(srp_err)).mean(), np.cos(np.deg2rad(srp_err)).mean()))),
                strong_pred_median=float(np.median(np.rad2deg(s_az[ok]))),
                tgt_median=float(np.median(np.rad2deg(tgt[ok]))),
            ))

    rdf = pd.DataFrame(rows)
    print()
    print("=== ROOM2 FOA ACOUSTIC & MODEL DIAGNOSTIC ===")
    print(rdf.round(2).to_string(index=False))
    rdf.to_csv(OUT / "room2_foa_diagnostic.csv", index=False)
    return rdf


if __name__ == "__main__":
    diagnose_soft_weighting()
    diagnose_room2_foa()
