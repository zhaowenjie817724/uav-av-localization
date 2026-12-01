"""EXPLORATORY DIAGNOSTIC, development rooms only (room2, room8, room15; 20 recordings). Not part of the frozen
confirmation; never run on formal or evaluation rooms.

Question: grid_multi pools the person candidates with equal weights, grid_top1 keeps only the candidate with the
largest head activity. Does a soft weighting by the cached head-activity strength (cand_association) sit between
them or beat both, across scene/added-noise ratios? weight_k ~ exp((s_k - max s) / T); T=inf is grid_multi,
T->0 is grid_top1. All listed T values are reported; none is selected here.
Usage: python weighted_dev.py"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent.parent / "20261126-confirm"
sys.path.insert(0, str(HERE))
import frozen, methods, score      # noqa: E402
features = frozen.features
ANGLES = sys.modules[methods.likelihood.__module__].ANGLES
TEMPS = (0.005, 0.01, 0.02, 0.05)
LEVELS = (-10, -5, 0, 5, 10, 15, 30)


def weighted(cand, strength, temp, sd=methods.VISUAL_SD, floor=methods.VISUAL_FLOOR):
    present = np.isfinite(cand)
    angle = np.nan_to_num(cand, nan=0.)[:, :, None] - ANGLES
    kernels = np.exp((np.cos(angle) - 1) / np.deg2rad(sd) ** 2)
    kernels /= kernels.mean(axis=2, keepdims=True)
    s = np.where(present, np.nan_to_num(strength, nan=-np.inf), -np.inf)
    top = np.max(s, axis=1, keepdims=True)
    w = np.where(present, np.exp((s - np.where(np.isfinite(top), top, 0.)) / temp), 0.) if np.isfinite(temp) else present.astype(float)
    total = w.sum(axis=1, keepdims=True)
    pooled = (kernels * w[:, :, None]).sum(axis=1) / np.maximum(total, 1e-300)
    return np.where(present.any(axis=1, keepdims=True), floor + (1 - floor) * pooled, 1.)


def variants(frame, audio, cand, strength):
    sound = methods.acoustic(audio)
    out = dict(methods.frozen_filters(frame, audio, cand))
    check = methods.estimate(frame, audio, sound * weighted(cand, strength, np.inf), methods.RESET_RATE)
    assert np.allclose(check, out["grid_multi"], equal_nan=True), "equal weights must reproduce grid_multi"
    for t in TEMPS:
        out[f"weighted_T{t}"] = methods.estimate(frame, audio, sound * weighted(cand, strength, t), methods.RESET_RATE)
    return out


def one(rec):
    rows = frozen.recordings("dev"); opt = frozen.settings(rec, frozen.config("dev"))
    targets, _ = frozen.labels("dev", rows[rec])
    table = []
    for condition, data in frozen.cached("dev", rec).items():
        target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in data["frame"]])
        for name, angles in variants(data["frame"], data["audio"], data["cand_geom"], data["cand_association"]).items():
            s = score.describe(target, angles)
            if s:
                table.append(dict(recording=rec, room=rows[rec]["room"], setting=condition, estimator=name, **s))
    archive = frozen.WORKSPACE / "data/archives"
    audio, rate = features._read_audio(archive / "STARSS23/mic_dev.zip", rows[rec]["audio_member"])
    data = frozen.cached("dev", rec, ["clean"])["clean"]
    target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in data["frame"]])
    interference, *_ = features._interference(archive, rec, audio, rate, {**opt, "mix_to_noise_db": 15.})
    for db in LEVELS:
        obs = features._sound_observations(audio, rate, data["frame"], opt, interference * np.float32(10 ** ((15 - db) / 20)))
        for name, angles in variants(data["frame"], obs["audio"], data["cand_geom"], data["cand_association"]).items():
            s = score.describe(target, angles)
            if s:
                table.append(dict(recording=rec, room=rows[rec]["room"], setting=f"snr{db:+d}", estimator=name, **s))
    return table


if __name__ == "__main__":
    out = Path(__file__).resolve().parent
    with ProcessPoolExecutor(max_workers=6) as pool:
        table = [r for rows in pool.map(one, list(frozen.recordings("dev"))) for r in rows]
    data = pd.DataFrame(table); data.to_csv(out / "weighted-dev-recordings.csv", index=False)
    for metric in ("mae_deg", "hit15_pct"):
        pivot = data.pivot_table(index="setting", columns="estimator", values=metric, aggfunc="mean")
        pivot.to_csv(out / f"weighted-dev-{metric}.csv")
        print(metric); print(pivot.round(2).to_string())
    print(data.groupby("setting").recording.nunique().to_string())
