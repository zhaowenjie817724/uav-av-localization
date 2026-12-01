"""EXPLORATORY, development rooms only: the frozen filters at -20, -15, -10 dB scene/added-noise ratio,
computed exactly as analyze.snr_one does for the published levels. Usage: python snr_low.py <output dir>"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent.parent / "20261126-confirm"
sys.path.insert(0, str(HERE))
import frozen, methods, score      # noqa: E402
features = frozen.features

def one(rec):
    rows = frozen.recordings("dev"); opt = frozen.settings(rec, frozen.config("dev"))
    archive = frozen.WORKSPACE / "data/archives"
    audio, rate = features._read_audio(archive / "STARSS23/mic_dev.zip", rows[rec]["audio_member"])
    data = frozen.cached("dev", rec, ["clean"])["clean"]
    targets, _ = frozen.labels("dev", rows[rec])
    target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in data["frame"]])
    interference, *_ = features._interference(archive, rec, audio, rate, {**opt, "mix_to_noise_db": 15.})
    out = []
    for db in (-20, -15, -10):
        obs = features._sound_observations(audio, rate, data["frame"], opt, interference * np.float32(10 ** ((15 - db) / 20)))
        for name, angles in methods.frozen_filters(data["frame"], obs["audio"], data["cand_geom"]).items():
            s = score.describe(target, angles)
            if s:
                out.append(dict(recording=rec, room=rows[rec]["room"], scene_to_added_noise_db=db, estimator=name, **s))
    return out

if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        table = [r for rows in pool.map(one, list(frozen.recordings("dev"))) for r in rows]
    data = pd.DataFrame(table); data.to_csv(out / "snr-low-recordings.csv", index=False)
    num = [c for c in data.select_dtypes("number").columns if c != "scene_to_added_noise_db"]
    summary = data.groupby(["scene_to_added_noise_db", "estimator"])[num].mean().reset_index()
    summary["recordings"] = data.groupby(["scene_to_added_noise_db", "estimator"]).size().to_numpy()
    summary.to_csv(out / "snr-low.csv", index=False)
    print(summary.pivot(index="scene_to_added_noise_db", columns="estimator", values="mae_deg").round(2).to_string())
    print(summary.pivot(index="scene_to_added_noise_db", columns="estimator", values="hit15_pct").round(2).to_string())
