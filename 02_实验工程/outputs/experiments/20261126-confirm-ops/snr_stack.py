"""EXPLORATORY, development rooms only (room2, room8, room15; 20 tuning recordings).

Public baseline (half-set family that never saw the recording's fold) and the frozen filter stacked on it,
at the scene/added-rotor-noise power ratios of analysis/snr.csv. Reads the network outputs produced on the
server by snr_baseline.py (explore-snr/) and, for 15 dB, the frozen P{A,B}_noise outputs in returned/.
Not part of the frozen confirmation; nothing here touches evaluation data.

Usage: python snr_stack.py <explore-snr directory> <output directory>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent / "20261126-confirm"
sys.path.insert(0, str(HERE))
import frozen      # noqa: E402
import methods     # noqa: E402
import score       # noqa: E402

LEVELS = (-20, -15, -10, -5, 0, 5, 10, 15, 20, 30)
name = lambda db: f"db{'m' if db < 0 else ''}{abs(db)}"


def outputs(root, rec, db):
    family = "A" if rec.startswith("fold4_") else "B"
    found = {}
    for seed in frozen.SEEDS:
        if db == 15:
            paths = list(frozen.RETURNED.glob(f"models/{family}_s{seed}/*/pred_P{family}_noise_0020000_speech/{rec}.npy"))
        else:
            paths = list(root.glob(f"models/{family}_s{seed}/*/pred_S{family}_{name(db)}_0020000_speech/{rec}.npy"))
        if len(paths) == 1:
            found[seed] = np.load(paths[0], allow_pickle=False)
    return found


def main():
    root, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = frozen.recordings("dev")
    table = []
    for rec, row in rows.items():
        data = frozen.cached("dev", rec, ["clean"])["clean"]
        targets, _ = frozen.labels("dev", row)
        target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in data["frame"]])
        for db in LEVELS:
            per_seed = {"baseline": [], "stack_audio": [], "stack_multi": []}
            for seed, speech in outputs(root, rec, db).items():
                azimuth = methods.always_readout(speech, data["frame"])
                both = methods.stacked(data["frame"], azimuth, data["cand_geom"])
                for key, value in {"baseline": azimuth, **both}.items():
                    per_seed[key].append(score.describe(target, np.asarray(value, dtype=np.float64)))
            for key, values in per_seed.items():
                summary = score.averaged(values) if values else None
                if summary:
                    table.append(dict(recording=rec, room=row["room"], scene_to_added_noise_db=db, estimator=key,
                                      seeds=len(values), **summary))
    data = pd.DataFrame(table)
    data.to_csv(out / "snr-baseline-recordings.csv", index=False)
    numeric = [c for c in data.select_dtypes("number").columns if c not in ("scene_to_added_noise_db", "seeds")]
    summary = data.groupby(["scene_to_added_noise_db", "estimator"], sort=True)[numeric].mean().reset_index()
    summary["recordings"] = data.groupby(["scene_to_added_noise_db", "estimator"], sort=True).size().to_numpy()
    summary["min_seeds"] = data.groupby(["scene_to_added_noise_db", "estimator"], sort=True)["seeds"].min().to_numpy()
    summary.to_csv(out / "snr-baseline.csv", index=False)
    print(summary.pivot(index="scene_to_added_noise_db", columns="estimator", values="mae_deg").round(2).to_string())
    print(summary.pivot(index="scene_to_added_noise_db", columns="estimator", values="hit15_pct").round(2).to_string())
    print(summary.pivot(index="scene_to_added_noise_db", columns="estimator", values="recordings").to_string())


if __name__ == "__main__":
    main()
