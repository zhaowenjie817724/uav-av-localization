"""Plot observations and errors on one reserved, untrained development recording."""

import numpy as np

from .dataset import save_csv
from .evaluation import DEFAULTS, evaluate_recording


def baseline(dest, cfg, recording, observations):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    clean = observations(recording, ["clean"])["clean"]
    geom = clean["geom"]
    constant = np.where(np.isfinite(geom), np.deg2rad(
        cfg["tracking"].get("fixed_visual_sd_deg", DEFAULTS["fixed_visual_sd_deg"]))**2, np.nan)
    pred = {"mu": geom, "variance": constant, "scale2": constant,
            "df": np.where(np.isfinite(geom), np.inf, np.nan)}
    tracks, scores = evaluate_recording(clean, pred, scale=1.0, settings=cfg["tracking"])
    curves = ("target", "audio", "audio_kf", "geom", "fixed_weight", "fixed")
    rows = [{"recording": recording, "frame": int(frame), "time_s": frame / 10,
             **{key + "_rad": tracks[key][i] for key in curves}}
            for i, frame in enumerate(tracks["frame"])]
    save_csv(dest / "tracks.csv", rows)
    save_csv(dest / "metrics.csv", [dict(recording=recording, **r) for r in scores
                                    if r["variant"] in ("audio", "audio_kf", "vision", "fixed_weight", "fixed")])
    failures = [dict(r, absolute_error_deg=abs(np.rad2deg(
        (r["fixed_rad"] - r["target_rad"] + np.pi) % (2*np.pi) - np.pi)))
        for r in rows if np.isfinite(r["target_rad"]) and np.isfinite(r["fixed_rad"])]
    if failures:
        save_csv(dest / "largest_errors.csv", sorted(failures, key=lambda r: -r["absolute_error_deg"])[:5])
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    for name, marker in (("audio", "."), ("audio_kf", "^"), ("geom", "x"), ("fixed", "+"), ("target", "o")):
        ax.scatter(tracks["frame"] / 10, np.rad2deg(tracks[name]), label=name, marker=marker,
                   s=14, alpha=0.8)
    ax.set(xlabel="Time (s)", ylabel="Azimuth (degrees)", ylim=(-185, 185), title=recording)
    ax.legend(ncols=4)
    fig.savefig(dest / "tracks.png", dpi=150)
    plt.close(fig)
