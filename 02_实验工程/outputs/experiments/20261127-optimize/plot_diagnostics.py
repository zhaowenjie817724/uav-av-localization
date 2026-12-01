"""Reproducible development-only diagnostic plots from actual stored measurements."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    output = HERE / "figures"
    output.mkdir(exist_ok=True)
    calibration_path = HERE / "dev/uncertainty-summary.csv"
    noise_path = HERE / "dev/whitening-recordings.csv"
    calibration = pd.read_csv(calibration_path)
    noise = pd.read_csv(noise_path)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    ax = axes[0]
    ax.plot([.45, 1], [.45, 1], color=".6", linestyle="--", linewidth=1, label="Nominal")
    for kind, name, color in [("raw", "Raw posterior (T=0.02)", colors[0]),
                              ("leave_room_out_empirical", "Leave-one-room empirical", colors[1])]:
        data = calibration[calibration.calibration == kind]
        ax.plot(data.nominal, data.coverage, "o-", markersize=4, color=color, label=name)
    ax.set(xlim=(.45, 1), ylim=(.45, 1), xlabel="Nominal coverage", ylabel="Observed coverage",
           title="a  Development calibration (3 rooms)")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.grid(alpha=.15)
    ax = axes[1]
    values = noise[noise.estimator == "weighted"].groupby(["frontend", "db", "room"]).mae_deg.mean().groupby(["frontend", "db"]).mean()
    for kind, name, color in zip(["srp", "spectral_plain", "whitened_0.1", "whitened_0.3"],
                                ["SRP-PHAT", "Spectral, no whitening", "Whitened, shrinkage 0.1", "Whitened, shrinkage 0.3"], colors):
        data = values.loc[kind].sort_index()
        ax.plot(data.index, data.values, "o-", markersize=4, color=color, label=name)
    ax.set(xlabel="Scene / added rotor-noise power ratio (dB)", ylabel="Mean angular error (degrees)",
           title="b  Front-end diagnostic (T=0.05)")
    ax.legend(loc="upper right", frameon=False, fontsize=7.5)
    ax.grid(alpha=.15)
    fig.savefig(output / "development-diagnostics.png", dpi=220)
    fig.savefig(output / "development-diagnostics.pdf")
    plt.close(fig)
    audit = {str(p.relative_to(HERE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (calibration_path, noise_path)}
    (output / "sources.json").write_text(json.dumps(audit, indent=2))
