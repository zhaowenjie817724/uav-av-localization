"""Plot prespecified held-out contrasts from complete recording-level results."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "figure.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 300,
})
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def rows(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    base = Path(__file__).resolve().parent
    contrasts, = (base/"project/outputs/main").glob("*/tables/contrasts.csv")
    supplied = (rows(contrasts), rows(base/"grid-formal/effects.csv"))
    groups = ("clean","noise","occlusion","both")
    labels = ("Original","Rotor noise","Occlusion","Noise + occlusion")
    titles = ("Variance calibration","Multi-candidate visual fusion")
    fig, axes = plt.subplots(1,2,figsize=(183/25.4,75/25.4))
    fig.subplots_adjust(left=.045,right=.98,bottom=.22,top=.76,wspace=.25)
    source = []
    for panel,(ax,table,title) in enumerate(zip(axes,supplied,titles)):
        variable = "calibrated_minus_raw_paired_mae_deg" if panel==0 else "multi_minus_grid_audio"
        selected = {r["condition"]:r for r in table if r.get("contrast",r.get("comparison"))==variable}
        if set(selected)!=set(groups):
            raise ValueError("Incomplete condition panel")
        ax.axvline(0,color="#878D90",lw=.7,ls="--",zorder=0)
        for i,cond in enumerate(groups):
            r=selected[cond]
            point,low,high=map(float,(r["delta_deg"],r["ci_low_deg"],r["ci_high_deg"]))
            color=("#515E74","#177A76")[panel]
            ax.plot([low,high],[3-i]*2,color=color,lw=1.15,solid_capstyle="round")
            ax.plot(point,3-i,marker="o" if panel else "s",ms=4.0,color=color)
            source.append(dict(panel=chr(65+panel),condition=cond,contrast=variable,delta_deg=point,
                               ci_low_deg=low,ci_high_deg=high,recordings=r.get("recordings",r.get("n_recordings_paired")),
                               rooms=r.get("rooms",r.get("n_rooms_paired"))))
        ax.set_title(title,loc="left",fontweight="bold",pad=9)
        ax.text(-.03,1.17,chr(97+panel),transform=ax.transAxes,fontsize=11,fontweight="bold")
        ax.set_xlabel("Paired change in angular MAE (°)")
        ax.set_yticks([3,2,1,0],labels)
        ax.tick_params(axis="y",length=0,pad=4)
        ax.spines["left"].set_visible(False)
        ax.set_ylim(-.48,3.5)
        ax.margins(x=.14)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    fig.subplots_adjust(left=.13,wspace=.49)
    target=base/"figures"
    target.mkdir(exist_ok=True)
    fig.savefig(target/"held-out-effects.pdf")
    fig.savefig(target/"held-out-effects.png",dpi=300)
    plt.close(fig)
    with (target/"held-out-effects.csv").open("w",encoding="utf-8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=source[0])
        writer.writeheader()
        writer.writerows(source)


if __name__=="__main__":
    main()
