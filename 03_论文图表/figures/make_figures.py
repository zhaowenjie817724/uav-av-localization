"""Rebuild four manuscript figures from the accompanying, unaltered source CSVs.

Run: python make_figures.py
Dependencies: numpy, pandas, matplotlib, Pillow.
Design: Springer Nature single-column manuscript, 126 mm wide; Arial >=7 pt.
Panel types inherit the LineTrend/plot_sweep.py and PairedBoxScatter production
assets of academic-figure-skill, with paired points rather than invented boxes.
All numerical panels read archived outputs. Figure 1 alone is a labelled schematic.
"""
from pathlib import Path
import json
import hashlib
import matplotlib as mpl
mpl.use("Agg")
# Academic Figure Skill Typography Baseline — COPY VERBATIM, place at TOP of script
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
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
})
# Academic Figure Skill Nature/Cell/Science Color Palette -- COPY VERBATIM
CATEGORICAL = ["#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666"]
CATEGORICAL_EXTENDED = [
    "#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666",
    "#4393C3", "#D6604D", "#5AAE61", "#B35806", "#9970AB", "#999999",
]
DIVERGING = ["#2166AC", "#F7F7F7", "#B2182B"]
SEQUENTIAL  = ["#F7FBFF", "#6BAED6", "#08306B"]
ACCENT_RED  = "#B2182B"
GREY        = "#999999"
BLACK       = "#222222"
# Academic Figure Skill Export Baseline — COPY VERBATIM
mpl.rcParams.update({
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})

def save_cns_figure(fig, filename):
    """Standard Academic Figure Skill export: vector PDF + 300dpi PNG preview."""
    fig.savefig(f"{filename}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"{filename}.png", bbox_inches="tight", dpi=300)

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "source-data"
BLUE, RED, GREEN, ORANGE, PURPLE, DARK = CATEGORICAL
TEAL = "#328A87"
LIGHT = "#E6EEF6"
WIDTH = 126 / 25.4
CAP_SIZE = 2
mpl.rcParams.update({"mathtext.fontset": "dejavusans", "text.color": BLACK,
                     "axes.labelcolor": BLACK, "xtick.color": DARK,
                     "ytick.color": DARK, "lines.linewidth": 1.2,
                     "lines.markersize": 4, "axes.unicode_minus": True})
REPORT = {}

def read(name):
    return pd.read_csv(DATA / name)

def panel(ax, letter, title):
    ax.text(-0.01, 1.075, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
    title_x = .10 if ax.get_position().width < .5 else .055
    ax.text(title_x, 1.075, title, transform=ax.transAxes, fontsize=8.3, va="bottom")

def finish(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tiny = [t.get_text() for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text() and t.get_fontsize() < 7]
    assert not tiny, tiny
    # Preserve the exact 126 mm canvas instead of tight-crop rescaling.
    with mpl.rc_context({"savefig.bbox": None}):
        for ext in ("pdf", "svg", "png"):
            fig.savefig(HERE / f"{name}.{ext}", bbox_inches=None, dpi=400)
    REPORT[name] = {"width_mm": 126, "height_mm": round(fig.get_figheight()*25.4, 2),
                    "minimum_font_pt": 7, "vector_formats": ["pdf", "svg"], "raster_dpi": 400}
    plt.close(fig)

def legend(fig, handles, y=0.015, ncol=2):
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,y),
               ncol=ncol, frameon=False, fontsize=7, handlelength=1.8, columnspacing=1.4)

def box(ax, xy, wh, text, edge=DARK, face="white", fs=8):
    x,y=xy; w,h=wh
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.012,rounding_size=.02",
                              linewidth=.8,edgecolor=edge,facecolor=face,clip_on=False))
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=fs,color=BLACK)

def arrow(ax, start, end, color=DARK):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=9,linewidth=.8,color=color))

def method():
    fig=plt.figure(figsize=(WIDTH,5.15))
    ax=fig.add_axes([.06,.715,.89,.235]); ax.axis("off"); ax.set(xlim=(0,1),ylim=(0,1))
    panel(ax,"a","Audio–visual posterior correction")
    box(ax,(.005,.55),(.28,.30),"Audio bearing\nPretrained localizer",edge=DARK)
    box(ax,(.005,.09),(.28,.30),"Person candidates\nPanoramic detections",edge=TEAL)
    box(ax,(.39,.20),(.29,.54),"Circular filter\n\nPredict · multiply\n· normalize",edge=BLUE,face=LIGHT)
    box(ax,(.78,.51),(.205,.30),"Azimuth\nestimate",edge=BLUE)
    box(ax,(.78,.08),(.205,.30),"Posterior\narc",edge=BLUE)
    arrow(ax,(.29,.70),(.38,.59)); arrow(ax,(.29,.24),(.38,.34))
    arrow(ax,(.685,.60),(.775,.66)); arrow(ax,(.685,.33),(.775,.23))
    ax.text(.535,.055,"Diffusion + uniform reset",ha="center",fontsize=7,color=DARK)

    ax=fig.add_axes([.14,.425,.79,.205]); panel(ax,"b","Candidate ambiguity is retained (schematic)")
    x=np.linspace(-180,180,721)
    def vm(mu,sigma):
        z=np.exp((np.cos(np.deg2rad(x-mu))-1)/np.deg2rad(sigma)**2)
        return z/z.mean()
    a=.2+.8*vm(-29,23)
    v=.5+.25*(vm(-48,12)+vm(79,12))
    p=a*v; p=p/np.trapezoid(p,x)
    # Normalized heights intentionally compare shapes, not posterior masses.
    ax.plot(x,a/a.max(),color=DARK,ls="--",label="Audio likelihood")
    ax.plot(x,v/v.max(),color=TEAL,ls=":",label="Visual likelihood")
    ax.plot(x,p/p.max(),color=BLUE,lw=1.5,label="Fused posterior")
    ax.fill_between(x,0,p/p.max(),where=(x>-65)&(x<-22),color=LIGHT,zorder=0)
    ax.plot([-48,79],[0,0],"^",color=TEAL,ms=5,clip_on=False)
    ax.set(xlim=(-180,180),ylim=(0,1.17),xticks=[-180,-90,0,90,180],yticks=[0,1],
           xlabel="Azimuth (°)",ylabel="Relative height")
    ax.text(1,.96,"Illustrative curves",transform=ax.transAxes,ha="right",va="top",fontsize=7,color=DARK)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.29),ncol=3,fontsize=7,handlelength=1.5,columnspacing=.8)

    ax=fig.add_axes([.06,.055,.89,.235]); ax.axis("off"); ax.set(xlim=(0,1),ylim=(0,1))
    panel(ax,"c","Room-level calibration in one communication round")
    for y,label in [(.69,"Room 1"),(.38,"Room 2"),(.07,"Room K")]:
        box(ax,(.005,y),(.22,.22),label+"  →  loss",edge=TEAL,fs=7.5)
        arrow(ax,(.23,y+.11),(.35,.49))
    box(ax,(.36,.21),(.36,.58),"Aggregate loss curves\n\n"+r"$(\sum_k L_k(\lambda)+1)/(K+1)$"+"\n≤ target miscoverage",edge=BLUE,face=LIGHT,fs=7.5)
    box(ax,(.81,.31),(.18,.37),"Selected\nmultiplier\n"+r"$\hat\lambda$",edge=BLUE)
    arrow(ax,(.725,.495),(.805,.495))
    ax.text(.54,.045,"Local labels stay within each calibration room",ha="center",fontsize=7,color=DARK)
    finish(fig,"Fig1_method")

def correction():
    fig=plt.figure(figsize=(WIDTH,5.15))
    ax=fig.add_axes([.19,.565,.75,.355]); panel(ax,"a","Paired room performance under 15 dB rotor noise")
    d=read("noise-recordings.csv")
    d=d[(d.condition=="noise")&d.estimator.isin(["S/baseline","S/stack_multi"])]
    q=d.groupby(["room","site","estimator"]).mae_deg.mean().unstack("estimator").reset_index()
    q=q.sort_values(["site","room"],key=lambda s:s.str.extract(r"(\d+)")[0].astype(float) if s.name=="room" else s)
    q.to_csv(DATA/"Fig2_room_means.csv",index=False)
    for j,r in enumerate(q.itertuples(index=False,name=None)):
        room,site,b,m=r
        ax.plot([b,m],[j,j],color="#BCC8D2",lw=1.6,zorder=1)
        ax.plot(b,j,"o",mfc="white",mec=DARK,ms=4.5)
        ax.plot(m,j,"o",color=BLUE,ms=4.5)
        ax.text(max(b,m)+.8,j,f"{m-b:+.1f}°",va="center",fontsize=7,color=BLUE if m<b else RED)
    ax.set(yticks=np.arange(len(q)),yticklabels=[r.replace("room","R")+(" · Tokyo" if s=="sony" else "") for r,s in zip(q.room,q.site)],
           xlabel="Room-mean MAE (°)",xlim=(0,61),ylim=(6.6,-.6))
    ax.set_xticks([0,15,30,45,60])
    # Direct series key in an empty part of the data rectangle (no marks beneath).
    ax.plot(42,4.5,"o",mfc="white",mec=DARK,ms=4.5)
    ax.text(44,4.5,"Network",va="center",fontsize=7)
    ax.plot(42,5.4,"o",color=BLUE,ms=4.5)
    ax.text(44,5.4,"+ visual",va="center",fontsize=7)

    ax=fig.add_axes([.23,.135,.70,.275]); panel(ax,"b","Detector substitution across four conditions")
    d=read("detector.csv")
    conds=["clean","noise","occlusion","both"]
    d=d[d.comparison.isin(["S/stack_multi_minus_S/baseline","S/stack_yolox_minus_S/baseline"])].copy()
    d.to_csv(DATA/"Fig2_detector_effects.csv",index=False)
    ax.axvline(0,color=GREY,lw=.7,ls="--")
    for i,c in enumerate(conds):
        for shift,est,col,mk in [(-.12,"S/stack_multi_minus_S/baseline",BLUE,"o"),(.12,"S/stack_yolox_minus_S/baseline",TEAL,"s")]:
            r=d[(d.condition==c)&(d.comparison==est)].iloc[0]
            ax.errorbar(r.delta_mae,i+shift,xerr=[[r.delta_mae-r.ci_low],[r.ci_high-r.delta_mae]],fmt=mk,color=col,
                        capsize=CAP_SIZE,ms=4,elinewidth=1,lw=1)
    ax.set(yticks=range(4),yticklabels=["Unperturbed","Rotor noise","Occlusion","Noise + occlusion"],ylim=(3.55,-.55),
           xlim=(-9.5,2),xlabel="Change in MAE (°); 95% sign-flip interval")
    ax.set_xticks([-9,-6,-3,0])
    legend(fig,[Line2D([],[],marker="o",color=BLUE,label="Faster R-CNN"),
                Line2D([],[],marker="s",color=TEAL,label="YOLOX-tiny")],y=.005)
    finish(fig,"Fig2_correction")

def calibration():
    fig=plt.figure(figsize=(WIDTH,5.1))
    ax=fig.add_axes([.14,.56,.80,.355]); panel(ax,"a","Coverage–width trade-off on seven held-out rooms")
    d=read("calibration.csv")
    d=d[(d.estimator=="S/stack_multi")&(d.nominal==.8)].copy()
    u=read("uncertainty.csv")
    dev=u[(u.estimator=="S/stack_multi")&(u.nominal==.8)&(u.calibration=="dev3_emp")]
    add=[]
    for scope in ["pooled","noise"]:
        z=dev[dev.scope_kind==("pooled" if scope=="pooled" else "cond")]
        if scope=="noise": z=z[z.condition=="noise"]
        z=z.groupby(["room","condition"])[["coverage","width_deg"]].mean().groupby("room").mean().mean()
        add.append(dict(estimator="S/stack_multi",scope=scope,nominal=.8,method="dev3_emp",eval_coverage=z.coverage,eval_width_deg=z.width_deg))
    d=pd.concat([d,pd.DataFrame(add)],ignore_index=True)
    d=d[d.scope.isin(["pooled","noise"])]
    d.to_csv(DATA/"Fig3_tradeoff.csv",index=False)
    styles={"raw":("Raw",DARK,"o"),"frame_conformal_iid":("Frame-pooled CP",DARK,"s"),
            "room_fedavg_emp":("Empirical rooms",DARK,"^"),"room_fed_crc":("Fed-CRC",BLUE,"D"),
            "dev3_emp":("3-room empirical",ORANGE,"v")}
    for method,(name,col,mk) in styles.items():
        z=d[d.method==method].sort_values("scope")
        ax.plot(z.eval_coverage*100,z.eval_width_deg,color=col,lw=.7,zorder=1)
        for r in z.itertuples():
            ax.plot(r.eval_coverage*100,r.eval_width_deg,marker=mk,color=col,
                    mfc=col if r.scope=="noise" else "white",ms=5,ls="none")
        r=z[z.scope=="noise"].iloc[0]
        offsets={"raw":(2,7),"frame_conformal_iid":(-1,-16),"room_fedavg_emp":(2,-8),
                 "room_fed_crc":(3,-3),"dev3_emp":(-3,7)}
        dx,dy=offsets[method]
        ax.annotate(name,(r.eval_coverage*100,r.eval_width_deg),xytext=(dx,dy),textcoords="offset points",fontsize=7,
                    color=col,ha="right" if method=="dev3_emp" else "left")
    ax.axvline(80,color=GREY,lw=.7,ls="--",zorder=0)
    ax.text(79.4,125,"80% target",rotation=90,ha="right",va="top",fontsize=7,color=DARK)
    ax.set(xlim=(57,96),ylim=(15,132),xlabel="Room-equal coverage (%)",ylabel="Mean arc width (°)",xticks=[60,70,80,90])
    ax.legend(handles=[Line2D([],[],marker="o",mfc="white",mec=DARK,color="none",label="Pooled conditions"),
                       Line2D([],[],marker="o",color=DARK,ls="none",label="Rotor noise")],
              loc="upper center",bbox_to_anchor=(.5,-.21),ncol=2,fontsize=7)

    d=read("scaling.csv")
    d=d[(d.estimator=="S/stack_multi")&(d.scope=="noise")&(d.nominal==.8)]
    d.to_csv(DATA/"Fig3_client_scaling.csv",index=False)
    ax1=fig.add_axes([.14,.145,.34,.25]); ax2=fig.add_axes([.62,.145,.32,.25])
    panel(ax1,"b","Coverage versus K"); panel(ax2,"c","Arc width versus K")
    for cal,col,mk in [("fed_crc",BLUE,"o"),("fed_emp",DARK,"s")]:
        z=d[d.calibration==cal].sort_values("k_clients")
        ax1.errorbar(z.k_clients,z.mean_coverage*100,yerr=z.std_coverage*100,color=col,fmt=mk+"-",capsize=CAP_SIZE,ms=4,lw=1)
        ax2.errorbar(z.k_clients,z.mean_width_deg,yerr=z.std_width_deg,color=col,fmt=mk+"-",capsize=CAP_SIZE,ms=4,lw=1)
        if cal=="fed_crc":
            r=z[z.k_clients==3].iloc[0]
            ax1.plot(3,r.mean_coverage*100,"o",mfc="white",mec=BLUE,ms=4,zorder=5)
            ax2.plot(3,r.mean_width_deg,"o",mfc="white",mec=BLUE,ms=4,zorder=5)
            ax2.annotate("Saturated",(3,r.mean_width_deg),xytext=(6,330),fontsize=7,
                         arrowprops=dict(arrowstyle="-",color=DARK,lw=.6))
    ax1.axhline(80,color=GREY,ls="--",lw=.7)
    ax1.set(xlim=(2,17),ylim=(60,102),xticks=[3,5,8,12,16],xlabel="Calibration rooms K",ylabel="Coverage (%)")
    ax2.set(xlim=(2,17),ylim=(0,375),xticks=[3,5,8,12,16],xlabel="Calibration rooms K",ylabel="Arc width (°)",yticks=[0,100,200,300])
    legend(fig,[Line2D([],[],marker="o",color=BLUE,label="Fed-CRC"),
                Line2D([],[],marker="s",color=DARK,label="Empirical rooms")],y=.005)
    finish(fig,"Fig3_calibration")

def boundaries():
    fig=plt.figure(figsize=(WIDTH,4.75))
    ax=fig.add_axes([.19,.55,.74,.365]); panel(ax,"a","External AVQ check: muted versus running rotors")
    d=read("flight.csv")
    d=d[d.estimator.isin(["grid_audio","grid_multi"])]
    z=d.pivot(index=["sequence","condition"],columns="estimator",values="mae_deg").reset_index()
    z.to_csv(DATA/"Fig4_flight_pairs.csv",index=False)
    ax.axhspan(2.5,6.5,facecolor="#F8EEEE",edgecolor="none",zorder=0)
    for i,r in enumerate(z.itertuples(index=False)):
        ax.plot([r.grid_multi,r.grid_audio],[i,i],color="#BBC6CE",lw=1.6,zorder=1)
        ax.plot(r.grid_audio,i,"o",mfc="white",mec=DARK,ms=4.5)
        ax.plot(r.grid_multi,i,"o",color=BLUE,ms=4.5)
    ax.set(yticks=range(7),yticklabels=z.sequence,ylim=(6.6,-.6),xlim=(0,120),xticks=[0,30,60,90,120],xlabel="Sequence MAE (°)")
    ax.text(117,1,"Rotors muted",ha="right",fontsize=7.5,color=DARK)
    ax.text(4,5.9,"Rotors running",ha="left",fontsize=7.5,color=RED)
    ax.axvline(90,color=GREY,lw=.7,ls="--")
    ax.legend(handles=[Line2D([],[],marker="o",mfc="white",mec=DARK,color="none",label="Acoustic filter"),
                       Line2D([],[],marker="o",color=BLUE,ls="none",label="+ equal visual candidates")],
              loc="upper center",bbox_to_anchor=(.48,-.22),ncol=2,fontsize=7)

    ax=fig.add_axes([.19,.11,.74,.245]); panel(ax,"b","Calibration transfer differs between recording sites")
    u=read("uncertainty.csv")
    u=u[(u.estimator=="S/stack_multi")&(u.nominal==.8)&(u.calibration=="fed_crc")&(u.scope_kind=="pooled")]
    q=u.groupby(["site","room","condition"])[["coverage","width_deg"]].mean().groupby(["site","room"]).mean().reset_index()
    q.to_csv(DATA/"Fig4_site_rooms.csv",index=False)
    for i,(site,title) in enumerate([("tau","Tampere"),("sony","Tokyo")]):
        s=q[q.site==site].sort_values("room")
        xx=np.linspace(i-.13,i+.13,len(s))
        ax.scatter(xx,s.coverage*100,s=22,color=BLUE,zorder=3)
        if site == "sony":
            for x,r in zip(xx,s.itertuples()):
                ax.annotate(r.room.replace("room","R"),(x,r.coverage*100),xytext=(4,0),textcoords="offset points",fontsize=7,va="center",color=DARK)
        mean=s.coverage.mean()*100
        ax.plot([i-.24,i+.24],[mean,mean],color=BLACK,lw=1.5,zorder=2)
        ax.text(i,98,f"{mean:.1f}% mean",ha="center",fontsize=7.5)
    ax.axhline(80,color=GREY,ls="--",lw=.7,zorder=0)
    ax.set(xticks=[0,1],xticklabels=["Tampere (5 rooms)","Tokyo (2 rooms)"],xlim=(-.45,1.5),ylim=(55,103),yticks=[60,70,80,90,100],ylabel="Coverage (%)")
    ax.text(1.48,80,"80%",fontsize=7,color=DARK,ha="right",va="bottom")
    finish(fig,"Fig4_boundaries")

def main():
    manifest=json.loads((DATA/"sources.json").read_text(encoding="utf-8"))
    for name,m in manifest.items():
        assert hashlib.sha256((DATA/name).read_bytes()).hexdigest()==m["sha256"],name
    method(); correction(); calibration(); boundaries()
    (HERE/"render_qa.json").write_text(json.dumps(REPORT,indent=2),encoding="utf-8")
    from PIL import Image,ImageOps,ImageDraw
    ims=[]
    for name in REPORT:
        im=Image.open(HERE/f"{name}.png").convert("RGB")
        im.thumbnail((750,800))
        tile=Image.new("RGB",(770,835),"white"); tile.paste(im,((770-im.width)//2,25))
        ImageDraw.Draw(tile).text((12,8),name,fill="black")
        ims.append(tile)
    sheet=Image.new("RGB",(1540,1670),"#E6E6E6")
    for i,im in enumerate(ims): sheet.paste(im,((i%2)*770,(i//2)*835))
    sheet.save(HERE/"all_figures_preview.png")
    print(json.dumps(REPORT,indent=2))

if __name__=="__main__":
    main()
