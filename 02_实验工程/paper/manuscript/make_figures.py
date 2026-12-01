"""Draw the data figures of the manuscript from the stored result files; no number is typed by hand.

Run: python make_figures.py [--journal cssp|sivp] [name ...]     (names: noise flight effects coverage)

Toolchain. The SciFig skill runtime supplies the journal kernel, the
grid recipes, the panel-label idiom, the legend and layout contract, the
layout audit and the editable-SVG export; its helper source is executed as shipped. The Nature figure
skill supplies the render-time panel-alignment gate. Artwork size follows the target journal's guide for
authors (both read on 2026-11-28):
  cssp  Circuits, Systems, and Signal Processing, small-sized: 119 mm wide, at most 195 mm high;
  sivp  Signal, Image and Video Processing, two columns: 84 mm or 174 mm wide, at most 234 mm high.
Design rules follow the Nature figure skill: its palette (one hero blue, neutral baselines), left and bottom
spines only, no legend boxes (series are labelled where they are drawn), Arial 7 pt with 6.5 pt annotations,
and no transparency (EPS).

Figure contracts (one claim per figure):
  noise     On the three development rooms the correction of the pretrained network by visual candidates
            is largest at moderate added rotor noise and shrinks once the network itself collapses.
  flight    On real quadcopter recordings the multi-candidate filter helps with the rotors muted and
            stays near chance with the rotors running.
  effects   Room-level paired differences of the five ordered comparisons and of the negative check.
            Rooms are the unit of inference; the summary is the recording-equal mean with its 95% interval.
  coverage  Credible arcs are over-confident; one multiplier per level from three rooms improves
            coverage but does not reach the nominal level, and it widens the arcs.
The thirteen previously inspected rooms are exploratory in every figure. Marks of the seven evaluation
rooms are drawn only when their result files exist.
"""
import argparse
import hashlib
import json
import os
import sys
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "outputs/experiments"
V3, STRONG, V4 = RUNS / "20261127-optimize", RUNS / "20261127-strong", RUNS / "20261128-v4"
LOCAL, EQUAL = RUNS / "20261127-local", RUNS / "20261128-coverage"
SCIFIG = Path(os.environ.get("SCIFIG_SKILL_ROOT", Path.home() / ".claude/skills/scifig-generate"))
NATURE = Path(os.environ.get("NATURE_FIGURE_ROOT", Path.home() / ".claude/skills/nature-skill/.upstream/skills/nature-figure"))
MM = 1 / 25.4

COMMON = {"font_family": ["Arial", "Helvetica", "DejaVu Sans"], "font_size_body_pt": 7, "font_size_small_pt": 6.5,
          "font_size_panel_label_pt": 8, "legend_font_size_pt": 6.5, "axis_linewidth_pt": 0.5}
JOURNALS = {"cssp": {"name": "cssp_springer_small", "single_width_mm": 119, "double_width_mm": 119, "max_height_mm": 195, **COMMON},
            "sivp": {"name": "sivp_springer_two_column", "single_width_mm": 84, "double_width_mm": 174, "max_height_mm": 234, **COMMON}}
# Millimetres: figure height, margins and the gap between two panels. No figure carries a legend box:
# series are labelled where they are drawn, marker keys sit in one frameless row under the axis.
GEOMETRY = {
    "cssp": {"noise": dict(wide=True, height=98, left=13, right=4, top=8, bottom=10, gap=9, columns=2),
             "flight": dict(wide=True, height=62, left=22, right=4, top=3, bottom=15, columns=3),
             "effects": dict(wide=True, height=86, left=35, right=46, top=3, bottom=16, columns=3),
             "coverage": dict(wide=True, height=60, left=12, right=4, top=8, bottom=10, gap=15, columns=3)},
    "sivp": {"noise": dict(wide=False, height=102, left=13, right=3, top=8, bottom=10, gap=9, columns=1),
             "flight": dict(wide=False, height=70, left=21, right=3, top=3, bottom=15, columns=2),
             "effects": dict(wide=True, height=84, left=38, right=48, top=3, bottom=16, columns=4),
             "coverage": dict(wide=True, height=62, left=13, right=4, top=8, bottom=10, gap=17, columns=6)}}
used = {}


def load_scifig():
    """Execute the helper source of the installed SciFig skill, as its generated scripts do."""
    namespace = {"__SCIFIG_SKILL_ROOT__": str(SCIFIG), "__name__": "scifig_runtime"}
    os.environ.setdefault("SCIFIG_FONTS_DIR", str(SCIFIG / "assets/fonts"))
    for name in ("template_mining_helpers.py", "helpers.py"):
        lines = (SCIFIG / "runtime" / name).read_text(encoding="utf-8-sig").strip().splitlines()
        if lines[0].startswith("```"):                      # helpers.py is stored as a fenced code block
            lines = lines[1:-1] if lines[-1].startswith("```") else lines[1:]
        exec(compile("\n".join(lines), name, "exec"), namespace)
    # The shipped registry file starts with a byte-order mark, which the helper's own reader rejects before
    # falling back to a three-colour table. Hand it the same file, decoded correctly.
    registry = SCIFIG / "resources/template-palette-registry.json"
    namespace["_PALETTE_CACHE"] = json.loads(registry.read_text(encoding="utf-8-sig"))
    return types.SimpleNamespace(**namespace)


sf = load_scifig()
sys.path.insert(0, str(NATURE / "scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

# Palette of the Nature figure skill (design theory, section 3): one hero blue for the method under test,
# neutral greys for baselines, a strong red for what gets worse, teal for the ablation, opaque tints for bands.
BLUE, BLUE_2, RED, TEAL = "#0F4D92", "#3775BA", "#B64342", "#42949E"
N_LIGHT, N_MID, N_DARK, INK = "#CFCECE", "#767676", "#4D4D4D", "#272727"
BAND, GOOD, BAD = "#F4F5F7", "#EEF6EF", "#FBEEEC"                           # neutral, works, fails
BASE, SMALL = 7, 6.5                                                        # lettering in points
JOURNAL, PROFILE, OUT = "cssp", JOURNALS["cssp"], HERE / "figures"
_contract_reports = []


def tint(color, amount):
    """The colour mixed with white (amount 0..1); used instead of transparency."""
    rgb = np.array(matplotlib.colors.to_rgb(color))
    return matplotlib.colors.to_hex(rgb + (1 - rgb) * amount)


def style():
    sf.apply_journal_kernel("compact", PROFILE)
    plt.rcParams.update({                                                    # journal overrides win over the kernel
        "font.family": ["Arial", "DejaVu Sans"], "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": BASE, "axes.labelsize": BASE, "axes.titlesize": BASE, "xtick.labelsize": SMALL,
        "ytick.labelsize": SMALL, "legend.fontsize": SMALL, "legend.frameon": False, "axes.linewidth": 0.5,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "xtick.direction": "out", "ytick.direction": "out", "lines.linewidth": 1.1, "lines.markersize": 3.6,
        "lines.solid_capstyle": "round", "axes.spines.top": False, "axes.spines.right": False,
        "axes.unicode_minus": False, "axes.axisbelow": True, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "savefig.bbox": "standard", "savefig.dpi": 600, "figure.dpi": 100})


def offset_axes(ax, left=True):
    """Left and bottom spines only, set slightly off the data rectangle."""
    for side in ("left", "bottom"):
        ax.spines[side].set_position(("outward", 2.5))
    ax.spines["left"].set_visible(left)


def label(ax, x, y, text, color=INK, back="#FFFFFF", **options):
    """Direct label on a backing of the local background colour, so that nothing shows behind the text."""
    options.setdefault("fontsize", SMALL)
    return ax.text(x, y, text, color=color, zorder=6,
                   bbox=dict(boxstyle="square,pad=0.1", facecolor=back, edgecolor="none"), **options)


def key_row(ax, entries, start_mm, below_mm, width_mm, height_mm):
    """Frameless marker key in one row under the x axis. entries: (text, marker style, advance in mm)."""
    bottom, top = ax.get_ylim()
    y = bottom + (below_mm / height_mm) * (bottom - top)
    column, x = ax.get_yaxis_transform(), start_mm
    for text, marker, advance in entries:
        ax.plot([x / width_mm], [y], transform=column, clip_on=False, linestyle="none", **marker)
        ax.text((x + 2.2) / width_mm, y, text, transform=column, ha="left", va="center", fontsize=SMALL, color=N_DARK)
        x += advance


def read(path):
    used[str(path.relative_to(RUNS)).replace("\\", "/")] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path)


def canvas(name, layout="single"):
    """Figure at the journal's width with margins given in millimetres. Returns (fig, axes, margins)."""
    geo = GEOMETRY[JOURNAL][name]
    width, height = PROFILE["double_width_mm" if geo["wide"] else "single_width_mm"], geo["height"]
    size = (width * MM, height * MM)
    if layout == "single":
        fig, axes = sf.build_grid("R0_single_panel", figsize=size)
    elif layout == "row":
        panel = (width - geo["left"] - geo["right"] - geo["gap"]) / 2
        fig, axes = sf.build_grid("R1_two_panel_horizontal", figsize=size, wspace=geo["gap"] / panel)
    else:                                                                    # two panels on one x axis, the upper one taller
        mean = (height - geo["top"] - geo["bottom"] - geo["gap"]) / 2
        fig = plt.figure(figsize=size)
        grid = fig.add_gridspec(2, 1, height_ratios=(1.3, 1.0), hspace=geo["gap"] / mean)
        upper = fig.add_subplot(grid[0])
        axes = [upper, fig.add_subplot(grid[1], sharex=upper)]
    margins = dict(left=geo["left"] / width, right=1 - geo["right"] / width,
                   top=1 - geo["top"] / height, bottom=geo["bottom"] / height)
    fig.subplots_adjust(**margins)
    return fig, axes, margins


def plan(name, primary, secondary=(), margins=None):
    """Chart plan in the SciFig vocabulary: one framed legend at the bottom centre, labels kept as drawn."""
    geo = GEOMETRY[JOURNAL][name]
    return {"primaryChart": primary, "secondaryCharts": list(secondary), "sharedLegend": True,
            "crowdingPlan": {"legendFontSizePt": 6.5, "legendBottomMarginMin": margins["bottom"],
                             "legendBottomMarginNoLegend": margins["bottom"],
                             "legendBottomMarginMax": margins["bottom"], "maxLegendColumns": geo["columns"],
                             "legendBottomAnchorY": 1.5 / geo["height"], "legendLabelMaxChars": 40, "maxDirectLabelsHero": 90,
                             "maxDirectLabelsSupport": 90, "maxBracketGroups": 90,
                             "legendFrameStyle": {"facecolor": "#FFFFFF", "edgecolor": "#B8BEC6", "linewidth": 0.45,
                                                  "alpha": 1.0, "pad": 0.35, "boxstyle": "round"}},
            "visualContentPlan": {"mode": "journal_editorial", "density": "medium", "minTotalEnhancements": 0,
                                  "minEnhancementsPerPanel": 0, "requireInPlotExplanatoryLabels": False}}


IMAGES = {}


def writable(path):
    """The path itself, or a sibling named .new when a viewer holds the file open (Windows)."""
    try:
        with open(path, "ab"):
            pass
        return path
    except PermissionError:
        return path.with_name(path.stem + ".new" + path.suffix)


def record_render_contract_report(figure_id, chart_plan, legend_contract_report):
    record = {"figureId": figure_id, "primaryChart": chart_plan.get("primaryChart"),
              "secondaryCharts": chart_plan.get("secondaryCharts", []), "crowdingPlan": chart_plan.get("crowdingPlan", {}),
              "visualContentPlan": chart_plan.get("visualContentPlan", {}), "legendContractReport": legend_contract_report}
    _contract_reports.append(record)
    (OUT / "reports/render_contracts.json").write_text(
        json.dumps(_contract_reports, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return record


def finish(fig, axes, chart_plan, name, source, margins):
    """Legend and layout contract, alignment gate, then the export bundle and the source data."""
    (OUT / "reports").mkdir(parents=True, exist_ok=True)
    (OUT / "source-data").mkdir(exist_ok=True)
    axes_map = sf.normalize_axes_map(fig, axes)
    legend_report = sf.enforce_figure_legend_contract(fig, axes_map, chart_plan, PROFILE)
    fig.subplots_adjust(**margins)                                           # the finalizer forces a 16% left margin; restore the plan
    for ax in axes_map.values():
        for text in ax.texts:
            if text.get_bbox_patch() is not None:
                text.get_bbox_patch().set_alpha(1.0)                         # EPS has no transparency
    layout_report = sf.audit_figure_layout_contract(fig, axes_map, chart_plan, PROFILE, strict=False)
    alignment = require_matplotlib_panel_alignment(
        fig, json_out=OUT / "reports" / f"{name}.alignment.json", overlay_svg=OUT / "reports" / f"{name}.alignment.svg",
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    record_render_contract_report(name, chart_plan, legend_report)
    bundle = sf.export_editable_svg_bundle(fig, name, OUT, axes=axes_map, chartPlan=chart_plan, raster_dpi=600,
                                           normalized_formats=["svg"], strict=True)
    files = {kind: writable(OUT / f"{name}.{kind}") for kind in ("pdf", "eps", "png")}
    fig.savefig(files["pdf"])                                               # vector files for submission
    fig.savefig(files["eps"])
    fig.savefig(files["png"], dpi=600)                                      # print-resolution image for reading
    IMAGES[name] = files["png"]
    pixels = plt.imread(files["png"])[..., :3] @ np.array([0.299, 0.587, 0.114])
    plt.imsave(OUT / "reports" / f"{name}.grayscale.png", pixels, cmap="gray", vmin=0, vmax=1)
    source.to_csv(OUT / "source-data" / f"{name}.csv", index=False)
    width, height = fig.get_size_inches() / MM
    allowed = {PROFILE["single_width_mm"], PROFILE["double_width_mm"]}
    if min(abs(width - value) for value in allowed) > 0.5 or height > PROFILE["max_height_mm"]:
        raise ValueError(f"{name}: {width:.1f} x {height:.1f} mm is outside the journal's artwork size")
    plt.close(fig)
    return dict(figure=name, pdf=files["pdf"].name, width_mm=round(float(width), 1), height_mm=round(float(height), 1),
                legend_failures=legend_report["legendContractFailures"], layout_failures=layout_report["layoutContractFailures"],
                alignment=alignment.get("verdict", alignment.get("status")), svg_hard_fail=bundle["svgRenderQa"]["hardFail"])


def noise():
    """Development rooms only: three rooms, 20 recordings, ten scene-to-noise ratios."""
    table = read(LOCAL / "strong-noise/curve-recordings.csv")
    mean = table.groupby(["scene_to_added_noise_db", "estimator"])[["mae_deg", "delta_vs_network_deg"]].mean().reset_index()
    rooms = table.groupby(["scene_to_added_noise_db", "estimator", "room"]).delta_vs_network_deg.mean().reset_index()
    pick = lambda frame, name: frame[frame.estimator == name].sort_values("scene_to_added_noise_db")
    network, multi, audio = (pick(mean, f"S/{name}") for name in ("baseline", "stack_multi", "stack_audio"))
    level = multi.scene_to_added_noise_db.to_numpy()
    spread = pick(rooms, "S/stack_multi").pivot(index="scene_to_added_noise_db", columns="room", values="delta_vs_network_deg")
    fig, (top, low), margins = canvas("noise", "stack")
    sf.add_panel_label(top, "a", fontsize=8)
    sf.add_panel_label(low, "b", fontsize=8)
    for ax in (top, low):
        ax.axvspan(-10, -23, linewidth=0, color=BAND, zorder=0)
        ax.axvline(15, color=N_MID, linestyle=(0, (3, 2)), linewidth=0.5, zorder=1)
        offset_axes(ax)

    top.axhline(90, color=N_MID, linestyle=":", linewidth=0.7, zorder=1)
    top.fill_between(level, network.mae_deg, multi.mae_deg, color=tint(BLUE, 0.72), linewidth=0, zorder=2)
    top.plot(level, network.mae_deg, color=N_MID, marker="o", markerfacecolor="white", markeredgewidth=0.9, zorder=3)
    top.plot(level, multi.mae_deg, color=BLUE, marker="o", markeredgecolor="white", markeredgewidth=0.4, zorder=4)
    label(top, 31.5, 46, "Pretrained network", N_DARK, ha="left", va="center")
    label(top, 6, 36, "+ visual candidates", BLUE, ha="left", va="center", fontweight="bold")
    label(top, 32, 92.5, "Chance", N_MID, ha="left", va="bottom")
    label(top, 16.2, 74, "Confirmatory\ncondition (15 dB)", N_DARK, ha="right", va="center")
    label(top, -16.5, 104, "near chance", N_MID, back=BAND, ha="center", va="center", style="italic")
    label(top, -22.3, 9, f"{table.room.nunique()} rooms\n{table.recording.nunique()} recordings", N_MID, back=BAND,
          ha="right", va="center")
    top.set_ylabel("Mean absolute error (°)")
    top.set_ylim(0, 112)
    top.set_yticks([0, 30, 60, 90])
    top.tick_params(labelbottom=False)

    low.axhline(0, color=INK, linewidth=0.6, zorder=1)
    low.fill_between(level, spread.min(axis=1), spread.max(axis=1), color=tint(BLUE, 0.87), linewidth=0, zorder=2)
    for room in spread.columns:
        low.plot(level, spread[room], color=tint(BLUE, 0.6), linewidth=0.5, zorder=2)
    low.plot(level, audio.delta_vs_network_deg, color=TEAL, linestyle=(0, (4, 1.5)), marker="^", markerfacecolor="white",
             markeredgewidth=0.9, zorder=3)
    low.plot(level, multi.delta_vs_network_deg, color=BLUE, marker="o", markeredgecolor="white", markeredgewidth=0.4, zorder=4)
    label(low, 31.5, 1.3, "Time filter only", TEAL, ha="left", va="center")
    label(low, 10.5, -6.75, "+ visual candidates", BLUE, ha="left", va="center", fontweight="bold")
    label(low, 31.5, -7.35, "Room range", tint(BLUE, 0.3), ha="left", va="center")
    low.set_ylabel("Change in error (°)")
    low.set_ylim(-8, 2)
    low.set_yticks([-8, -6, -4, -2, 0, 2])
    low.set_xlim(33, -23)                                                    # noise grows to the right
    low.set_xticks([30, 20, 10, 0, -10, -20])
    low.set_xlabel("Scene-to-noise ratio (dB)")
    source = mean.merge(spread.add_prefix("delta_").reset_index())
    return finish(fig, {"A": top, "B": low}, plan("noise", "line_ci", ["line"], margins), "fig-noise", source, margins)


def flight():
    """AVQ real-flight sequences: frozen parameters, nothing tuned, errors in array-frame degrees."""
    scores = read(LOCAL / "avq-external/scores.csv")
    wide = scores.pivot(index="sequence", columns="estimator", values="mae_deg")
    running = scores.drop_duplicates("sequence").set_index("sequence").condition.str.startswith("rotors")
    order = list(wide.index[~running.loc[wide.index].to_numpy()]) + list(wide.index[running.loc[wide.index].to_numpy()])
    muted, geo = int((~running.loc[order]).sum()), GEOMETRY[JOURNAL]["flight"]
    fig, (ax,), margins = canvas("flight")
    width = PROFILE["double_width_mm" if geo["wide"] else "single_width_mm"] - geo["left"] - geo["right"]
    height = geo["height"] - geo["top"] - geo["bottom"]
    last = len(order) - 0.25
    ax.axhspan(-0.6, muted - 0.5, linewidth=0, color=GOOD, zorder=0)
    ax.axhspan(muted - 0.5, last, linewidth=0, color=BAD, zorder=0)
    ax.axvline(90, color=N_MID, linestyle=":", linewidth=0.7, zorder=1)
    for row, name in enumerate(order):
        before, after = wide.loc[name, "grid_audio"], wide.loc[name, "grid_multi"]
        back = GOOD if row < muted else BAD
        ax.annotate("", xy=(after, row), xytext=(before, row), zorder=2,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.18", color=N_DARK, linewidth=0.8,
                                    shrinkA=2.8, shrinkB=3.0))
        ax.plot([before], [row], linestyle="none", marker="o", markersize=5, markerfacecolor="white",
                markeredgecolor=N_MID, markeredgewidth=1.0, zorder=3)
        ax.plot([after], [row], linestyle="none", marker="o", markersize=5.4, color=BLUE, markeredgecolor="white",
                markeredgewidth=0.4, zorder=3)
        label(ax, before + 3.4, row, f"{after - before:+.1f}°", INK, back=back, ha="left", va="center")
    label(ax, 128.5, 0.5, "Rotors\nmuted", N_DARK, back=GOOD, ha="right", va="center", fontsize=BASE, fontweight="bold")
    label(ax, 2.5, muted + 0.5, "Rotors\nrunning", RED, back=BAD, ha="left", va="center", fontsize=BASE, fontweight="bold")
    label(ax, 92, last - 0.26, "chance", N_MID, back=BAD, ha="left", va="center")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([name.replace("/seq", ", seq. ") for name in order])
    ax.tick_params(axis="y", length=0)                                       # rows are categories
    ax.set_ylim(last, -0.6)
    ax.set_xlim(0, 130)
    ax.set_xticks([0, 30, 60, 90, 120])
    ax.set_xlabel("Mean absolute azimuth error (°)")
    offset_axes(ax, left=False)
    key_row(ax, [("Acoustic-only filter", dict(marker="o", markersize=5, markerfacecolor="white", markeredgecolor=N_MID,
                                               markeredgewidth=1.0), 30),
                 ("Multi-candidate filter", dict(marker="o", markersize=5.4, color=BLUE, markeredgecolor="white",
                                                 markeredgewidth=0.4), 30)], 2, 11.5, width, height)
    source = wide.loc[order].reset_index().assign(rotors_running=running.loc[order].to_numpy())
    return finish(fig, {"A": ax}, plan("flight", "dumbbell", margins=margins), "fig-flight", source, margins)


STEPS = [("1", "Network + vision", "Pretrained, rotor noise"), ("2", "Multi-candidate filter", "vs acoustic-only"),
         ("3", "Network + vision", "Pretrained, unperturbed"), ("4", "Multi-candidate filter", "vs single candidate"),
         ("5", "Network + vision", "Baseline, unperturbed"), ("", "Motion weighting", "vs equal weights (check)")]
SITES = (("tau", "o", BLUE_2, "Room in Tampere"), ("sony", "s", TEAL, "Room in Tokyo"), ("unknown", "^", N_MID, "Room, site not named"))


def p_text(p):
    return f"{p:.4f}" if p < 0.001 else f"{p:.3f}"


def effects():
    """Per-room paired differences and the room-level summary of the fixed sequence (method minus reference)."""
    stages = [stage for stage in ("eval", "formal") if (V4 / stage / "effects.csv").exists()]
    geo = GEOMETRY[JOURNAL]["effects"]
    if len(stages) == 2:
        geo.update(height=geo["height"] + 21, bottom=geo["bottom"] + 5)
    fig, (ax,), margins = canvas("effects")
    width = PROFILE["double_width_mm"] - geo["left"] - geo["right"]          # of the plot area, mm
    height = geo["height"] - geo["top"] - geo["bottom"]
    column = ax.get_yaxis_transform()                                        # x in axes fractions, y in rows
    check, collected, lowest, highest, seen = len(STEPS) - 1, [], 0.0, 0.0, set()
    for row in range(len(STEPS)):
        if row == check or row % 2 == 0:
            ax.axhspan(row - 0.5, row + 0.5, linewidth=0, color=BAD if row == check else BAND, zorder=0)
    for number, stage in enumerate(stages):
        summary = read(V4 / stage / "effects.csv")
        records = read(V4 / stage / "contrasts-recordings.csv")
        site_file = STRONG / stage / "contrasts-recordings.csv"
        if site_file.exists():
            records = records.merge(read(site_file)[["recording", "site"]].drop_duplicates(), on="recording", how="left")
        else:
            records = records.assign(site="unknown")
        records["site"] = records.site.fillna("unknown")
        rooms = records.groupby(["comparison", "room", "site"]).delta_deg.mean().reset_index()
        primary = number == 0                                                # the evaluation rooms lead once they exist
        centre = 0.0 if len(stages) == 1 else (number - 0.5) * 0.46
        up, down, lanes = (0.17, 0.19, 0.075) if len(stages) == 1 else (0.07, 0.09, 0.045)
        for row, comparison in enumerate(summary.comparison):
            part = rooms[rooms.comparison == comparison].sort_values("delta_deg").reset_index(drop=True)
            lane = row + centre + down + lanes * (part.index.to_numpy() % 3 - 1)   # three lanes: neighbours do not overlap
            for site, marker, shade, _ in SITES:
                chosen = (part.site == site).to_numpy()
                if chosen.any():
                    seen.add(site)
                    ax.plot(part.delta_deg[chosen], lane[chosen], linestyle="none", marker=marker, markersize=3.2,
                            markerfacecolor=tint(shade, 0.25 if primary else 0.65), markeredgecolor="white",
                            markeredgewidth=0.35, zorder=3)
            effect = summary.iloc[row]
            bounded = np.isfinite(effect.low) and np.isfinite(effect.high)
            colour = (RED if row == check else INK) if primary else N_MID
            if bounded:
                ax.plot([effect.low, effect.high], [row + centre - up] * 2, color=colour, linewidth=1.4,
                        solid_capstyle="butt", zorder=4)
            ax.plot([effect.point], [row + centre - up], linestyle="none", marker="D", markersize=4.6,
                    markerfacecolor=colour if primary else "white", markeredgecolor="white" if primary else colour,
                    markeredgewidth=0.4 if primary else 0.9, zorder=5)
            where, ink = row + centre - (up - down) / 2, (INK if primary else N_MID)
            text = f"{effect.point:+.1f} ({effect.low:+.1f}, {effect.high:+.1f})" if bounded else f"{effect.point:+.1f}"
            for offset, value in ((3, text), (27, f"{int(effect.rooms_negative)}/{int(effect.rooms)}"), (36.5, p_text(effect.p))):
                ax.text(1 + offset / width, where, value, transform=column, ha="left", va="center", fontsize=SMALL, color=ink)
            values = list(part.delta_deg) + ([effect.low, effect.high] if bounded else [])
            lowest, highest = min(lowest, min(values)), max(highest, max(values))
            collected.append(part.assign(stage=stage, point=effect.point, low=effect.low, high=effect.high, p=effect.p))
    for row, (number, name, condition) in enumerate(STEPS):
        if number:
            ax.text(-(geo["left"] - 3) / width, row - 0.12, number, transform=column, ha="center", va="center",
                    fontsize=SMALL, fontweight="bold", color="white",
                    bbox=dict(boxstyle="circle,pad=0.22", facecolor=BLUE, edgecolor="none"))
        ax.text(-2.5 / width, row - 0.13, name, transform=column, ha="right", va="center", fontsize=BASE, fontweight="bold")
        ax.text(-2.5 / width, row + 0.2, condition, transform=column, ha="right", va="center", fontsize=SMALL, color=N_MID)
    for offset, head in ((3, "Mean (95% CI), °"), (27, "Rooms"), (36.5, "P")):
        ax.text(1 + offset / width, -0.77, head, transform=column, ha="left", va="center", fontsize=SMALL, fontweight="bold")
    ax.text(-0.7, -0.77, "← better", ha="right", va="center", fontsize=SMALL, color=N_MID)
    ax.text(0.7, -0.77, "worse →", ha="left", va="center", fontsize=SMALL, color=N_MID)
    edges = [-(geo["left"] - 1) / width, 1 + (geo["right"] - 1) / width]
    for y, weight in ((-1.03, 0.8), (-0.5, 0.4)):                             # table rules above and below the header row
        ax.plot(edges, [y, y], transform=column, color=INK, linewidth=weight, clip_on=False, zorder=2)
    bottom = len(STEPS) - 0.45
    ax.set_ylim(bottom, -1.06)
    ax.set_yticks([])
    low, high = 5 * np.floor((lowest - 0.5) / 5), 5 * np.ceil((highest + 0.5) / 5)
    ax.set_xlim(low, high)
    ticks = np.arange(low, high + 0.1, 5 if width > 55 or high - low <= 30 else 10)
    ax.set_xticks(ticks)
    ax.vlines(ticks, -0.5, bottom, color="#E3E5E8", linewidth=0.4, zorder=1)  # guides stop below the header row
    ax.vlines(0, -0.5, bottom, color=INK, linewidth=0.7, zorder=2)
    ax.set_xlabel("Change in mean absolute error (°)")
    offset_axes(ax, left=False)
    sites = [(text, dict(marker=marker, markersize=3.2, markerfacecolor=tint(shade, 0.25), markeredgecolor="white",
                         markeredgewidth=0.35), 6 + 1.25 * len(text)) for site, marker, shade, text in SITES if site in seen]
    diamond = lambda face, edge, weight: dict(marker="D", markersize=4.6, markerfacecolor=face, markeredgecolor=edge,
                                              markeredgewidth=weight)
    if len(stages) == 1:
        key_row(ax, sites + [("Mean and 95% interval", diamond(INK, "white", 0.4), 40)], -(geo["left"] - 3), 12, width, height)
    else:                                                                    # two rows: the marks, then the two sets of rooms
        key_row(ax, sites, -(geo["left"] - 3), 12, width, height)
        key_row(ax, [("Evaluation rooms: mean, 95% interval", diamond(INK, "white", 0.4), 52),
                     ("Inspected rooms: mean, 95% interval", diamond("white", N_MID, 0.9), 50)],
                -(geo["left"] - 3), 16.5, width, height)
    return finish(fig, {"A": ax}, plan("effects", "forest", ["dot_strip"], margins), "fig-effects",
                  pd.concat(collected, ignore_index=True), margins)


def coverage():
    """Observed coverage and width of the credible arcs of the equal-weight filter, by set of rooms."""
    def summary(frame, kinds):
        mean = frame.groupby(["calibration", "nominal", "room", "condition"])[["coverage", "width_deg"]].mean()
        mean = mean.groupby(["calibration", "nominal"]).mean()
        return {name: mean.loc[kind].reset_index() for name, kind in kinds.items()}
    sets = [("dev", "Development\nrooms (3)", TEAL, "^", {"raw": "raw", "scaled": "leave_room_out_empirical"}, (-0.2, 92, "left")),
            ("formal", "Inspected\nrooms (13)", BLUE, "o", {"raw": "raw", "scaled": "empirical"}, (3.2, 45, "right")),
            ("eval", "Evaluation\nrooms (7)", RED, "s", {"raw": "raw", "scaled": "empirical"}, (2.0, 40, "right"))]
    sets = [item for item in sets if (EQUAL / item[0] / "uncertainty-recordings.csv").exists()]
    found = {item[0]: summary(read(EQUAL / item[0] / "uncertainty-recordings.csv"), item[4]) for item in sets}
    lead = sets[-1]                                                          # the most independent set of rooms present
    fig, (left, right), margins = canvas("coverage", "row")
    sf.add_panel_label(left, "a", fontsize=8)
    sf.add_panel_label(right, "b", fontsize=8)
    levels = [0.5, 0.8, 0.9, 0.95]                                           # the four design levels, equally spaced
    place = {level: k for k, level in enumerate(levels)}
    nominal = [100 * level for level in levels]
    left.fill_between(range(len(levels)), nominal, 100 * found[lead[0]]["raw"].coverage.to_numpy(),
                      color=tint(lead[2], 0.88), linewidth=0, zorder=1)
    left.plot(range(len(levels)), nominal, color=INK, linestyle=":", linewidth=0.8, zorder=2)
    collected = []
    for stage, name, color, marker, kinds, (x, y, side) in sets:
        for kind, line, face in (("raw", (0, (3, 2)), "white"), ("scaled", "-", color)):
            part = found[stage][kind]
            for ax, values in ((left, 100 * part.coverage), (right, part.width_deg)):
                ax.plot(part.nominal.map(place), values, color=color, linestyle=line, marker=marker, markerfacecolor=face,
                        markeredgecolor=color if face == "white" else "white", markeredgewidth=0.9 if face == "white" else 0.4,
                        zorder=3)
            collected.append(part.assign(rooms=name.replace("\n", " "), arc=kind))
        label(left, x, y, name, color, ha=side, va="center", fontweight="bold")
    label(left, 2.45, 97, "nominal", INK, ha="right", va="center")
    for y, line, text in ((0.92, "-", "scaled by the multiplier"), (0.81, (0, (3, 2)), "as computed")):
        right.plot([0.06, 0.19], [y, y], transform=right.transAxes, color=N_DARK, linestyle=line, linewidth=1.1)
        right.text(0.23, y, text, transform=right.transAxes, ha="left", va="center", fontsize=SMALL, color=N_DARK)
    for ax in (left, right):
        ax.set_xlim(-0.3, len(levels) - 0.7)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels([f"{100 * level:g}" for level in levels])
        ax.set_xlabel("Nominal level (%)")
        offset_axes(ax)
    left.set_ylim(30, 100)
    left.set_yticks([40, 60, 80, 100])
    left.set_ylabel("Observed coverage (%)")
    right.set_ylim(0, 180)
    right.set_yticks([0, 45, 90, 135, 180])
    right.set_ylabel("Mean arc width (°)")
    return finish(fig, {"A": left, "B": right}, plan("coverage", "calibration", ["line"], margins), "fig-coverage",
                  pd.concat(collected, ignore_index=True), margins)


def contact_sheet(names):
    """All figures on one page, for a first look; not a submission file."""
    sheet, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))
    for ax, name in zip(axes.ravel(), list(names) + [None] * 4):
        ax.axis("off")
        if name:
            ax.imshow(plt.imread(IMAGES[f"fig-{name}"]))
            ax.set_title(f"fig-{name}", fontsize=10)
    sheet.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.01, wspace=0.03, hspace=0.08)
    sheet.savefig(writable(OUT / "all-figures-preview.png"), dpi=300)
    plt.close(sheet)


FIGURES = {"noise": noise, "flight": flight, "effects": effects, "coverage": coverage}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", choices=[*FIGURES, []], default=[])
    parser.add_argument("--journal", choices=tuple(JOURNALS), default="cssp")
    args = parser.parse_args()
    JOURNAL, PROFILE = args.journal, JOURNALS[args.journal]
    OUT = HERE / ("figures" if JOURNAL == "cssp" else f"figures-{JOURNAL}")
    (OUT / "reports").mkdir(parents=True, exist_ok=True)
    for stale in [*OUT.glob("reports/*.preview-600dpi.png"), *OUT.glob("reports/*.collision-audit.pdf")]:
        stale.unlink()
    style()
    reports = [FIGURES[name]() for name in (args.names or list(FIGURES))]
    contact_sheet(FIGURES)
    (OUT / "reports/sources.json").write_text(json.dumps(used, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(reports, indent=2))
