"""Write the LaTeX tables of the manuscript from the stored result files; no number is typed by hand.

Run: python make_tables.py        (from any directory)
The thirteen previously inspected rooms are exploratory in every table. Tables of the seven
evaluation rooms are written only when their result files exist. Confirmatory status is read from
the version-4 analysis alone: the status column of the version-3 evaluation file follows a
superseded order and is not used.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "outputs/experiments"
V3, STRONG, V4 = RUNS / "20261127-optimize", RUNS / "20261127-strong", RUNS / "20261128-v4"
LOCAL = RUNS / "20261127-local"
NOISE = LOCAL / "strong-noise"
EQUAL = RUNS / "20261128-coverage"
FEDCRC = RUNS / "20261128-fedcrc"
OPS = RUNS / "20261128-ops"
OUT = HERE / "tables"
CONDITIONS = {"clean": "Unperturbed", "noise": "Rotor noise", "occlusion": "Occlusion", "both": "Noise + occlusion"}
STAGES = {"formal": "thirteen previously inspected rooms, exploratory", "eval": "seven evaluation rooms"}
# Labels of the fixed sequence, in the order frozen in protocol-v4.md (matched by the leading step number).
STEPS = {"1": "Pretrained network + visual candidates $-$ pretrained network, rotor noise",
         "2": "Multi-candidate filter $-$ acoustic-only filter",
         "3": "Pretrained network + visual candidates $-$ pretrained network, unperturbed",
         "4": "Multi-candidate filter $-$ single-candidate filter",
         "5": "Baseline network + visual candidates $-$ baseline network, unperturbed"}
CHECK = "Motion-weighted $-$ equal-weight candidates (negative check)"
OUTCOME = {(True, "confirmatory"): "confirmed", (False, "confirmatory"): "not confirmed",
           (False, "not_reached_in_fixed_sequence"): "not reached", (False, "outside_the_confirmatory_family"): "--",
           (False, "exploratory_previously_inspected_rooms"): "exploratory"}
used = {}


def read(path):
    used[str(path.relative_to(RUNS)).replace("\\", "/")] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path)


def p_value(p):
    return f"{p:.4f}" if p < 0.001 else f"{p:.3f}"


def interval(low, high):
    return "--" if not (abs(low) < 1e6 and abs(high) < 1e6) else f"[{low:+.2f}, {high:+.2f}]"


def effect_cells(e):
    return f"{e.point:+.2f} & {interval(e.low, e.high)} & {p_value(e.p)} & {int(e.rooms_negative)}/{int(e.rooms)}"


def table(name, columns, header, body, note):
    lines = [f"% {note}", f"\\begin{{tabular}}{{{columns}}}", "\\toprule", header + " \\\\", "\\midrule",
             *body, "\\botrule", "\\end{tabular}"]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def confirm(stage):
    """The five steps of the fixed sequence and the negative check; method minus reference, MAE in degrees."""
    effects = read(V4 / stage / "effects.csv")
    body = []
    for row in effects.itertuples():
        label = STEPS.get(row.comparison[0], CHECK)
        step = row.comparison[0] if row.comparison[0] in STEPS else "--"
        body.append(f"{step} & {label} & {effect_cells(row)} & {OUTCOME[(bool(row.confirmed), row.status)]} \\\\")
    table(f"confirm-{stage}.tex", "@{}clrlrrl@{}",
          "Step & Comparison & $\\Delta$MAE ($^\\circ$) & 95\\% interval & $p$ & Rooms improved & Outcome", body,
          f"{STAGES[stage]}; room-level exact sign-flip test, two-sided; negative = lower error")


def levels(stage):
    """Recording-equal levels; every estimator on its own scored frames; network seeds averaged within a recording."""
    family = "C" if stage == "eval" else "X"
    half = read(V3 / stage / "recordings.csv")
    half["estimator"] = half.estimator.str.replace(r"^([A-Z])_s[012]/", r"\1/", regex=True)
    half = half.groupby(["recording", "condition", "estimator"], as_index=False)[["mae_deg", "hit15_pct"]].mean()
    strong = pd.concat([read(STRONG / stage / "recordings.csv"), read(NOISE / stage / "recordings.csv")])
    strong = strong[strong.estimator.str.startswith("S/")]
    both = pd.concat([half, strong]).groupby(["condition", "estimator"])[["mae_deg", "hit15_pct"]].mean()
    names = [("grid_audio", "Acoustic-only filter (SRP-PHAT)"), ("grid_top1", "Single-candidate filter"),
             ("grid_multi", "Multi-candidate filter, equal weights"), ("weighted", "Multi-candidate filter, motion weights"),
             (f"{family}/baseline", "Baseline audio-visual network"), (f"{family}/stack_multi", "\\quad + visual candidates"),
             ("S/baseline", "Pretrained audio network"), ("S/stack_audio", "\\quad + time filter without vision"),
             ("S/stack_multi", "\\quad + visual candidates"), ("S/weighted", "\\quad + motion-weighted candidates")]
    body = []
    for key, label in names:
        cells = []
        for condition in CONDITIONS:
            if (condition, key) in both.index:
                r = both.loc[(condition, key)]
                cells.append(f"{r.mae_deg:.1f} & {r.hit15_pct:.0f}")
            else:
                cells.append("-- & --")
        body.append(f"{label} & " + " & ".join(cells) + " \\\\")
    table(f"levels-{stage}.tex", "@{}l" + "rr" * len(CONDITIONS) + "@{}",
          "& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{name}}}" for name in CONDITIONS.values()) + " \\\\\n"
          "Estimator" + " & MAE & $\\le15^\\circ$" * len(CONDITIONS), body,
          f"{STAGES[stage]}; MAE in degrees, share of scored frames within 15 degrees in percent")


def sites(stage):
    """Pretrained network + visual candidates minus pretrained network, by recording site and condition."""
    effects = pd.concat([read(STRONG / stage / "effects.csv"), read(NOISE / stage / "effects.csv")])
    effects = effects[effects.comparison == "S/stack_multi_minus_S/baseline"].set_index(["condition", "scope"])
    scopes = [("all", "All rooms"), ("sony", "Tokyo"), ("tau", "Tampere")]
    body = []
    for condition, name in CONDITIONS.items():
        body.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{name}}}}} \\\\")
        body += [f"\\quad {label} & {effect_cells(effects.loc[(condition, scope)])} \\\\"
                 for scope, label in scopes if (condition, scope) in effects.index]
    table(f"sites-{stage}.tex", "@{}lrlrr@{}",
          "Condition and site & $\\Delta$MAE ($^\\circ$) & 95\\% interval & $p$ & Rooms improved", body,
          f"{STAGES[stage]}; an interval is omitted where too few rooms make it unbounded")


def coverage():
    """Room-equal coverage and arc width of both multi-candidate filters, averaged over the four conditions."""
    def summary(frame, kinds):
        mean = frame.groupby(["calibration", "nominal", "room", "condition"])[["coverage", "width_deg"]].mean()
        mean = mean.groupby(["calibration", "nominal"]).mean()
        return [mean.loc[kind] for kind in kinds]
    stages = [("dev", "Development rooms (3)", ("raw", "leave_room_out_empirical")),
              ("formal", "Inspected rooms (13)", ("raw", "empirical")), ("eval", "Evaluation rooms (7)", ("raw", "empirical"))]
    filters = [("Equal weights", EQUAL), ("Motion weights", V3)]
    present = [stage for stage in stages if all((root / stage[0] / "uncertainty-recordings.csv").exists() for _, root in filters)]
    body = []
    for label, root in filters:
        scales = json.loads((root / "dev/calibration.json").read_text())["scales"]
        blocks = [summary(read(root / stage / "uncertainty-recordings.csv"), kinds) for stage, _, kinds in present]
        body.append(f"\\multicolumn{{{2 + 2 * len(present)}}}{{@{{}}l}}{{\\textit{{{label}}}}} \\\\")
        for level in (0.5, 0.8, 0.9, 0.95):
            cells = [f"{100 * level:.0f}", f"{scales[str(level)]:.2f}"]
            cells += [f"{100 * kind.loc[level].coverage:.1f} ({kind.loc[level].width_deg:.0f})" for kinds in blocks for kind in kinds]
            body.append(" & ".join(cells) + " \\\\")
    table("coverage.tex", "@{}rr" + "rr" * len(present) + "@{}",
          "& & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{name}}}" for _, name, _ in present) + " \\\\\n"
          "Nominal (\\%) & Multiplier" + " & Raw & Scaled" * len(present),
          body, "observed coverage in percent (mean arc width in degrees); development column scaled leave-one-room-out")


def noise_curve():
    """Development rooms only (3 rooms, 20 recordings): the pretrained network against added rotor noise."""
    curve = read(NOISE / "curve.csv").set_index(["scene_to_added_noise_db", "estimator"])
    body = []
    for level in sorted(curve.index.get_level_values(0).unique(), reverse=True):
        base, audio, multi = (curve.loc[(level, f"S/{name}")] for name in ("baseline", "stack_audio", "stack_multi"))
        body.append(f"{level:+d} & ".replace("+0 ", "0 ") + f"{base.mae_deg:.1f} & {audio.delta_vs_network_deg:+.2f} & "
                    f"{multi.delta_vs_network_deg:+.2f} & {int(multi.rooms_improved)}/3 \\\\")
    table("noise-curve.tex", "@{}rrrrr@{}",
          "Scene-to-noise ratio (dB) & Network MAE ($^\\circ$) & $\\Delta$ time filter & $\\Delta$ visual candidates & Rooms improved",
          body, "three development rooms, descriptive; differences are estimator minus network, MAE in degrees")


def flight():
    """AVQ real-flight recordings: frozen parameters, nothing tuned; errors in array-frame degrees."""
    scores = read(LOCAL / "avq-external/scores.csv")
    wide = scores.pivot(index="sequence", columns="estimator", values="mae_deg")
    first = scores.drop_duplicates("sequence").set_index("sequence")
    body = []
    for sequence in wide.index:
        r, info = wide.loc[sequence], first.loc[sequence]
        condition = info.condition[0].upper() + info.condition[1:].replace("%", "\\%")
        body.append(f"{sequence} & {condition} & {info.mean_people:.1f} & {r.grid_audio:.1f} & {r.grid_top1:.1f} & "
                    f"{r.grid_multi:.1f} & {r.grid_multi - r.grid_audio:+.1f} \\\\")
    table("flight.tex", "@{}llrrrrr@{}",
          "Sequence & Rotors and motion & People in view & Acoustic-only & Single candidate & Multi-candidate & $\\Delta$",
          body, "AVQ; exploratory external check; MAE in degrees over annotated active frames; "
                "$\\Delta$ = multi-candidate minus acoustic-only")


def fed_crc_eval():
    """Federated room-level conformal calibration (Fed-CRC) on 13 LORO rooms and 7 unseen eval rooms."""
    loro_path = FEDCRC / "dev/loro-summary.csv"
    eval_path = FEDCRC / "eval/uncertainty-summary.csv"
    pair_path = FEDCRC / "ablations/paired_width_eval.csv"
    if not (loro_path.exists() and eval_path.exists()):
        return
    loro = read(loro_path)
    loro = loro[loro.scope == "pooled"].set_index(["estimator", "nominal", "calibration"])
    ev = read(eval_path).set_index(["estimator", "nominal", "calibration"])
    est_labels = [
        ("S/stack_multi", "Pretrained network + visual candidates (\\texttt{S/stack\\_multi})"),
        ("S/stack_audio", "Pretrained network + time filter (\\texttt{S/stack\\_audio})"),
        ("grid_multi", "Multi-candidate filter, equal weights (\\texttt{grid\\_multi})"),
    ]
    cals = ("raw", "dev3_emp", "fed_emp", "fed_crc")
    body = []
    for est, label in est_labels:
        body.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\textit{{{label}}}}} \\\\")
        for nom in (0.5, 0.8, 0.9):
            cells = [f"{100 * nom:.0f}"]
            for cal in cals:
                r = loro.loc[(est, nom, cal)]
                cells.append(f"{100 * r.coverage:.1f} ({r.width_deg:.0f})")
            for cal in cals:
                r = ev.loc[(est, nom, cal)]
                cells.append(f"{100 * r.coverage:.1f} ({r.width_deg:.0f})")
            body.append(" & ".join(cells) + " \\\\")
    table(
        "fedcrc-coverage.tex", "@{}r" + "r" * 8 + "@{}",
        "& \\multicolumn{4}{c}{Inspected rooms (13, LORO $K{=}15$)} & \\multicolumn{4}{c}{Evaluation rooms (7, $K{=}16$)} \\\\\n"
        "Nom. (\\%) & Raw & Dev-3 & FedAvg & Fed-CRC & Raw & Dev-3 & FedAvg & Fed-CRC",
        body,
        "room-equal coverage in percent (mean arc width in degrees), averaged over the four conditions; "
        "Fed-CRC aggregates 1-D monotone client curves in 1 round without sharing raw audio/video",
    )

    if pair_path.exists():
        pair = read(pair_path)
        sub = pair[((pair.scope == "pooled") & (pair.nominal.isin([0.5, 0.8, 0.9]))) |
                   ((pair.scope == "cond") & (pair.nominal == 0.8))]
        pbody = []
        scope_names = {
            ("pooled", "all"): "All four conditions (pooled)",
            ("cond", "clean"): "Unperturbed (condition-specific)",
            ("cond", "noise"): "Rotor noise 15 dB (condition-specific)",
            ("cond", "occlusion"): "Occlusion (condition-specific)",
            ("cond", "both"): "Noise + occlusion (condition-specific)",
        }
        for r in sub.itertuples():
            label = scope_names[(r.scope, r.condition)]
            pbody.append(
                f"{label} & {100 * r.nominal:.0f} & {100 * r.audio_coverage:.1f} ({r.audio_width_deg:.1f}) & "
                f"{100 * r.multi_coverage:.1f} ({r.multi_width_deg:.1f}) & {r.delta_width_deg:+.2f} & "
                f"{interval(r.ci_low, r.ci_high)} & {p_value(r.p)} & {int(r.rooms_narrowed)}/{int(r.rooms)} \\\\"
            )
        table(
            "fedcrc-width.tex", "@{}lrrrrlrr@{}",
            "Scope & Nom. (\\%) & Audio-only cov. (width) & +Visual cov. (width) & $\\Delta$Width ($^\\circ$) & 95\\% interval & $p$ & Rooms narrowed",
            pbody,
            "seven evaluation rooms; Fed-CRC calibrated credible arcs; room-level exact sign-flip test of S/stack_multi minus S/stack_audio width",
        )


def fed_crc_ablations():
    """Fed-CRC system ablations on the 7 evaluation rooms: federation size K and SecAgg quantization."""
    scale_path = FEDCRC / "ablations/client_scaling.csv"
    quant_path = FEDCRC / "ablations/quantization_comm.csv"
    if not (scale_path.exists() and quant_path.exists()):
        return
    sc = read(scale_path)
    sc = sc[(sc.estimator == "S/stack_multi") & (sc.nominal == 0.8) & (sc.scope == "noise")]
    sbody = []
    for k in (3, 5, 8, 12, 16):
        e = sc[(sc.k_clients == k) & (sc.calibration == "fed_emp")].iloc[0]
        c = sc[(sc.k_clients == k) & (sc.calibration == "fed_crc")].iloc[0]
        sbody.append(
            f"{k} & {100 * e.mean_coverage:.1f} $\\pm$ {100 * e.std_coverage:.1f} & {e.mean_width_deg:.1f} & "
            f"{100 * c.mean_coverage:.1f} $\\pm$ {100 * c.std_coverage:.1f} & {c.mean_width_deg:.1f} & {100 * c.p_meet_nominal:.0f} \\\\"
        )
    table(
        "fedcrc-scaling.tex", "@{}rrrrrr@{}",
        "Clients $K$ & FedAvg cov. (\\%) & Width ($^\\circ$) & Fed-CRC cov. (\\%) & Width ($^\\circ$) & Fed-CRC $\\ge 80\\%$ (\\%)",
        sbody,
        "seven evaluation rooms, S/stack_multi under 15 dB rotor noise, nominal 80% coverage; mean +/- std across 200 random client subsets (exact for K=16)",
    )

    qt = read(quant_path)
    qt = qt[(qt.estimator == "S/stack_multi") & (qt.nominal == 0.8)]
    qbody = []
    for scope, title in (("pooled", "All four conditions (pooled)"), ("noise", "Rotor noise 15 dB")):
        qbody.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
        for r in qt[qt.scope == scope].itertuples():
            qbody.append(
                f"\\quad {r.config} & {int(r.bytes_per_room)} & {r.multiplier:.2f} & "
                f"{100 * r.eval_coverage:.1f} & {100 * r.eval_min_room:.1f} & {r.eval_width_deg:.1f} \\\\"
            )
    table(
        "fedcrc-comm.tex", "@{}lrrrrr@{}",
        "Payload configuration & Bytes/room & Multiplier $\\hat{\\lambda}$ & Eval cov. (\\%) & Min room (\\%) & Width ($^\\circ$)",
        qbody,
        "seven evaluation rooms, S/stack_multi, nominal 80%; ceiling uint8/uint16 quantization preserves additive SecAgg compatibility and finite-sample CRC validity",
    )


def eval_diagnostics_tables():
    """Supplementary evaluation tables: C/N comparisons and classical/ablation filters on 7 eval rooms."""
    cn_path = OPS / "eval-diagnostics/eval_cn_contrasts.csv"
    cl_path = OPS / "eval-diagnostics/eval_classical_ablation.csv"
    if cn_path.exists():
        cn = read(cn_path)
        keep = [
            ("C/stack_multi_minus_C/baseline", "Baseline C + visual $-$ Baseline C"),
            ("N/stack_multi_minus_N/baseline", "Noise-trained N + visual $-$ Noise-trained N"),
            ("N/baseline_minus_C/baseline", "Noise-trained N $-$ Baseline C"),
        ]
        body = []
        for cond, cname in CONDITIONS.items():
            body.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{cname}}}}} \\\\")
            for key, label in keep:
                r = cn[(cn.condition == cond) & (cn.comparison == key)].iloc[0]
                body.append(
                    f"\\quad {label} & {r.ref_mae:.1f} & {r.method_mae:.1f} & {r.delta_mae:+.2f} & "
                    f"{interval(r.ci_low, r.ci_high)} & {p_value(r.p)} & {int(r.rooms_improved)}/{int(r.rooms)} \\\\"
                )
        table(
            "cn-eval.tex", "@{}lrrrlrr@{}",
            "Comparison & Ref. MAE & Method MAE & $\\Delta$MAE ($^\\circ$) & 95\\% interval & $p$ & Rooms improved",
            body,
            "seven evaluation rooms; supplementary comparisons for full-dev baseline C and noise-augmented baseline N (3 seeds averaged per recording)",
        )

    if cl_path.exists():
        cl = read(cl_path)
        cl = cl[cl.condition == "clean"]
        names = {
            "audio": "Raw SRP-PHAT peak",
            "grid_audio": "Acoustic-only grid filter",
            "grid_top1": "Single-candidate grid filter",
            "grid_multi": "Multi-candidate grid filter (equal weights)",
            "lag_audio": "Acoustic-only fixed-lag smoother (0.6 s)",
            "lag_multi": "Multi-candidate fixed-lag smoother (0.6 s)",
            "multi_no_reset": "\\quad without uniform reset",
            "multi_no_visual_floor": "\\quad without visual clutter floor",
            "multi_no_audio_floor": "\\quad without acoustic clutter floor",
            "multi_bare": "\\quad without reset or clutter floors",
            "kf_audio": "Gated Kalman tracker (acoustic only)",
            "kf_nn": "Gated Kalman tracker (nearest-neighbour visual)",
            "kf_pda": "Gated Kalman tracker (PDA visual)",
            "near30": "Nearest candidate within $30^\\circ$ (hard replace)",
            "near30_kf": "Nearest candidate within $30^\\circ$ + Kalman",
            "yolox_multi": "Multi-candidate grid filter (YOLOX detector)",
        }
        body = []
        for r in cl.itertuples():
            delta = "--" if r.estimator == "grid_multi" else f"{r.grid_multi_minus_est:+.2f}"
            pv = "--" if r.estimator == "grid_multi" else p_value(r.p)
            body.append(
                f"{names.get(r.estimator, r.estimator)} & {r.mae_deg:.1f} & {r.hit15_pct:.1f} & {r.gross30_pct:.1f} & {delta} & {pv} \\\\"
            )
        table(
            "classical-eval.tex", "@{}lrrrrr@{}",
            "Estimator & MAE ($^\\circ$) & $\\le15^\\circ$ (\\%) & $>30^\\circ$ (\\%) & Multi $-$ Est. ($^\\circ$) & $p$",
            body,
            "seven evaluation rooms, unperturbed condition; supplementary descriptive comparison against classical trackers and component ablations",
        )

    det_path = OPS / "eval-diagnostics/detector_agnostic_eval.csv"
    if det_path.exists():
        det = read(det_path)
        body = []
        for cond, cname in CONDITIONS.items():
            body.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{cname}}}}} \\\\")
            for key, label in (
                ("S/stack_multi_minus_S/baseline", "Faster R-CNN candidates $-$ Pretrained network"),
                ("S/stack_yolox_minus_S/baseline", "YOLOX-tiny candidates $-$ Pretrained network"),
                ("S/stack_yolox_minus_S/stack_multi", "YOLOX-tiny $-$ Faster R-CNN candidates"),
            ):
                r = det[(det.condition == cond) & (det.comparison == key)].iloc[0]
                body.append(
                    f"\\quad {label} & {r.ref_mae:.1f} & {r.method_mae:.1f} & {r.delta_mae:+.2f} & "
                    f"{interval(r.ci_low, r.ci_high)} & {p_value(r.p)} & {int(r.rooms_improved)}/{int(r.rooms)} \\\\"
                )
        table(
            "detector-eval.tex", "@{}lrrrlrr@{}",
            "Comparison & Ref. MAE & Method MAE & $\\Delta$MAE ($^\\circ$) & 95\\% interval & $p$ & Rooms improved",
            body,
            "seven evaluation rooms; detector-agnostic check replacing Faster R-CNN with YOLOX-tiny on the pretrained audio network",
        )

    fvr_path = OPS / "eval-diagnostics/fedcrc_frame_vs_room.csv"
    if fvr_path.exists():
        fvr = read(fvr_path)
        fvr = fvr[fvr.nominal == 0.8]
        m_names = {
            "raw": "Uncalibrated raw posterior arc",
            "frame_conformal_iid": "Frame-pooled split conformal (i.i.d. frames)",
            "room_fedavg_emp": "Room-equal FedAvg (no finite-sample correction)",
            "room_fed_crc": "Room-equal Fed-CRC (proposed, $K{=}16$)",
        }
        body = []
        for est, elabel in (("S/stack_multi", "Pretrained network + visual candidates (\\texttt{S/stack\\_multi})"),
                            ("grid_multi", "Multi-candidate filter (\\texttt{grid\\_multi})")):
            for scope, slabel in (("pooled", "pooled 4 conditions"), ("noise", "rotor noise 15 dB")):
                body.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{elabel}, {slabel}}}}} \\\\")
                sub = fvr[(fvr.estimator == est) & (fvr.scope == scope)]
                for r in sub.itertuples():
                    body.append(
                        f"\\quad {m_names[r.method]} & {r.multiplier:.2f} & {100 * r.eval_coverage:.1f} & "
                        f"{100 * r.eval_min_room:.1f} & {int(r.rooms_ge_nominal)}/7 & {r.eval_width_deg:.1f} \\\\"
                    )
        table(
            "fedcrc-frame-vs-room.tex", "@{}lrrrrr@{}",
            "Calibration method & $\\hat{\\lambda}$ & Eval cov. (\\%) & Min room (\\%) & Rooms $\\ge80\\%$ & Width ($^\\circ$)",
            body,
            "seven evaluation rooms, nominal 80% coverage; demonstrates why room-level Fed-CRC is required over frame-pooled i.i.d. conformal and uncorrected FedAvg",
        )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for stage in STAGES:
        if (V4 / stage / "effects.csv").exists():
            confirm(stage)
        if all((root / stage / "recordings.csv").exists() for root in (V3, STRONG, NOISE)):
            levels(stage)
            sites(stage)
    coverage()
    fed_crc_eval()
    fed_crc_ablations()
    eval_diagnostics_tables()
    noise_curve()
    flight()
    for stale in ("effects-formal.tex", "effects-eval.tex"):          # tables of the superseded version-3 layout
        (OUT / stale).unlink(missing_ok=True)
    (OUT / "sources.json").write_text(json.dumps(used, indent=2) + "\n", encoding="utf-8")
    print("\n".join(sorted(p.name for p in OUT.iterdir())))
