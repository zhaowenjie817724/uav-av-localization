"""Rebuild six manuscript tables from the accompanying CSV snapshots.

Requirements: Python 3.10+ and pandas.
Run from any directory: python make_tables.py
For initial import only: python make_tables.py --source-root PATH/outputs/experiments
Existing snapshots are never overwritten; SHA-256 mismatches stop the build.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SNAPSHOTS = HERE / "source-data"
SOURCE_PATHS = {
    "effects": "20261128-v4/eval/effects.csv",
    "levels": "20261127-optimize/eval/recordings.csv",
    "strong": "20261127-strong/eval/recordings.csv",
    "noise": "20261127-local/strong-noise/eval/recordings.csv",
    "detector": "20261128-ops/eval-diagnostics/detector_agnostic_eval.csv",
    "calibration": "20261128-ops/eval-diagnostics/fedcrc_frame_vs_room.csv",
    "summary": "20261128-fedcrc/eval/uncertainty-summary.csv",
    "by_condition": "20261128-fedcrc/eval/uncertainty-by-condition.csv",
    "width": "20261128-fedcrc/ablations/paired_width_eval.csv",
    "communication": "20261128-fedcrc/ablations/quantization_comm.csv",
    "ablation": "20261128-ops/eval-diagnostics/eval_classical_ablation.csv",
}
CONDITIONS = ("clean", "noise", "occlusion", "both")
CONDITION_NAMES = dict(zip(CONDITIONS, ("Unperturbed", "Rotor noise", "Occlusion", "Noise + occlusion")))
TABLE_SOURCES = {
    "comparisons.tex": ["effects"],
    "performance.tex": ["levels", "strong", "noise", "detector"],
    "calibration.tex": ["calibration", "summary", "by_condition"],
    "width.tex": ["width"],
    "communication.tex": ["communication"],
    "ablation.tex": ["ablation"],
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_inputs(source_root: Path | None) -> dict[str, pd.DataFrame]:
    SNAPSHOTS.mkdir(exist_ok=True)
    previous_path = SNAPSHOTS / "manifest.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.exists() else {}
    sources, frames = {}, {}
    for name, relative in SOURCE_PATHS.items():
        dest = SNAPSHOTS / relative
        if not dest.exists():
            if source_root is None:
                raise FileNotFoundError(f"Missing CSV snapshot: {dest}; use --source-root to import it")
            source = source_root / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
        checksum = digest(dest)
        old = previous.get("sources", {}).get(name)
        if old and checksum != old["sha256"]:
            raise ValueError(f"CSV checksum mismatch: {relative}")
        if source_root is not None and digest(source_root / relative) != checksum:
            raise ValueError(f"Source differs from existing snapshot: {relative}")
        frames[name] = pd.read_csv(dest)
        sources[name] = {"source_relative_to_experiments": relative, "snapshot": relative,
                         "sha256": checksum, "rows": len(frames[name])}
    manifest = {
        "sources": sources,
        "table_sources": TABLE_SOURCES,
        "aggregation": {
            "performance": "Seed means within recording, then equally weighted recordings; each estimator uses its own valid frames.",
            "comparisons": "Paired recording-equal effects; whole-room sign flips and inverted 95% intervals.",
            "calibration": "Equal conditions and recordings within room, then equal rooms; noise uses condition-specific calibration.",
            "width": "Recording-equal paired differences; whole-room sign flips. The same nominal target does not imply identical observed coverage.",
            "communication": "Encoded risk-vector bytes per room, estimator, nominal level and scope; excludes transport and cryptographic overhead.",
            "ablation": "Unperturbed condition. Delta is G+V minus the comparator, preserving the source comparison direction.",
        },
    }
    previous_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return frames


def one(frame: pd.DataFrame, **filters) -> pd.Series:
    for key, value in filters.items():
        frame = frame[frame[key] == value]
    if len(frame) != 1:
        raise ValueError(f"Expected one row for {filters}; found {len(frame)}")
    return frame.iloc[0]


def pv(value: float) -> str:
    return f"{value:.4f}" if value < .001 else f"{value:.3f}"


def ci(low: float, high: float) -> str:
    return f"$[{low:+.2f}, {high:+.2f}]$"


def write_table(name: str, columns: str, header: list[str], rows: list[list[str]], note: str,
                group_header: str | None = None) -> None:
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"Wrong column count in {name}: {row}")
    lines = [f"% {note}", r"\begingroup", r"\setlength{\tabcolsep}{3pt}",
             r"\renewcommand{\arraystretch}{1.12}",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + columns + "@{}}", r"\toprule"]
    if group_header:
        lines.extend([group_header + r" \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-5}"])
    lines.extend([" & ".join(header) + r" \\", r"\midrule"])
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\endgroup", ""])
    (HERE / name).write_text("\n".join(lines), encoding="utf-8")


def comparisons(data):
    names = [(r"S+V $-$ S", "Rotor noise"), (r"G+V $-$ G", "Unperturbed"),
             (r"S+V $-$ S", "Unperturbed"), (r"G+V $-$ G+1", "Unperturbed"),
             (r"C+V $-$ C", "Unperturbed"), (r"G+M $-$ G+V", "Unperturbed")]
    rows = []
    for i, r in enumerate(data["effects"].itertuples()):
        if i < 5 and not r.comparison.startswith(str(i + 1) + " "):
            raise ValueError("Unexpected order of primary comparison rows")
        label, condition = names[i]
        rows.append([label, condition, f"${r.point:+.2f}$", ci(r.low, r.high), pv(r.p),
                     f"{int(r.rooms_negative)}/{int(r.rooms)}"])
    write_table("comparisons.tex", "llrlrc",
                ["Comparison", "Condition", r"$\Delta$MAE ($^\circ$)", r"95\% interval", "$p$", "Rooms"], rows,
                "Recording-equal paired effects; rooms is the number improved out of seven. G+M uses motion weights.")


def performance(data):
    d = data["levels"].copy()
    d["estimator"] = d.estimator.str.replace(r"^([A-Z])_s[012]/", r"\1/", regex=True)
    d = d.groupby(["recording", "condition", "estimator"], as_index=False)[["mae_deg", "hit15_pct"]].mean()
    strong = pd.concat([data["strong"], data["noise"]])
    strong = strong[strong.estimator.str.startswith("S/")]
    if strong.duplicated(["recording", "condition", "estimator"]).any():
        raise ValueError("Strong-model files contain duplicate recording-condition rows")
    values = pd.concat([d, strong]).groupby(["condition", "estimator"])[["mae_deg", "hit15_pct"]].mean()
    names = [("grid_audio", "G"), ("grid_top1", "G+1"), ("grid_multi", "G+V"),
             ("C/baseline", "C"), ("C/stack_multi", "C+V"), ("N/baseline", "N"),
             ("N/stack_multi", "N+V"), ("S/baseline", "S"), ("S/stack_audio", "S+T"),
             ("S/stack_multi", "S+V (FRCNN)"), ("S/stack_yolox", "S+V (YOLOX)")]
    rows = []
    for key, label in names:
        cells = []
        for condition in CONDITIONS:
            if key == "S/stack_yolox":
                r = one(data["detector"], condition=condition, comparison="S/stack_yolox_minus_S/baseline")
                mae, hit = r.method_mae, r.method_hit15
            else:
                r = values.loc[(condition, key)]
                mae, hit = r.mae_deg, r.hit15_pct
            cells.append(f"{mae:.1f} / {hit:.1f}")
        rows.append([label, *cells])
    write_table("performance.tex", "lrrrr",
                ["Estimator", "Unperturbed", "Rotor noise", "Occlusion", r"Noise + occl."], rows,
                "Each cell gives recording-equal MAE (degrees) / hit rate within 15 degrees (percent).")


def calibration(data):
    rows = []
    for key, label in [("raw", "Raw arcs"), ("frame_conformal_iid", "Frame-pooled CP"),
                       ("room_fedavg_emp", "Empirical room average"), ("dev3_emp", "Three-room calibration"),
                       ("room_fed_crc", "Fed-CRC")]:
        cells = []
        for scope in ("pooled", "noise"):
            if key == "dev3_emp":
                if scope == "pooled":
                    r = one(data["summary"], estimator="S/stack_multi", nominal=.8, calibration=key)
                else:
                    r = one(data["by_condition"], estimator="S/stack_multi", nominal=.8,
                            calibration=key, scope_kind="cond", condition="noise")
                cov, width = r.coverage, r.width_deg
            else:
                r = one(data["calibration"], estimator="S/stack_multi", nominal=.8, scope=scope, method=key)
                cov, width = r.eval_coverage, r.eval_width_deg
            cells.extend([f"{100*cov:.1f}", f"{width:.1f}"])
        rows.append([label, *cells])
    write_table("calibration.tex", "lrrrr",
                ["Calibration", r"Cov. (\%)", r"Width ($^\circ$)", r"Cov. (\%)", r"Width ($^\circ$)"], rows,
                "S+V, 80% target; room-equal summaries. Noise calibrators are condition-specific.",
                r" & \multicolumn{2}{c}{All four conditions} & \multicolumn{2}{c}{Rotor noise}")


def width(data):
    rows = []
    scopes = [("pooled", "all", .8), ("pooled", "all", .9), ("cond", "clean", .8),
              ("cond", "noise", .8), ("cond", "noise", .9), ("cond", "occlusion", .8), ("cond", "both", .8)]
    for scope, condition, nominal in scopes:
        r = one(data["width"], scope=scope, condition=condition, nominal=nominal)
        label = "All conditions" if scope == "pooled" else CONDITION_NAMES[condition]
        rows.append([label, f"{100*nominal:.0f}", f"${r.delta_width_deg:+.2f}$", ci(r.ci_low, r.ci_high),
                     pv(r.p), f"{int(r.rooms_narrowed)}/{int(r.rooms)}"])
    write_table("width.tex", "lrrlrc",
                ["Condition", r"Target (\%)", r"$\Delta$width ($^\circ$)", r"95\% interval", "$p$", "Rooms"], rows,
                "S+V minus S+T, recording-equal paired arc widths, same nominal target; rooms narrowed out of seven.")


def communication(data):
    rows = []
    for grid, encoding, source_config in [(381, "float32", "B=381, float32 (exact)"),
                                         (381, "uint16", "B=381, uint16 (SecAgg)"),
                                         (191, "uint8", "B=191, uint8 (SecAgg)"),
                                         (96, "uint8", "B=96, uint8 (SecAgg)"),
                                         (39, "uint8", "B=39, uint8 (SecAgg)")]:
        cells = []
        for scope in ("pooled", "noise"):
            r = one(data["communication"], estimator="S/stack_multi", nominal=.8, scope=scope, config=source_config)
            if r.grid_points != grid:
                raise ValueError("Unexpected communication grid size")
            cells.append(f"{100*r.eval_coverage:.1f} / {r.eval_width_deg:.1f}")
        rows.append([str(grid), encoding, str(int(r.bytes_per_room)), *cells])
    write_table("communication.tex", "rlrrr",
                ["Grid points", "Encoding", "Bytes", "All conditions", "Rotor noise"], rows,
                "S+V, 80% target. Last two columns: coverage (%) / width (degrees), room-equal. Payload excludes protocol overhead.")


def ablation(data):
    labels = {
        "audio": "Raw SRP-PHAT", "grid_audio": "G", "grid_top1": "G+1", "grid_multi": "G+V",
        "lag_audio": "Audio smoother (0.6 s)", "lag_multi": "Visual smoother (0.6 s)",
        "multi_no_reset": "G+V, no reset", "multi_no_visual_floor": "G+V, no visual floor",
        "multi_no_audio_floor": "G+V, no acoustic floor", "multi_bare": "G+V, no reset or floors",
        "kf_audio": "Kalman, acoustic only", "kf_nn": "Kalman, nearest candidate", "kf_pda": "Kalman, PDA",
        "near30": r"Hard replacement ($30^\circ$)", "near30_kf": r"Hard replacement + Kalman",
        "yolox_multi": "G+V, YOLOX",
    }
    order = ["grid_multi", "grid_audio", "grid_top1", "audio", "lag_multi", "lag_audio",
             "multi_no_reset", "multi_no_visual_floor", "multi_no_audio_floor", "multi_bare",
             "kf_audio", "kf_nn", "kf_pda", "near30", "near30_kf", "yolox_multi"]
    rows = []
    for key in order:
        r = one(data["ablation"], condition="clean", estimator=key)
        delta = "--" if key == "grid_multi" else f"${r.grid_multi_minus_est:+.2f}$"
        p = "--" if key == "grid_multi" else pv(r.p)
        rows.append([labels[key], f"{r.mae_deg:.1f}", f"{r.hit15_pct:.1f}", delta, p])
    write_table("ablation.tex", "lrrrr",
                ["Comparator $m$", r"MAE ($^\circ$)", r"Hit (\%)", r"$\Delta_{\mathrm{G+V}-m}$ ($^\circ$)", "$p$"], rows,
                "Unperturbed condition; delta is G+V minus comparator. Negative delta favours G+V. Hit threshold is 15 degrees.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args()
    data = read_inputs(args.source_root)
    for generator in (comparisons, performance, calibration, width, communication, ablation):
        generator(data)
    print("Generated " + ", ".join(TABLE_SOURCES))


if __name__ == "__main__":
    main()
