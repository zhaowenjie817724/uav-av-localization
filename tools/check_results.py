"""Re-score archived frame predictions against official labels; never run training.

Run from any directory: python -X utf8 tools/check_results.py
Only the review report directory is written. NumPy and pandas are required.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path, PurePosixPath
import re
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "02_实验工程"
EX = CODE / "outputs/experiments"
REPORT = ROOT / "04_核对记录"
LAYERS = {
    "v3": "20261127-optimize/eval",
    "models": "20261127-optimize/eval-models",
    "strong": "20261127-strong/eval",
    "noise": "20261127-local/strong-noise/eval",
    "coverage": "20261128-coverage/eval",
    "fed": "20261128-fedcrc/eval",
}
CONDITIONS = ("clean", "noise", "occlusion", "both")
SEQUENCE = [
    ("1 strong network + equal candidates vs strong network, rotor noise", "noise", "noise", "S/stack_multi", "S/baseline"),
    ("2 equal-candidate filter vs audio-only filter", "clean", "v3", "grid_multi", "grid_audio"),
    ("3 strong network + equal candidates vs strong network, clean", "clean", "strong", "S/stack_multi", "S/baseline"),
    ("4 equal-candidate filter vs single-candidate filter", "clean", "v3", "grid_multi", "grid_top1"),
    ("5 baseline network + equal candidates vs baseline network, clean", "clean", "models", "{M}/stack_multi", "{M}/baseline"),
    ("soft weighting vs equal candidates (pre-specified check of a negative transfer)", "clean", "v3", "weighted", "grid_multi"),
]
METHODS = [("raw", "raw", "pooled")] + [
    (f"{scope}_{method}", method, scope)
    for scope in ("pooled", "cond") for method in ("dev3_emp", "fed_emp", "fed_crc")
]
PUBLISHED_MD5 = {
    "metadata_eval.zip": "a35720627712f45d67cc7f59b3724087",
    "metadata_eval_map_to_original_filenames.txt": "73f23d23c54aea0ae4b9f3ae959029d7",
}


def digest(path, algorithm="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def official_labels():
    folder = CODE / "data/archives/STARSS23-eval"
    for name, expected in PUBLISHED_MD5.items():
        if digest(folder / name, "md5") != expected:
            raise ValueError(f"Official label checksum mismatch: {name}")
    rooms, sites = {}, {}
    for line in (folder / "metadata_eval_map_to_original_filenames.txt").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.lower().startswith("mix_no"):
            continue
        number, original, *_ = [s.strip() for s in line.split(",")]
        rec = f"mix{int(number):03d}"
        room = re.findall(r"room\d+(?!\d)", original)
        site = [s for s in ("sony", "tau") if s in original.lower()]
        if len(room) != 1 or len(site) != 1 or rec in rooms:
            raise ValueError(f"Invalid or duplicate room/site mapping: {rec}")
        rooms[rec], sites[rec] = room[0], site[0]
    rows = {}
    with ZipFile(folder / "metadata_eval.zip") as z:
        for name in z.namelist():
            p = PurePosixPath(name)
            if p.suffix != ".csv" or name.startswith("__MACOSX/") or p.name.startswith("._"):
                continue
            if p.stem in rows:
                raise ValueError(f"Duplicate labels: {p.stem}")
            rows[p.stem] = [tuple(int(v) for v in line.split(","))
                            for line in z.read(name).decode("utf-8-sig").splitlines() if line.strip()]
    if len(rows) != 79 or set(rows) != set(rooms):
        raise ValueError("The official archive and mapping must contain the same 79 recordings")
    widths = {len(row) for rec in rows.values() for row in rec}
    if len(widths) != 1 or not widths <= {4, 5, 6}:
        raise ValueError(f"Unexpected metadata column counts: {widths}")
    width = widths.pop()
    if width == 5:
        all_rows = [row for rec in rows.values() for row in rec]
        no_distance = all(r[2] >= 0 and -180 <= r[3] <= 180 and -90 <= r[4] <= 90 for r in all_rows)
        no_source = all(-180 <= r[2] <= 180 and -90 <= r[3] <= 90 and r[4] >= 0 for r in all_rows)
        if no_distance == no_source:
            raise ValueError("Ambiguous or invalid five-column metadata")
        layout = "no_source" if no_source else "no_distance"
    else:
        layout = {4: "plain", 6: "development"}[width]
    source_available = layout in ("development", "no_distance")
    az_col, el_col = (3, 4) if source_available else (2, 3)
    labels = {}
    for rec, entries in rows.items():
        speech = defaultdict(list)
        for row in entries:
            if row[0] < 0 or not -180 <= row[az_col] <= 180 or not -90 <= row[el_col] <= 90:
                raise ValueError(f"Invalid angle or frame in {rec}")
            if row[1] in (0, 1):
                speech[row[0]].append((row[2] if source_available else 0, row[az_col]))
        # Without source IDs, any two speech annotations exclude the frame,
        # including two speakers with the same rounded bearing.
        labels[rec] = {frame: float(np.deg2rad(items[0][1])) for frame, items in speech.items()
                       if (len(set(items)) == 1 if source_available else len(items) == 1)}
    return labels, rooms, sites, layout


def error_rad(point, truth):
    return np.abs((point - truth + np.pi) % (2 * np.pi) - np.pi)


def point_metrics(truth, point):
    valid = np.isfinite(truth) & np.isfinite(point)
    if not valid.any():
        return None
    e = np.rad2deg(error_rad(point[valid], truth[valid]))
    return dict(n_target=int(np.isfinite(truth).sum()), n_scored=int(valid.sum()),
                output_coverage_pct=100 * valid.sum() / np.isfinite(truth).sum(),
                mae_deg=float(e.mean()), hit15_pct=float(100 * (e <= 15 + 1e-6).mean()),
                gross30_pct=float(100 * (e > 30 + 1e-6).mean()),
                hit15open_pct=float(100 * (e < 15 - 1e-6).mean()), median_deg=float(np.median(e)))


def load_stats():
    path = EX / "20261126-confirm/stats.py"
    spec = importlib.util.spec_from_file_location("archived_room_stats", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Review:
    def __init__(self, out):
        self.out = out
        self.checks = []

    def record(self, name, passed, **details):
        self.checks.append(dict(check=name, passed=bool(passed), **details))

    def compare(self, name, actual, expected, keys, columns=None, atol=1e-9):
        expected = pd.read_csv(expected, float_precision="round_trip") if isinstance(expected, Path) else expected
        columns = columns or [c for c in expected.columns if c not in keys]
        actual = actual.set_index(keys).sort_index()
        expected = expected.set_index(keys).sort_index()
        if not actual.index.is_unique or not expected.index.is_unique or not actual.index.equals(expected.index):
            self.record(name, False, reason="row keys differ or are duplicated", actual_rows=len(actual), expected_rows=len(expected))
            return
        errors, mismatched = {}, {}
        for col in columns:
            if col not in actual:
                mismatched[col] = "missing column"
            elif pd.api.types.is_numeric_dtype(expected[col]) and not pd.api.types.is_bool_dtype(expected[col]):
                a, b = actual[col].to_numpy(float), expected[col].to_numpy(float)
                ok = np.isclose(a, b, atol=atol, rtol=0, equal_nan=True)
                finite = np.isfinite(a) & np.isfinite(b)
                errors[col] = float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else 0.0
                if not ok.all():
                    mismatched[col] = int((~ok).sum())
            elif not actual[col].fillna("").astype(str).equals(expected[col].fillna("").astype(str)):
                mismatched[col] = "values differ"
        self.record(name, not mismatched, rows=len(actual), absolute_tolerance=atol,
                    max_absolute_errors=errors, mismatched=mismatched)

    def save(self, name, frame):
        frame.to_csv(self.out / name, index=False, encoding="utf-8-sig")


def run(review):
    manifest = json.loads((REPORT / "source_manifest.json").read_text(encoding="utf-8"))
    bad = [row["packaged"] for row in manifest["files"]
           if not (ROOT / row["packaged"]).is_file() or digest(ROOT / row["packaged"]) != row["packaged_sha256"]]
    review.record("交付副本与 SHA-256 清单", not bad, files=len(manifest["files"]), mismatched=bad)
    if bad:
        raise ValueError("Packaged files differ from the source manifest")
    labels, rooms, sites, layout = official_labels()
    prediction_count = 0
    for layer in LAYERS.values():
        folder = EX / layer
        tracks = json.loads((folder / "tracks.json").read_text(encoding="utf-8"))["files"]
        expected_files = {f"{rec}.npz" for rec in labels}
        if set(tracks) != expected_files or {p.name for p in folder.glob("*.npz")} != expected_files:
            raise ValueError(f"Prediction manifest coverage differs: {layer}")
        for name in sorted(expected_files):
            if digest(folder / name) != tracks[name]:
                raise ValueError(f"Prediction differs from original experiment hash: {layer}/{name}")
            prediction_count += 1
    review.record("逐帧预测与原实验 tracks.json", True, files=prediction_count, layers=len(LAYERS))
    review.record("官方标注校验和与格式", True, recordings=len(labels), rooms=len(set(rooms.values())), layout=layout)
    stats = load_stats()
    calibration = json.loads((EX / "20261128-fedcrc/dev/calibration.json").read_text(encoding="utf-8"))
    levels = calibration["levels"]
    point_rows = {key: [] for key in ("v3", "strong", "noise")}
    pair_rows, uncertainty_rows, frame_rows = [], [], []
    scaling_max, scaled_arrays = 0.0, 0
    for rec in sorted(labels):
        arrays = {}
        for name, layer in LAYERS.items():
            with np.load(EX / layer / f"{rec}.npz", allow_pickle=False) as z:
                arrays[name] = dict(z)
        frames, truths = {}, {}
        for cond in CONDITIONS:
            frame = arrays["v3"][f"{cond}/frame"]
            if frame.ndim != 1 or not np.isfinite(frame).all() or np.any(np.diff(frame) <= 0) or np.any(frame != frame.astype(int)):
                raise ValueError(f"Invalid frame grid: {rec}/{cond}")
            for layer, data in arrays.items():
                if f"{cond}/frame" in data and not np.array_equal(frame, data[f"{cond}/frame"]):
                    raise ValueError(f"Frame grids disagree: {rec}/{cond}/{layer}")
            frames[cond] = frame
            truths[cond] = np.array([labels[rec].get(int(f), np.nan) for f in frame])
            frame_rows.append(dict(recording=rec, room=rooms[rec], condition=cond,
                                   eligible_frames=int(np.isfinite(truths[cond]).sum())))
        head = dict(recording=rec, room=rooms[rec])
        base = {**arrays["v3"], **arrays["models"]}
        for cond in CONDITIONS:
            prefix = cond + "/"
            for key, value in base.items():
                if not key.startswith(prefix) or key.endswith("/frame") or "radius_" in key:
                    continue
                metrics = point_metrics(truths[cond], value)
                if metrics:
                    point_rows["v3"].append({**head, "condition": cond, "estimator": key[len(prefix):], **metrics})
            source = "strong" if cond in ("clean", "occlusion") else "noise"
            estimators = {k[len(prefix):]: v for k, v in arrays[source].items() if k.startswith(prefix + "S/")}
            estimators.update({est: arrays["v3"][prefix + est] for est in ("weighted", "grid_multi", "grid_top1", "grid_audio")})
            for est, value in estimators.items():
                metrics = point_metrics(truths[cond], value)
                if metrics:
                    point_rows[source].append({**head, "site": sites[rec], "condition": cond, "estimator": est, **metrics})
        for label, cond, source, method, reference in SEQUENCE:
            values = []
            for seed in range(3) if "{M}" in method else (None,):
                a = arrays[source][f"{cond}/" + method.replace("{M}", f"C_s{seed}")]
                b = arrays[source][f"{cond}/" + reference.replace("{M}", f"C_s{seed}")]
                truth = truths[cond]
                valid = np.isfinite(truth) & np.isfinite(a) & np.isfinite(b)
                if valid.any():
                    values.append((int(valid.sum()), float(np.rad2deg(error_rad(a[valid], truth[valid]) - error_rad(b[valid], truth[valid])).mean())))
            if values:
                if len(values) != (3 if "{M}" in method else 1):
                    raise ValueError(f"A training seed is missing paired frames: {rec}/{label}")
                pair_rows.append({**head, "comparison": label, "condition": cond,
                                  "n": float(np.mean([x[0] for x in values])), "delta_deg": float(np.mean([x[1] for x in values]))})
        for cond in CONDITIONS:
            truth = truths[cond]
            source = "strong" if cond in ("clean", "occlusion") else "noise"
            for est in ("S/stack_multi", "S/stack_audio", "grid_multi"):
                point = arrays["v3" if est == "grid_multi" else source][f"{cond}/{est}"]
                valid = np.isfinite(truth) & np.isfinite(point)
                prefix = f"{cond}/{est}/radius_"
                raw = arrays["fed"][prefix + "raw"]
                if raw.shape != (len(truth), len(levels)):
                    raise ValueError(f"Invalid radius shape: {rec}/{cond}/{est}")
                for key, method, scope in METHODS:
                    radius = arrays["fed"][prefix + key]
                    if not np.isfinite(radius[valid]).all() or np.any(radius[valid] < 0) or np.any(radius[valid] > np.pi + 1e-12):
                        raise ValueError(f"Invalid radius: {rec}/{cond}/{est}/{key}")
                    if method != "raw":
                        scales = [calibration["multipliers"][est]["pooled" if scope == "pooled" else cond][str(lvl)][method] for lvl in levels]
                        expected = np.minimum(np.pi, raw * np.array(scales)[None, :])
                        if not np.allclose(radius, expected, atol=1e-12, rtol=0, equal_nan=True):
                            raise ValueError(f"Stored calibrated arcs differ from raw arcs and multipliers: {rec}/{cond}/{est}/{key}")
                        finite = np.isfinite(expected)
                        if finite.any():
                            scaling_max = max(scaling_max, float(np.max(np.abs(radius[finite] - expected[finite]))))
                        scaled_arrays += 1
                    if valid.any():
                        errors = error_rad(point[valid], truth[valid])
                        for k, lvl in enumerate(levels):
                            r = radius[valid, k]
                            uncertainty_rows.append({**head, "site": sites[rec], "condition": cond, "estimator": est,
                                "scope_kind": scope, "calibration": method, "nominal": lvl, "n": int(valid.sum()),
                                "coverage": float((errors <= r + 1e-12).mean()), "width_deg": float(np.rad2deg(2 * r).mean())})
    review.record("各层预测帧对齐及校准乘子计算", True, scaled_arrays=scaled_arrays, max_absolute_error=scaling_max)
    frame_table = pd.DataFrame(frame_rows)
    review.save("recomputed_frame_counts.csv", frame_table)
    for name, rows in point_rows.items():
        table = pd.DataFrame(rows)
        review.save(f"recomputed_{name}_recordings.csv", table)
        review.compare(f"{name}：全部逐录制点指标", table, EX / LAYERS[name] / "recordings.csv", ["recording", "condition", "estimator"])
        if name in ("strong", "noise"):
            absolute = table.groupby(["condition", "estimator"])[["mae_deg", "hit15_pct", "gross30_pct"]].mean().reset_index()
            review.compare(f"{name}：录制等权绝对水平", absolute, EX / LAYERS[name] / "levels.csv", ["condition", "estimator"])
    s_points = pd.concat([pd.DataFrame(point_rows[n]) for n in ("strong", "noise")], ignore_index=True)
    s_levels = s_points[s_points.estimator.str.startswith("S/")].groupby(["condition", "estimator"])[["mae_deg", "hit15_pct", "gross30_pct"]].mean().reset_index()
    review.save("recomputed_strong_levels.csv", s_levels)
    pairs = pd.DataFrame(pair_rows)
    review.save("recomputed_contrasts_recordings.csv", pairs)
    review.compare("最终 6 项比较：逐录制配对差", pairs, EX / "20261128-v4/eval/contrasts-recordings.csv", ["recording", "comparison"])
    effects, active = [], True
    for i, (label, *_rest) in enumerate(SEQUENCE):
        rows = pairs[pairs.comparison == label].to_dict("records")
        result = stats.summary(rows, "delta_deg")
        total, count, room_names = stats.clusters(rows, "delta_deg")
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=len(room_names))))
        brute_p = float(np.mean(np.abs(signs @ total) >= abs(total.sum()) - 1e-9))
        review.record(f"比较 {i + 1}：独立枚举房间符号翻转 p 值", abs(brute_p - result["p"]) < 1e-12,
                      enumerated_patterns=len(signs), brute_p=brute_p, archived_algorithm_p=result["p"])
        if i < 5:
            status = "confirmatory" if active else "not_reached_in_fixed_sequence"
            confirmed = bool(active and result["point"] < 0 and result["p"] <= .05)
            active = confirmed
        else:
            status, confirmed = "outside_the_confirmatory_family", False
        effects.append(dict(comparison=label, **result, status=status, confirmed=confirmed))
    effects = pd.DataFrame(effects)
    review.save("recomputed_effects.csv", effects)
    review.compare("最终 6 项比较：效应、区间、p 值及顺序检验", effects, EX / "20261128-v4/eval/effects.csv", ["comparison"])
    uncertainty = pd.DataFrame(uncertainty_rows)
    keys = ["recording", "condition", "estimator", "scope_kind", "calibration", "nominal"]
    review.save("recomputed_uncertainty_recordings.csv", uncertainty)
    review.compare("Fed-CRC：全部逐录制覆盖率及弧宽", uncertainty, EX / "20261128-fedcrc/eval/uncertainty-recordings.csv", keys)
    room_keys = ["estimator", "scope_kind", "calibration", "nominal", "condition", "room"]
    by_room = uncertainty.groupby(room_keys)[["coverage", "width_deg"]].mean().reset_index()
    review.save("recomputed_uncertainty_room_condition.csv", by_room)
    review.compare("Fed-CRC：房间与条件汇总", by_room, EX / "20261128-fedcrc/eval/uncertainty-room-condition.csv", room_keys)
    aggregation = dict(rooms=("room", "nunique"), coverage=("coverage", "mean"), min_room_coverage=("coverage", "min"), width_deg=("width_deg", "mean"))
    cond_keys = ["estimator", "scope_kind", "calibration", "nominal", "condition"]
    by_cond = by_room.groupby(cond_keys).agg(**aggregation).reset_index()
    review.save("recomputed_uncertainty_by_condition.csv", by_cond)
    review.compare("Fed-CRC：分条件房间等权指标", by_cond, EX / "20261128-fedcrc/eval/uncertainty-by-condition.csv", cond_keys)
    pooled_room = by_room[by_room.scope_kind == "pooled"].groupby(["estimator", "calibration", "nominal", "room"])[["coverage", "width_deg"]].mean().reset_index()
    pooled_keys = ["estimator", "calibration", "nominal"]
    pooled = pooled_room.groupby(pooled_keys).agg(**aggregation).reset_index()
    review.save("recomputed_uncertainty_summary.csv", pooled)
    review.compare("Fed-CRC：四条件综合指标", pooled, EX / "20261128-fedcrc/eval/uncertainty-summary.csv", pooled_keys)
    # Width contrasts use recording-equal differences, while the displayed
    # absolute widths and coverages use room-equal averages.
    width_rows = []
    for scope in ("pooled", "cond"):
        for lvl in levels:
            for cond in (["all"] if scope == "pooled" else CONDITIONS):
                sub = uncertainty[(uncertainty.scope_kind == scope) & (uncertainty.calibration == "fed_crc") & (uncertainty.nominal == lvl)]
                if cond != "all":
                    sub = sub[sub.condition == cond]
                a = sub[sub.estimator == "S/stack_multi"].groupby(["recording", "room"])[["coverage", "width_deg"]].mean()
                b = sub[sub.estimator == "S/stack_audio"].groupby(["recording", "room"])[["coverage", "width_deg"]].mean()
                idx = a.index.intersection(b.index)
                differences = [dict(recording=rec, room=room, dw=float(a.loc[(rec, room), "width_deg"] - b.loc[(rec, room), "width_deg"])) for rec, room in idx]
                result = stats.summary(differences, "dw")
                def room_mean(est):
                    return sub[sub.estimator == est].groupby(["room", "condition"])[["coverage", "width_deg"]].mean().groupby("room").mean().mean()
                mean_a, mean_b = room_mean("S/stack_multi"), room_mean("S/stack_audio")
                width_rows.append(dict(scope=scope, condition=cond, nominal=lvl,
                    multi_coverage=mean_a.coverage, multi_width_deg=mean_a.width_deg,
                    audio_coverage=mean_b.coverage, audio_width_deg=mean_b.width_deg,
                    delta_width_deg=result["point"], ci_low=result["low"], ci_high=result["high"],
                    p=result["p"], rooms_narrowed=result["rooms_negative"], rooms=result["rooms"]))
    widths = pd.DataFrame(width_rows)
    review.save("recomputed_paired_width.csv", widths)
    review.compare("Fed-CRC：配对弧宽差及统计区间", widths, EX / "20261128-fedcrc/ablations/paired_width_eval.csv", ["scope", "condition", "nominal"])
    return dict(recordings=79, rooms=len(set(rooms.values())), eligible_recordings=int((frame_table.query("condition == 'clean'").eligible_frames > 0).sum()),
                official_annotation_bins_100ms=sum(len(v) for v in labels.values()),
                eligible_frames_per_condition=frame_table.groupby("condition").eligible_frames.sum().to_dict(),
                source_files=manifest["source_count"], prediction_files=prediction_count,
                point_metric_rows=sum(len(rows) for rows in point_rows.values()), uncertainty_rows=len(uncertainty),
                primary_effect=effects.iloc[0].to_dict(), strong_levels=s_levels.to_dict("records"),
                fedcrc_80_pooled=pooled.query("estimator == 'S/stack_multi' and calibration == 'fed_crc' and nominal == 0.8").to_dict("records"),
                fedcrc_80_noise=by_cond.query("estimator == 'S/stack_multi' and scope_kind == 'cond' and calibration == 'fed_crc' and nominal == 0.8 and condition == 'noise'").to_dict("records"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    out = args.output.resolve()
    if out == CODE or CODE in out.parents:
        parser.error("Reports must be outside the archived experiment tree")
    out.mkdir(parents=True, exist_ok=True)
    review, summary, fatal = Review(out), {}, None
    try:
        summary = run(review)
    except Exception as exc:
        fatal = f"{type(exc).__name__}: {exc}"
        review.record("重算执行", False, error=fatal)
    passed = fatal is None and all(item["passed"] for item in review.checks)
    payload = dict(passed=passed, generated_utc=datetime.now(timezone.utc).isoformat(),
                   summary=summary, checks=review.checks,
                   scope="Archived predictions and official labels; no model retraining or inference from raw media.")
    (out / "results_check.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 论文主要结果重算记录", "", f"结果：{'全部已执行项目一致' if passed else '存在差异或执行失败，见下表及 JSON'}。", "",
             "核对入口直接读取官方标注和 NPZ 逐帧预测，重新计算误差、命中率、配对效应及覆盖率；原汇总表只用于比较，不参与指标计算。", "",
             "| 核对项目 | 结果 |", "|---|---|"]
    lines += [f"| {row['check']} | {'一致' if row['passed'] else '不一致 / 失败'} |" for row in review.checks]
    if summary:
        effect = summary["primary_effect"]
        lines += ["", f"共 {summary['recordings']} 段评价录制、{summary['rooms']} 个房间；其中 {summary['eligible_recordings']} 段有符合评分条件的语音帧。",
                  f"官方 100 ms 标注含 {summary['official_annotation_bins_100ms']:,} 个单说话者时间格；在实际 200 ms 预测网格上，每个条件参与评分的格数为 {summary['eligible_frames_per_condition']['clean']:,}。",
                  f"重算 {summary['point_metric_rows']:,} 行逐录制点指标、{summary['uncertainty_rows']:,} 行覆盖率与弧宽指标。",
                  "", f"主要噪声对比：MAE 配对差 {effect['point']:.8f}°，95% 区间 [{effect['low']:.8f}, {effect['high']:.8f}]°，p = {effect['p']:.5f}。",
                  "", "## 口径与范围", "",
                  "- 点指标先在录制内平均，再对录制等权；训练种子在同一录制内平均。",
                  "- Fed-CRC 覆盖率和绝对弧宽先对录制等权，再对房间等权；综合结果对四种条件等权。",
                  "- 配对区间调用原 stats.py；p 值另外独立枚举全部房间符号组合核对。",
                  "- 保存预测的 SHA-256 同时与交付清单和原实验 tracks.json 比较。",
                  "- 校准弧由附带的 raw radius 和既定乘子再次计算；未重新从原始校准音视频生成客户端损失曲线。",
                  "- AVQ、十档噪声扫描等补充实验已有输出，代码位置见源码说明.txt。本次交付验证未从原始音视频重复训练或推理。",
                  "", "详细数值误差见 results_check.json；重算表以 recomputed_ 开头，原实验结果文件未被覆盖。"]
    if fatal:
        lines += ["", f"执行错误：`{fatal}`。"]
    (out / "结果核对报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(dict(passed=passed, checks=len(review.checks), failed=[x["check"] for x in review.checks if not x["passed"]],
                          report=str(out / "results_check.json"), fatal=fatal), ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
