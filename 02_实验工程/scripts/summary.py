"""Aggregate held-out predictions with equal weight per recording.

CSV score columns are equal-owner means within each seed, then equal-seed
means within each recording. Per-recording counts such as n_target follow
the same rule, with total expected/scorable recording counts reported
separately. Intervals describe these predictions conditional on fitted models.
"""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .dataset import write_file


MODEL = ("condition", "method", "head", "variant")
RECORD = ("room", "recording", *MODEL)
KEY = (*RECORD, "seed", "owner")
SCORES = (
    "n_target", "n_scored", "no_output_rate", "mae_deg", "p95_deg", "n_paired",
    "paired_mae_deg", "paired_delta_vs_raw_deg", "paired_label_seconds", "n_prediction_only",
    "n_paired_audio_kf", "mae_on_audio_kf_pairs_deg", "paired_delta_vs_audio_kf_deg",
    "n_audio_observed", "n_audio_rejected", "n_vision_observed", "n_vision_rejected",
    "visual_n", "visual_nll", "coverage_50", "width_50_deg", "coverage_80",
    "width_80_deg", "coverage_90", "width_90_deg",
    "n_speech_only", "mae_speech_only_deg", "n_target_masked", "mae_target_masked_deg",
)
# Paired differences that evaluation already forms inside each recording, for the
# primary model in every condition: (label, variant row, column holding the difference).
CONTRASTS = (
    ("calibrated_minus_raw", "calibrated", "paired_delta_vs_raw_deg"),
    ("fixed_minus_audio_kf", "fixed", "paired_delta_vs_audio_kf_deg"),
    ("raw_minus_audio_kf", "raw", "paired_delta_vs_audio_kf_deg"),
    ("calibrated_minus_audio_kf", "calibrated", "paired_delta_vs_audio_kf_deg"),
)
RESAMPLES = 2000
RNG_SEED = 2027


def _groups(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    for key, members in sorted(groups.items()):
        yield dict(zip(keys, key)), members


def _mean(values):
    finite = [v for v in values if math.isfinite(v)]
    return math.fsum(finite) / len(finite) if finite else math.nan


def _means(rows):
    return {key: _mean(row[key] for row in rows) for key in SCORES}


def _read_attempt(path):
    config_path = path / "config.json"
    stage = json.loads(config_path.read_text(encoding="utf-8")).get("stage") if config_path.exists() else None
    data = []
    keys = set()
    with (path / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = set(KEY) | {"n_target", "n_scored", "mae_deg"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing metrics columns {sorted(missing)}")
        for row in reader:
            record = {k: (row[k] or "").strip() for k in KEY}
            if not all(record.values()):
                raise ValueError(f"{path}: empty metric identifier")
            record["seed"] = int(record["seed"])
            for key in ("method", "head", "condition", "variant"):
                record[key] = record[key].lower()
            unique = tuple(record[k] for k in KEY)
            if unique in keys:
                raise ValueError(f"{path}: duplicate metric row {unique}")
            keys.add(unique)
            row_stage = row.get("stage") or stage
            if stage and row_stage != stage:
                raise ValueError(f"{path}: inconsistent stage")
            stage = row_stage
            for k in SCORES:
                record[k] = float(row[k]) if row.get(k, "") not in ("", None) else math.nan
                if math.isinf(record[k]):
                    raise ValueError(f"{path}: infinite metric {k}")
            data.append(record)
    jobs = {(row["room"], row["seed"]) for row in data}
    if len(jobs) != 1:
        raise ValueError(f"{path}: each completed attempt must have one room and seed and at least one metric")
    return data, jobs.pop(), stage or "unspecified"


def _mean_over_recordings(rows, keys):
    output = []
    for info, group in _groups(rows, keys):
        info.update(_means(group))
        info.update(n_recordings=len(group), n_rooms=len({r["room"] for r in group}),
                    n_recordings_mae=sum(math.isfinite(r["mae_deg"]) for r in group),
                    n_recordings_paired=sum(math.isfinite(r["paired_mae_deg"]) for r in group),
                    n_recordings_paired_audio_kf=sum(math.isfinite(r["mae_on_audio_kf_pairs_deg"]) for r in group),
                    n_recordings_visual=sum(math.isfinite(r["visual_nll"]) for r in group),
                    sum_recording_n_target=math.fsum(r["n_target"] for r in group if math.isfinite(r["n_target"])),
                    sum_recording_n_paired=math.fsum(r["n_paired"] for r in group if math.isfinite(r["n_paired"])))
        output.append(info)
    return output


def _primary(data, jobs):
    # Form each difference before averaging across seeds, so one missing
    # member of a pair cannot give the other member extra weight.
    pair_values = defaultdict(list)
    rooms_records = sorted({(r["room"], r["recording"]) for r in data})
    selected = [r for r in data if (r["method"], r["head"], r["condition"]) == ("fedavg", "nig", "clean")
                and r["variant"] in ("raw", "calibrated")]
    for key, rows in _groups(selected, ("room", "recording", "seed", "owner")):
        variants = {r["variant"]: r for r in rows}
        if "raw" in variants and "calibrated" in variants:
            raw, cal = variants["raw"], variants["calibrated"]
            if raw["n_paired"] != cal["n_paired"]:
                raise ValueError(f"{key}: primary variants have unequal paired counts")
            if raw["n_paired"] > 0 and all(math.isfinite(r["paired_mae_deg"]) for r in (raw, cal)):
                delta = cal["paired_mae_deg"] - raw["paired_mae_deg"]
                if math.isfinite(cal["paired_delta_vs_raw_deg"]) and not math.isclose(
                        delta, cal["paired_delta_vs_raw_deg"], rel_tol=1e-7, abs_tol=1e-7):
                    raise ValueError(f"{key}: inconsistent paired difference")
                pair_values[(key["room"], key["recording"])].append(delta)

    deltas_by_room = defaultdict(list)
    for room, rec in rooms_records:
        deltas = pair_values[(room, rec)]
        if deltas:
            deltas_by_room[room].append(_mean(deltas))
    sums = np.array([math.fsum(values) for values in deltas_by_room.values()])
    counts = np.array([len(values) for values in deltas_by_room.values()], dtype=int)
    n_rooms = len(counts)
    n_paired = int(counts.sum())
    low = high = math.nan
    if n_rooms >= 2:
        rng = np.random.default_rng(RNG_SEED)
        draws = rng.integers(0, n_rooms, size=(RESAMPLES, n_rooms))
        estimates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
        low, high = (float(v) for v in np.percentile(estimates, [2.5, 97.5]))
    return {
        "method": "fedavg", "head": "nig", "condition": "clean",
        "contrast": "calibrated_minus_raw_paired_mae_deg",
        "delta_deg": float(sums.sum() / n_paired) if n_paired else math.nan,
        "n_recordings": len(rooms_records), "n_recordings_paired": n_paired,
        "n_room_recording_seed_pairs": sum(len(values) for values in pair_values.values()),
        "n_rooms": len({room for room, _ in jobs}), "n_rooms_paired": n_rooms,
        "ci_low_deg": low, "ci_high_deg": high,
        "ci_method": "room_cluster_percentile_95" if n_rooms >= 2 else "fewer_than_two_paired_rooms",
        "ci_scope": "descriptive_on_available_held_out_predictions",
        "bootstrap_reps": RESAMPLES if n_rooms >= 2 else 0, "bootstrap_seed": RNG_SEED,
    }


def _contrasts(data):
    """Seed-averaged paired differences per recording, pooled with equal recording weight.

    The interval resamples whole rooms, as for the primary comparison. A negative
    difference against audio_kf means fusion tracked better than acoustics alone.
    """
    model = [r for r in data if (r["method"], r["head"]) == ("fedavg", "nig")]
    rows = []
    for condition in sorted({r["condition"] for r in model}):
        for label, variant, column in CONTRASTS:
            by_recording = defaultdict(list)
            for r in model:
                if (r["condition"], r["variant"]) == (condition, variant) and math.isfinite(r[column]):
                    by_recording[(r["room"], r["recording"])].append(r[column])
            by_room = defaultdict(list)
            for (room, _), values in sorted(by_recording.items()):
                by_room[room].append(_mean(values))
            sums = np.array([math.fsum(values) for values in by_room.values()])
            counts = np.array([len(values) for values in by_room.values()], dtype=int)
            low = high = math.nan
            if len(counts) >= 2:
                draws = np.random.default_rng(RNG_SEED).integers(0, len(counts), size=(RESAMPLES, len(counts)))
                low, high = (float(v) for v in np.percentile(
                    sums[draws].sum(axis=1) / counts[draws].sum(axis=1), [2.5, 97.5]))
            rows.append({
                "method": "fedavg", "head": "nig", "condition": condition,
                "contrast": label + "_paired_mae_deg",
                "delta_deg": float(sums.sum() / counts.sum()) if len(counts) else math.nan,
                "n_recordings_paired": int(counts.sum()), "n_rooms_paired": len(counts),
                "ci_low_deg": low, "ci_high_deg": high,
                "ci_method": "room_cluster_percentile_95" if len(counts) >= 2 else "fewer_than_two_paired_rooms",
            })
    return rows


def _save_table(path, rows, headers, metadata):
    fields = [*metadata, *headers]
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(metadata | row for row in rows)
    write_file(path, write)


def summarize(attempts: list[Path], dest: Path, *, expected_jobs: int, partial: bool) -> dict:
    """Write per-recording, per-room, overall, primary and paired-contrast tables."""
    if expected_jobs < len(attempts) or expected_jobs < 0:
        raise ValueError("expected_jobs cannot be smaller than the number of completed attempts")
    dest = Path(dest)
    data, jobs, stages = [], set(), set()
    for attempt in attempts:
        rows, job, stage = _read_attempt(Path(attempt))
        if job in jobs:
            raise ValueError(f"multiple completed attempts for room/seed {job}")
        jobs.add(job)
        data.extend(rows)
        stages.add(stage)
    if len(stages) > 1:
        raise ValueError(f"mixed experiment stages: {sorted(stages)}")
    stage = next(iter(stages), "unspecified")
    partial = bool(partial or len(jobs) != expected_jobs)
    metadata = {
        "stage": stage, "scope": ("partial_" if partial else "") + stage,
        "partial": partial, "completed_jobs": len(jobs), "expected_jobs": expected_jobs,
    }
    seeds = {}
    for key, group in _groups(data, (*RECORD, "seed")):
        if key["method"] != "local" and len(group) != 1:
            raise ValueError(f"{key}: one global model per seed is required")
        idx = tuple(key[k] for k in (*RECORD, "seed"))
        seeds[idx] = key | _means(group) | {
            "n_owners": len(group), "n_owners_scored": sum(math.isfinite(r["mae_deg"]) for r in group),
        }
    # Preserve missing cells as unavailable, including a whole recording absent
    # in one seed but present in another seed of the same held-out room.
    rooms_records = defaultdict(set)
    models = set()
    for row in data:
        rooms_records[row["room"]].add(row["recording"])
        models.add(tuple(row[k] for k in MODEL))
    empty = {k: math.nan for k in SCORES}
    for room, seed in jobs:
        for rec in rooms_records[room]:
            for model in models:
                idx = (room, rec, *model, seed)
                if idx not in seeds:
                    seeds[idx] = dict(zip((*RECORD, "seed"), idx)) | empty | {"n_owners": 0, "n_owners_scored": 0}
    recording = []
    for key, group in _groups(seeds.values(), RECORD):
        recording.append(key | _means(group) | {
            "n_seeds": len(group), "n_seeds_with_rows": sum(r["n_owners"] > 0 for r in group),
            "n_seeds_mae": sum(math.isfinite(r["mae_deg"]) for r in group),
            "n_seeds_paired": sum(math.isfinite(r["paired_mae_deg"]) for r in group),
            "n_owner_seed_rows": sum(r["n_owners"] for r in group),
            "n_owner_seed_rows_scored": sum(r["n_owners_scored"] for r in group),
        })
    rooms = _mean_over_recordings(recording, ("room", *MODEL))
    results = _mean_over_recordings(recording, MODEL)
    primary = _primary(data, jobs)
    rec_counts = ("n_seeds", "n_seeds_with_rows", "n_seeds_mae", "n_seeds_paired",
                  "n_owner_seed_rows", "n_owner_seed_rows_scored")
    counts = ("n_recordings", "n_rooms", "n_recordings_mae", "n_recordings_paired", "n_recordings_paired_audio_kf", "n_recordings_visual",
              "sum_recording_n_target", "sum_recording_n_paired")
    _save_table(dest / "recording_results.csv", recording, (*RECORD, *SCORES, *rec_counts), metadata)
    _save_table(dest / "room_results.csv", rooms, ("room", *MODEL, *SCORES, *counts), metadata)
    _save_table(dest / "results.csv", results, (*MODEL, *SCORES, *counts), metadata)
    _save_table(dest / "primary.csv", [primary], tuple(primary), metadata)
    _save_table(dest / "contrasts.csv", _contrasts(data), (
        "method", "head", "condition", "contrast", "delta_deg", "n_recordings_paired",
        "n_rooms_paired", "ci_low_deg", "ci_high_deg", "ci_method"), metadata)
    plotted = _coverage_plot(results, dest / "coverage_width.png", metadata["scope"])
    files = ["recording_results.csv", "room_results.csv", "results.csv", "primary.csv", "contrasts.csv"]
    if plotted:
        files.append("coverage_width.png")
    return metadata | {
        "n_recordings": primary["n_recordings"], "n_rooms": primary["n_rooms"],
        "n_rows": len(results), "primary_delta_deg": primary["delta_deg"] if math.isfinite(primary["delta_deg"]) else None,
        "paths": {Path(filename).stem: str(dest / filename) for filename in files},
    }


def _coverage_plot(results, path, scope):
    rows = [r for r in results if (r["method"], r["head"], r["condition"]) == ("fedavg", "nig", "clean")
            and r["variant"] in ("raw", "calibrated") and math.isfinite(r["coverage_90"])]
    if not rows:
        path.unlink(missing_ok=True)
        return False
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(7, 3.2), layout="constrained")
    FigureCanvasAgg(fig)
    coverage, width = fig.subplots(1, 2)
    levels = [50, 80, 90]
    for row in rows:
        coverage.plot(levels, [100 * row[f"coverage_{l}"] for l in levels], marker="o", label=row["variant"])
        width.plot(levels, [row[f"width_{l}_deg"] for l in levels], marker="o", label=row["variant"])
    coverage.plot([50, 90], [50, 90], color="0.55", linestyle="--", linewidth=1)
    coverage.set(ylabel="Empirical coverage (%)", ylim=(0, 102))
    width.set(ylabel="Mean interval width (deg)", ylim=(0, None))
    for ax in (coverage, width):
        ax.set(xlabel="Nominal coverage (%)", xticks=levels)
    coverage.legend()
    fig.suptitle(f"FedAvg / NIG, original recordings ({scope})")
    write_file(path, lambda f: fig.savefig(f, format="png", dpi=140), binary=True)
    return True
