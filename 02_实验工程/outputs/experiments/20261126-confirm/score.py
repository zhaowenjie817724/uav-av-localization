"""Join labels to the fixed trajectories and score the pre-specified comparisons.

Usage: python score.py dev|formal|eval|pooled        (the evaluation stage is scored once)

Each comparison is `test - reference` on the label frames of one recording and condition where
the single talker is annotated and both estimators give an output: mean absolute circular error
(degrees), share of frames within 15 degrees and share beyond 30 degrees (percentage points).
Labels are whole degrees and the grid has 3 degree cells, so errors of the grid filters are whole
numbers and many frames sit exactly on a threshold. A frame at 15 degrees is within 15 degrees and
a frame at 30 degrees is not beyond 30; `hit15open` leaves the frames at 15 degrees out.
Estimators that exist in several versions (baseline seeds, particle runs) are compared version
by version and averaged within the recording. Rooms are the unit of inference (stats.py).
"""
import sys
import json
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import frozen
import methods
import stats
from grid import difference
from scripts.dataset import save_csv, save_json

ALPHA = 0.05
TIE = 1e-6                                           # degrees; decides the frames that sit on a threshold
METRICS = {"delta_mae_deg": -1, "delta_hit15_pp": +1, "delta_gross30_pp": -1,       # sign of an improvement
           "delta_hit15open_pp": +1}
LEVELS = ("mae_deg", "hit15_pct", "gross30_pct", "hit15open_pct")
PARTICLE = "pf"
ESTIMATORS = ("audio", "grid_audio", "grid_top1", "grid_multi", "lag_audio", "lag_multi", "multi_no_reset",
              "multi_no_visual_floor", "multi_no_audio_floor", "multi_bare", "kf_audio", "kf_nn", "kf_pda",
              "near30", "near30_kf", PARTICLE, "yolox_multi")
BASELINE = ("baseline", "stack_audio", "stack_multi", "stack_yolox")
# (test, reference). Entries ending in @ are completed with every baseline family of the stage.
COMPARISONS = [
    ("grid_multi", "grid_audio"), ("grid_multi", "grid_top1"), ("grid_top1", "grid_audio"),
    ("grid_multi", "kf_audio"), ("grid_audio", "kf_audio"), ("grid_audio", "audio"), ("grid_multi", "audio"),
    ("lag_multi", "lag_audio"), ("lag_multi", "grid_multi"), ("lag_audio", "grid_audio"),
    ("grid_multi", "multi_no_reset"), ("grid_multi", "multi_no_visual_floor"),
    ("grid_multi", "multi_no_audio_floor"), ("grid_multi", "multi_bare"),
    ("grid_multi", "kf_nn"), ("grid_multi", "kf_pda"), ("grid_multi", PARTICLE),
    ("grid_multi", "near30"), ("grid_multi", "near30_kf"),
    ("kf_nn", "kf_audio"), ("kf_pda", "kf_audio"), ("near30_kf", "kf_audio"), ("near30", "audio"),
    ("yolox_multi", "grid_audio"), ("grid_multi", "yolox_multi"),
    ("grid_multi", "baseline@"), ("grid_audio", "baseline@"), ("grid_top1", "baseline@"),
    ("lag_multi", "baseline@"), ("yolox_multi", "baseline@"),
    ("stack_multi@", "baseline@"), ("stack_audio@", "baseline@"), ("stack_multi@", "stack_audio@"),
    ("stack_yolox@", "baseline@"), ("stack_multi@", "grid_multi"),
]
# The confirmatory sequence on the evaluation rooms, unperturbed recordings; @ is the primary baseline family.
SEQUENCE = [("grid_multi", "grid_audio", "delta_mae_deg"), ("stack_multi@", "baseline@", "delta_mae_deg"),
            ("grid_multi", "baseline@", "delta_hit15_pp"), ("grid_multi", "grid_top1", "delta_mae_deg"),
            ("grid_multi", "baseline@", "delta_mae_deg")]


def family_models(stage):
    """Baseline family -> its model tags. Development-set recordings have the one family that never saw them."""
    if stage != "eval":
        return {"X": [f"X_s{seed}" for seed in frozen.SEEDS]}
    one = {family: [f"{family}_s{seed}" for seed in frozen.SEEDS] for family in frozen.EVAL_FAMILIES}
    return {**one, "H": one["A"] + one["B"]}          # H: the six half-set models together


def tables(stage):
    """(recording, condition) -> filter trajectories, and -> model tag -> baseline trajectories."""
    folder = frozen.folder(stage)
    hashes = {}
    for line in (folder / "tracks.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split()
        if name in hashes:
            raise ValueError("Duplicate trajectory hash")
        hashes[name] = digest
        if frozen.sha256(folder / name) != digest:
            raise ValueError(f"{name} is not the file whose hash was recorded")
    if set(hashes) != {"trajectories.csv.gz", "baseline-tracks.csv.gz"}:
        raise ValueError("Incomplete trajectory hash manifest")
    keys = ["recording", "condition"]
    read = lambda name: pd.read_csv(folder / name, float_precision="round_trip")       # noqa: E731
    plain = {key: part.reset_index(drop=True) for key, part in read("trajectories.csv.gz").groupby(keys, sort=False)}
    models = defaultdict(dict)
    for (*key, tag), part in read("baseline-tracks.csv.gz").groupby([*keys, "model"], sort=False):
        part = part.reset_index(drop=True)
        if tuple(key) not in plain or not np.array_equal(part["frame"], plain[tuple(key)]["frame"]):
            raise ValueError(f"Baseline trajectory of {tag} is on another time grid: {key}")
        models[tuple(key)][tag] = part
    return plain, models


def complete(stage, plain, models):
    """Condition -> families with an output of every model for every recording; a partial family stops the run."""
    out = defaultdict(list)
    expected = {(rec, condition) for rec in frozen.recordings(stage) for condition in frozen.CONDITIONS}
    if set(plain) != expected:
        raise ValueError(f"Trajectory coverage differs from the stage index: missing {len(expected - set(plain))}, "
                         f"extra {len(set(plain) - expected)} recording/condition pairs")
    for key, table in plain.items():
        frames = table["frame"].to_numpy()
        if not len(frames) or not np.isfinite(frames).all() or np.any(frames != frames.astype(int)) or np.any(np.diff(frames) <= 0):
            raise ValueError(f"Invalid, duplicate or unordered frames: {key}")
        if not np.array_equal(frames, frozen.cached(stage, key[0], [key[1]])[key[1]]["frame"]):
            raise ValueError(f"Trajectory frames differ from the cached observations: {key}")
    for condition in frozen.CONDITIONS:
        keys = [key for key in plain if key[1] == condition]
        for family, tags in family_models(stage).items():
            present = sum(tag in models.get(key, {}) for key in keys for tag in tags)
            if present == len(keys) * len(tags):
                out[condition].append(family)
            elif present:
                raise ValueError(f"Family {family} is incomplete in the {condition} condition: "
                                 f"{present} of {len(keys) * len(tags)} outputs")
        if stage == "eval" and set(out[condition]) != set(family_models(stage)):
            raise ValueError(f"The evaluation stage requires C, N, A and B, all three seeds: {condition}")
    return out


def versions(name, stage, plain, models):
    """Version key -> trajectory of one estimator on one recording and condition."""
    if "@" in name:
        column, family = name.split("@")
        return {tag: models[tag][column].to_numpy() for tag in family_models(stage)[family]}
    if name == PARTICLE:
        return {run: plain[f"pf_run{run}"].to_numpy() for run in range(methods.PARTICLE_RUNS)}
    return {None: plain[name].to_numpy()}


def paired(test, reference):
    """Pairs of trajectories: version by version, a single-version estimator meeting every version of the other."""
    if None in reference:
        return [(t, reference[None]) for t in test.values()]
    if None in test:
        return [(test[None], r) for r in reference.values()]
    if test.keys() != reference.keys():
        raise ValueError("Versions of the two estimators do not correspond")
    return [(test[key], reference[key]) for key in test]


def error(pred, target):
    return np.abs(np.rad2deg(difference(pred, target)))


def level(e, prefix):
    return {f"{prefix}mae_deg": e.mean(), f"{prefix}hit15_pct": 100 * (e <= 15 + TIE).mean(),
            f"{prefix}gross30_pct": 100 * (e > 30 + TIE).mean(), f"{prefix}hit15open_pct": 100 * (e < 15 - TIE).mean()}


def compare(target, test, reference):
    ok = np.isfinite(target) & np.isfinite(test) & np.isfinite(reference)
    if not ok.any():
        return None
    e_test, e_ref = error(test[ok], target[ok]), error(reference[ok], target[ok])
    new, old = level(e_test, "method_"), level(e_ref, "reference_")
    return {"n_paired": int(ok.sum()), **old, **new, "delta_mae_deg": (e_test - e_ref).mean(),
            **{f"delta_{name[:-4]}_pp": new["method_" + name] - old["reference_" + name] for name in LEVELS[1:]}}


def describe(target, pred):
    ok = np.isfinite(target) & np.isfinite(pred)
    if not ok.any():
        return None
    e = error(pred[ok], target[ok])
    return {"n_scored": int(ok.sum()), **level(e, ""), "median_deg": float(np.median(e))}


def averaged(values):
    """Mean over versions of each quantity; None when no version has a paired frame."""
    values = [v for v in values if v is not None]
    return {key: float(np.mean([v[key] for v in values])) for key in values[0]} if values else None


def expand(stage, families):
    """The comparison list of one condition with @ completed by each available family."""
    out = []
    for test, reference in COMPARISONS:
        if "@" not in test + reference:
            out.append((test, reference))
        out += [(test.replace("@", "@" + family), reference.replace("@", "@" + family))
                for family in families if "@" in test + reference]
    return out


def score(stage):
    """Per-recording rows of every comparison and of every estimator on its own."""
    plain, models = tables(stage)
    families = complete(stage, plain, models)
    rooms, records, cfg = frozen.rooms(stage), frozen.recordings(stage), frozen.config(stage)
    rows, single, targets = [], [], {}
    for (recording, condition), table in plain.items():
        if recording not in targets:
            targets[recording] = frozen.labels(stage, records[recording])[0]
        frame = table["frame"].to_numpy()
        target = np.array([targets[recording].get(int(f), (-1, np.nan))[1] for f in frame])
        head = dict(room=rooms[recording], recording=recording, condition=condition,
                    n_target=int(np.isfinite(target).sum()))
        get = lambda name: versions(name, stage, table, models.get((recording, condition), {}))  # noqa: E731
        for test, reference in expand(stage, families[condition]):
            found = averaged(compare(target, t, r) for t, r in paired(get(test), get(reference)))
            if found:
                rows.append({**head, "comparison": f"{test}_minus_{reference}", **found})
        names = [*ESTIMATORS, *(f"{column}@{family}" for family in families[condition] for column in BASELINE)]
        for name in names:
            found = averaged(describe(target, pred) for pred in get(name).values())
            if found:
                single.append({**head, "estimator": name, **found})
    return rows, single, families, cfg


def effect(group):
    """Recording-equal levels and room-level inference of one comparison in one condition."""
    out = dict(rooms=len({r["room"] for r in group}), recordings=len(group),
               paired=round(sum(r["n_paired"] for r in group)))
    for side in ("reference_", "method_"):
        out.update({side + name: float(np.mean([r[side + name] for r in group])) for name in LEVELS})
    for metric, better in METRICS.items():
        found = stats.summary(group, metric, ALPHA)
        out.update({metric: found["point"], metric + "_p": found["p"], metric + "_low": found["low"],
                    metric + "_high": found["high"], metric + "_boot_low": found["boot_low"],
                    metric + "_boot_high": found["boot_high"],
                    metric + "_rooms_better": found["rooms_negative" if better < 0 else "rooms_positive"]})
    return out


def effects(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["condition"], row["comparison"]].append(row)
    order = {condition: k for k, condition in enumerate(frozen.CONDITIONS)}
    return [dict(condition=condition, comparison=comparison, **effect(group))
            for (condition, comparison), group in sorted(groups.items(), key=lambda kv: order[kv[0][0]])]


def estimators(single):
    groups = defaultdict(list)
    for row in single:
        groups[row["condition"], row["estimator"]].append(row)
    return [dict(condition=condition, estimator=name, rooms=len({r["room"] for r in group}), recordings=len(group),
                 coverage=sum(r["n_scored"] for r in group) / sum(r["n_target"] for r in group),
                 **{key: float(np.mean([r[key] for r in group])) for key in (*LEVELS, "median_deg")})
            for (condition, name), group in groups.items()]


def sequence(table, families):
    """Fixed-sequence test: each step is tested at ALPHA only while every earlier step was confirmed."""
    if "C" not in families:
        raise ValueError("The primary evaluation baseline is family C, trained on all development recordings")
    family = "C"
    found = {row["comparison"]: row for row in table if row["condition"] == "clean"}
    steps, tested = [], True
    for number, (test, reference, metric) in enumerate(SEQUENCE, 1):
        row = found[f"{test}_minus_{reference}".replace("@", "@" + family)]
        confirmed = bool(tested and np.sign(row[metric]) == METRICS[metric] and row[metric + "_p"] <= ALPHA)
        steps.append(dict(step=number, comparison=row["comparison"], metric=metric, estimate=row[metric],
                          p=row[metric + "_p"], low=row[metric + "_low"], high=row[metric + "_high"],
                          rooms=row["rooms"], rooms_better=row[metric + "_rooms_better"],
                          tested=tested, confirmed=confirmed))
        tested = confirmed
    return dict(alpha=ALPHA, baseline_family=family, steps=steps)


def finite(value):
    """JSON-safe copy: infinite interval limits and missing values become None."""
    if isinstance(value, dict):
        return {key: finite(v) for key, v in value.items()}
    if isinstance(value, list):
        return [finite(v) for v in value]
    return None if isinstance(value, float) and not np.isfinite(value) else value


def pooled():
    """Formal and evaluation rooms together; the baseline is the half-set family of each stage."""
    rows = []
    for stage, family in (("formal", "X"), ("eval", "H")):
        for row in pd.read_csv(frozen.folder(stage) / "recordings.csv").to_dict("records"):
            name = row["comparison"].replace("@" + family, "@half")
            if "@" not in name.replace("@half", ""):
                rows.append({**row, "room": f"{stage}:{row['room']}", "comparison": name})
    save_csv(frozen.OUT / "pooled" / "effects.csv", effects(rows))


def main():
    stage, = sys.argv[1:]
    if stage == "pooled":
        return pooled()
    if stage not in frozen.STAGES:
        raise SystemExit(__doc__)
    stats.self_check()
    folder = frozen.folder(stage)
    if stage == "eval":
        frozen.verify_freeze()
        if (folder / "recordings.csv").exists():
            raise FileExistsError("The evaluation set is scored once")
        # A crash is recorded as an attempt too; resuming requires a documented protocol amendment.
        attempt = frozen.OUT / "score-started.json" if frozen.REHEARSAL else frozen.HERE / "eval-score-started.json"
        with attempt.open("x", encoding="utf-8") as stream:
            json.dump({"started_utc": datetime.now(timezone.utc).isoformat(),
                       "tracks_manifest_sha256": frozen.sha256(folder / "tracks.sha256")}, stream, indent=2)
    rows, single, families, _ = score(stage)
    table = effects(rows)
    if stage == "eval":
        save_json(folder / "confirmation.json",
                  finite({"scored_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                          **sequence(table, families["clean"])}))
    save_csv(folder / "recordings.csv", rows)
    save_csv(folder / "recording-estimators.csv", single)
    save_csv(folder / "effects.csv", table)
    save_csv(folder / "estimators.csv", estimators(single))
    print(stage, "families", dict(families), "rows", len(rows))


if __name__ == "__main__":
    main()
