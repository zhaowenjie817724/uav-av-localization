"""Version-3 additions; never change the previously frozen implementation.

Development-only selection/calibration, label-free inference, and an explicit freeze.
Run from any directory: python optimization.py develop|freeze|tracks|score ...
"""
import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261126-confirm"))
import numpy as np
import pandas as pd
import frozen
import methods
from grid import ANGLES, COST, difference, transition

TEMPERATURES = (0.005, 0.01, 0.02, 0.05)
LEVELS = (0.5, 0.8, 0.9, 0.95)
DEV_ROOMS = {"room2", "room8", "room15"}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def soft_visual(candidates, strength, temperature):
    """Activity softmax. Invalid scores have zero weight; all invalid falls back to equal.

    Kernels and the clutter floor are exactly those of the frozen equal-weight filter.
    """
    candidates, strength = np.asarray(candidates), np.asarray(strength)
    if candidates.ndim != 2 or candidates.shape != strength.shape or candidates.shape[1] == 0:
        raise ValueError("Candidate angles and activities need matching nonempty matrices")
    if not temperature > 0:
        raise ValueError("Temperature must be positive")
    present = np.isfinite(candidates)
    usable = present & np.isfinite(strength)
    scores = np.where(usable, strength, -np.inf)
    top = scores.max(axis=1, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    if math.isinf(temperature):
        weight = present.astype(float)
    else:
        weight = np.exp((scores - top) / temperature)
        weight = np.where(usable.any(axis=1, keepdims=True), weight, present.astype(float))
    angle = np.where(present, candidates, 0.0)[:, :, None] - ANGLES
    kernels = np.exp((np.cos(angle) - 1) / np.deg2rad(methods.VISUAL_SD) ** 2)
    kernels /= kernels.mean(axis=2, keepdims=True)
    total = weight.sum(axis=1, keepdims=True)
    pooled = (kernels * weight[:, :, None]).sum(axis=1) / np.maximum(total, 1e-300)
    return np.where(total > 0, methods.VISUAL_FLOOR + (1 - methods.VISUAL_FLOOR) * pooled, 1.0)


def posterior_filter(frame, audio, density):
    """Original causal recursion and tie-breaking, with the normalized posterior retained."""
    frame, audio, density = np.asarray(frame), np.asarray(audio), np.asarray(density)
    if frame.ndim != 1 or audio.shape != frame.shape or density.shape != (len(frame), len(ANGLES)):
        raise ValueError("Frame/audio/density dimensions disagree")
    if np.any(np.diff(frame) <= 0) or not np.isfinite(density).all() or np.any(density < 0):
        raise ValueError("Invalid time grid or likelihood")
    if np.any(density.sum(axis=1) <= 0):
        raise ValueError("Likelihood has zero mass")
    point = np.full(len(frame), np.nan)
    posterior = np.full_like(density, np.nan, dtype=float)
    p = np.full(len(ANGLES), 1 / len(ANGLES))
    prev = None
    for i in range(len(frame)):
        if prev is None:
            if not np.isfinite(audio[i]):
                continue
            predicted = p
        else:
            predicted = p @ transition(int(frame[i] - frame[i - 1]), methods.RESET_RATE)
        p = predicted * density[i]
        p /= p.sum()
        risk = COST @ p
        tied = np.flatnonzero(risk <= risk.min() + 1e-12)
        ref = audio[i] if prev is None else prev
        prev = ANGLES[tied[np.argmin(np.abs(difference(ANGLES[tied], ref)))]]
        point[i], posterior[i] = prev, p
    return point, posterior


def credible_radius(point, posterior, levels=LEVELS):
    """Symmetric circular arcs about the L1 estimate, including half a grid cell.

    These are posterior credible arcs, not Gaussian intervals or HPD sets.
    All posterior modes contribute. A radius of pi is the whole circle.
    """
    levels = np.asarray(levels, dtype=float)
    if np.any((levels <= 0) | (levels > 1)):
        raise ValueError("Coverage levels must lie in (0, 1]")
    result = np.full((len(point), len(levels)), np.nan)
    valid = np.isfinite(point) & np.isfinite(posterior).all(axis=1)
    if not valid.any():
        return result
    distance = abs(difference(ANGLES[None, :], point[valid, None]))
    order = np.argsort(distance, axis=1, kind="stable")
    radii = np.take_along_axis(distance, order, axis=1)
    mass = np.take_along_axis(posterior[valid], order, axis=1).cumsum(axis=1)
    mass[:, -1] = 1.0
    for k, level in enumerate(levels):
        index = np.argmax(mass >= level - 1e-12, axis=1)
        result[valid, k] = np.minimum(np.pi, radii[np.arange(len(index)), index] + np.pi / len(ANGLES))
    return result


def weighted_quantile(values, weights, level):
    values, weights = np.asarray(values), np.asarray(weights)
    if not len(values) or not np.isfinite(values).all() or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Quantile requires finite values and positive weights")
    order = np.argsort(values, kind="stable")
    cumulative = weights[order].cumsum()
    index = min(np.searchsorted(cumulative, level * cumulative[-1], side="left"), len(order) - 1)
    return float(values[order[index]])


def room_conformal_quantile(room_scores, level):
    """Split-conformal rank with a +infinity sentinel; no frame-count pseudo-replication.

    The caller must supply independent exchangeable calibration room scores from a
    model fitted without them. The development diagnostics DO NOT satisfy that premise.
    """
    values = np.asarray(room_scores, dtype=float)
    if not 0 < level < 1 or not np.isfinite(values).all():
        raise ValueError("Invalid scores or coverage")
    rank = math.ceil((len(values) + 1) * level - 1e-12)
    return math.inf if rank > len(values) else float(np.sort(values)[rank - 1])


def select_temperature(table, rooms=DEV_ROOMS):
    # snr+15 reproduces the cached noise condition exactly; do not double its weight.
    table = table[table.room.isin(rooms) & (table.setting != "snr+15")]
    # Each condition and room has equal weight; each recording within a room is equal.
    objective = table.groupby(["estimator", "room", "setting"]).mae_deg.mean().groupby("estimator").mean()
    best = min(TEMPERATURES, key=lambda t: (objective[f"weighted_T{t}"], t))
    return best, {str(t): float(objective[f"weighted_T{t}"]) for t in TEMPERATURES}


def calibration_weights(table):
    """Equal rooms, equal recordings within room, equal scored frames within recording."""
    room_count = table.room.nunique()
    recording_count = table.groupby("room").recording.transform("nunique").to_numpy()
    frame_count = table.groupby(["room", "recording"]).error.transform("size").to_numpy()
    return 1.0 / (room_count * recording_count * frame_count)


def fit_empirical(table):
    weights = calibration_weights(table)
    return {str(level): max(1.0, weighted_quantile(table.error / table[f"radius_{level}"], weights, level))
            for level in LEVELS}


def uncertainty_summary(table, scales, label, excluded_room=""):
    rows = []
    for (room, recording, condition), group in table.groupby(["room", "recording", "condition"]):
        for level in LEVELS:
            radius = np.minimum(np.pi, group[f"radius_{level}"] * scales[str(level)])
            rows.append(dict(room=room, recording=recording, condition=condition, calibration=label,
                             excluded_room=excluded_room, nominal=level, n=len(group),
                             coverage=float((group.error <= radius + 1e-12).mean()),
                             width_deg=float(np.rad2deg(2 * radius).mean())))
    return rows


def develop():
    if (HERE / "freeze.json").exists():
        raise RuntimeError("Development is closed after freezing")
    out = HERE / "dev"
    out.mkdir(exist_ok=True)
    source = HERE.parent / "20261127-explore/weighted-dev-recordings.csv"
    tuning = pd.read_csv(source)
    if set(tuning.room) != DEV_ROOMS or tuning.recording.nunique() != 20:
        raise ValueError("The existing tuning table is not the three development rooms")
    expected = set(frozen.recordings("dev"))
    if set(tuning.recording) != expected or tuning.duplicated(["recording", "setting", "estimator"]).any():
        raise ValueError("Unexpected or duplicate development tuning rows")
    cells = tuning.groupby(["recording", "setting"]).estimator.agg(set)
    required = {"grid_audio", "grid_top1", "grid_multi", *(f"weighted_T{t}" for t in TEMPERATURES)}
    if not all(value == required for value in cells) or tuning.setting.nunique() != 11:
        # Four cached conditions plus seven explicit power ratios.
        raise ValueError("Incomplete development candidate grid")
    cached_noise = tuning[tuning.setting == "noise"].set_index(["recording", "estimator"]).mae_deg.sort_index()
    duplicate = tuning[tuning.setting == "snr+15"].set_index(["recording", "estimator"]).mae_deg.sort_index()
    np.testing.assert_array_equal(cached_noise.to_numpy(), duplicate.to_numpy())
    temperature, objectives = select_temperature(tuning)
    folds = {room: select_temperature(tuning, DEV_ROOMS - {room})[0] for room in sorted(DEV_ROOMS)}
    selection = dict(temperature=temperature, temperatures=list(TEMPERATURES),
                     objective="equal recording within room; equal room and setting; 10 unique settings (snr+15 duplicates noise)",
                     objective_mae_deg=objectives, leave_room_out_temperatures=folds,
                     input_sha256=frozen.sha256(source), development_rooms=sorted(DEV_ROOMS))
    all_rows, replay_rows = [], []
    for number, (rec, row) in enumerate(frozen.recordings("dev").items(), 1):
        targets, _ = frozen.labels("dev", row)
        for condition, data in frozen.cached("dev", rec).items():
            frame, audio = data["frame"], data["audio"]
            target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in frame])
            for temp in sorted({temperature, *folds.values()}):
                density = methods.acoustic(audio) * soft_visual(data["cand_geom"], data["cand_association"], temp)
                point, posterior = posterior_filter(frame, audio, density)
                np.testing.assert_allclose(point, methods.estimate(frame, audio, density, methods.RESET_RATE), rtol=0, atol=0)
                radius = credible_radius(point, posterior)
                valid = np.isfinite(target) & np.isfinite(point)
                errors = abs(difference(point[valid], target[valid]))
                all_rows.append(pd.DataFrame(dict(recording=rec, room=row["room"], condition=condition,
                    temperature=temp, frame=frame[valid], error=errors,
                    **{f"radius_{level}": radius[valid, k] for k, level in enumerate(LEVELS)})))
                if temp == temperature:
                    old = tuning[(tuning.recording == rec) & (tuning.setting == condition) &
                                 (tuning.estimator == f"weighted_T{temp}")].iloc[0]
                    mae = float(np.rad2deg(errors).mean())
                    if not np.isclose(mae, old.mae_deg, atol=1e-10, rtol=0):
                        raise ValueError(f"Softmax replay differs: {rec} {condition}")
                    replay_rows.append(dict(recording=rec, room=row["room"], condition=condition,
                                            mae_deg=mae, replay_difference_deg=mae - old.mae_deg))
        print(f"development {number}/20 {rec}", flush=True)
    table = pd.concat(all_rows, ignore_index=True)
    chosen = table[table.temperature == temperature]
    # One condition-agnostic multiplier per level, preventing use of a true test SNR label.
    scales = fit_empirical(chosen)
    diagnostics = uncertainty_summary(chosen, dict.fromkeys(map(str, LEVELS), 1.0), "raw")
    diagnostics += uncertainty_summary(chosen, scales, "in_sample_empirical")
    for room, temp in folds.items():
        fit = table[(table.temperature == temp) & (table.room != room)]
        test = table[(table.temperature == temp) & (table.room == room)]
        diagnostics += uncertainty_summary(test, fit_empirical(fit), "leave_room_out_empirical", room)
    calibration = dict(scales=scales, fitted_on="three development rooms; all four conditions, balanced",
        guarantee=False, reason="Temperature selection and calibration use the same previously inspected rooms; frames are dependent.",
        room_rank_limit={str(level): {"calibration_rooms": 3, "rank": math.ceil(4 * level),
                         "finite_quantile_possible": math.ceil(4 * level) <= 3,
                         "minimum_independent_rooms_for_finite_quantile": math.ceil(level / (1 - level) - 1e-10)}
                         for level in LEVELS})
    write_json(out / "selection.json", selection)
    write_json(out / "calibration.json", calibration)
    pd.DataFrame(replay_rows).to_csv(out / "replay.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(out / "uncertainty-recordings.csv", index=False)
    pd.DataFrame(diagnostics).groupby(["calibration", "nominal", "room", "condition"])[["coverage", "width_deg"]].mean().groupby(
        ["calibration", "nominal"]
    ).mean().to_csv(out / "uncertainty-summary.csv")
    print(json.dumps(dict(selection=selection, calibration=calibration), indent=2), flush=True)


def verify():
    spec = json.loads((HERE / "freeze.json").read_text(encoding="utf-8"))
    for name, digest in spec["files"].items():
        if frozen.sha256(HERE / name) != digest:
            raise ValueError(f"Changed after v3 freeze: {name}")
    return spec


def freeze():
    if (HERE / "freeze.json").exists():
        raise FileExistsError("Version 3 is already frozen")
    if any((frozen.EVAL_ARCHIVES / name).exists() for name in frozen.EVAL_MD5):
        raise RuntimeError("Evaluation labels already exist; cannot claim a pre-label freeze")
    names = ["optimization.py", "whitening.py", "test_optimization.py", "protocol-v3.md",
             "dev/selection.json", "dev/calibration.json", "dev/whitening-selection.json",
             "../20261126-confirm/FROZEN-SHA256SUMS"]
    # Pin actual transitive source files, not merely the old manifest's text.
    imported = {Path(m.__file__).resolve() for m in list(sys.modules.values())
                if getattr(m, "__file__", None) and str(getattr(m, "__file__", "")).endswith(".py")
                and HERE.parent in Path(m.__file__).resolve().parents}
    for path in sorted(imported):
        name = os.path.relpath(path, HERE).replace("\\", "/")
        if name not in names:
            names.append(name)
    names += ["gpu_queue.py", "test_gpu_queue.py", "../20261125-4090/grid-dev/selection.json",
              "../20261126-confirm/score.py", "../20261126-confirm/stats.py",
              "../20261126-confirm/returned/SHA256SUMS", "../20261127-explore/weighted-dev-recordings.csv",
              "../20261125-4090/project/configs/dev.json", "../20261125-4090/project/configs/formal.json",
              "../20261125-4090/project/data/processed/recordings.csv"]
    write_json(HERE / "freeze.json", dict(version=3, frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        registration="local immutable hash record; not a public preregistration",
        evaluation_labels_present=False, files={name: frozen.sha256(HERE / name) for name in names}))
    verify()
    print("Version 3 frozen and verified")


def trajectories(stage):
    verify()
    if any((frozen.EVAL_ARCHIVES / name).exists() for name in frozen.EVAL_MD5):
        raise RuntimeError("Label-free generation must precede evaluation metadata download")
    selection = json.loads((HERE / "dev/selection.json").read_text())
    calibration = json.loads((HERE / "dev/calibration.json").read_text())
    out = HERE / stage
    out.mkdir(exist_ok=True)
    if (out / "tracks.json").exists():
        raise FileExistsError("Tracks already sealed")
    entries = {}
    for number, rec in enumerate(frozen.recordings(stage), 1):
        path = out / f"{rec}.npz"
        if path.exists():
            raise FileExistsError(f"Partial output exists: {path}; retain it and record recovery")
        arrays = {}
        for condition, data in frozen.cached(stage, rec).items():
            frame, audio, cand = data["frame"], data["audio"], data["cand_geom"]
            vision = soft_visual(cand, data["cand_association"], selection["temperature"])
            point, posterior = posterior_filter(frame, audio, methods.acoustic(audio) * vision)
            raw = credible_radius(point, posterior)
            calibrated = np.minimum(np.pi, raw * np.array([calibration["scales"][str(level)] for level in LEVELS]))
            prefix = condition + "/"
            arrays.update({prefix + "frame": frame, prefix + "weighted": point,
                           prefix + "radius_raw": raw, prefix + "radius_empirical": calibrated,
                           **{prefix + name: val for name, val in methods.frozen_filters(frame, audio, cand).items()}})
            for tag, speech in frozen.baseline_outputs(stage, rec, condition).items():
                az = methods.always_readout(speech, frame)
                stacked, _ = posterior_filter(frame, az, methods.acoustic(az) * vision)
                arrays[prefix + tag + "/baseline"] = az
                arrays[prefix + tag + "/weighted"] = stacked
                arrays[prefix + tag + "/stack_multi"] = methods.stacked(frame, az, cand)["stack_multi"]
        np.savez_compressed(path, **arrays)
        entries[path.name] = frozen.sha256(path)
        print(f"{stage} label-free tracks {number}/{len(frozen.recordings(stage))}", flush=True)
    write_json(out / "tracks.json", dict(stage=stage, files=entries,
        frozen_spec_sha256=frozen.sha256(HERE / "freeze.json"), labels_used=False,
        sealed_at_utc=datetime.now(timezone.utc).isoformat()))


def additional_models():
    """Append C/N outputs in a separate sealed layer, without editing initial tracks."""
    verify()
    if any((frozen.EVAL_ARCHIVES / name).exists() for name in frozen.EVAL_MD5):
        raise RuntimeError("Model tracks must precede evaluation metadata")
    manifest = json.loads((HERE / "eval/tracks.json").read_text())
    expected = {f"{family}_s{seed}" for family in ("C", "N") for seed in frozen.SEEDS}
    # Check completeness before writing anything.
    for rec in frozen.recordings("eval"):
        for condition in frozen.CONDITIONS:
            if not expected <= frozen.baseline_outputs("eval", rec, condition).keys():
                raise ValueError(f"Missing C/N network outputs: {rec}, {condition}")
    out = HERE / "eval-models"
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Additional model output directory must be empty")
    temperature = json.loads((HERE / "dev/selection.json").read_text())["temperature"]
    entries = {}
    for rec in frozen.recordings("eval"):
        if frozen.sha256(HERE / "eval" / f"{rec}.npz") != manifest["files"][f"{rec}.npz"]:
            raise ValueError("Initial evaluation tracks changed")
        arrays = {}
        for condition, data in frozen.cached("eval", rec).items():
            frame, cand = data["frame"], data["cand_geom"]
            vision = soft_visual(cand, data["cand_association"], temperature)
            arrays[condition + "/frame"] = frame
            for tag, speech in frozen.baseline_outputs("eval", rec, condition).items():
                if tag not in expected:
                    continue
                az = methods.always_readout(speech, frame)
                point, _ = posterior_filter(frame, az, methods.acoustic(az) * vision)
                prefix = condition + "/" + tag + "/"
                arrays.update({prefix + "baseline": az, prefix + "weighted": point,
                               prefix + "stack_multi": methods.stacked(frame, az, cand)["stack_multi"]})
        path = out / f"{rec}.npz"
        np.savez_compressed(path, **arrays)
        entries[path.name] = frozen.sha256(path)
        print(f"sealed C/N tracks: {rec}", flush=True)
    write_json(out / "tracks.json", dict(files=entries, base_manifest_sha256=frozen.sha256(HERE / "eval/tracks.json"),
        sealed_at_utc=datetime.now(timezone.utc).isoformat(), labels_used=False))


def ready_for_labels():
    """Verify complete C/N tracks before anyone obtains evaluation annotations."""
    verify()
    base = json.loads((HERE / "eval/tracks.json").read_text())
    extra = json.loads((HERE / "eval-models/tracks.json").read_text())
    if extra["base_manifest_sha256"] != frozen.sha256(HERE / "eval/tracks.json"):
        raise ValueError("Additional predictions refer to another base manifest")
    expected = {f"{family}_s{seed}" for family in ("C", "N") for seed in frozen.SEEDS}
    for rec in frozen.recordings("eval"):
        for folder, manifest in (("eval", base), ("eval-models", extra)):
            path = HERE / folder / f"{rec}.npz"
            if frozen.sha256(path) != manifest["files"][path.name]:
                raise ValueError(f"Prediction hash mismatch: {path.name}")
        with np.load(HERE / "eval" / f"{rec}.npz") as a, np.load(HERE / "eval-models" / f"{rec}.npz") as b:
            for condition in frozen.CONDITIONS:
                frame = a[condition + "/frame"]
                if not np.array_equal(frame, b[condition + "/frame"]):
                    raise ValueError("Additional models use another time grid")
                for tag in expected:
                    for name in ("baseline", "weighted", "stack_multi"):
                        if b[condition + "/" + tag + "/" + name].shape != frame.shape:
                            raise ValueError("Incomplete model trajectory")
    print("C/N predictions complete and sealed; strong-model supplement readiness must also be recorded before metadata download")


def score_stage(stage):
    verify()
    if stage == "eval":
        ready_for_labels()
        # This receipt is a concrete upstream run result, not a default waiver.
        supplement = json.loads((HERE / "eval/strong-model-status.json").read_text())
        if supplement.get("status") not in ("sealed", "unavailable_with_evidence"):
            raise ValueError("Strong model prediction status is unresolved")
        if not supplement.get("reason") or not supplement.get("evidence"):
            raise ValueError("Strong model status needs a reason and hashed evidence")
        for record in supplement["evidence"]:
            if frozen.sha256(HERE / record["file"]) != record["sha256"]:
                raise ValueError("Strong model evidence hash mismatch")
        marker = HERE / "eval/score-started.json"
        if marker.exists():
            raise RuntimeError("Evaluation scoring was already started; preserve marker and document recovery")
        write_json(marker, dict(started_at_utc=datetime.now(timezone.utc).isoformat(),
                               protocol_sha256=frozen.sha256(HERE / "freeze.json")))
    from score import describe
    from stats import summary
    out = HERE / stage
    manifest = json.loads((out / "tracks.json").read_text())
    if (out / "recordings.csv").exists():
        raise FileExistsError("This stage was already scored")
    rows, coverage, contrasts = [], [], []
    room_map = frozen.rooms(stage)
    for rec, row in frozen.recordings(stage).items():
        row = {**row, "room": room_map[rec]}
        path = out / f"{rec}.npz"
        if frozen.sha256(path) != manifest["files"][path.name]:
            raise ValueError("Trajectory hash mismatch")
        targets, _ = frozen.labels(stage, row)
        with np.load(path, allow_pickle=False) as archive:
            z = dict(archive)
            if stage == "eval":
                with np.load(HERE / "eval-models" / path.name, allow_pickle=False) as extra:
                    for name in extra.files:
                        if name.endswith("/frame"):
                            np.testing.assert_array_equal(z[name], extra[name])
                        else:
                            z[name] = extra[name]
            for condition in frozen.CONDITIONS:
                prefix = condition + "/"
                target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in z[prefix + "frame"]])
                names = [name[len(prefix):] for name in z if name.startswith(prefix) and not
                         any(x in name for x in ("radius_", "/frame"))]
                for name in names:
                    values = describe(target, z[prefix + name])
                    if values:
                        n_target = int(np.isfinite(target).sum())
                        rows.append(dict(recording=rec, room=row["room"], condition=condition, estimator=name,
                            n_target=n_target, output_coverage_pct=100 * values["n_scored"] / n_target, **values))
                pairs = [("weighted", "grid_multi"), ("weighted", "grid_top1"), ("weighted", "grid_audio")]
                pairs += [(name, name.replace("/weighted", "/baseline")) for name in names if name.endswith("/weighted")]
                pairs += [(name, name.replace("/weighted", "/stack_multi")) for name in names if name.endswith("/weighted")]
                for method, reference in pairs:
                    a, b = z[prefix + method], z[prefix + reference]
                    valid = np.isfinite(target) & np.isfinite(a) & np.isfinite(b)
                    if valid.any():
                        contrasts.append(dict(recording=rec, room=row["room"], condition=condition,
                            comparison=method + "_minus_" + reference, n=int(valid.sum()),
                            delta_deg=float(np.rad2deg(abs(difference(a[valid], target[valid])) -
                                                        abs(difference(b[valid], target[valid]))).mean())))
                point = z[prefix + "weighted"]
                valid = np.isfinite(target) & np.isfinite(point)
                for kind in ("raw", "empirical"):
                    radius = z[prefix + "radius_" + kind][valid]
                    err = abs(difference(point[valid], target[valid]))
                    for k, level in enumerate(LEVELS):
                        if valid.any():
                            coverage.append(dict(recording=rec, room=row["room"], condition=condition,
                                calibration=kind, nominal=level, n=int(valid.sum()),
                                coverage=float((err <= radius[:, k] + 1e-12).mean()),
                                width_deg=float(np.rad2deg(2 * radius[:, k]).mean())))
    pd.DataFrame(rows).to_csv(out / "recordings.csv", index=False)
    pd.DataFrame(coverage).to_csv(out / "uncertainty-recordings.csv", index=False)
    paired = pd.DataFrame(contrasts)
    # Seeds are optimization replicates, never independent rooms or recordings.
    models = paired[paired.comparison.str.contains("_s[012]/", regex=True)].copy()
    if len(models):
        models["comparison"] = models.comparison.str.replace(r"_s[012]/", "/", regex=True)
        sizes = models.groupby(["recording", "room", "condition", "comparison"]).size()
        if not (sizes == 3).all():
            raise ValueError("Every model-family contrast needs all three seeds")
        averaged = models.groupby(["recording", "room", "condition", "comparison"], as_index=False)[["n", "delta_deg"]].mean()
        paired = pd.concat([paired, averaged], ignore_index=True)
    paired.to_csv(out / "contrasts-recordings.csv", index=False)
    effects = [dict(condition=c, comparison=n, status="supplementary" if stage == "eval" else "exploratory_previously_inspected_rooms",
                    **summary(group.to_dict("records"), "delta_deg"))
               for (c, n), group in paired.groupby(["condition", "comparison"])]
    if stage == "eval":
        sequence = ["weighted_minus_grid_multi", "C/weighted_minus_C/baseline", "C/weighted_minus_C/stack_multi",
                    "weighted_minus_grid_top1", "weighted_minus_grid_audio"]
        active = True
        for name in sequence:
            effect, = [e for e in effects if e["condition"] == "clean" and e["comparison"] == name]
            effect["status"] = "confirmatory" if active else "not_reached_in_fixed_sequence"
            active = active and effect["point"] < 0 and effect["p"] <= .05
    pd.DataFrame(effects).to_csv(out / "effects.csv", index=False)
    print(pd.DataFrame(effects).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("develop", "freeze", "tracks", "models", "ready", "score", "verify"))
    parser.add_argument("--stage", choices=("dev", "formal", "eval"), default="formal")
    args = parser.parse_args()
    if args.command == "develop": develop()
    elif args.command == "freeze": freeze()
    elif args.command == "verify": verify()
    elif args.command == "tracks": trajectories(args.stage)
    elif args.command == "models": additional_models()
    elif args.command == "ready": ready_for_labels()
    else: score_stage(args.stage)
