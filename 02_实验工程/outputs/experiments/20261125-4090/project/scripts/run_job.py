"""Connect frozen feature loading, federated heads, calibration, and scoring.

The job runner deliberately keeps the outer-test loader behind model selection.
It can therefore be used with a loader that performs expensive media decoding or
feature extraction without contaminating calibration with test recordings.
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import time
from collections import defaultdict
from itertools import repeat
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import torch

from .dataset import save_csv, save_json
from .evaluation import choose_scale, evaluate_recording
from .learning import predict, train_models


_CONDITIONS = ("clean", "noise", "occlusion", "both")
_TRAJECTORY_COLUMNS = (
    "stage", "seed", "method", "head", "owner", "room", "recording",
    "condition", "frame", "target", "audio", "audio_kf", "audio_kf_used_audio", "geom", "vision",
    "fixed_weight", "fixed", "raw", "calibrated",
    "vision_variance_rad2", "vision_scale2_rad2", "vision_df",
    "scale_multiplier", "fixed_used_audio", "fixed_used_vision",
    "raw_used_audio", "raw_used_vision", "calibrated_used_audio",
    "calibrated_used_vision", "paired", "paired_audio_kf",
    "concurrent_event", "target_masked",
)
_HIT_DEG = 15.0


def _safe(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_") or "item"


def _hits(item, audio, geom, target):
    """Labelled frames whose acoustic bearing, accepted proposal or any stored proposal is near the target.

    Counts only: they separate detector recall from speaker association in sample_counts.csv.
    """
    def near(bearing):
        return np.abs((bearing - target + np.pi) % (2 * np.pi) - np.pi) <= np.deg2rad(_HIT_DEG)

    hits = {"n_target_audio_hit": int(near(audio).sum()), "n_target_selected_hit": int(near(geom).sum())}
    if "cand_geom" in item:
        hits["n_target_candidate_hit"] = int(near(np.asarray(item["cand_geom"]).T).any(axis=0).sum())
    return hits | {"hit_tolerance_deg": _HIT_DEG}


def _load_one(recording, role, conditions, source, load_record, counts, costs):
    cache_hits = getattr(load_record, 'cache_hits', None)
    extracted = getattr(load_record, 'extracted', None)
    started = time.perf_counter()
    result = load_record(recording, conditions)
    room = source['room']
    costs.append(dict(phase='feature_load_or_encode', role=role, room=room, recording=recording,
                      conditions=','.join(conditions), seconds=time.perf_counter() - started,
                      cache_hits=(load_record.cache_hits - cache_hits if cache_hits is not None else ''),
                      extracted_conditions=(load_record.extracted - extracted if extracted is not None else '')))
    reference = None
    for condition in conditions:
        if condition not in result:
            raise ValueError(f'{recording}: loader did not return {condition}')
        item = result[condition]
        required = {'x', 'frame', 'audio', 'geom', 'target'}
        if missing := required - item.keys():
            raise ValueError(f'{recording}/{condition}: missing fields {sorted(missing)}')
        x, frame, audio, geom, target = (np.asarray(item[k]) for k in ('x', 'frame', 'audio', 'geom', 'target'))
        if (frame.ndim != 1 or x.ndim != 2 or len(x) != len(frame) or x.shape[1] < 1
                or any(a.shape != frame.shape for a in (audio, geom, target))):
            raise ValueError(f'{recording}/{condition}: incompatible feature, frame or observation shapes')
        if reference is None:
            reference = frame, target
        elif not (np.array_equal(frame, reference[0]) and np.array_equal(target, reference[1], equal_nan=True)):
            raise ValueError(f'{recording}/{condition}: paired conditions must share frames and targets')
        vision = np.isfinite(geom) & np.isfinite(x).all(axis=1)
        target_valid = np.isfinite(target)
        source_fields = {k: source.get(k, '') for k in ('site', 'official_split', 'audio_member', 'video_member', 'label_member')}
        perturbation = {k: item.get(k, "") for k in ("noise_id", "mix_to_noise_db", "occlusion_fraction")}
        for key in ("noise_gain", "noise_offset_sample", "noise_yaw_deg", "mask_start_fraction"):
            values = item.get(key)
            if values is not None and len(values) and np.isfinite(values[0]):
                perturbation[key] = values[0]
        counts.append(dict(role=role, recording=recording, room=room, condition=condition,
                           n_frames=len(frame), n_audio=int(np.isfinite(audio).sum()),
                           n_vision=int(vision.sum()), n_target=int(target_valid.sum()),
                           n_supervised=int((vision & target_valid).sum()),
                           **_hits(item, audio, geom, target), feature_key=item.get("feature_key", ""),
                           **source_fields, **perturbation))
    return result


def _training_roles(attempt, fold, records, load_record, counts, costs):
    roles, paired_counts = {}, defaultdict(dict)
    for role in ('train', 'val', 'cal'):
        pieces = defaultdict(list)
        for recording in fold[role]:
            source = records[recording]
            data = _load_one(recording, role, ['clean'], source, load_record, counts, costs)['clean']
            room = source['room']
            pieces[room].append({key: data[key] for key in ('x', 'geom', 'target')})
            paired_counts[room][role] = paired_counts[room].get(role, 0) + counts[-1]['n_supervised']
        roles[role] = {r: {k: np.concatenate([item[k] for item in items], axis=0)
                           for k in ('x', 'geom', 'target')} for r, items in pieces.items()}

    active, excluded = [], {}
    for room, numbers in sorted(paired_counts.items()):
        empty_roles = [role for role in roles if numbers.get(role, 0) == 0]
        if empty_roles:
            excluded[room] = 'zero supervised pairs in ' + ','.join(empty_roles)
            for split in roles.values():
                split.pop(room, None)
        else:
            active.append(room)
    for row in counts:
        row['participating_client'] = row['room'] in active
        row['exclusion_reason'] = excluded.get(row['room'], '')
    save_csv(attempt / 'sample_counts.csv', counts)
    if len(active) < 2:
        msg = f'Need at least two clients with paired visual targets in train, val and cal; found {active}, excluded {excluded}'
        save_json(attempt / 'summary.json', {'active_clients': active, 'excluded_clients': excluded, 'error': msg})
        save_csv(attempt / 'costs.csv', costs)
        raise ValueError(msg)
    return roles, active, excluded


def _write_checkpoint(path: Path, model, *, method, head, owner, selected_round, scale, seed):
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    payload = {
        "state_dict": state, "input_dim": model.input_dim, "hidden": model.hidden,
        "head": head, "method": method, "owner": owner,
        "selected_round": selected_round, "scale": float(scale), "seed": int(seed),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def _trajectory_rows(tracks, metadata):
    columns = _TRAJECTORY_COLUMNS[len(metadata):]
    arrays = (tracks[k].astype('uint8') if tracks[k].dtype == bool else tracks[k] for k in columns)
    return zip(*(repeat(v) for v in metadata), *arrays)


def _model_spec(spec: Mapping) -> tuple[str, str]:
    try:
        method, head = str(spec["method"]).lower(), str(spec["head"]).lower()
    except KeyError as exc:
        raise ValueError(f"model spec missing {exc.args[0]!r}") from exc
    if method not in {"local", "centralized", "fedavg", "fedprox"}:
        raise ValueError(f"unknown model method: {method}")
    if head not in {"gaussian", "nig"}:
        raise ValueError(f"unknown model head: {head}")
    return method, head


def run_job(
    attempt: Path, *, cfg: dict, fold: dict[str, list[str]],
    records: Mapping[str, Mapping], load_record: Callable,
    seed: int, device: str,
) -> dict:
    """Run one reproducible fold attempt and write its auditable artifacts.

    load_record(recording, conditions) is called for train, validation and
    calibration first. Test recordings are requested only after all requested
    models have been selected and calibrated.
    """
    attempt = Path(attempt)
    attempt.mkdir(parents=True, exist_ok=True)
    stage = str(cfg["stage"])
    if set(fold) != {"train", "val", "cal", "test"} or not all(fold.values()):
        raise ValueError("fold must contain nonempty train, val, cal and test roles")
    ids = [recording for group in fold.values() for recording in group]
    if len(set(ids)) != len(ids) or set(ids) - records.keys():
        raise ValueError("duplicate or unknown recording in fold")
    outer_rooms = {records[r]["room"] for r in fold["test"]}
    inner_rooms = {records[r]["room"] for role in ("train", "val", "cal") for r in fold[role]}
    if len(outer_rooms) != 1 or outer_rooms & inner_rooms:
        raise ValueError("each fold must hold out a separate test room")
    models_requested = [_model_spec(spec) for spec in cfg["models"]]
    if not models_requested or len(set(models_requested)) != len(models_requested):
        raise ValueError("supply at least one unique method/head model specification")
    conditions = [str(c).lower() for c in cfg.get("conditions", ["clean"])]
    if (not conditions or len(set(conditions)) != len(conditions)
            or any(c not in _CONDITIONS for c in conditions)):
        raise ValueError(f"conditions must be unique and drawn from {_CONDITIONS}")
    tracking = dict(cfg.get("tracking", {}))
    scales = cfg.get("scales", [0.25, 0.5, 1.0, 2.0, 4.0])
    gpu = torch.device(device) if torch.device(device).type == "cuda" else None
    costs, counts, history_rows, calibration_rows, metric_rows = [], [], [], [], []
    roles, active, excluded = _training_roles(attempt, fold, records, load_record, counts, costs)
    checkpoint_info, model_results = [], []
    for method, head in models_requested:
        meta = dict(stage=stage, seed=seed, method=method, head=head)
        if gpu is not None:
            torch.cuda.reset_peak_memory_stats(gpu)
        started = time.perf_counter()
        models, history = train_models(
            roles["train"], roles["val"], head=head, method=method, seed=seed,
            settings=dict(cfg["training"]), device=device,
        )
        costs.append(dict(**meta, phase="train", owner_group=",".join(models), seconds=time.perf_counter() - started,
                          peak_gpu_bytes=int(torch.cuda.max_memory_allocated(gpu)) if gpu is not None else 0))
        for row in history:
            item = {k: json.dumps(v, sort_keys=True) if isinstance(v, dict) else v for k, v in row.items()}
            history_rows.append(item | meta)
        selected = {row["owner"]: row["round"] for row in history if row["selected"]}
        for owner, model in models.items():
            started = time.perf_counter()
            owner_rooms = [owner] if method == "local" else active
            cal_predictions = {r: (roles["cal"][r], predict(model, roles["cal"][r])) for r in owner_rooms}
            scale, rows = choose_scale(cal_predictions, list(scales))
            costs.append(dict(**meta, phase="calibrate", owner=owner, seconds=time.perf_counter()-started,
                              bytes_up=(len(owner_rooms) * (8 * len(set(scales)) + 8)
                                        if method in {"fedavg", "fedprox"} else 0)))
            calibration_rows.extend(row | meta | {"owner": owner} for row in rows)
            ckpt = _write_checkpoint(
                attempt / "checkpoints" / f"{_safe(method)}_{_safe(head)}_{_safe(owner)}.pt",
                model, method=method, head=head, owner=owner, selected_round=selected[owner], scale=scale, seed=seed,
            )
            checkpoint_info.append(ckpt.relative_to(attempt).as_posix())
            model_results.append((method, head, owner, model.cpu(), float(scale)))
    save_csv(attempt / "history.csv", history_rows)
    save_csv(attempt / "calibration.csv", calibration_rows)
    del roles, cal_predictions
    for _, _, _, model, _ in model_results:
        model.to(device)
    # A recording is loaded once for all models. All test features and trajectories
    # can then be released before the next recording.
    trajectory_path = attempt / "predictions.csv.gz"
    with gzip.open(trajectory_path, "wt", encoding="utf-8", newline="", compresslevel=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(_TRAJECTORY_COLUMNS)
        for recording in fold["test"]:
            source = records[recording]
            room = str(source["room"])
            testing = _load_one(recording, "test", conditions, source, load_record, counts, costs)
            for method, head, owner, model, scale in model_results:
                meta = dict(stage=stage, seed=seed, method=method, head=head, owner=owner, room=room, recording=recording)
                for condition in conditions:
                    data = testing[condition]
                    started = time.perf_counter()
                    pred = predict(model, data)
                    tracks, rows = evaluate_recording(data, pred, scale=scale, settings=tracking)
                    costs.append(dict(**meta, phase="evaluate", condition=condition, seconds=time.perf_counter()-started))
                    metric_rows.extend(row | meta | {"condition": condition} for row in rows)
                    writer.writerows(_trajectory_rows(tracks, (stage, seed, method, head, owner, room, recording, condition)))

    save_csv(attempt / "metrics.csv", metric_rows)
    save_csv(attempt / "sample_counts.csv", counts)
    save_csv(attempt / "costs.csv", costs)
    summary = {
        "stage": stage, "seed": int(seed), "device": str(device),
        "models": cfg["models"], "conditions": conditions, "active_clients": active, "excluded_clients": excluded,
        "checkpoint_paths": checkpoint_info, "predictions": trajectory_path.name,
        "sample_counts": "sample_counts.csv", "costs": "costs.csv", "history": "history.csv",
        "calibration": "calibration.csv", "metrics": "metrics.csv",
        "metrics_rows": len(metric_rows), "history_rows": len(history_rows), "calibration_rows": len(calibration_rows),
        "loaded_test_after_model_selection": True,
    }
    save_json(attempt / "summary.json", summary)
    return {
        "summary": summary, "metrics": metric_rows, "history": history_rows,
        "calibration": calibration_rows, "costs": costs, "predictions": trajectory_path,
    }
