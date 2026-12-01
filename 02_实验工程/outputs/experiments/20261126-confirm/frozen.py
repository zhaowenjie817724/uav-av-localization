"""Read-only access to the data of each stage: recordings, cached observations, labels, baseline outputs.

Stages: 'dev' (rooms 2, 8, 15, where every setting was chosen), 'formal' (the thirteen other
development-set rooms) and 'eval' (the seven rooms of the STARSS23 evaluation set).
Nothing here writes into the earlier run directories. The development index is read from the
saved CSV instead of scripts.dataset.audit, which rewrites it whenever an archive timestamp differs.
Only labels() and eval_rooms() touch the evaluation metadata; trajectories never call them.
"""
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
from functools import lru_cache
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
WORKSPACE = EXPERIMENTS.parents[1]
RUN = EXPERIMENTS / "20261125-4090"
PROJECT = RUN / "project"
BASELINE = EXPERIMENTS / "20261125-avseld"
# A rehearsal directory holds a mock evaluation set built from development recordings (rehearsal.py).
REHEARSAL = os.environ.get("CONFIRM_REHEARSAL")
OUT = Path(REHEARSAL or os.environ.get("CONFIRM_RESULTS", str(HERE))).resolve()
RETURNED = (OUT if REHEARSAL else HERE) / "returned"       # files brought back from the server
EVAL_ARCHIVES = OUT / "archives" if REHEARSAL else WORKSPACE / "data/archives/STARSS23-eval"
EVAL_MD5 = (json.loads((EVAL_ARCHIVES / "md5.json").read_text(encoding="utf-8")) if REHEARSAL else
            {"metadata_eval.zip": "a35720627712f45d67cc7f59b3724087",
             "metadata_eval_map_to_original_filenames.txt": "73f23d23c54aea0ae4b9f3ae959029d7"})
FREEZE = HERE / "FROZEN-SHA256SUMS"
sys.path[:0] = [str(RUN), str(PROJECT), str(EXPERIMENTS / "20261126-grid2")]

from scripts import features                                                      # noqa: E402
from scripts.dataset import RESERVED_ROOMS, eligible, fingerprint, read_labels    # noqa: E402

STAGES = ("dev", "formal", "eval")
CONDITIONS = ("clean", "noise", "occlusion", "both")
SEEDS = (0, 1, 2)
# Baseline families on the evaluation rooms: C trained on the whole development set, N the same
# with rotor-noise augmentation, A and B the two half-set directions of the earlier protocol.
EVAL_FAMILIES = ("C", "N", "A", "B")


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def folder(stage):
    """Where the trajectories and results of a stage live; only the evaluation stage moves in a rehearsal."""
    return (HERE if REHEARSAL and stage != "eval" else OUT) / stage


def verify_freeze():
    """Stop unless the protocol and every listed code file are the ones frozen before the evaluation data."""
    if REHEARSAL and not FREEZE.exists():
        return                                      # a rehearsal may precede the freeze
    entries = FREEZE.read_text(encoding="utf-8").splitlines()
    required = {"protocol.md", "frozen.py", "methods.py", "score.py", "stats.py", "tracks.py",
                "dev/reference-selection.json"}
    seen = set()
    for line in entries:
        digest, name = line.split(maxsplit=1)
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or name in seen:
            raise ValueError("Invalid or duplicate entry in the protocol manifest")
        seen.add(name)
        if sha256(HERE / name) != digest:
            raise ValueError(f"{name} changed after the protocol was frozen")
    if required - seen:
        raise ValueError(f"Incomplete protocol manifest: {sorted(required - seen)}")


def index():
    """Recording -> row of the frozen development index, after checking the file against its audited hash."""
    path = PROJECT / "data/processed/recordings.csv"
    report = json.loads((PROJECT / "outputs/audit/archives.json").read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["index_sha256"]:
        raise ValueError("The recording index differs from the audited one")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["n_single_speech_frames"] = int(row["n_single_speech_frames"])
    return {row["recording"]: row for row in rows}


def recordings(stage):
    """Recording -> index row, in sorted order.

    Evaluation rows are the audio/video pairs listed by the server's extraction; they carry no room.
    """
    if stage == "eval":
        with (RETURNED / "eval-index.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        names = [row["recording"] for row in rows]
        if not names or len(set(names)) != len(names) or any(not re.fullmatch(r"mix_?\d+", n) for n in names):
            raise ValueError("The evaluation index has missing, duplicate or malformed recording names")
        if not REHEARSAL and len(names) != 79:
            raise ValueError(f"Expected all 79 evaluation audio/video pairs, received {len(names)}")
        return {row["recording"]: row for row in sorted(rows, key=lambda r: r["recording"])}
    rows = index()
    return {rec: row for rec, row in sorted(rows.items())
            if eligible(row) and (row["room"] in RESERVED_ROOMS) == (stage == "dev")}


def config(stage):
    """The evaluation rooms use the settings of the formal stage."""
    name = "dev" if stage == "dev" else "formal"
    return json.loads((PROJECT / "configs" / f"{name}.json").read_text(encoding="utf-8"))


def settings(recording, cfg):
    """Extractor settings of one recording, as scripts.cache.Observations.settings."""
    pool = cfg["noise_ids"]
    return {**features.DEFAULTS, **cfg["features"],
            "noise_id": pool[int(fingerprint(recording)[:8], 16) % len(pool)]}


def cached(stage, recording, conditions=CONDITIONS):
    """Condition -> unlabelled observations exactly as the extractor stored them."""
    if stage == "eval":
        folder = RETURNED / "eval-features" / recording
    else:
        folder, = (PROJECT / "data/processed/features" / recording).iterdir()
    out = {}
    for condition in conditions:
        with np.load(folder / f"{condition}.npz", allow_pickle=False) as archive:
            out[condition] = dict(archive)
    return out


def _published(name):
    """Path of an evaluation metadata file, after checking it against the publisher's MD5."""
    path = EVAL_ARCHIVES / name
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != EVAL_MD5[name]:
            raise ValueError(f"{name} differs from the published file")
    return path


def eval_rooms():
    """Evaluation recording -> room, from the publisher's map to the original file names.

    A line naming neither a clip nor a room is a heading. Any other line must name exactly one
    evaluation clip (mix + digits, not part of a longer name) and one room, or the run stops.
    """
    rooms = {}
    for line in _published("metadata_eval_map_to_original_filenames.txt").read_text(encoding="utf-8-sig").splitlines():
        clip = set(re.findall(r"(?<![A-Za-z0-9_])mix_?\d+(?![A-Za-z0-9_])", line))
        room = set(re.findall(r"room\d+(?!\d)", line))
        if not clip and not room:
            continue
        if len(clip) != 1 or len(room) != 1 or clip <= rooms.keys():
            raise ValueError(f"Unexpected line in the evaluation file map: {line!r}")
        rooms[clip.pop()] = room.pop()
    return rooms


def rooms(stage):
    """Recording -> room for every recording of the stage."""
    names = recordings(stage)
    if stage != "eval":
        return {rec: row["room"] for rec, row in names.items()}
    mapped = eval_rooms()
    if not names.keys() <= mapped.keys():
        raise ValueError(f"Evaluation recordings without a room: {sorted(names.keys() - mapped.keys())}")
    if not REHEARSAL:
        actual = {mapped[rec] for rec in names}
        if len(actual) != 7 or actual & {row["room"] for row in index().values()}:
            raise ValueError("The evaluation set must contain seven rooms disjoint from the development set")
    return {rec: mapped[rec] for rec in names}


def _rows(stream):
    return [[int(cell) for cell in row] for row in csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig")) if row]


@lru_cache
def eval_layout():
    """Column layout of the evaluation labels, decided once over the whole archive.

    Five columns may omit distance or source. Accept a layout only when it is the sole layout
    consistent with source IDs, angle ranges and nonnegative distances across the entire archive.
    Ambiguous layouts stop the run instead of silently shifting the azimuth column.
    """
    with ZipFile(_published("metadata_eval.zip")) as z:
        rows = [row for member in z.namelist() if member.endswith(".csv") for row in _rows(z.open(member))]
    widths = {len(row) for row in rows}
    if len(widths) != 1 or not widths <= {4, 5, 6}:
        raise ValueError(f"Unexpected evaluation label layout: {sorted(widths)} columns")
    width = widths.pop()
    if width != 5:
        return {4: "plain", 6: "development"}[width]
    no_distance = all(r[2] >= 0 and -180 <= r[3] <= 180 and -90 <= r[4] <= 90 for r in rows)
    no_source = all(-180 <= r[2] <= 180 and -90 <= r[3] <= 90 and r[4] >= 0 for r in rows)
    if no_distance == no_source:
        raise ValueError("Five-column evaluation labels have an ambiguous or invalid layout")
    return "no_source" if no_source else "no_distance"


def eval_labels(stream, layout):
    """read_labels for one evaluation label file; a missing source index is 0 and a missing distance 0."""
    order = {"development": (0, 1, 2, 3, 4, 5), "no_distance": (0, 1, 2, 3, 4, None),
             "no_source": (0, 1, None, 2, 3, 4), "plain": (0, 1, None, 2, 3, None)}[layout]
    rows = _rows(stream)
    text = "\n".join(",".join(str(0 if k is None else row[k]) for k in order) for row in rows)
    targets, others = read_labels(io.BytesIO(text.encode()))
    if layout in ("no_source", "plain"):
        # Without source IDs two simultaneous talkers at the same quantized azimuth must not
        # collapse into one source merely because read_labels sees identical (0, angle) tuples.
        speech_frames = [row[0] for row in rows if row[1] in (0, 1)]
        from collections import Counter
        for frame, count in Counter(speech_frames).items():
            if count > 1:
                targets.pop(frame, None)
    return targets, others


def labels(stage, row):
    """(frame -> (source index, azimuth rad) of the single talker, frames holding any other event)."""
    if stage == "eval":
        layout = eval_layout()
        with ZipFile(_published("metadata_eval.zip")) as z:
            member, = (m for m in z.namelist() if PurePosixPath(m).suffix == ".csv"
                       and PurePosixPath(m).stem == row["recording"])
            with z.open(member) as stream:
                return eval_labels(stream, layout)
    with ZipFile(PROJECT / "data/archives/STARSS23/metadata_dev.zip") as z, z.open(row["label_member"]) as stream:
        return read_labels(stream)


def join_labels(data, targets, others, opt):
    """Label-derived columns on the frames of cached observations."""
    frames = data["frame"]
    found = [targets.get(int(f), (-1, math.nan)) for f in frames]
    target = np.array([azimuth for _, azimuth in found], dtype=np.float64)
    return {"target": target, "speaker": np.array([source for source, _ in found]),
            "concurrent_event": np.array([int(f) in others for f in frames], dtype=bool),
            "target_masked": features.masked_bearing(target, data["mask_start_fraction"], opt)}


def observations(row, cfg, conditions=CONDITIONS, stage="dev"):
    """Condition -> cached observations joined with labels, as scripts.cache.Observations returns them."""
    targets, others = labels(stage, row)
    opt = settings(row["recording"], cfg)
    return {condition: {**data, **join_labels(data, targets, others, opt)}
            for condition, data in cached(stage, row["recording"], conditions).items()}


def baseline_outputs(stage, recording, condition):
    """Model tag -> saved speech output (tracks x xyz x speech classes x label frames) of that model.

    Development-set recordings have one family, X: the three models of the direction that never
    trained on the recording's fold (A trained on fold 3, B on fold 4). Clean outputs come from the
    earlier baseline run; everything else is read from the files returned by the server. Models
    without a file are left out, so a family is empty until its outputs exist.
    """
    found = {}
    if stage == "eval":
        for family in EVAL_FAMILIES:
            for seed in SEEDS:
                found[f"{family}_s{seed}"] = RETURNED.glob(
                    f"models/{family}_s{seed}/*/pred_E_{condition}_0020000_speech/{recording}.npy")
    else:
        direction = "A" if recording.startswith("fold4_") else "B"
        clean = {"A": "closeout-evidence/models/A_s{}/*/pred_official_fast_0020000_speech",
                 "B": "evidence/models/B_s{}/*/pred_B_quick_0020000_speech"}[direction]
        for seed in SEEDS:
            found[f"X_s{seed}"] = (
                BASELINE.glob(clean.format(seed) + f"/{recording}.npy") if condition == "clean" else
                RETURNED.glob(f"models/{direction}_s{seed}/*/pred_P{direction}_{condition}_0020000_speech/{recording}.npy"))
    out = {}
    for tag, paths in found.items():
        paths = list(paths)
        if len(paths) > 1:
            raise ValueError(f"Several outputs of {tag} for {recording} [{condition}]")
        if paths:
            out[tag] = np.load(paths[0], allow_pickle=False)
    return out


def yolox_candidates(stage, recording, condition):
    """Bearings of the baseline's own person detector on the filter's time grid, or None before export.

    Noise leaves the video untouched, so 'noise' reads the clean export and 'both' the occluded one.
    """
    video = "occlusion" if condition in ("occlusion", "both") else "clean"
    path = RETURNED / "yolox" / ("eval" if stage == "eval" else "dev") / video / f"{recording}.npz"
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)
