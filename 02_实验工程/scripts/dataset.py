"""Build an auditable recording index and recording-disjoint room splits."""

import csv
import hashlib
import io
import json
import math
import os
import re
import tempfile
import wave
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


RELEASE = {
    "STARSS23/metadata_dev.zip": "e73af95a6d5f3f7e009ac6a70804f44a",
    "STARSS23/mic_dev.zip": "06967bcc8def1580c2425fabc311dbd2",
    "STARSS23/video_dev.zip": "b92295e162600adb545ed99bdc0a9c76",
    "STARSS23/README.md": "bbfde2b9d0e47c7dafd3cbc92107c920",
    "STARSS23/LICENSE": "1c11108eda7c915172b10c48276cc189",
    "AVQ/all_drone_noises.zip": "d92ba84946d91e81422ff29ab49fe4ac",
}
MEDIA = {
    "audio": ("mic_dev.zip", ".wav"),
    "video": ("video_dev.zip", ".mp4"),
    "label": ("metadata_dev.zip", ".csv"),
}
RESERVED_ROOMS = ("room2", "room8", "room15")
DEVELOPMENT_NOISE = ("n116", "n117", "n118", "n119", "n120")
EVALUATION_NOISE = ("n121", "n122")
RECORDING = re.compile(r"fold\d+_(room\d+)_mix\d+")


def write_file(path, writer, *, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {} if binary else {"encoding": "utf-8", "newline": ""}
    with tempfile.NamedTemporaryFile(mode="wb" if binary else "w", dir=path.parent,
                                     delete=False, **options) as stream:
        temp = Path(stream.name)
        try:
            writer(stream)
            stream.close()
            os.replace(temp, path)
        finally:
            stream.close()
            temp.unlink(missing_ok=True)


def save_json(path, value):
    write_file(path, lambda f: json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False))


def save_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    keys = list(dict.fromkeys(key for row in rows for key in row))

    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    write_file(path, write)


def fingerprint(obj):
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode()).hexdigest()


def read_labels(stream):
    """Single-speaker targets plus the frames that hold any non-speech event.

    Frame f is the 100 ms bin [0.1 f, 0.1 (f + 1)) s; enumeration begins at 0.
    """
    single, ambiguous, others = {}, set(), set()
    for row in csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig")):
        frame, event, source, azi, elev, _distance = map(int, row)
        if frame < 0 or not -180 <= azi <= 180 or not -90 <= elev <= 90:
            raise ValueError(f"Invalid STARSS23 label: {row}")
        if event in (0, 1):
            obs = (source, math.radians(azi))
            if frame in single and single[frame] != obs:
                ambiguous.add(frame)
            single[frame] = obs
        else:
            others.add(frame)
    for frame in ambiguous:
        del single[frame]
    return single, others


def speech_targets(stream):
    """Frame -> (speaker ID, azimuth rad); other event classes may co-occur."""
    return read_labels(stream)[0]


def members(archive, suffix):
    result = {}
    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        if path.suffix.lower() != suffix:
            continue
        if not RECORDING.fullmatch(path.stem) or path.stem in result:
            raise ValueError(f"Malformed or duplicate recording: {path}")
        result[path.stem] = info.filename
    return result


def release_stats(archives):
    stats = {}
    for name in RELEASE:
        info = (archives / name).stat()
        stats[name] = [info.st_size, info.st_mtime_ns]
    return stats


def audit(archives, root, *, force=False):
    stats = release_stats(archives)
    report_path = root / "outputs/audit/archives.json"
    index_path = root / "data/processed/recordings.csv"
    if not force and report_path.is_file() and index_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (report.get("stats") == stats and report.get("md5") == RELEASE
                and report.get("index_sha256") == hashlib.sha256(index_path.read_bytes()).hexdigest()):
            with index_path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            for row in rows:
                row["n_single_speech_frames"] = int(row["n_single_speech_frames"])
            return rows, report

    for name, expected in RELEASE.items():
        with (archives / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "md5").hexdigest()
        if actual != expected:
            raise ValueError(f"MD5 mismatch for {name}: expected {expected}, found {actual}")

    indexes = {}
    for kind, (name, suffix) in MEDIA.items():
        with ZipFile(archives / "STARSS23" / name) as archive:
            indexes[kind] = members(archive, suffix)
    rows = []
    with ZipFile(archives / "STARSS23/metadata_dev.zip") as labels:
        for rec in sorted(set().union(*indexes.values())):
            paths = {kind: index.get(rec, "") for kind, index in indexes.items()}
            directories = {PurePosixPath(p).parent.name for p in paths.values() if p}
            if len(directories) != 1:
                raise ValueError(f"Official subsets disagree for {rec}")
            subset = directories.pop()
            with labels.open(paths["label"]) as stream:
                n_speech = len(speech_targets(stream))
            rows.append({"recording": rec, "room": RECORDING.fullmatch(rec)[1],
                         "site": subset.rsplit("-", 1)[-1], "official_split": subset,
                         **{f"{k}_member": v for k, v in paths.items()},
                         "n_single_speech_frames": n_speech})
    with ZipFile(archives / "AVQ/all_drone_noises.zip") as archive:
        noises = {}
        for path in sorted(p for p in archive.namelist() if p.endswith(".wav")):
            with archive.open(path) as stream, wave.open(stream) as wav:
                noises[PurePosixPath(path).stem] = {
                    "member": path, "channels": wav.getnchannels(), "rate": wav.getframerate(),
                    "frames": wav.getnframes()}
    save_csv(index_path, rows)
    by_room = defaultdict(list)
    for row in rows:
        by_room[row["room"]].append(row)
    rooms = []
    for room, items in sorted(by_room.items()):
        av = [r for r in items if r["audio_member"] and r["video_member"] and r["label_member"]]
        rooms.append({"room": room, "site": items[0]["site"], "audio": len(items),
                      "paired": len(av), "paired_with_single_speech": sum(eligible(r) for r in av),
                      "single_speech_frames_in_pairs": sum(r["n_single_speech_frames"] for r in av)})
    save_csv(root / "outputs/audit/rooms.csv", rooms)
    report = {"release_doi": "10.5281/zenodo.7880637", "avq_doi": "10.5281/zenodo.4553667",
              "stats": stats, "md5": RELEASE, "media_counts": {k: len(v) for k,v in indexes.items()},
              "paired": sum(r["paired"] for r in rooms), "rooms": len(rooms),
              "eligible": sum(eligible(r) for r in rows), "avq": noises,
              "index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest()}
    save_json(report_path, report)
    return rows, report


def eligible(row):
    return bool(row["video_member"] and row["audio_member"] and row["label_member"]
                and row["n_single_speech_frames"] > 0)


def make_folds(rows, cfg):
    candidates = {r["recording"]: r for r in rows if eligible(r)}
    if cfg["stage"] == "pilot":
        fold = cfg["pilot_split"]
        folds = {cfg["pilot_room"]: fold}
    else:
        # dev rehearses the formal leave-one-room-out path on the reserved rooms only.
        development = cfg["stage"] == "dev"
        groups = defaultdict(list)
        for rec, row in candidates.items():
            if (row["room"] in RESERVED_ROOMS) == development:
                groups[row["room"]].append(rec)
        inner = {}
        for room, recs in sorted(groups.items()):
            ordered = sorted(recs, key=lambda r: fingerprint([cfg["split_seed"], room, r]))
            n = max(1, len(ordered) // 5)
            if len(ordered) < 2*n+1:
                raise ValueError(f"{room} needs at least 3 eligible original recordings")
            inner[room] = {"val": ordered[:n], "cal": ordered[n:2*n], "train": ordered[2*n:]}
        folds = {}
        for room in sorted(groups):
            fold = {role: [rec for name, split in inner.items() if name != room for rec in split[role]]
                    for role in ("train", "val", "cal")}
            folds[room] = {**fold, "test": sorted(groups[room])}
    for test_room, fold in folds.items():
        if set(fold) != {"train", "val", "cal", "test"} or not all(fold.values()):
            raise ValueError(f"Missing/empty roles in {test_room}")
        ids = [rec for part in fold.values() for rec in part]
        if len(ids) != len(set(ids)) or not set(ids) <= candidates.keys():
            raise ValueError(f"Repeated, unknown or ineligible recording in {test_room}")
        rooms = {role: {candidates[r]["room"] for r in recs} for role, recs in fold.items()}
        if rooms["test"] != {test_room} or test_room in rooms["train"]:
            raise ValueError(f"Test room leakage for {test_room}")
        if not (len(rooms["train"]) >= 2 and rooms["train"] == rooms["val"] == rooms["cal"]):
            raise ValueError(f"Each training client needs separate train/val/cal recordings: {test_room}")
        all_rooms = rooms["train"] | rooms["test"]
        allowed = set(RESERVED_ROOMS)
        if (cfg["stage"] != "formal" and not all_rooms <= allowed
                or cfg["stage"] == "formal" and all_rooms & allowed):
            raise ValueError("Development and formal rooms overlap")
    return folds
