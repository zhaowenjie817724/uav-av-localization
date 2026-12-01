"""Version 4 of the confirmatory analysis: one fixed sequence, read from trajectories sealed earlier.

No trajectory is produced here. Every estimate comes from label-free files whose hashes were recorded
before any evaluation label existed (version 3 tracks, strong-model tracks, strong-model noise tracks,
and the C/N layer still to be sealed). This file only pairs them with labels and applies the frozen
room-level test. See protocol-v4.md.

  python confirm_v4.py freeze | verify
  python confirm_v4.py score --stage formal    13 inspected rooms, exploratory rehearsal (X stands in for C)
  python confirm_v4.py score --stage eval      7 new rooms, once, after C/N tracks are sealed
"""
import argparse
from datetime import datetime, timezone
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
V3, STRONG = EXPERIMENTS / "20261127-optimize", EXPERIMENTS / "20261127-strong"
NOISE = EXPERIMENTS / "20261127-local/strong-noise"
sys.path[:0] = [str(EXPERIMENTS / "20261126-confirm"), str(V3)]
import frozen                                    # noqa: E402
import optimization as v3                        # noqa: E402
from association import difference               # noqa: E402
from stats import summary                        # noqa: E402

ALPHA = 0.05
# (label, condition, source, method, reference). "{M}" is the full-development-set family: C on the
# evaluation rooms, and its half-set stand-in X on the 13 rooms that C was trained on.
SEQUENCE = [
    ("1 strong network + equal candidates vs strong network, rotor noise", "noise", "noise", "S/stack_multi", "S/baseline"),
    ("2 equal-candidate filter vs audio-only filter", "clean", "v3", "grid_multi", "grid_audio"),
    ("3 strong network + equal candidates vs strong network, clean", "clean", "strong", "S/stack_multi", "S/baseline"),
    ("4 equal-candidate filter vs single-candidate filter", "clean", "v3", "grid_multi", "grid_top1"),
    ("5 baseline network + equal candidates vs baseline network, clean", "clean", "models", "{M}/stack_multi", "{M}/baseline"),
]
# Reported with the same test, outside the confirmatory family whatever the outcome of the sequence.
NEGATIVE_CHECK = ("soft weighting vs equal candidates (pre-specified check of a negative transfer)",
                  "clean", "v3", "weighted", "grid_multi")
FROZEN_FILES = ("confirm_v4.py", "test_confirm_v4.py", "protocol-v4.md",
                "../20261127-optimize/freeze.json", "../20261127-optimize/eval/tracks.json",
                "../20261127-optimize/eval/strong-model-status.json",
                "../20261127-strong/freeze.json", "../20261127-strong/eval/tracks.json",
                "../20261127-local/strong-noise/freeze.json", "../20261127-local/strong-noise/eval/tracks.json",
                "../20261127-local/strong_noise.py", "../20261127-local/safe_queue.py",
                "../20261127-local/test_safe_queue.py", "../20261127-local/power/comparisons.csv")


def labels_present():
    return any((frozen.EVAL_ARCHIVES / name).exists() for name in frozen.EVAL_MD5)


def freeze():
    if (HERE / "freeze.json").exists():
        raise FileExistsError("Version 4 is already frozen; it is the last ordering")
    if labels_present():
        raise RuntimeError("Evaluation labels already exist; cannot claim a pre-label freeze")
    if (V3 / "eval/score-started.json").exists():
        raise RuntimeError("Evaluation scoring has already started under version 3")
    v3.verify()
    v3.write_json(HERE / "freeze.json", dict(version=4, frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        registration="local immutable hash record; not a public preregistration",
        supersedes="order of protocol-v3.md; second and last change of the confirmatory order",
        evaluation_labels_present=False, cn_tracks_sealed=(V3 / "eval-models/tracks.json").exists(),
        sequence=[step[0] for step in SEQUENCE], negative_check=NEGATIVE_CHECK[0],
        files={name: frozen.sha256(HERE / name) for name in FROZEN_FILES}))
    verify()
    print("Version 4 frozen and verified")


def verify():
    v3.verify()
    spec = json.loads((HERE / "freeze.json").read_text(encoding="utf-8"))
    for name, digest in spec["files"].items():
        if frozen.sha256(HERE / name) != digest:
            raise ValueError(f"Changed after the version-4 freeze: {name}")
    return spec


def sources(stage):
    """source -> (folder, manifest of file hashes). The C/N layer exists for the evaluation rooms only."""
    out = {"v3": V3 / stage, "strong": STRONG / stage, "noise": NOISE / stage}
    out["models"] = V3 / "eval-models" if stage == "eval" else V3 / stage
    return {name: (folder, json.loads((folder / "tracks.json").read_text())["files"]) for name, folder in out.items()}


def seeds(names, method):
    """Trajectory names of one estimator; three seeds for a network family, otherwise the name itself."""
    if "{M}" not in method:
        return [method]
    found = sorted({name.split("/")[1][0] for name in names if "_s" in name.split("/")[1]} & {"C", "X"})
    if len(found) != 1:
        raise ValueError(f"Expected exactly one of the families C or X, found {found}")
    return [method.replace("{M}", f"{found[0]}_s{seed}") for seed in frozen.SEEDS]


def paired_delta(target, files, condition, method, reference):
    """Mean over seeds of (|error of method| - |error of reference|) on their common scored bins."""
    frame = files[condition + "/frame"]
    truth = np.array([target.get(int(f), (-1, np.nan))[1] for f in frame])
    values = []
    for a_name, b_name in zip(seeds(files, method), seeds(files, reference)):
        a, b = files[f"{condition}/{a_name}"], files[f"{condition}/{b_name}"]
        valid = np.isfinite(truth) & np.isfinite(a) & np.isfinite(b)
        if valid.any():
            values.append((int(valid.sum()), float(np.rad2deg(np.abs(difference(a[valid], truth[valid])) -
                                                              np.abs(difference(b[valid], truth[valid]))).mean())))
    if not values:
        return None
    if len(values) != len(seeds(files, method)):
        raise ValueError("A seed has no common scored bin although another one has")
    return float(np.mean([n for n, _ in values])), float(np.mean([d for _, d in values]))


def decide(effects):
    """Fixed sequence: a step is confirmatory only while every earlier step improved with p <= ALPHA."""
    active = True
    for effect in effects:
        effect["status"] = "confirmatory" if active else "not_reached_in_fixed_sequence"
        effect["confirmed"] = bool(active and effect["point"] < 0 and effect["p"] <= ALPHA)
        active = effect["confirmed"]
    return effects


def score(stage):
    verify()
    out = HERE / stage
    if (out / "effects.csv").exists():
        raise FileExistsError("This stage was already scored")
    if stage == "eval":
        v3.ready_for_labels()                    # C/N tracks complete and sealed against the base manifest
        marker = HERE / "eval/score-started.json"
        if marker.exists() or (V3 / "eval/score-started.json").exists():
            raise RuntimeError("Evaluation scoring was already started; preserve the marker and document recovery")
        v3.write_json(marker, dict(started_at_utc=datetime.now(timezone.utc).isoformat(),
                                   protocol_sha256=frozen.sha256(HERE / "freeze.json")))
    out.mkdir(exist_ok=True)
    where, room_map, rows = sources(stage), frozen.rooms(stage), []
    for rec, row in frozen.recordings(stage).items():
        target, _ = frozen.labels(stage, {**row, "room": room_map[rec]})
        opened = {}
        for name, (folder, manifest) in where.items():
            path = folder / f"{rec}.npz"
            if frozen.sha256(path) != manifest[path.name]:
                raise ValueError(f"Trajectory hash mismatch: {name} {path.name}")
            with np.load(path, allow_pickle=False) as archive:
                opened[name] = dict(archive)
        for label, condition, source, method, reference in [*SEQUENCE, NEGATIVE_CHECK]:
            if not np.array_equal(opened[source][condition + "/frame"], opened["v3"][condition + "/frame"]):
                raise ValueError("Sources disagree on the time grid")
            found = paired_delta(target, opened[source], condition, method, reference)
            if found:
                rows.append(dict(recording=rec, room=room_map[rec], comparison=label, condition=condition,
                                 n=found[0], delta_deg=found[1]))
    table = pd.DataFrame(rows)
    table.to_csv(out / "contrasts-recordings.csv", index=False)
    effect = lambda label: dict(comparison=label, **summary(table[table.comparison == label].to_dict("records"), "delta_deg", ALPHA))
    effects = decide([effect(step[0]) for step in SEQUENCE])
    effects.append(dict(effect(NEGATIVE_CHECK[0]), status="outside_the_confirmatory_family", confirmed=False))
    if stage != "eval":
        for item in effects:
            item["status"] = "exploratory_previously_inspected_rooms"
            item["confirmed"] = False
    result = pd.DataFrame(effects)
    result.to_csv(out / "effects.csv", index=False)
    pd.set_option("display.width", 250)
    print(result[["comparison", "status", "rooms", "recordings", "point", "low", "high", "p", "rooms_negative",
                  "confirmed"]].round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("freeze", "verify", "score"))
    parser.add_argument("--stage", choices=("formal", "eval"), default="formal")
    args = parser.parse_args()
    if args.command == "freeze": freeze()
    elif args.command == "verify": verify(); print("verified")
    else: score(args.stage)
