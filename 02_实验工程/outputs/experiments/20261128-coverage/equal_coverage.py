"""Credible arcs of the equal-weight filter. Supplementary and descriptive; not part of the confirmatory family.

Version 3 sealed credible arcs only for the motion-weighted filter. After the main line moved to equal
weights (protocol v4), the same arcs are computed here for the equal-weight filter. Definitions, levels,
weighting and the multiplier rule are those of version 3 (its functions are called, not copied); the point
estimate must equal the sealed grid_multi trajectory bit for bit.

  python equal_coverage.py develop                 3 development rooms: multipliers and leave-one-room-out diagnostic
  python equal_coverage.py freeze | verify         local hash record
  python equal_coverage.py tracks --stage formal   label-free radii, sealed (also --stage eval, before any label exists)
  python equal_coverage.py score --stage formal    coverage and width per recording (eval: after the version-4 scoring)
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
V3, V4 = EXPERIMENTS / "20261127-optimize", EXPERIMENTS / "20261128-v4"
sys.path[:0] = [str(EXPERIMENTS / "20261126-confirm"), str(V3)]
import frozen                                    # noqa: E402
import methods                                   # noqa: E402
import optimization as v3                        # noqa: E402
from grid import difference                      # noqa: E402

LEVELS = v3.LEVELS


def arcs(data):
    """Point estimate and raw credible radii of the equal-weight filter for one cached condition."""
    frame, audio = data["frame"], data["audio"]
    point, posterior = v3.posterior_filter(frame, audio, methods.acoustic(audio) * methods.visual(data["cand_geom"]))
    return frame, point, v3.credible_radius(point, posterior)


def develop():
    if (HERE / "freeze.json").exists():
        raise RuntimeError("Development is closed after freezing")
    out = HERE / "dev"
    out.mkdir(exist_ok=True)
    rows = []
    for number, (rec, row) in enumerate(frozen.recordings("dev").items(), 1):
        targets, _ = frozen.labels("dev", row)
        for condition, data in frozen.cached("dev", rec).items():
            frame, point, radius = arcs(data)
            np.testing.assert_array_equal(point, methods.frozen_filters(frame, data["audio"], data["cand_geom"])["grid_multi"])
            target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in frame])
            valid = np.isfinite(target) & np.isfinite(point)
            rows.append(pd.DataFrame(dict(recording=rec, room=row["room"], condition=condition, frame=frame[valid],
                error=abs(difference(point[valid], target[valid])),
                **{f"radius_{level}": radius[valid, k] for k, level in enumerate(LEVELS)})))
        print(f"development {number}/20 {rec}", flush=True)
    table = pd.concat(rows, ignore_index=True)
    if set(table.room) != v3.DEV_ROOMS:
        raise ValueError("Calibration must use exactly the three development rooms")
    scales = v3.fit_empirical(table)
    diagnostics = v3.uncertainty_summary(table, dict.fromkeys(map(str, LEVELS), 1.0), "raw")
    diagnostics += v3.uncertainty_summary(table, scales, "in_sample_empirical")
    for room in sorted(v3.DEV_ROOMS):
        diagnostics += v3.uncertainty_summary(table[table.room == room], v3.fit_empirical(table[table.room != room]),
                                              "leave_room_out_empirical", room)
    v3.write_json(out / "calibration.json", dict(scales=scales, estimator="grid_multi (equal weights)", guarantee=False,
        fitted_on="three development rooms; all four conditions, balanced",
        reason="Empirical multipliers from three previously inspected rooms; frames are dependent."))
    frame = pd.DataFrame(diagnostics)
    frame.to_csv(out / "uncertainty-recordings.csv", index=False)
    summary = frame.groupby(["calibration", "nominal", "room", "condition"])[["coverage", "width_deg"]].mean().groupby(
        ["calibration", "nominal"]).mean()
    summary.to_csv(out / "uncertainty-summary.csv")
    print(json.dumps(scales, indent=2))
    print(summary.round(3).to_string())


def labels_present():
    return any((frozen.EVAL_ARCHIVES / name).exists() for name in frozen.EVAL_MD5)


def freeze():
    if (HERE / "freeze.json").exists():
        raise FileExistsError("Already frozen")
    if labels_present():
        raise RuntimeError("Evaluation labels already exist; cannot claim a pre-label freeze")
    v3.verify()
    v3.write_json(HERE / "freeze.json", dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        registration="local hash record; supplementary and descriptive, not part of the confirmatory family",
        evaluation_labels_present=False, v3_freeze_sha256=frozen.sha256(V3 / "freeze.json"),
        v4_freeze_sha256=frozen.sha256(V4 / "freeze.json"),
        files={name: frozen.sha256(HERE / name) for name in
               ("equal_coverage.py", "test_equal_coverage.py", "dev/calibration.json", "dev/uncertainty-recordings.csv")}))
    verify()
    print("Equal-weight coverage supplement frozen and verified")


def verify():
    v3.verify()
    spec = json.loads((HERE / "freeze.json").read_text(encoding="utf-8"))
    for name, digest in spec["files"].items():
        if frozen.sha256(HERE / name) != digest:
            raise ValueError(f"Changed after the freeze: {name}")
    return spec


def tracks(stage):
    verify()
    if labels_present():
        raise RuntimeError("Label-free generation must precede evaluation metadata download")
    out = HERE / stage
    out.mkdir(exist_ok=True)
    if (out / "tracks.json").exists():
        raise FileExistsError("Tracks already sealed")
    scales = json.loads((HERE / "dev/calibration.json").read_text())["scales"]
    scale = np.array([scales[str(level)] for level in LEVELS])
    base = json.loads((V3 / stage / "tracks.json").read_text())["files"]
    entries = {}
    names = frozen.recordings(stage)
    for number, rec in enumerate(names, 1):
        path, sealed = out / f"{rec}.npz", V3 / stage / f"{rec}.npz"
        if path.exists():
            raise FileExistsError(f"Partial output exists: {path}; retain it and record recovery")
        if frozen.sha256(sealed) != base[sealed.name]:
            raise ValueError(f"Version-3 trajectory changed: {sealed.name}")
        arrays = {}
        with np.load(sealed, allow_pickle=False) as first:
            for condition, data in frozen.cached(stage, rec).items():
                frame, point, radius = arcs(data)
                np.testing.assert_array_equal(frame, first[condition + "/frame"])
                np.testing.assert_array_equal(point, first[condition + "/grid_multi"])
                arrays.update({condition + "/frame": frame, condition + "/radius_raw": radius,
                               condition + "/radius_empirical": np.minimum(np.pi, radius * scale)})
        np.savez_compressed(path, **arrays)
        entries[path.name] = frozen.sha256(path)
        print(f"{stage} equal-weight arcs {number}/{len(names)}", flush=True)
    v3.write_json(out / "tracks.json", dict(stage=stage, files=entries, labels_used=False,
        freeze_sha256=frozen.sha256(HERE / "freeze.json"), base_manifest_sha256=frozen.sha256(V3 / stage / "tracks.json"),
        sealed_at_utc=datetime.now(timezone.utc).isoformat()))


def score(stage):
    verify()
    out = HERE / stage
    if (out / "uncertainty-recordings.csv").exists():
        raise FileExistsError("This stage was already scored")
    if stage == "eval" and not (V4 / "eval/score-started.json").exists():
        raise RuntimeError("The confirmatory scoring of version 4 comes first")
    manifest = json.loads((out / "tracks.json").read_text())["files"]
    base = json.loads((V3 / stage / "tracks.json").read_text())["files"]
    room_map, rows = frozen.rooms(stage), []
    for rec, row in frozen.recordings(stage).items():
        path, sealed = out / f"{rec}.npz", V3 / stage / f"{rec}.npz"
        if frozen.sha256(path) != manifest[path.name] or frozen.sha256(sealed) != base[sealed.name]:
            raise ValueError("Trajectory hash mismatch")
        targets, _ = frozen.labels(stage, {**row, "room": room_map[rec]})
        with np.load(path, allow_pickle=False) as mine, np.load(sealed, allow_pickle=False) as first:
            for condition in frozen.CONDITIONS:
                frame, point = mine[condition + "/frame"], first[condition + "/grid_multi"]
                target = np.array([targets.get(int(f), (-1, np.nan))[1] for f in frame])
                valid = np.isfinite(target) & np.isfinite(point)
                if not valid.any():
                    continue
                error = abs(difference(point[valid], target[valid]))
                for kind in ("raw", "empirical"):
                    radius = mine[f"{condition}/radius_{kind}"][valid]
                    for k, level in enumerate(LEVELS):
                        rows.append(dict(recording=rec, room=room_map[rec], condition=condition, calibration=kind,
                                         nominal=level, n=int(valid.sum()),
                                         coverage=float((error <= radius[:, k] + 1e-12).mean()),
                                         width_deg=float(np.rad2deg(2 * radius[:, k]).mean())))
    table = pd.DataFrame(rows)
    table.to_csv(out / "uncertainty-recordings.csv", index=False)
    summary = table.groupby(["calibration", "nominal", "room", "condition"])[["coverage", "width_deg"]].mean().groupby(
        ["calibration", "nominal"]).mean()
    summary.to_csv(out / "uncertainty-summary.csv")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("develop", "freeze", "verify", "tracks", "score"))
    parser.add_argument("--stage", choices=("formal", "eval"), default="formal")
    args = parser.parse_args()
    if args.command == "develop": develop()
    elif args.command == "freeze": freeze()
    elif args.command == "verify": verify(); print("verified")
    elif args.command == "tracks": tracks(args.stage)
    else: score(args.stage)
