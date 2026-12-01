"""Fetch the two evaluation label files once every prediction layer is sealed, then check that the frozen readers accept them.

  python fetch_labels.py
Order enforced here: (1) every sealed layer is re-hashed, (2) the files are downloaded and compared with
the published MD5, (3) the frozen readers parse the room map and all 79 label files. No trajectory is
compared with a label and no error is computed; the confirmatory scoring is a separate command
(20261128-v4/confirm_v4.py score --stage eval).
"""
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
V3, V4 = EXPERIMENTS / "20261127-optimize", EXPERIMENTS / "20261128-v4"
LAYERS = {"version-3 filters and A/B": V3 / "eval", "C/N models": V3 / "eval-models",
          "pretrained network": EXPERIMENTS / "20261127-strong/eval",
          "pretrained network, noise": EXPERIMENTS / "20261127-local/strong-noise/eval",
          "equal-weight arcs": EXPERIMENTS / "20261128-coverage/eval"}
sys.path[:0] = [str(EXPERIMENTS / "20261126-confirm"), str(V3), str(V4)]
import frozen                # noqa: E402
import optimization as v3    # noqa: E402
import confirm_v4            # noqa: E402


def sealed():
    """Every layer the scoring reads must exist and match its own manifest before any label is fetched."""
    confirm_v4.verify()
    v3.ready_for_labels()
    report = {}
    for name, folder in LAYERS.items():
        files = json.loads((folder / "tracks.json").read_text(encoding="utf-8"))["files"]
        if len(files) != 79:
            raise ValueError(f"{name}: {len(files)} sealed files instead of 79")
        for file, digest in files.items():
            if frozen.sha256(folder / file) != digest:
                raise ValueError(f"{name}: {file} differs from its sealed hash")
        report[name] = frozen.sha256(folder / "tracks.json")
    for marker in (V4 / "eval/score-started.json", V3 / "eval/score-started.json"):
        if marker.exists():
            raise RuntimeError(f"Scoring was already started: {marker}")
    return report


def md5(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest()


def fetch():
    release = json.loads((EXPERIMENTS / "20261126-confirm/release.json").read_text(encoding="utf-8"))["files"]
    frozen.EVAL_ARCHIVES.mkdir(parents=True, exist_ok=True)
    for name, expected in frozen.EVAL_MD5.items():
        if release[name]["md5"] != expected:
            raise ValueError(f"release.json and the frozen MD5 disagree for {name}")
        target = frozen.EVAL_ARCHIVES / name
        if not target.exists():
            partial = target.with_name(name + ".part")
            subprocess.run(["curl", "-sS", "-L", "--fail", "--retry", "3", "-m", "600", "-o", str(partial),
                            release[name]["url"]], check=True)
            if partial.stat().st_size != release[name]["size"] or md5(partial) != expected:
                raise ValueError(f"Downloaded {name} differs from the published size or MD5; kept as {partial.name}")
            partial.replace(target)
        if md5(target) != expected:
            raise ValueError(f"{name} differs from the published MD5")
        print(f"{name}: {target.stat().st_size} bytes, MD5 as published", flush=True)


def format_check():
    rooms = frozen.rooms("eval")
    layout = frozen.eval_layout()
    frames = 0
    for rec, row in frozen.recordings("eval").items():
        targets, _ = frozen.labels("eval", {**row, "room": rooms[rec]})
        frames += len(targets)
    per_room = Counter(rooms[rec] for rec in frozen.recordings("eval"))
    print(json.dumps(dict(recordings=len(rooms), rooms=len(per_room), recordings_per_room=dict(sorted(per_room.items())),
                          label_layout=layout, single_talker_frames=frames), indent=2))


if __name__ == "__main__":
    layers = sealed()
    print(json.dumps(dict(sealed_manifests=layers), indent=2), flush=True)
    fetch()
    format_check()
