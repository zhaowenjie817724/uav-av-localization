"""Run the frozen evaluation scorers with a runtime-only patch for two Zenodo archive packaging quirks.

No frozen file on disk is modified, and every frozen SHA-256 verification runs unchanged before scoring.
Two publisher-side quirks in the newly downloaded STARSS23 v1.2 evaluation files broke frozen.py's
pre-download parser guesses:
  1. metadata_eval_map_to_original_filenames.txt stores the evaluation index in column 1 as a bare
     integer (e.g. '1, eval-tau/fold5_room3_mix003.csv, 40') instead of 'mix001', whereas the original
     filename contains 'mix003', so regex matching '(?<![A-Za-z0-9_])mix_?\d+' found zero eval clip IDs.
  2. metadata_eval.zip contains five macOS resource fork files ('__MACOSX/metadata_eval/._mix*.csv'),
     which caused frozen.eval_layout() to fail UTF-8 decoding when iterating over every '.csv' member.

This runner monkey-patches only frozen.eval_rooms, frozen.eval_layout, frozen.labels, and
strong.eval_sites in memory (with strict assertions and MD5 checks preserved), then executes the exact
frozen scorers in the required order:
  1. confirm_v4.score('eval')           -- Version-4 confirmatory 5-step sequence + negative check
  2. optimization.score_stage('eval')   -- Version-3 supplementary scoring (A/B/C/N + filters)
  3. strong.score_stage('eval')         -- Strong pretrained model (clean & occlusion)
  4. strong_noise.score_stage('eval')   -- Strong pretrained model (rotor noise & both)
  5. equal_coverage.score('eval')       -- Equal-weight filter credible arcs
  6. fed_crc.score('eval')              -- Federated room-level conformal calibration (Fed-CRC)
"""
from collections import Counter
import json
from pathlib import Path, PurePosixPath
import re
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
CONFIRM = EXPERIMENTS / "20261126-confirm"
V3 = EXPERIMENTS / "20261127-optimize"
V4 = EXPERIMENTS / "20261128-v4"
STRONG = EXPERIMENTS / "20261127-strong"
LOCAL = EXPERIMENTS / "20261127-local"
COV = EXPERIMENTS / "20261128-coverage"
FED = EXPERIMENTS / "20261128-fedcrc"

sys.path[:0] = [str(CONFIRM), str(V3), str(V4), str(STRONG), str(LOCAL), str(COV), str(FED)]
import frozen                  # noqa: E402
import optimization as v3      # noqa: E402
import confirm_v4              # noqa: E402
import strong                  # noqa: E402
import strong_noise            # noqa: E402
import equal_coverage          # noqa: E402
import fed_crc                 # noqa: E402


def _parse_eval_map():
    text = frozen._published("metadata_eval_map_to_original_filenames.txt").read_text(encoding="utf-8-sig")
    rooms, sites = {}, {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.lower().startswith("mix_no"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not parts[0].isdigit():
            raise ValueError(f"Unexpected line in evaluation map: {line!r}")
        rec = f"mix{int(parts[0]):03d}"
        orig = parts[1]
        room = re.findall(r"room\d+(?!\d)", orig)
        site = [s for s in ("sony", "tau") if s in orig.lower()]
        if len(room) != 1 or len(site) != 1 or rec in rooms:
            raise ValueError(f"Unexpected room/site in evaluation map: {line!r}")
        rooms[rec] = room[0]
        sites[rec] = site[0]
    if len(rooms) != 79:
        raise ValueError(f"Expected 79 mapped evaluation clips, got {len(rooms)}")
    return rooms, sites


def _real_csv_members(zipfile_handle):
    return [
        m for m in zipfile_handle.namelist()
        if m.endswith(".csv")
        and not m.startswith("__MACOSX/")
        and not PurePosixPath(m).name.startswith("._")
    ]


def _patched_eval_rooms():
    return _parse_eval_map()[0]


def _patched_eval_sites():
    return _parse_eval_map()[1]


def _patched_eval_layout():
    with ZipFile(frozen._published("metadata_eval.zip")) as z:
        members = _real_csv_members(z)
        if len(members) != 79:
            raise ValueError(f"Expected 79 real CSVs in metadata_eval.zip, got {len(members)}")
        rows = [row for member in members for row in frozen._rows(z.open(member))]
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


_orig_labels = frozen.labels


def _patched_labels(stage, row):
    if stage != "eval":
        return _orig_labels(stage, row)
    layout = frozen.eval_layout()
    with ZipFile(frozen._published("metadata_eval.zip")) as z:
        matches = [m for m in _real_csv_members(z) if PurePosixPath(m).stem == row["recording"]]
        if len(matches) != 1:
            raise ValueError(f"Expected 1 CSV for {row['recording']}, got {matches}")
        with z.open(matches[0]) as stream:
            return frozen.eval_labels(stream, layout)


def apply_runtime_patch():
    frozen.eval_rooms = _patched_eval_rooms
    frozen.eval_layout = _patched_eval_layout
    frozen.labels = _patched_labels
    strong.eval_sites = _patched_eval_sites


def main():
    apply_runtime_patch()

    # 0. Format verification (matching fetch_labels.py format_check)
    rooms = frozen.rooms("eval")
    layout = frozen.eval_layout()
    frames = sum(len(frozen.labels("eval", {**row, "room": rooms[rec]})[0])
                 for rec, row in frozen.recordings("eval").items())
    per_room = Counter(rooms[rec] for rec in frozen.recordings("eval"))
    print("=== 0. FORMAT CHECK ===")
    print(json.dumps(dict(
        recordings=len(rooms),
        rooms=len(per_room),
        recordings_per_room=dict(sorted(per_room.items())),
        sites=dict(sorted(Counter(strong.eval_sites().values()).items())),
        label_layout=layout,
        single_talker_frames=frames,
    ), indent=2), flush=True)

    # 1. Version-4 confirmatory scoring (MUST RUN FIRST)
    print("\n=== 1. CONFIRM V4 (EVAL) ===", flush=True)
    if not (V4 / "eval/effects.csv").exists():
        confirm_v4.score("eval")
    else:
        print("already scored", flush=True)

    # 2. Version-3 supplementary scoring (also creates V3/eval/score-started.json required by strong.py)
    print("\n=== 2. V3 SUPPLEMENTARY (EVAL) ===", flush=True)
    if not (V3 / "eval/recordings.csv").exists():
        v3.score_stage("eval")
    else:
        print("already scored", flush=True)

    # 3. Strong pretrained model (clean & occlusion)
    print("\n=== 3. STRONG CLEAN/OCCLUSION (EVAL) ===", flush=True)
    if not (STRONG / "eval/recordings.csv").exists():
        strong.score_stage("eval")
    else:
        print("already scored", flush=True)

    # 4. Strong pretrained model (rotor noise & both)
    print("\n=== 4. STRONG NOISE/BOTH (EVAL) ===", flush=True)
    if not (LOCAL / "strong-noise/eval/recordings.csv").exists():
        strong_noise.score("eval")
    else:
        print("already scored", flush=True)

    # 5. Equal-weight filter credible arcs
    print("\n=== 5. EQUAL COVERAGE (EVAL) ===", flush=True)
    if not (COV / "eval/uncertainty-recordings.csv").exists():
        equal_coverage.score("eval")
    else:
        print("already scored", flush=True)

    # 6. Federated room-level conformal calibration (Fed-CRC)
    print("\n=== 6. FED-CRC (EVAL) ===", flush=True)
    if not (FED / "eval/uncertainty-recordings.csv").exists():
        fed_crc.score("eval")
    else:
        print("already scored", flush=True)


if __name__ == "__main__":
    main()
