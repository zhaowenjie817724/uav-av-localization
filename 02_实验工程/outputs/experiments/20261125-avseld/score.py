"""Score the AV-SELD baseline on the frozen single-speaker grid, paired with the grid filter."""
import argparse
import csv
import glob
import gzip
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

OURS = ["grid_multi", "grid_top1", "grid_audio"]
READOUTS = ("always", "threshold", "oracle")
NUMERIC = ("n_paired", "baseline_mae_deg", "method_mae_deg", "baseline_within15", "method_within15", "delta_deg")


def readouts(speech, frame, target, difference):
    """speech: tracks x xyz x speech classes x label frames -> azimuth per requested frame."""
    vectors = speech.transpose(0, 2, 1, 3).reshape(6, 3, -1)
    inside = frame < vectors.shape[-1]
    vectors = vectors[:, :, frame[inside]]
    norm = np.linalg.norm(vectors, axis=1)
    azimuth = np.arctan2(vectors[:, 1], vectors[:, 0])
    column = np.arange(norm.shape[1])
    best = norm.argmax(axis=0)
    active = norm > 0.3
    miss = np.where(active, np.abs(difference(azimuth, target[inside])), np.inf)
    out = {name: np.full(len(frame), np.nan) for name in READOUTS}
    out["always"][inside] = azimuth[best, column]
    out["threshold"][inside] = np.where(active[best, column], azimuth[best, column], np.nan)
    out["oracle"][inside] = np.where(active.any(axis=0), azimuth[miss.argmin(axis=0), column], np.nan)
    return out


def save(path, table):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal", type=Path, required=True, help="run directory of the grid filter")
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trajectories", type=Path, help="default: grid-formal trajectories of --formal")
    parser.add_argument("--tag", default="test", help="prediction folder tag; * also takes the fast re-evaluation")
    parser.add_argument("--ours", help="comma-separated trajectory columns to pair with the baseline")
    args = parser.parse_args()
    sys.path.insert(0, str(args.formal))
    from association import difference, interval

    if args.ours:
        OURS[:] = args.ours.split(",")
    tracks = defaultdict(lambda: defaultdict(list))
    rooms = {}
    with gzip.open(args.trajectories or args.formal / "grid-formal/trajectories.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            if row["condition"] == "clean":
                rooms[row["recording"]] = row["room"]
                for key in ("frame", "target", *OURS):
                    tracks[row["recording"]][key].append(float(row[key]))
    tracks = {rec: {k: np.array(v) for k, v in cols.items()} for rec, cols in tracks.items()}

    rows = []
    for path in sorted(glob.glob(str(args.models / ("[AB]_s*/*/pred_[AB]_" + args.tag + "_0020000_speech/*.npy")))):
        tag = Path(path).parents[2].name
        rec = Path(path).stem
        cols = tracks[rec]
        scored = np.isfinite(cols["target"])
        frame, target = cols["frame"][scored].astype(int), cols["target"][scored]
        for name, base in readouts(np.load(path), frame, target, difference).items():
            for ours in OURS:
                mine = cols[ours][scored]
                pair = np.isfinite(base) & np.isfinite(mine)
                e_base = np.abs(np.rad2deg(difference(base[pair], target[pair])))
                e_ours = np.abs(np.rad2deg(difference(mine[pair], target[pair])))
                stats = (e_base.mean(), e_ours.mean(), (e_base <= 15).mean(), (e_ours <= 15).mean(),
                         (e_ours - e_base).mean()) if pair.any() else (np.nan,) * 5
                rows.append(dict(room=rooms[rec], recording=rec, direction=tag[0], seed=int(tag[3:]),
                                 readout=name, comparison=ours + "_minus_baseline",
                                 n_target=int(scored.sum()), **dict(zip(NUMERIC, (int(pair.sum()), *stats)))))
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "recording-seed.csv", rows)
    jobs = sorted({(r["direction"], r["seed"]) for r in rows})
    print("jobs", jobs, "recordings", {k: len({r["recording"] for r in rows if (r["direction"], r["seed"]) == k}) for k in jobs})

    grouped = defaultdict(list)
    for r in rows:
        if r["n_paired"]:
            grouped[r["readout"], r["comparison"], r["recording"]].append(r)
    recordings = [dict(room=g[0]["room"], recording=rec, direction=g[0]["direction"], readout=readout,
                       comparison=comparison, seeds=len(g), n_target=g[0]["n_target"],
                       **{k: float(np.mean([r[k] for r in g])) for k in NUMERIC})
                  for (readout, comparison, rec), g in sorted(grouped.items())]
    save(args.out / "recordings.csv", recordings)

    def effect(group, **label):
        point, low, high, n_rooms = interval(group)
        by_room = defaultdict(list)
        for r in group:
            by_room[r["room"]].append(r["delta_deg"])
        return dict(**label, rooms=n_rooms, recordings=len(group),
                    coverage=sum(r["n_paired"] for r in group) / sum(r["n_target"] for r in group),
                    rooms_ours_better=sum(np.mean(v) < 0 for v in by_room.values()),
                    recordings_ours_better=sum(r["delta_deg"] < 0 for r in group),
                    baseline_mae_deg=np.mean([r["baseline_mae_deg"] for r in group]),
                    method_mae_deg=np.mean([r["method_mae_deg"] for r in group]),
                    baseline_within15=np.mean([r["baseline_within15"] for r in group]),
                    method_within15=np.mean([r["method_within15"] for r in group]),
                    delta_deg=point, ci_low_deg=low, ci_high_deg=high)

    effects, room_rows = [], []
    for readout in READOUTS:
        for ours in OURS:
            comparison = ours + "_minus_baseline"
            pick = [r for r in recordings if r["readout"] == readout and r["comparison"] == comparison]
            effects.append(effect(pick, readout=readout, comparison=comparison, scope="all", seed="mean"))
            for d in "AB":
                effects.append(effect([r for r in pick if r["direction"] == d], readout=readout,
                                      comparison=comparison, scope="direction " + d, seed="mean"))
            for seed in (0, 1, 2):
                one = [r for r in rows if r["readout"] == readout and r["comparison"] == comparison
                       and r["seed"] == seed and r["n_paired"]]
                if one:
                    effects.append(effect(one, readout=readout, comparison=comparison, scope="all", seed=seed))
            for room in sorted(set(rooms.values()), key=lambda x: int(x[4:])):
                group = [r for r in pick if r["room"] == room]
                if group:
                    e = effect(group, readout=readout, comparison=comparison, room=room)
                    room_rows.append({k: v for k, v in e.items()
                                      if k not in ("rooms", "ci_low_deg", "ci_high_deg", "rooms_ours_better")})
    save(args.out / "effects.csv", effects)
    save(args.out / "rooms.csv", room_rows)
    for e in effects:
        if e["scope"] == "all" and e["seed"] == "mean":
            print("{readout:9s} {comparison:28s} cov={coverage:.3f} base={baseline_mae_deg:6.2f} ours={method_mae_deg:6.2f} "
                  "delta={delta_deg:+6.2f} [{ci_low_deg:+.2f}, {ci_high_deg:+.2f}] rooms={rooms_ours_better}/{rooms}".format(**e))


if __name__ == "__main__":
    main()
