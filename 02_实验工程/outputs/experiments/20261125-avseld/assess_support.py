"""Audit completed baseline tables and quantify the already reported 15-degree endpoint.

The added intervals are an exploratory audit dated 2026-11-26.
They do not replace the prespecified primary MAE comparison.
"""
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def room_interval(rows, column):
    totals, counts = [], []
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["room"]].append(float(row[column]))
    for room in sorted(grouped):
        totals.append(math.fsum(grouped[room]))
        counts.append(len(grouped[room]))
    totals, counts = np.array(totals), np.array(counts)
    draw = np.random.default_rng(2027).integers(0, len(counts), size=(2000, len(counts)))
    low, high = np.quantile(totals[draw].sum(1) / counts[draw].sum(1), [.025, .975])
    return float(totals.sum() / counts.sum()), float(low), float(high)


def main():
    original = ROOT / "scores-quick"
    local = ROOT / "rescore-local"
    comparison = "grid_multi_minus_baseline"
    seeds = read(original / "recording-seed.csv")
    keys = [(r["recording"], r["seed"], r["readout"], r["comparison"]) for r in seeds]
    assert len(keys) == len(set(keys)) == 127 * 3 * 3 * 3
    selected = [r for r in seeds if r["readout"] == "always" and r["comparison"] == comparison]
    assert len(selected) == 381
    assert Counter(r["seed"] for r in selected) == {"0": 127, "1": 127, "2": 127}

    effects = read(original / "effects.csv")
    recomputed = read(local / "effects.csv")
    assert len(effects) == len(recomputed)
    differences = []
    for a, b in zip(effects, recomputed):
        for name in ("readout", "comparison", "scope", "seed", "rooms", "recordings"):
            assert a[name] == b[name]
        for name in ("coverage", "baseline_mae_deg", "method_mae_deg", "baseline_within15",
                     "method_within15", "delta_deg", "ci_low_deg", "ci_high_deg"):
            differences.append(abs(float(a[name]) - float(b[name])))
    assert max(differences) < 1e-6

    recordings = [r for r in read(original / "recordings.csv") if r["comparison"] == comparison]
    for row in recordings:
        row["hit_delta_pp"] = 100 * (float(row["method_within15"]) - float(row["baseline_within15"]))
    summary = []
    for readout in ("always", "threshold", "oracle"):
        chosen = [r for r in recordings if r["readout"] == readout]
        for direction in ("all", "A", "B"):
            group = chosen if direction == "all" else [r for r in chosen if r["direction"] == direction]
            point, low, high = room_interval(group, "hit_delta_pp")
            summary.append(dict(readout=readout, direction=direction, rooms=len({r["room"] for r in group}),
                                recordings=len(group), hit_delta_pp=point, ci_low_pp=low, ci_high_pp=high,
                                mean_baseline_hit_percent=100*np.mean([float(r["baseline_within15"]) for r in group]),
                                mean_method_hit_percent=100*np.mean([float(r["method_within15"]) for r in group]),
                                coverage=sum(float(r["n_paired"]) for r in group)/sum(float(r["n_target"]) for r in group)))
    dest = ROOT / "support-audit"
    dest.mkdir(exist_ok=True)
    with (dest / "hit15-exploratory.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    lists = ROOT / "closeout-evidence/lists"
    def recordings_in_list(name):
        return {Path(s.strip()).stem for s in (lists / name).read_text().splitlines() if s.strip()}
    def rooms(recs):
        return {s.split("_")[1] for s in recs}
    folds = []
    for direction in ("A", "B"):
        train = recordings_in_list(direction + "_train.txt")
        test = recordings_in_list(direction + "_test.txt")
        assert not rooms(train) & rooms(test) and not train & test
        folds.append(dict(direction=direction, train_recordings=len(train), test_recordings=len(test),
                          train_rooms=sorted(rooms(train)), test_rooms=sorted(rooms(test))))
    assert recordings_in_list("official_fast.txt") == recordings_in_list("official_devtest.txt")
    checkpoints = []
    for checkpoint in sorted((ROOT / "evidence/models").glob("*/*/params_*_0020000.pth")):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        steps = {float(v["step"]) for v in state["optimizer_state_dict"]["state"].values() if "step" in v}
        assert steps == {20000.0}
        assert all(torch.isfinite(t).all() for t in state["model_state_dict"].values())
        checkpoints.append(dict(job=checkpoint.parents[1].name, optimizer_steps=20000,
                                all_state_tensors_finite=True, path=str(checkpoint.relative_to(ROOT))))
    assert len(checkpoints) == 6
    report = dict(completed_room_recording_seeds=381, unique_scoring_rows=len(keys),
                  max_abs_difference_from_local_rescoring=max(differences),
                  room_disjoint_folds=folds, official_test_recordings=len(recordings_in_list("official_fast.txt")),
                  checkpoints=checkpoints,
                  interpretation="Hit-rate intervals are exploratory. The original primary endpoint remains MAE.")
    (dest / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
