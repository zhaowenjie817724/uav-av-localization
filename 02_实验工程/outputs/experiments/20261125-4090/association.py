"""A paired, deterministic test of audio-guided visual bearing refinement."""
import argparse
import csv
import gzip
from collections import defaultdict
from itertools import repeat
from pathlib import Path
import sys

import numpy as np


def difference(a, b):
    return (a - b + np.pi) % (2 * np.pi) - np.pi


def refine(audio, candidates):
    distance = np.abs(difference(candidates, audio[:, None]))
    distance = np.where(np.isfinite(distance), distance, np.inf)
    nearest = np.argmin(distance, axis=1)
    row = np.arange(len(audio))
    accept = distance[row, nearest] <= np.deg2rad(30)
    return np.where(accept, candidates[row, nearest], audio), accept


def check_refine():
    audio = np.deg2rad([179., 0., -40., 0., np.nan])
    candidates = np.deg2rad([[-177., 100.], [np.nan, 12.], [40., -9.],
                             [-10., 10.], [0., 1.]])
    out, used = refine(audio, candidates)
    np.testing.assert_allclose(np.rad2deg(out), [-177., 12., -40., -10., np.nan], atol=1e-9)
    np.testing.assert_equal(used, [True, True, False, True, False])
    out, _ = refine(audio, np.full((len(audio), 1), np.nan))
    np.testing.assert_equal(out, audio)


def interval(rows):
    rooms = defaultdict(list)
    for row in rows:
        if np.isfinite(row["delta_deg"]):
            rooms[row["room"]].append(row["delta_deg"])
    if not rooms:
        return np.nan, np.nan, np.nan, 0
    totals = np.array([sum(v) for v in rooms.values()])
    count = np.array([len(v) for v in rooms.values()])
    point = totals.sum() / count.sum()
    if len(rooms) == 1:
        return point, np.nan, np.nan, 1
    draws = np.random.default_rng(2027).integers(len(rooms), size=(2000, len(rooms)))
    low, high = np.quantile(totals[draws].sum(1) / count[draws].sum(1), [0.025, 0.975])
    return point, low, high, len(rooms)


def score(row, observed, baseline, prediction):
    valid = observed & np.isfinite(baseline) & np.isfinite(prediction)
    truth = row["target"][valid]
    ref = np.abs(np.rad2deg(difference(baseline[valid], truth)))
    err = np.abs(np.rad2deg(difference(prediction[valid], truth)))
    return dict(n_target=int(observed.sum()), n_paired=int(valid.sum()),
                reference_mae_deg=float(ref.mean()) if len(ref) else np.nan,
                method_mae_deg=float(err.mean()) if len(err) else np.nan,
                delta_deg=float((err - ref).mean()) if len(err) else np.nan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--config", required=True, choices=["dev", "formal"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    project = args.project.resolve()
    sys.path.insert(0, str(project))
    from scripts.cache import Observations, required_conditions
    from scripts.dataset import audit, make_folds, save_csv
    from scripts.evaluation import _kalman, _settings
    from scripts.experiment import config
    check_refine()
    args.out.mkdir(parents=True, exist_ok=False)
    archives = project / "data/archives"
    cfg = config(project / "configs" / (args.config + ".json"))
    records, _ = audit(archives, project)
    recs = {r["recording"]: r for r in records}
    folds = make_folds(records, cfg)
    loader = Observations(archives, project, recs, cfg)
    opts = _settings(cfg["tracking"])
    gated = _settings(dict(cfg["tracking"], nis_threshold=3.84, restart_after=2, audio_sd_deg=20.0))
    run_rows = []
    with gzip.open(args.out / "trajectories.csv.gz", "wt", newline="", compresslevel=1) as f:
        writer = csv.writer(f)
        writer.writerow(["room", "recording", "condition", "frame", "target", "audio", "top1", "multi",
                         "audio_kf", "top1_kf", "multi_kf", "audio_gated", "multi_gated", "top1_used", "multi_used"])
        for rec, conditions in required_conditions(folds, cfg).items():
            data = loader(rec, conditions)
            for cond, item in data.items():
                audio, cand = item["audio"], item["cand_geom"]
                one, use_one = refine(audio, cand[:, :1])
                multi, use_multi = refine(audio, cand)
                absent = np.full(len(audio), np.nan)
                frame = item["frame"]
                def track(values, settings=opts):
                    return _kalman(frame, values, absent, absent, settings, values)[0]
                akf, okf, mkf = (track(values) for values in (audio, one, multi))
                agate, mgate = (track(values, gated) for values in (audio, multi))
                room = recs[rec]["room"]
                truth = np.isfinite(item["target"])
                strata = {"all": truth, "speech_only": truth & ~item["concurrent_event"],
                          "concurrent": truth & item["concurrent_event"]}
                if cond in ("occlusion", "both"):
                    strata["target_masked"] = truth & item["target_masked"]
                comparisons = (("top1_minus_audio", audio, one), ("multi_minus_audio", audio, multi),
                               ("multi_minus_top1", one, multi), ("top1_kf_minus_audio_kf", akf, okf),
                               ("multi_kf_minus_audio_kf", akf, mkf), ("multi_kf_minus_top1_kf", okf, mkf),
                               ("multi_gated_minus_audio_gated", agate, mgate),
                               ("audio_gated_minus_audio_kf", akf, agate))
                for stratum, mask in strata.items():
                    for name, ref, pred in comparisons:
                        run_rows.append(dict(room=room, recording=rec, condition=cond, stratum=stratum,
                                             comparison=name, feature_key=item["feature_key"],
                                             n_audio=int((mask & np.isfinite(audio)).sum()),
                                             n_top1_used=int((mask & use_one).sum()),
                                             n_multi_used=int((mask & use_multi).sum()),
                                             **score(item, mask, ref, pred)))
                writer.writerows(zip(repeat(room), repeat(rec), repeat(cond), frame, item["target"], audio,
                                     one, multi, akf, okf, mkf, agate, mgate, use_one.astype(int), use_multi.astype(int)))
    if loader.extracted:
        raise RuntimeError("Unplanned extractions during the read-only comparison")
    save_csv(args.out / "recordings.csv", run_rows)
    groups = defaultdict(list)
    for row in run_rows:
        groups[(row["condition"], row["stratum"], row["comparison"])].append(row)
    aggregates = []
    for (cond, stratum, comp), group in sorted(groups.items()):
        delta, low, high, nroom = interval(group)
        supported = [r for r in group if r["n_paired"]]
        aggregates.append(dict(condition=cond, stratum=stratum, comparison=comp, rooms=nroom,
                               recordings=len(supported), target=sum(r["n_target"] for r in group),
                               paired=sum(r["n_paired"] for r in group),
                               reference_mae_deg=np.mean([r["reference_mae_deg"] for r in supported]) if supported else np.nan,
                               method_mae_deg=np.mean([r["method_mae_deg"] for r in supported]) if supported else np.nan,
                               delta_deg=delta, ci_low_deg=low, ci_high_deg=high))
    save_csv(args.out / "effects.csv", aggregates)
    print(f"{args.config}: {len(recs)} indexed, {len({r['recording'] for r in run_rows})} evaluated, {loader.cache_hits} cached conditions")


if __name__ == "__main__":
    main()
