"""Causal circular-grid filtering for anonymous audio/visual directions."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from functools import lru_cache
from itertools import repeat
from pathlib import Path
import sys

import numpy as np

from association import difference, interval, score


ANGLES = np.linspace(-np.pi, np.pi, 120, endpoint=False)
COST = np.abs(difference(ANGLES[:, None], ANGLES))


@lru_cache(maxsize=32)
def transition(delta_frames, reset_rate):
    dt = delta_frames * 0.1
    kernel = np.exp(-0.5 * COST**2 / (np.deg2rad(15)**2 * dt))
    smooth = np.exp(-reset_rate * dt)
    return smooth * kernel / kernel.sum(axis=1, keepdims=True) + (1 - smooth) / len(ANGLES)


def likelihood(bearings, sd, background):
    present = np.isfinite(bearings)
    # Individual candidate kernels have the same total mass.
    angle = np.nan_to_num(bearings, nan=0.)[:, :, None] - ANGLES
    kernels = np.exp((np.cos(angle) - 1) / np.deg2rad(sd)**2)
    kernels /= kernels.mean(axis=2, keepdims=True)
    counts = present.sum(axis=1, keepdims=True)
    pooled = (kernels * present[:, :, None]).sum(axis=1) / np.maximum(1, counts)
    return np.where(counts, background + (1 - background) * pooled, 1.)


def estimate(frame, audio, density, rate):
    out = np.full(len(frame), np.nan)
    p = np.full(len(ANGLES), 1 / len(ANGLES))
    prev = None
    for i in range(len(frame)):
        if prev is None:
            if not np.isfinite(audio[i]):
                continue
            predicted = p
        else:
            predicted = p @ transition(int(frame[i] - frame[i - 1]), rate)
        p = predicted * density[i]
        p /= p.sum()
        risk = COST @ p
        tied = np.flatnonzero(risk <= risk.min() + 1e-12)
        ref = audio[i] if prev is None else prev
        prev = ANGLES[tied[np.argmin(np.abs(difference(ANGLES[tied], ref)))]]
        out[i] = prev
    return out


def self_check():
    audio = np.deg2rad([np.nan, 179., -179., np.nan, 177.])
    x = np.arange(len(audio)) * 2
    obs = likelihood(audio[:, None], 12, 0.2)
    out = estimate(x, audio, obs, 1.0)
    assert np.isnan(out[0]) and np.max(np.abs(np.rad2deg(difference(out[1:], np.pi)))) <= 6
    np.testing.assert_allclose(out[:3], estimate(x[:3], audio[:3], obs[:3], 1.0))
    np.testing.assert_allclose(likelihood(np.full((3, 2), np.nan), 8, .5), 1.)
    np.testing.assert_allclose(transition(2, .2).sum(axis=1), 1.)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--stage", choices=["dev", "formal"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    self_check()
    project = args.project.resolve()
    sys.path.insert(0, str(project))
    from scripts.cache import Observations, required_conditions
    from scripts.dataset import audit, make_folds, save_csv, save_json
    from scripts.evaluation import _kalman, _settings
    from scripts.experiment import config
    cfg = config(project / "configs" / (args.stage + ".json"))
    metadata, _ = audit(project / "data/archives", project)
    recs = {r["recording"]: r for r in metadata}
    loader = Observations(project / "data/archives", project, recs, cfg)
    plan = required_conditions(make_folds(metadata, cfg), cfg)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.stage == "dev":
        tuning = []
        for rec in plan:
            item = loader(rec, ["clean"])["clean"]
            audio = item["audio"]
            for sd in (12, 25):
                densities = likelihood(audio[:, None], sd, .2)
                for rate in (.2, 1.):
                    pred = estimate(item["frame"], audio, densities, rate)
                    paired = np.isfinite(item["target"]) & np.isfinite(pred)
                    mae = np.rad2deg(abs(difference(pred[paired], item["target"][paired]))).mean() if paired.any() else np.nan
                    tuning.append(dict(room=recs[rec]["room"], recording=rec, sd=sd, rate=rate, n=int(paired.sum()), mae_deg=mae))
        save_csv(args.out / "tuning.csv", tuning)
        candidates = defaultdict(list)
        for r in tuning:
            if r["n"]:
                candidates[r["sd"], r["rate"]].append(r["mae_deg"])
        sd, rate = min(candidates, key=lambda k: (np.mean(candidates[k]), *k))
    else:
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        if selection["advanced"] is not True:
            raise ValueError("Development gate did not pass")
        sd, rate = selection["audio_sd_deg"], selection["reset_rate_per_s"]
    rows = []
    gated = _settings({"nis_threshold": 3.84, "restart_after": 2, "audio_sd_deg": 20.})
    with gzip.open(args.out / "trajectories.csv.gz", "wt", newline="", compresslevel=1) as f:
        writer = csv.writer(f)
        writer.writerow(["room","recording","condition","frame","target","audio","audio_gated","grid_audio","grid_top1","grid_multi"])
        for rec, conditions in plan.items():
            for cond, item in loader(rec, conditions).items():
                audio, frame, cand = item["audio"], item["frame"], item["cand_geom"]
                acoust = likelihood(audio[:, None], sd, .2)
                a = estimate(frame, audio, acoust, rate)
                one = estimate(frame, audio, acoust * likelihood(cand[:, :1], 8, .5), rate)
                multi = estimate(frame, audio, acoust * likelihood(cand, 8, .5), rate)
                missing = np.full(len(frame), np.nan)
                gated_audio = _kalman(frame, audio, missing, missing, gated, audio)[0]
                room = recs[rec]["room"]
                writer.writerows(zip(repeat(room),repeat(rec),repeat(cond),frame,item["target"],audio,gated_audio,a,one,multi))
                for label, ref, test in [("multi_minus_grid_audio",a,multi),("multi_minus_gated_audio",gated_audio,multi),
                                         ("multi_minus_top1",one,multi),("grid_audio_minus_gated_audio",gated_audio,a)]:
                    rows.append(dict(room=room,recording=rec,condition=cond,comparison=label,
                                     **score(item, np.isfinite(item["target"]), ref, test)))
    if loader.extracted:
        raise RuntimeError("Missing frozen observation caches")
    save_csv(args.out / "recordings.csv", rows)
    effects = []
    for cond in cfg["conditions"]:
        for label in sorted({r["comparison"] for r in rows}):
            group = [r for r in rows if r["condition"] == cond and r["comparison"] == label and r["n_paired"]]
            point, lo, hi, nroom = interval(group)
            roomvalues = defaultdict(list)
            for r in group:
                roomvalues[r["room"]].append(r["delta_deg"])
            effects.append(dict(condition=cond,comparison=label,rooms=nroom,recordings=len(group),
                                paired=sum(r["n_paired"] for r in group),
                                rooms_improved=sum(float(np.mean(v)) < 0 for v in roomvalues.values()),
                                reference_mae_deg=np.mean([r["reference_mae_deg"] for r in group]),
                                method_mae_deg=np.mean([r["method_mae_deg"] for r in group]),
                                delta_deg=point,ci_low_deg=lo,ci_high_deg=hi))
    save_csv(args.out / "effects.csv", effects)
    target = [r for r in effects if r["condition"]=="clean" and r["comparison"] in ("multi_minus_grid_audio","multi_minus_gated_audio")]
    if args.stage == "dev":
        advanced = all(r["delta_deg"]<0 and r["rooms_improved"]>=2 for r in target)
        save_json(args.out / "selection.json", dict(advanced=bool(advanced),audio_sd_deg=sd,reset_rate_per_s=rate,
                                                    gate_clean=target))
    print(args.stage, sd, rate, [(r["comparison"], r["delta_deg"], r["rooms_improved"]) for r in target])


if __name__ == "__main__":
    main()
