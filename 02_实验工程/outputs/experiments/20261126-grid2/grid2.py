"""Activity-weighted candidates and fixed-lag smoothing on the frozen circular grid filter."""
import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from itertools import repeat
from pathlib import Path

import numpy as np

GAMMAS = (0, 1, 2)
LAGS = {"causal": 0, "lag06": 6, "full": None}          # label frames of 0.1 s


def weighted(bearings, strength, gamma, sd=8, background=.5):
    from grid import ANGLES
    present = np.isfinite(bearings)
    angle = np.nan_to_num(bearings, nan=0.)[:, :, None] - ANGLES
    kernels = np.exp((np.cos(angle) - 1) / np.deg2rad(sd)**2)
    kernels /= kernels.mean(axis=2, keepdims=True)
    weight = np.where(present, np.maximum(np.nan_to_num(strength, nan=0.), 1e-6)**gamma, 0.)
    total = weight.sum(axis=1, keepdims=True)
    pooled = (kernels * weight[:, :, None]).sum(axis=1) / np.maximum(total, 1e-300)
    return np.where(total > 0, background + (1 - background) * pooled, 1.)


def smooth(frame, audio, density, rate, lag):
    """Posterior-risk estimate at each step from observations up to `lag` label frames ahead."""
    from grid import ANGLES, COST, difference, transition
    n = len(frame)
    out = np.full(n, np.nan)
    finite = np.flatnonzero(np.isfinite(audio))
    if not len(finite):
        return out
    start = int(finite[0])
    step = [None] * n
    forward = np.empty((n, len(ANGLES)))
    p = np.full(len(ANGLES), 1 / len(ANGLES))
    for i in range(start, n):
        if i > start:
            step[i] = transition(int(frame[i] - frame[i - 1]), rate)
            p = p @ step[i]
        p = p * density[i]
        p /= p.sum()
        forward[i] = p
    backward = np.ones((n, len(ANGLES)))
    if lag is None:
        for i in range(n - 2, start - 1, -1):
            b = step[i + 1] @ (density[i + 1] * backward[i + 1])
            backward[i] = b / b.sum()
    elif lag:
        for i in range(start, n):
            end = i
            while end + 1 < n and frame[end + 1] - frame[i] <= lag:
                end += 1
            b = np.ones(len(ANGLES))
            for j in range(end, i, -1):
                b = step[j] @ (density[j] * b)
                b /= b.sum()
            backward[i] = b
    prev = None
    for i in range(start, n):
        p = forward[i] * backward[i]
        risk = COST @ (p / p.sum())
        tied = np.flatnonzero(risk <= risk.min() + 1e-12)
        ref = audio[i] if prev is None else prev
        prev = ANGLES[tied[np.argmin(np.abs(difference(ANGLES[tied], ref)))]]
        out[i] = prev
    return out


def self_check():
    from grid import estimate, likelihood
    rng = np.random.default_rng(0)
    frame = np.cumsum(rng.choice([2, 2, 2, 4], size=60))
    audio = rng.uniform(-np.pi, np.pi, 60)
    audio[[0, 7, 8]] = np.nan
    cand = rng.uniform(-np.pi, np.pi, (60, 4))
    cand[rng.random((60, 4)) < .4] = np.nan
    strength = rng.uniform(.03, .4, (60, 4))
    np.testing.assert_allclose(weighted(cand, strength, 0), likelihood(cand, 8, .5))
    density = likelihood(audio[:, None], 12, .2) * weighted(cand, strength, 1)
    np.testing.assert_array_equal(smooth(frame, audio, density, .2, 0), estimate(frame, audio, density, .2))
    # A lag longer than the recording is full smoothing.
    np.testing.assert_array_equal(smooth(frame, audio, density, .2, 10**6), smooth(frame, audio, density, .2, None))
    # One confident later observation must pull a flat earlier step towards it only when lag allows.
    flat = np.ones((3, 120))
    flat[2] = likelihood(np.array([[1.0]]), 8, 0.)[0]
    f, a = np.array([0, 2, 4]), np.array([-2., np.nan, np.nan])
    assert abs(smooth(f, a, flat, .2, None)[1] - 1.0) < .2 and abs(smooth(f, a, flat, .2, 0)[1] - 1.0) > 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="run directory holding grid.py and project/")
    parser.add_argument("--stage", choices=["dev", "formal"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    base = args.base.resolve()
    project = base / "project"
    sys.path[:0] = [str(base), str(project)]
    from association import interval, score
    from grid import likelihood
    from scripts.cache import Observations, required_conditions
    from scripts.dataset import audit, make_folds, save_csv, save_json
    from scripts.experiment import config
    self_check()
    frozen = json.loads((base / "grid-dev/selection.json").read_text(encoding="utf-8"))
    sd, rate = frozen["audio_sd_deg"], frozen["reset_rate_per_s"]
    cfg = config(project / "configs" / (args.stage + ".json"))
    metadata, _ = audit(project / "data/archives", project)
    recs = {r["recording"]: r for r in metadata}
    loader = Observations(project / "data/archives", project, recs, cfg)
    plan = required_conditions(make_folds(metadata, cfg), cfg)
    args.out.mkdir(parents=True, exist_ok=False)

    def mae(item, pred):
        from grid import difference
        ok = np.isfinite(item["target"]) & np.isfinite(pred)
        return (float(np.rad2deg(np.abs(difference(pred[ok], item["target"][ok]))).mean()) if ok.any() else np.nan,
                int(ok.sum()))

    if args.stage == "dev":
        tuning = []
        for rec in plan:
            item = loader(rec, ["clean"])["clean"]
            acoust = likelihood(item["audio"][:, None], sd, .2)
            for gamma in GAMMAS:
                vision = weighted(item["cand_geom"], item["cand_association"], gamma)
                for label, lag in LAGS.items():
                    value, n = mae(item, smooth(item["frame"], item["audio"], acoust * vision, rate, lag))
                    tuning.append(dict(room=recs[rec]["room"], recording=rec, gamma=gamma, lag=label, n=n, mae_deg=value))
        save_csv(args.out / "tuning.csv", tuning)
        causal = {g: {r["recording"]: r for r in tuning if r["gamma"] == g and r["lag"] == "causal" and r["n"]}
                  for g in GAMMAS}
        mean = {g: float(np.mean([r["mae_deg"] for r in causal[g].values()])) for g in GAMMAS}
        best = min(GAMMAS, key=lambda g: (mean[g], g))
        rooms = defaultdict(list)
        for rec, r in causal[best].items():
            rooms[r["room"]].append(r["mae_deg"] - causal[0][rec]["mae_deg"])
        improved = sum(float(np.mean(v)) < 0 for v in rooms.values())
        adopted = best if best != 0 and mean[best] < mean[0] and improved >= 2 else 0
        save_json(args.out / "selection.json", dict(gamma=adopted, best_by_mean=best, rooms_improved=improved,
                                                    causal_mae_by_gamma=mean, audio_sd_deg=sd, reset_rate_per_s=rate))
        print("dev", mean, "best", best, "rooms improved", improved, "adopted", adopted)
        if loader.extracted:
            raise RuntimeError("Missing frozen observation caches")
        return

    gamma = json.loads(args.selection.read_text(encoding="utf-8"))["gamma"]
    columns = ["grid_audio", "grid_multi"] + [f"{kind}_{label}" for label in LAGS for kind in ("audio", "v2")]
    pairs = [(f"v2_{label}", ref) for label in LAGS for ref in ("grid_multi", "grid_audio", f"audio_{label}")]
    rows = []
    with gzip.open(args.out / "trajectories.csv.gz", "wt", newline="", compresslevel=1) as f:
        writer = csv.writer(f)
        writer.writerow(["room", "recording", "condition", "frame", "target", *columns])
        for rec, conditions in plan.items():
            for cond, item in loader(rec, conditions).items():
                frame, audio, cand = item["frame"], item["audio"], item["cand_geom"]
                acoust = likelihood(audio[:, None], sd, .2)
                both = acoust * weighted(cand, item["cand_association"], gamma)
                track = {"grid_audio": smooth(frame, audio, acoust, rate, 0),
                         "grid_multi": smooth(frame, audio, acoust * likelihood(cand, 8, .5), rate, 0)}
                for label, lag in LAGS.items():
                    track[f"audio_{label}"] = smooth(frame, audio, acoust, rate, lag)
                    track[f"v2_{label}"] = smooth(frame, audio, both, rate, lag)
                room = recs[rec]["room"]
                writer.writerows(zip(repeat(room), repeat(rec), repeat(cond), frame, item["target"],
                                     *(track[c] for c in columns)))
                for test, ref in pairs:
                    rows.append(dict(room=room, recording=rec, condition=cond, comparison=f"{test}_minus_{ref}",
                                     **score(item, np.isfinite(item["target"]), track[ref], track[test])))
    if loader.extracted:
        raise RuntimeError("Missing frozen observation caches")
    save_csv(args.out / "recordings.csv", rows)
    effects = []
    for cond in cfg["conditions"]:
        for test, ref in pairs:
            label = f"{test}_minus_{ref}"
            group = [r for r in rows if r["condition"] == cond and r["comparison"] == label and r["n_paired"]]
            point, lo, hi, nroom = interval(group)
            by_room = defaultdict(list)
            for r in group:
                by_room[r["room"]].append(r["delta_deg"])
            effects.append(dict(condition=cond, comparison=label, gamma=gamma, rooms=nroom, recordings=len(group),
                                paired=sum(r["n_paired"] for r in group),
                                rooms_improved=sum(float(np.mean(v)) < 0 for v in by_room.values()),
                                recordings_improved=sum(r["delta_deg"] < 0 for r in group),
                                reference_mae_deg=np.mean([r["reference_mae_deg"] for r in group]),
                                method_mae_deg=np.mean([r["method_mae_deg"] for r in group]),
                                delta_deg=point, ci_low_deg=lo, ci_high_deg=hi))
    save_csv(args.out / "effects.csv", effects)
    for e in effects:
        if e["condition"] == "clean":
            print("{comparison:34s} ref={reference_mae_deg:6.2f} new={method_mae_deg:6.2f} delta={delta_deg:+6.2f} "
                  "[{ci_low_deg:+.2f}, {ci_high_deg:+.2f}] rooms={rooms_improved}/{rooms}".format(**e))


if __name__ == "__main__":
    main()
