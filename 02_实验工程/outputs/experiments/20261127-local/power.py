"""Planning evidence for the one-time test on the seven evaluation rooms. No evaluation data is read.

Question: if the seven new rooms (2 Tokyo, 5 Tampere) behaved like the thirteen rooms already scored, how often
would each pre-specified comparison be confirmed, and how far would each ordering of the fixed-sequence procedure
get? The answer uses the frozen room-level sign-flip test (stats.signflip) on simulated sets of seven rooms:

  bootstrap   rooms drawn with replacement within site from the thirteen scored rooms, with their recordings
  normal      new room means drawn from a normal model (site means, pooled within-site covariance of the room
              means, widened by 1 + 1/rooms of the site), with recording counts drawn within site

The thirteen rooms are exploratory and the half-set models X stand in for the full-set model C, so these are
planning figures, not results. A comparison counts as confirmed when its estimate is an improvement and p <= 0.05;
a step of a sequence is confirmed only if every earlier step was.

Usage: python power.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
sys.path.insert(0, str(EXPERIMENTS / "20261126-confirm"))
import numpy as np
import pandas as pd

import frozen
import stats

V3 = EXPERIMENTS / "20261127-optimize/formal/contrasts-recordings.csv"
V2 = EXPERIMENTS / "20261126-confirm/complete/formal/recordings.csv"
STRONG = EXPERIMENTS / "20261127-strong/formal/contrasts-recordings.csv"
# name: (table, comparison, column, sign of an improvement). X is the half-set proxy of the primary baseline C.
STEPS = {
    "soft_filter-equal_filter": (V3, "weighted_minus_grid_multi", "delta_deg", -1),
    "soft_stack-network": (V3, "X/weighted_minus_X/baseline", "delta_deg", -1),
    "soft_stack-equal_stack": (V3, "X/weighted_minus_X/stack_multi", "delta_deg", -1),
    "soft_filter-top1_filter": (V3, "weighted_minus_grid_top1", "delta_deg", -1),
    "soft_filter-audio_filter": (V3, "weighted_minus_grid_audio", "delta_deg", -1),
    "equal_filter-audio_filter": (V2, "grid_multi_minus_grid_audio", "delta_mae_deg", -1),
    "equal_stack-network": (V2, "stack_multi@X_minus_baseline@X", "delta_mae_deg", -1),
    "equal_filter-network_hit15": (V2, "grid_multi_minus_baseline@X", "delta_hit15_pp", +1),
    "equal_filter-top1_filter": (V2, "grid_multi_minus_grid_top1", "delta_mae_deg", -1),
    "equal_filter-network": (V2, "grid_multi_minus_baseline@X", "delta_mae_deg", -1),
    "equal_stack-strong_network": (STRONG, "S/stack_multi_minus_S/baseline", "delta_deg", -1),
    "soft_stack-strong_network": (STRONG, "S/weighted_minus_S/baseline", "delta_deg", -1),
}
SEQUENCES = {
    "v3_frozen": ["soft_filter-equal_filter", "soft_stack-network", "soft_stack-equal_stack",
                  "soft_filter-top1_filter", "soft_filter-audio_filter"],
    "v2_superseded": ["equal_filter-audio_filter", "equal_stack-network", "equal_filter-network_hit15",
                      "equal_filter-top1_filter", "equal_filter-network"],
    "option_equal_stack_first": ["equal_stack-network", "equal_filter-audio_filter", "equal_filter-top1_filter",
                                 "soft_filter-top1_filter", "soft_filter-equal_filter"],
    "option_soft_stack_first": ["soft_stack-network", "soft_filter-top1_filter", "soft_filter-audio_filter",
                                "soft_stack-equal_stack", "soft_filter-equal_filter"],
}
EVAL_ROOMS = {"sony": 2, "tau": 5}                     # STARSS23 v1.2 README, evaluation split
DRAWS, SEED, ALPHA = 20000, 20261127, 0.05


def room_table():
    """One row per room and comparison: site, recordings, and the mean with improvements negative."""
    site = {row["room"]: row["site"] for row in frozen.index().values()}
    rows = []
    for name, (path, comparison, column, sign) in STEPS.items():
        table = pd.read_csv(path)
        table = table[(table.condition == "clean") & (table.comparison == comparison)]
        if table.recording.nunique() != 127 or table.room.nunique() != 13:
            raise ValueError(f"Incomplete formal table for {name}")
        for room, group in table.groupby("room"):
            rows.append(dict(step=name, room=room, site=site[room], recordings=len(group),
                             mean=-sign * group[column].mean()))
    return pd.DataFrame(rows)


def confirmed(total, count):
    found = stats.signflip(total, count, ALPHA)
    return found["point"] < 0 and found["p"] <= ALPHA


def simulate(rooms, design, rng):
    """DRAWS x steps booleans: the comparison alone would be confirmed in a simulated set of seven rooms."""
    wide = rooms.pivot(index="room", columns="step", values="mean")[list(STEPS)]
    info = rooms.drop_duplicates("room").set_index("room").loc[wide.index]
    by_site = {site: np.flatnonzero(info.site.to_numpy() == site) for site in EVAL_ROOMS}
    means, counts = wide.to_numpy(), info.recordings.to_numpy(dtype=float)
    centre = {site: means[index].mean(axis=0) for site, index in by_site.items()}
    residual = np.concatenate([means[index] - centre[site] for site, index in by_site.items()])
    covariance = residual.T @ residual / (len(means) - len(by_site))
    out = np.zeros((DRAWS, len(STEPS)), dtype=bool)
    for draw in range(DRAWS):
        value, count = [], []
        for site, wanted in EVAL_ROOMS.items():
            picked = rng.choice(by_site[site], size=wanted, replace=True)
            count.append(counts[picked])
            if design == "bootstrap":
                value.append(means[picked])
            else:
                spread = covariance * (1 + 1 / len(by_site[site]))
                value.append(rng.multivariate_normal(centre[site], spread, size=wanted, method="svd"))
        value, count = np.concatenate(value), np.concatenate(count)
        out[draw] = [confirmed(value[:, k] * count, count) for k in range(len(STEPS))]
    return out


def main():
    out = HERE / "power"
    out.mkdir(exist_ok=True)
    rooms = room_table()
    rooms.to_csv(out / "room-effects.csv", index=False)
    observed = []
    for name, group in rooms.groupby("step", sort=False):
        found = stats.signflip((group["mean"] * group.recordings).to_numpy(), group.recordings.to_numpy(dtype=float))
        observed.append(dict(step=name, observed_point=found["point"], observed_p=found["p"],
                             rooms_improved=int((group["mean"] < 0).sum()), rooms=len(group),
                             tokyo_mean=group[group.site == "sony"]["mean"].mean(),
                             tampere_mean=group[group.site == "tau"]["mean"].mean(),
                             room_sd=group["mean"].std(ddof=1)))
    comparisons = pd.DataFrame(observed)
    sequences = []
    for design in ("bootstrap", "normal"):
        passed = simulate(rooms, design, np.random.default_rng(SEED))
        comparisons[f"confirmed_alone_{design}"] = passed.mean(axis=0)
        for label, steps in SEQUENCES.items():
            index = [list(STEPS).index(step) for step in steps]
            reached = np.cumprod(passed[:, index], axis=1)
            for position, step in enumerate(steps):
                sequences.append(dict(sequence=label, design=design, position=position + 1, step=step,
                                      confirmed=reached[:, position].mean()))
            sequences.append(dict(sequence=label, design=design, position=0, step="steps confirmed, mean",
                                  confirmed=reached.sum(axis=1).mean()))
    comparisons.to_csv(out / "comparisons.csv", index=False)
    table = pd.DataFrame(sequences)
    table.to_csv(out / "sequences.csv", index=False)
    pd.set_option("display.width", 220)
    print(comparisons.round(3).to_string(index=False))
    print(table.pivot_table(index=["sequence", "position", "step"], columns="design", values="confirmed",
                            sort=False).round(3).to_string())


if __name__ == "__main__":
    stats.self_check()
    main()
