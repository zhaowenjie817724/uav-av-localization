"""Room-level inference for paired recording-level differences.

The point estimate is the recording-equal mean. Rooms are the exchangeable units: under the
null the two compared methods can be swapped within a room, which flips the sign of that
room's total. The test enumerates every sign pattern, and the interval is the set of constant
shifts the same test does not reject.
"""
from collections import defaultdict

import numpy as np

MAX_ROOMS = 22


def clusters(rows, value):
    """Room totals and recording counts of one recording-level column.

    Rooms keep their order of first appearance and totals use the built-in sum, so that the
    bootstrap below reproduces the earlier protocols' intervals digit for digit.
    """
    values = defaultdict(list)
    for row in rows:
        if np.isfinite(row[value]):
            values[row["room"]].append(row[value])
    rooms = list(values)
    return (np.array([sum(values[r]) for r in rooms], dtype=float),
            np.array([len(values[r]) for r in rooms], dtype=float), rooms)


def subset_sums(values):
    """Sums over every subset; bit r of the index says whether element r is included."""
    out = np.zeros(1)
    for value in values:
        out = np.concatenate([out, out + value])
    return out


def signflip(total, count, alpha=0.05):
    """Exact two-sided sign-flip test of a zero mean, with the interval that inverts it.

    Flipping the rooms in a set F leaves the sum no larger than observed iff the total over F
    is non-negative. For a hypothesised shift d the same holds with total - d * count, i.e. iff
    the recording-equal mean over F is at least d. The interval limits are therefore order
    statistics of the means over all non-empty sets of rooms.
    """
    total, count = np.asarray(total, dtype=float), np.asarray(count, dtype=float)
    rooms = len(total)
    result = dict(rooms=rooms, point=total.sum() / count.sum() if rooms else np.nan,
                  p=np.nan, low=np.nan, high=np.nan, min_p=np.nan)
    if rooms < 2:
        return result
    if rooms > MAX_ROOMS:
        raise ValueError(f"Exact enumeration is limited to {MAX_ROOMS} rooms")
    sums, sizes = subset_sums(total)[1:], subset_sums(count)[1:]
    patterns = 2 ** rooms
    tie = 1e-12 * np.abs(total).sum()
    not_larger = 1 + np.count_nonzero(sums >= -tie)      # sign patterns with a sum <= observed
    not_smaller = 1 + np.count_nonzero(sums <= tie)
    result["p"] = min(1.0, 2 * min(not_larger, not_smaller) / patterns)
    result["min_p"] = 2 / patterns
    reject = int(np.floor(alpha / 2 * patterns + 1e-9))  # a one-sided count this small rejects
    if reject >= 1:
        means = np.sort(sums / sizes)
        result["low"], result["high"] = means[reject - 1], means[-reject]
    else:
        result["low"], result["high"] = -np.inf, np.inf
    return result


def bootstrap(total, count, draws=2000, seed=2027):
    """Percentile interval from resampling rooms, as in the earlier protocols (descriptive)."""
    total, count = np.asarray(total, dtype=float), np.asarray(count, dtype=float)
    if len(total) < 2:
        return np.nan, np.nan
    pick = np.random.default_rng(seed).integers(len(total), size=(draws, len(total)))
    return tuple(np.quantile(total[pick].sum(1) / count[pick].sum(1), [0.025, 0.975]))


def summary(rows, value, alpha=0.05):
    """Point estimate, exact test, inverted interval and bootstrap interval of one column."""
    total, count, rooms = clusters(rows, value)
    out = signflip(total, count, alpha)
    out["boot_low"], out["boot_high"] = bootstrap(total, count)
    out["recordings"] = int(count.sum())
    out["rooms_negative"] = int(np.count_nonzero(total < 0))
    out["rooms_positive"] = int(np.count_nonzero(total > 0))
    return out


def self_check():
    rng = np.random.default_rng(1)
    for rooms in (2, 5, 6, 7, 9, 13):
        for _ in range(40):
            count = rng.integers(1, 9, rooms).astype(float)
            total = rng.normal(rng.normal(0, 2), 1.5, rooms) * count
            got = signflip(total, count)
            signs = np.array([[1 if (k >> r) & 1 else -1 for r in range(rooms)] for k in range(2 ** rooms)])
            flipped = signs @ total
            brute = np.mean(np.abs(flipped) >= abs(total.sum()) - 1e-9)
            assert abs(got["p"] - brute) < 1e-12, (rooms, got["p"], brute)
            assert got["low"] <= got["point"] <= got["high"]
            # The interval excludes zero exactly when the test rejects.
            assert (got["p"] <= 0.05) == (not got["low"] <= 0 <= got["high"]), (rooms, got)
            # Shifting every recording by d moves the estimate and the limits by d.
            moved = signflip(total + 3.5 * count, count)
            np.testing.assert_allclose([moved["point"], moved["low"], moved["high"]],
                                       np.array([got["point"], got["low"], got["high"]]) + 3.5)
            # A limit sits on the edge of rejection: just inside is kept, just outside is rejected.
            if np.isfinite(got["high"]):
                assert signflip(total - (got["high"] - 1e-7) * count, count)["p"] > 0.05
                assert signflip(total - (got["high"] + 1e-7) * count, count)["p"] <= 0.05
                assert signflip(total - (got["low"] + 1e-7) * count, count)["p"] > 0.05
                assert signflip(total - (got["low"] - 1e-7) * count, count)["p"] <= 0.05
    assert signflip(-np.arange(1., 8), np.ones(7))["p"] == 2 / 128
    assert signflip(np.array([1., -2, -3, -4, -5, -6, -7]), np.ones(7))["p"] == 4 / 128
    assert signflip(np.array([-1., 2, -3, -4, -5, -6, -7]), np.ones(7))["p"] == 6 / 128
    assert signflip(np.array([-1., -2, 3, -4, -5, -6, -7]), np.ones(7))["p"] > 0.05
    assert not np.isfinite(signflip(-np.arange(1., 6), np.ones(5))["high"])
    rows = [dict(room=f"room{r}", x=float(v)) for r, v in zip([1, 1, 2, 3, 3, 3], [1, 2, 3, 4, 5, np.nan])]
    total, count, rooms = clusters(rows, "x")
    assert rooms == ["room1", "room2", "room3"] and list(total) == [3, 3, 9] and list(count) == [2, 1, 2]


if __name__ == "__main__":
    self_check()
    print("stats self-check passed")
