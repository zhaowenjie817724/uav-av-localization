import numpy as np
import pytest

import confirm_v4 as v4


def test_sequence_stops_at_first_failure():
    effects = v4.decide([dict(point=-2., p=.02), dict(point=-1., p=.2), dict(point=-3., p=.01)])
    assert [e["status"] for e in effects] == ["confirmatory", "confirmatory", "not_reached_in_fixed_sequence"]
    assert [e["confirmed"] for e in effects] == [True, False, False]


def test_a_significant_worsening_is_not_a_confirmation():
    effects = v4.decide([dict(point=2., p=.02), dict(point=-2., p=.02)])
    assert [e["confirmed"] for e in effects] == [False, False]


def test_seeds_are_averaged_and_family_is_unambiguous():
    frame = np.arange(4)
    target = {int(f): (0, 0.0) for f in frame}
    files = {"clean/frame": frame}
    for seed, error in enumerate((10., 20., 30.)):
        files[f"clean/C_s{seed}/baseline"] = np.full(4, np.deg2rad(error))
        files[f"clean/C_s{seed}/stack_multi"] = np.full(4, np.deg2rad(error - 6.))
    count, delta = v4.paired_delta(target, files, "clean", "{M}/stack_multi", "{M}/baseline")
    assert count == 4 and delta == pytest.approx(-6.)
    files["clean/X_s0/baseline"] = files["clean/C_s0/baseline"]
    with pytest.raises(ValueError):
        v4.seeds(files, "{M}/baseline")


def test_only_common_scored_bins_count():
    frame = np.arange(3)
    files = {"clean/frame": frame, "clean/a": np.deg2rad([5., np.nan, 5.]), "clean/b": np.deg2rad([15., 15., np.nan])}
    count, delta = v4.paired_delta({0: (0, 0.), 1: (0, 0.), 2: (0, 0.)}, files, "clean", "a", "b")
    assert count == 1 and delta == pytest.approx(-10.)
    assert v4.paired_delta({}, files, "clean", "a", "b") is None
