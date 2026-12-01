import numpy as np

import equal_coverage as ec


def first_dev():
    rec = next(iter(ec.frozen.recordings("dev")))
    return ec.frozen.cached("dev", rec)


def test_point_is_the_frozen_equal_weight_filter_and_radii_are_ordered():
    for condition, data in first_dev().items():
        frame, point, radius = ec.arcs(data)
        np.testing.assert_array_equal(point, ec.methods.frozen_filters(frame, data["audio"], data["cand_geom"])["grid_multi"])
        seen = np.isfinite(point)
        assert seen.any() and np.isfinite(radius[seen]).all() and np.isnan(radius[~seen]).all()
        assert (np.diff(radius[seen], axis=1) >= 0).all()                       # a higher level never has a smaller arc
        assert radius[seen].min() >= np.pi / 120 - 1e-12 and radius[seen].max() <= np.pi + 1e-12


def test_without_candidates_it_is_the_acoustic_only_filter():
    data = dict(first_dev()["clean"])
    data["cand_geom"] = np.full_like(data["cand_geom"], np.nan)
    frame, point, _ = ec.arcs(data)
    np.testing.assert_array_equal(point, ec.methods.frozen_filters(frame, data["audio"], data["cand_geom"])["grid_audio"])
