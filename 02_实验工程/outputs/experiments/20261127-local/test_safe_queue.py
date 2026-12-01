import pytest

import safe_queue
from safe_queue import Packer, jobs, report, simulate


def test_all_thirty_jobs_run_once_and_training_precedes_inference():
    timeline, _ = simulate(56, 3)
    assert sorted(row["job"] for row in timeline) == sorted(job["name"] for job in jobs())
    train_end = max(row["end_h"] for row in timeline if ":" not in row["job"])
    assert min(row["start_h"] for row in timeline if ":" in row["job"]) >= train_end


@pytest.mark.parametrize("available", (30, 42, 56, 64, 90))
def test_committed_memory_never_exceeds_budget_minus_headroom(available):
    timeline, _ = simulate(available, 4)
    assert safe_queue.peak(timeline) + safe_queue.HEADROOM_GIB <= available


def test_noise_jobs_are_never_three_at_once_on_a_64gb_machine():
    timeline, _ = simulate(56, 3)
    noise = [row for row in timeline if row["job"].startswith("N_s") and ":" not in row["job"]]
    assert max(sum(r["start_h"] <= row["start_h"] < r["end_h"] for r in noise) for row in noise) == 2


def test_serial_inference_breaks_the_queue_limit_and_parallel_fits():
    assert not report(56, 1)["fits_queue_limit"]
    assert report(56, 2)["fits_queue_limit"] and report(56, 3)["fits_queue_limit"]
    assert report(56, 3)["training_hours"] == 15


def test_first_inference_runs_alone_then_measured_peak_is_used():
    packer = Packer([job for job in jobs() if job["kind"] == "infer"], 56, 3)
    first = packer.admit(56)
    assert first and packer.admit(56) is None
    packer.finish(first, peak_gib=4.0)
    assert packer.infer_gib == 5.0
    assert [packer.admit(56) is not None for _ in range(4)] == [True, True, True, False]


def test_live_memory_can_veto_and_failure_stops_admission():
    packer = Packer(jobs(), 56, 3)
    assert packer.admit(29.9) is not None and packer.running[0]["family"] == "C"   # N does not fit, C does
    assert packer.admit(19.9) is None
    packer.finish(packer.running[0], ok=False)
    assert packer.admit(56) is None and packer.idle


def test_too_small_machine_is_rejected():
    with pytest.raises(ValueError):
        simulate(19, 3)
