import pytest
from gpu_queue import concurrency, plan


def test_64gb_machine_never_runs_three_noise_jobs():
    assert concurrency("N", 64) == 2
    assert concurrency("N", 56) == 2
    assert concurrency("C", 56) == 3
    assert sum(row["estimated_training_hours"] for row in plan(56)) == 15


def test_resource_boundaries():
    assert concurrency("N", 29.9) == 0
    assert concurrency("N", 30) == 1
    assert concurrency("N", 74) == 3
    with pytest.raises(ValueError): plan(10)
