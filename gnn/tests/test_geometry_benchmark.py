"""Not a Contribution. Compare matching observables, separate setup from lookup."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functor_gnn.geometry_benchmark import measure_geometry, synthetic_state


def test_geometry_benchmark_exercises_actual_transfer_and_rejections():
    result = measure_geometry(sizes=(2, 3), samples=1, lookups=2)
    assert not result["prediction_reuse_authorized"]
    assert not result["numerical_replay_reduction_authorized"]
    assert len(result["cases"]) == 2
    assert result["definitions"]["relation"] == "active-rigid-identity-atom-map-v1"
    for case in result["cases"]:
        assert case["atoms"] == 3*case["carbon_atoms"]+2
        assert case["pairs"] == case["atoms"]*(case["atoms"]-1)//2
        assert case["step_coordinates_exact"] == [True]*3
        assert case["rejected_rounded_cases"] == 2
        assert all(value > 0 for value in case["ns"].values())
        assert case["evidence_bytes"] > 0
        assert case["steady_state_exact_observable_speedup"] > 0  # Never assert timing thresholds.
        assert case["conservative_setup_ns"] > case["ns"]["independent_chain_verification"]
    assert "NOT authorized" in result["protocol"]["float64_comparator"]


@pytest.mark.parametrize("kwargs", [dict(sizes=()), dict(sizes=[2]), dict(sizes=(True,)), dict(sizes=(0,)),
                                     dict(sizes=(171,)), dict(sizes=(2,)*9), dict(samples=0),
                                     dict(samples=True), dict(lookups=-1), dict(lookups=10001)])
def test_geometry_benchmark_parameters_fail_closed(kwargs):
    with pytest.raises(ValueError):
        measure_geometry(**kwargs)


@pytest.mark.parametrize("count", [0, 171, True, 2.5])
def test_synthetic_state_parameters_are_bounded(count):
    with pytest.raises(ValueError):
        synthetic_state(count)
