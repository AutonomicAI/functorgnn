"""Not a Contribution. Cost-accounting regressions, not a speedup assertion."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functor_gnn.registry_benchmark import break_even, measure_registry_costs


def test_break_even_requires_strictly_positive_net_savings():
    assert break_even(100, 30, 10)["minimum_hits_for_positive_savings"] == 6
    assert break_even(100, 10, 10)["minimum_hits_for_positive_savings"] is None
    assert break_even(100, 9, 10)["minimum_hits_for_positive_savings"] is None
    assert break_even(0, 30, 10)["minimum_hits_for_positive_savings"] == 1
    for values in ((-1, 1, 0), (1, float("inf"), 0), (1, 1, float("nan"))):
        with pytest.raises(ValueError):
            break_even(*values)


def test_registry_cost_measurement_separates_offline_and_guarded_runtime():
    result = measure_registry_costs(samples=1, lookup_iterations=2)
    assert result["classes"] == 11
    assert result["known_members_authorized"] == result["representations"] == 44
    assert result["duplicate_representation_opportunities"] == 33
    assert result["unique_admitted_states"] == 42
    assert result["unknown_isomorphic_status"] == "needs_certification"
    offline = result["offline"]
    assert offline["whole_registry_setup_ns"] == (
        offline["certification_total_ns"] + offline["save_ns"]
        + offline["load_reverification_ns"] + offline["activation_ns"])
    assert all(value > 0 for value in result["runtime_ns"].values())
    simulated = result["economics"]["simulated_one_second_evaluation"]
    assert simulated["evaluation_ns"] == 1_000_000_000
    assert offline["protocol_forward_executions_certify_and_reload"] == 44 * 8 + 42 * 4 == 520
    assert simulated["setup_ns"] == offline["whole_registry_setup_ns"] + 520 * 1_000_000_000
    assert simulated["minimum_hits_for_positive_savings"] >= 521


@pytest.mark.parametrize("kwargs", [dict(samples=0), dict(samples=True), dict(lookup_iterations=-1)])
def test_invalid_measurement_parameters_fail(kwargs):
    with pytest.raises(ValueError):
        measure_registry_costs(**kwargs)
