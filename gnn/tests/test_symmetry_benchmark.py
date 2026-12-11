"""Not a Contribution. Counting is not representative construction."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functor_gnn.symmetry_benchmark import measure_symmetry, run_strategy
from functor_gnn.chemical_symmetry import chon_problem


def test_benchmark_separates_counting_construction_verification_and_memory():
    result = measure_symmetry(samples=1, include_large=False)
    assert not result["prediction_reuse_authorized"]
    assert not result["numerical_replay_reduction_authorized"]
    assert result["protocol"]["counting_is_not_generation"]
    assert len(result["cases"]) == 4
    for case in result["cases"]:
        assert case["partition_agreement"]
        assert case["polya_orbits"] == case["burnside_orbits"] == case["independently_established_orbit_count"]
        assert not case["chemical_stereoisomers_enumerated"]
        assert all(v > 0 for v in case["ns"].values())
        strategies = case["strategies"]
        assert strategies["linear_exact"]["structures_generated"] == case["configurations"]
        assert strategies["wl_indexed"]["structures_generated"] == case["configurations"]
        assert strategies["symmetry_pruned"]["structures_generated"] == case["polya_orbits"]
        for strategy in strategies.values():
            assert strategy["unique_contract_classes"] == case["polya_orbits"]
            assert strategy["peak_python_traced_bytes"] > 0
            assert strategy["live_discovery_graph_tensor_bytes"] > 0
        assert case["independent_offline_check_counts"]["explicit_graph_witness_checks"] == case["configurations"]
        assert case["evidence_payload_bytes"] > 0
    oriented = next(c for c in result["cases"] if "A4" in c["workload"])
    assert oriented["constitutional_graph_classes"] == 1 and oriented["ideal_oriented_classes"] == 2


@pytest.mark.parametrize("kwargs", [dict(samples=0), dict(samples=True), dict(samples=21), dict(include_large="yes")])
def test_benchmark_inputs_are_bounded(kwargs):
    with pytest.raises(ValueError):
        measure_symmetry(**kwargs)


def test_unknown_strategy_rejected():
    with pytest.raises(ValueError):
        run_strategy(chon_problem(), "fingerprint-is-proof")
