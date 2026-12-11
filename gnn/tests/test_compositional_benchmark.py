"""Not a Contribution. Compare equivalent audit claims and separate inspection."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functor_gnn.compositional_benchmark import measure_composition


def test_same_record_comparison_preserves_replay_and_reports_all_costs():
    result = measure_composition(samples=1, inspections=2, include_large=False)
    assert len(result["cases"]) == 4
    assert not result["prediction_reuse_authorized"] and not result["numerical_replay_reduction_authorized"]
    assert "NOT a fresh audit" in result["protocol"]["repeated_use"]
    for case in result["cases"]:
        assert case["root_reconstruction_counts"]["full_covered_members"] == case["configurations"]
        assert case["root_reconstruction_counts"]["compositional_covered_members"] == 0
        assert case["root_reconstruction_counts"]["full_representatives"] == case["orbits"]
        assert case["root_reconstruction_counts"]["compositional_representatives"] == case["orbits"]
        assert all(value > 0 for value in case["ns"].values())
        assert all(value > 0 for value in case["memory_bytes"].values())
        assert case["certificate_payload_bytes"] > 0
        assert case["fresh_audit_speedup"] > 0  # No unstable performance threshold.
        assert case["algebraic_member_map_checks"] == case["configurations"]
    assert result["cases"][-1]["representative_derivations_retained"] == 4


@pytest.mark.parametrize("kwargs", [dict(samples=0), dict(samples=True), dict(samples=101),
                                     dict(inspections=0), dict(inspections=True), dict(include_large="yes")])
def test_benchmark_parameter_limits(kwargs):
    with pytest.raises(ValueError):
        measure_composition(**kwargs)
