"""Not a Contribution. Cost differences cannot become authorization by assertion."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functor_gnn.frame_benchmark import measure_frames


def test_frame_benchmark_preserves_verification_counts_and_reports_unknowns():
    result = measure_frames(samples=1, inspections=2)
    assert result["forward_counts"] == dict(construction=4, independent_full_check=8,
                                            session_activation=8, original_check=8, repeated_inspection=0)
    assert not result["prediction_reuse_authorized"]
    assert not result["numerical_replay_reduction_authorized"]
    assert result["remaining_proof_obligations"]
    assert all(v > 0 for v in result["ns"].values())


@pytest.mark.parametrize("kwargs", [dict(samples=0), dict(inspections=True), dict(inspections=-1)])
def test_measurement_parameters_fail_closed(kwargs):
    with pytest.raises(ValueError):
        measure_frames(**kwargs)
