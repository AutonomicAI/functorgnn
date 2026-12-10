"""Not a Contribution. End-to-end effectivity and honest offline cost accounting."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functor_gnn.result_benchmark import measure_result_store


def test_actual_hit_miss_streams_and_replay_cost_accounting():
    before = torch.random.get_rng_state().clone()
    result = measure_result_store(samples=1, iterations=2, simulated_delay_s=.001)
    assert torch.equal(before, torch.random.get_rng_state())
    assert result["warm_hits"] == result["representations"] == 44
    for key in ("prepared_cold_cache", "delayed_cold_cache"):
        stream = result["streams"][key]
        assert stream["hit"] == 33
        assert stream["miss"] == stream["evaluations"] == stream["fills"] == 11
    assert all(value > 0 for value in result["warm_cost_ns"].values())
    analysis = result["offline_reduction_investigation"]
    assert analysis["current_replay_evaluations"] == 520
    assert analysis["exact_dedup_replay_evaluations"] == 504
    assert analysis["potential_replays_saved_by_exact_dedup"] == 16
    assert analysis["exact_unique_execution_frames"] == 11
    assert analysis["representative_frame_protocol_potential_replays"] == 132
    assert result["economics"]["charging_offline_delays"]["setup_ns"] == (
        result["offline_ns"]["total"] + 520 * result["measured_incremental_delay_ns"])
    # Timing is measured, not asserted to improve; tiny GNN can be cheaper than I/O.


@pytest.mark.parametrize("options", [dict(samples=0), dict(iterations=True),
                                     dict(simulated_delay_s=-1), dict(simulated_delay_s=2)])
def test_invalid_benchmark_inputs(options):
    with pytest.raises(ValueError):
        measure_result_store(**options)
