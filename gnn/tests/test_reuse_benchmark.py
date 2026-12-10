"""Not a Contribution. Opportunity accounting, not a speedup benchmark."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functor_gnn.reuse_benchmark import controlled_states, measure_reuse_opportunities


def test_controlled_benchmark_counts_structural_and_verified_opportunities():
    rng = torch.random.get_rng_state().clone()
    result = measure_reuse_opportunities()
    assert torch.equal(rng, torch.random.get_rng_state())
    assert result["representations"] == 44
    assert result["structural_classes"] == 11
    assert result["structural_opportunities"] == 33
    assert result["structural_opportunity_fraction"] == 0.75
    assert result["identical_state_repeats"] + result["reordered_state_opportunities"] == 33
    assert result["authorized_opportunities"] == sum(p["authorized"] for p in result["pairs"])
    assert result["numerical_mismatches"] == sum(not p["pair_bitwise_equal"] for p in result["pairs"])
    assert all(not p["authorized"] or p["pair_bitwise_equal"] for p in result["pairs"])


def test_originals_alone_do_not_manufacture_reuse():
    result = measure_reuse_opportunities(permutations=0)
    assert result["representations"] == result["structural_classes"] == 11
    assert result["structural_opportunities"] == result["authorized_opportunities"] == 0


def test_permutation_generation_is_reproducible_and_validated():
    assert controlled_states(1) == controlled_states(1)
    for invalid in (-1, True, 0.5):
        with pytest.raises(ValueError):
            controlled_states(invalid)
