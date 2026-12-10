"""Not a Contribution. Exact canonical ordering and numerical mechanism regressions."""

from dataclasses import replace
import itertools
import platform
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functor_gnn.canonical_execution import canonical_execution_graph
from functor_gnn.chemistry import toy_molecule_dataset
from functor_gnn.equivalence import SearchLimitExceeded
from functor_gnn.model import FunctorGNN
from functor_gnn.projection import get_projection
from functor_gnn.reuse_analysis import diagnose_pair, estimate_runtime_costs, trace_execution
from functor_gnn.reuse_benchmark import controlled_states, measure_reuse_opportunities
from functor_gnn.reuse_validation import deterministic_validation_environment, prepare_execution
from functor_gnn.commit_store import CommitStore


def bits(value):
    return value.contiguous().view(torch.int32)


@pytest.mark.parametrize("graph", toy_molecule_dataset(), ids=lambda g: g["graph_id"])
def test_canonical_tensors_identical_across_atom_permutations(graph):
    x, a, e = graph["x"], graph["adj"], graph["edge_attr"]
    expected = canonical_execution_graph(x, a, e)
    for seed in range(5):
        p = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
        actual = canonical_execution_graph(x[p], a[p][:, p], e[p][:, p])
        for left, right in zip(expected[:3], actual[:3]):
            assert torch.equal(bits(left), bits(right))
        # A canonicalizer may only permute attributes, never edit them.
        order = actual[3]
        assert torch.equal(actual[0], x[p][order])
        assert torch.equal(actual[1], a[p][:, p][order][:, order])
        assert torch.equal(actual[2], e[p][:, p][order][:, order])


def test_canonical_labeling_includes_bond_labels_and_not_feature_norms():
    x = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 1.]])
    adj = torch.ones(4, 4) - torch.eye(4)
    edge = torch.zeros(4, 4, 2)
    for i in range(4):
        for j in range(i + 1, 4):
            edge[i, j, (i + j) % 2] = edge[j, i, (i + j) % 2] = 1
    expected = canonical_execution_graph(x, adj, edge)
    for p in itertools.permutations(range(4)):
        p = list(p)
        result = canonical_execution_graph(x[p], adj[p][:, p], edge[p][:, p])
        assert all(torch.equal(l, r) for l, r in zip(expected[:3], result[:3]))
    changed = edge.clone()
    changed[0, 1] = changed[1, 0] = torch.tensor([1., 0.])
    assert not torch.equal(expected[2], canonical_execution_graph(x, adj, changed)[2])


def test_signed_zero_labels_do_not_create_index_tiebreaks():
    x = torch.tensor([[0.], [-0.]])
    adj = torch.zeros(2, 2)
    edge = torch.zeros(2, 2, 1)
    first = canonical_execution_graph(x, adj, edge)
    second = canonical_execution_graph(x.flip(0), adj, edge)
    assert torch.equal(bits(first[0]), bits(second[0]))


def test_budget_is_fail_closed_and_input_errors_are_not_hidden():
    x, a, e = torch.ones(10, 1), torch.zeros(10, 10), torch.zeros(10, 10, 1)
    with pytest.raises(SearchLimitExceeded):
        canonical_execution_graph(x, a, e)
    for invalid in (0, -1, True, 0.5):
        with pytest.raises(ValueError):
            canonical_execution_graph(x, a, e, max_orders=invalid)
    with pytest.raises(ValueError):
        canonical_execution_graph(x[:1], a[:1, :1], None)


@pytest.mark.parametrize("source,target,mechanism", [
    (8, 9, "pool"), (24, 25, "layer0.affine"), (24, 27, "layer0.affine"),
])
def test_historical_failed_pairs_now_have_identical_canonical_traces(source, target, mechanism):
    with deterministic_validation_environment(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        model = FunctorGNN(in_dim=13).eval()
        states = controlled_states()
        result = diagnose_pair(model, states[source], states[target], get_projection("assay_charge"))
        assert result["canonical_all_trace_stages_bitwise_equal"]
        for name in ("features", "normalized_adj", "edge_attr", "message_matrix"):
            assert result["aligned_stages"][name]["differing_float32_words"] == 0
        assert result["affine_after_restoring_row_order"]["differing_float32_words"] == 0
        # Local vendor-kernel effects are not portable numerical golden values.
        # When reproducing a historical failure, assert the isolated mechanism.
        recorded_backend = (platform.machine() == "arm64" and torch.__version__ == "2.9.1"
                            and "BLAS_INFO=accelerate" in torch.__config__.show())
        if result["first_aligned_difference"] is not None and recorded_backend:
            assert result["aligned_stages"]["layer0.aggregate"]["differing_float32_words"] == 0
            assert result["first_aligned_difference"] == mechanism
            assert result["fixed_hidden_pool_order_effect"]["differing_float32_words"] > 0
        if mechanism == "pool" and result["first_aligned_difference"] == "pool":
            assert result["pool_after_restoring_right_hidden_order"]["differing_float32_words"] == 0


def test_mean_pool_nonassociativity_is_not_a_stochastic_failure():
    # Exact same scalar multiset, different reduction order. No tolerance.
    a = torch.tensor([[1e20], [-1e20], [1.], [1.]])
    b = a[[0, 2, 1, 3]]
    with deterministic_validation_environment():
        assert not torch.equal(bits(a.mean(0)), bits(b.mean(0)))
        assert torch.equal(bits(b.mean(0)), bits(b.mean(0)))


def test_canonical_benchmark_authorizes_every_controlled_equivalent_pair():
    result = measure_reuse_opportunities(execution_order="canonical")
    assert result["structural_opportunities"] == result["authorized_opportunities"] == 33
    assert result["numerical_mismatches"] == 0


def test_runtime_estimate_accounting_without_claiming_a_cache(tmp_path):
    with deterministic_validation_environment(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        model = FunctorGNN(in_dim=13).eval()
        states = controlled_states()
        result = estimate_runtime_costs(model, states[24], states[25], get_projection("assay_charge"),
                                        CommitStore(tmp_path / "commits"), samples=1)
    costs = result["ns"]
    assert all(value > 0 for value in costs.values())
    assert costs["build_plus_authorization"] == costs["artifact_build"] + costs["independent_authorization"]
    assert result["hypothetical_prevalidated_prepared_hits_to_amortize_setup"] >= 1


def test_cpu_affine_row_position_effect_is_repeatable_not_attribute_loss():
    with deterministic_validation_environment(), torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(123)
        model = FunctorGNN(in_dim=13).eval()
        stages, _ = trace_execution(model, controlled_states()[24], get_projection("assay_charge"))
        repeated = stages["layer0.aggregate"][5:6].repeat(9, 1)
        assert torch.equal(bits(repeated[0]), bits(repeated[8]))
        first = model.layers[0].linear(repeated)
        second = model.layers[0].linear(repeated)
        assert torch.equal(bits(first), bits(second))
        if torch.equal(bits(first[0]), bits(first[8])):
            pytest.skip("This CPU backend does not exhibit the recorded row-position effect.")
        assert not torch.equal(bits(first[0]), bits(first[8]))


def test_benchmark_rejects_unknown_execution_order_even_without_duplicates():
    with pytest.raises(ValueError, match="Unsupported"):
        measure_reuse_opportunities(0, execution_order="invalid")


def test_message_dot_accumulation_can_break_an_internal_graph_automorphism():
    with deterministic_validation_environment(), torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(123)
        model = FunctorGNN(in_dim=13).eval()
        stages, _ = trace_execution(model, controlled_states()[8], get_projection("assay_charge"))
        p = [1, 0, 3, 2]  # Simultaneously exchange both carbons and their hydrogens.
        matrix, x = stages["message_matrix"], stages["features"]
        assert torch.equal(bits(matrix), bits(matrix[p][:, p]))
        assert torch.equal(bits(x), bits(x[p]))
        first = matrix @ x
        assert torch.equal(bits(first), bits(matrix @ x))
        if torch.equal(bits(first[0]), bits(first[1])):
            pytest.skip("This backend does not exhibit the recorded float32 dot-product asymmetry.")
        assert not torch.equal(bits(first[0]), bits(first[1]))
