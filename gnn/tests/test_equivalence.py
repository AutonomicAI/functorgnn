"""Not a Contribution. Exact relation, evidence, and legacy compatibility tests."""

import copy
import itertools
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functor_gnn.canonicalize import canonicalize_graph, canonicalize_edge_attr, normalize_adj
from functor_gnn.chemistry import build_molecule_graph, toy_molecule_dataset
from functor_gnn.equivalence import (
    EquivalenceContext, EquivalenceEvidence, EquivalenceRule,
    RestrictedStructuralEquivalence, SearchLimitExceeded,
    find_labeled_graph_isomorphism,
)

CONTEXT = EquivalenceContext(task="toxicity", projection_id="assay",
                             projection_digest="definition-v1", model_commit="commit-a",
                             seed=42, conditions=(("solvent", "water"),))
RULE = RestrictedStructuralEquivalence()


def molecule(atoms, bonds):
    return build_molecule_graph("fixture", atoms, bonds, 0)


def reorder(graph, order):
    """Rebuild metadata and tensors in the new explicit atom order."""
    inverse = {old: new for new, old in enumerate(order)}
    return molecule([graph["atoms"][i] for i in order],
                    [(inverse[i], inverse[j], b) for i, j, b in graph["bonds"]])


def assert_witness(left, right, mapping):
    assert sorted(mapping) == list(range(len(left["x"])))
    p = torch.tensor(mapping)
    assert torch.equal(left["x"], right["x"][p])
    assert torch.equal(left["adj"], right["adj"][p][:, p])
    if "edge_attr" in left:
        assert torch.equal(left["edge_attr"], right["edge_attr"][p][:, p])


@pytest.mark.parametrize("graph", toy_molecule_dataset(), ids=lambda g: g["graph_id"])
def test_atom_reordering_and_evidence(graph):
    for seed in range(5):
        order = torch.randperm(graph["n"], generator=torch.Generator().manual_seed(seed)).tolist()
        other = reorder(graph, order)
        evidence = RULE.evaluate(graph, other, context=CONTEXT)
        assert evidence.status == "equivalent"
        assert_witness(graph, other, evidence.atom_mapping)
        assert evidence.context == CONTEXT
        assert not evidence.prediction_reuse_authorized
        assert json.loads(json.dumps(evidence.to_dict())) == evidence.to_dict()


def test_legacy_ordering_is_not_a_canonical_labeling():
    # Same degrees and feature norms, but O and N occupy tied endpoints.
    graph = molecule(["O", "C", "N"], [(0, 1, "single"), (1, 2, "single")])
    other = reorder(graph, [2, 1, 0])
    x1, _, _ = canonicalize_graph(graph["x"], graph["adj"])
    x2, _, _ = canonicalize_graph(other["x"], other["adj"])
    assert not torch.equal(x1, x2)
    assert_witness(graph, other, find_labeled_graph_isomorphism(graph, other))


def test_same_degree_sequence_and_labels_do_not_prove_isomorphism():
    cycle = molecule(["C"] * 6, [(i, (i + 1) % 6, "single") for i in range(6)])
    triangles = molecule(["C"] * 6, [(i, j, "single") for i, j in
                         [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]])
    assert torch.equal(cycle["x"], triangles["x"])
    assert find_labeled_graph_isomorphism(cycle, triangles) is None
    assert RULE.evaluate(cycle, triangles, context=CONTEXT).status == "not_equivalent"


@pytest.mark.parametrize("atoms,bond", [
    (["N", "C"], "single"),
    ([{"symbol": "C", "formal_charge": 1}, "C"], "single"),
    ([{"symbol": "C", "aromatic": True}, "C"], "single"),
    (["C", "C"], "double"),
    (["C", "C"], "triple"),
    (["C", "C"], "aromatic"),
])
def test_atom_and_bond_attributes_are_preserved(atoms, bond):
    left = molecule(["C", "C"], [(0, 1, "single")])
    right = molecule(atoms, [(0, 1, bond)])
    assert RULE.evaluate(left, right, context=CONTEXT).status == "not_equivalent"


def test_bond_label_placement_not_just_bond_histogram():
    # O-C-C-N: same single/double counts but different labeled endpoints.
    left = molecule(["O", "C", "C", "N"],
                    [(0, 1, "double"), (1, 2, "single"), (2, 3, "single")])
    right = molecule(["O", "C", "C", "N"],
                     [(0, 1, "single"), (1, 2, "single"), (2, 3, "double")])
    assert find_labeled_graph_isomorphism(left, right) is None


@pytest.mark.parametrize("key,value", [
    ("stereo", "R"), ("chirality", "S"), ("isotope", 13), ("chiral_tag", "CW"),
])
def test_unsupported_atom_distinctions_fail_closed(key, value):
    with pytest.raises(ValueError, match="Unsupported atom attributes"):
        molecule([{"symbol": "C", key: value}], [])
    graph = molecule(["C"], [])
    other = copy.deepcopy(graph)
    other["atoms"][0][key] = value
    evidence = RULE.evaluate(graph, other, context=CONTEXT)
    assert evidence.status == "unsupported"
    assert evidence.atom_mapping is None
    assert not evidence.prediction_reuse_authorized


@pytest.mark.parametrize("location", ["top", "bond", "tensor_only", "inconsistent"])
def test_unencoded_or_inconsistent_chemistry_is_unsupported(location):
    graph = molecule(["C", "C"], [(0, 1, "double")])
    other = copy.deepcopy(graph)
    if location == "top":
        other["stereochemistry"] = "E"
    elif location == "bond":
        other["bonds"] = [(0, 1, "double", "Z")]
    elif location == "tensor_only":
        del other["atoms"]
        del other["bonds"]
    else:
        other["x"][0, 0] = 0
    assert RULE.evaluate(graph, other, context=CONTEXT).status == "unsupported"


def test_search_budget_is_unknown_not_a_negative_result():
    graph = molecule(["C"] * 6, [(i, (i + 1) % 6, "single") for i in range(6)])
    with pytest.raises(SearchLimitExceeded):
        find_labeled_graph_isomorphism(graph, graph, max_states=1)
    evidence = RestrictedStructuralEquivalence(max_states=1).evaluate(graph, graph, context=CONTEXT)
    assert evidence.status == "undetermined"
    assert evidence.left_digest and evidence.right_digest
    assert evidence.atom_mapping is None
    with pytest.raises(ValueError, match="positive"):
        find_labeled_graph_isomorphism(graph, graph, max_states=0)


def test_evidence_binds_ordered_inputs_rule_and_context_not_cache_permission():
    left = molecule(["C", "O"], [(0, 1, "single")])
    right = reorder(left, [1, 0])
    evidence = RULE.evaluate(left, right, context=CONTEXT)
    assert evidence.left_digest != evidence.right_digest  # NOT canonical keys
    assert evidence == RULE.evaluate(left, right, context=CONTEXT)
    changed_context = EquivalenceContext(task="solubility", model_commit="commit-b")
    changed = RULE.evaluate(left, right, context=changed_context)
    assert changed.context != evidence.context
    assert changed.status == evidence.status == "equivalent"
    assert not changed.prediction_reuse_authorized
    right["label"], right["graph_id"] = 1, "different-record"
    assert RULE.evaluate(left, right, context=CONTEXT) == evidence
    mutated = molecule(["C", "O"], [(0, 1, "double")])
    assert RULE.evaluate(left, mutated, context=CONTEXT).right_digest != evidence.right_digest


def test_context_rule_extension_point():
    class UnvalidatedEndpointRule:
        rule_id = "example-context-rule"
        rule_version = "1"

        def evaluate(self, left, right, *, context):
            return EquivalenceEvidence(
                self.rule_id, self.rule_version, "behavior:unvalidated",
                "undetermined", context, "Endpoint validation not available.")

    rule: EquivalenceRule = UnvalidatedEndpointRule()
    assert rule.evaluate({}, {}, context=CONTEXT).status == "undetermined"


@pytest.mark.parametrize("mutation", [
    lambda g: g.update(adj=torch.ones(3, 2)),
    lambda g: g["adj"].__setitem__((0, 0), 1),
    lambda g: g["adj"].__setitem__((0, 1), 0),
    lambda g: g["adj"].__setitem__((0, 1), 0.5),
    lambda g: g["x"].__setitem__((0, 0), float("nan")),
    lambda g: g.update(edge_attr=torch.zeros(2, 2)),
    lambda g: g["edge_attr"].__setitem__((0, 0, 0), 1),
    lambda g: g["edge_attr"].__setitem__((0, 1, 0), 0),
])
def test_invalid_tensor_graphs_are_not_compared(mutation):
    graph = molecule(["C", "O"], [(0, 1, "single")])
    other = copy.deepcopy(graph)
    mutation(other)
    with pytest.raises(ValueError):
        find_labeled_graph_isomorphism(graph, other)
    assert RULE.evaluate(graph, other, context=CONTEXT).status == "unsupported"


def test_tensor_only_relation_scope_and_missing_edge_labels():
    graph = molecule(["C"], [])
    other = copy.deepcopy(graph)
    del other["edge_attr"]
    assert find_labeled_graph_isomorphism(graph, other) is None
    other = copy.deepcopy(graph)
    other["edge_attr"] = torch.zeros(1, 1, 2)
    assert find_labeled_graph_isomorphism(graph, other) is None
    assert RULE.evaluate(other, other, context=CONTEXT).status == "unsupported"


@pytest.mark.parametrize("atoms,bonds", [
    ([{"symbol": "C", "formal_charge": 0.5}], []),
    ([{"symbol": "C", "formal_charge": True}], []),
    ([{"symbol": "C", "aromatic": "false"}], []),
    (["C", "C"], [(0.5, 1, "single")]),
])
def test_lossy_chemistry_input_coercion_is_rejected(atoms, bonds):
    with pytest.raises(ValueError):
        molecule(atoms, bonds)


def test_exact_search_agrees_with_brute_force_on_small_graphs():
    # Independent permutation oracle, including negative and disconnected cases.
    generator = torch.Generator().manual_seed(12)
    for _ in range(40):
        graphs = []
        for _ in range(2):
            adj = torch.triu(torch.randint(0, 2, (5, 5), generator=generator), diagonal=1).float()
            graphs.append({"x": torch.ones(5, 1), "adj": adj + adj.T})
        left, right = graphs
        expected = any(torch.equal(left["adj"], right["adj"][list(p)][:, list(p)])
                       for p in itertools.permutations(range(5)))
        mapping = find_labeled_graph_isomorphism(left, right)
        assert (mapping is not None) == expected
        if mapping is not None:
            assert_witness(left, right, mapping)


def test_connected_regular_graphs_require_actual_bijection_search():
    # Triangular prism versus K3,3: connected, six C atoms, all degree three.
    prism = molecule(["C"] * 6, [(i, j, "single") for i, j in [
        (0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)]])
    bipartite = molecule(["C"] * 6, [(i, j, "single") for i in range(3) for j in range(3, 6)])
    assert torch.equal(prism["x"], bipartite["x"])
    assert find_labeled_graph_isomorphism(prism, bipartite) is None
    assert RULE.evaluate(prism, bipartite, context=CONTEXT).status == "not_equivalent"


def test_different_graph_sizes_and_isolated_atoms():
    one = molecule(["C"], [])
    two = molecule(["C", "C"], [])
    assert find_labeled_graph_isomorphism(one, two) is None
    assert find_labeled_graph_isomorphism(one, one) == (0,)
    assert RULE.evaluate(two, two, context=CONTEXT).status == "equivalent"
