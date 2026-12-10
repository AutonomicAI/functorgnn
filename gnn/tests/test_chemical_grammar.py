"""Not a Contribution. Grammar obligations do not grant computational reuse."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functor_gnn.chemical_grammar import (
    AtomTerm, JoinTerm, JoinPorts, MoleculeTerm, construct, OpenFragment,
    PureVariant, Operation, ReindexMap, inventory, valence_invariant,
    verify_variant, structural_relation, chemical_relation, transformation_relation,
)
from functor_gnn.grammar_benchmark import example_terms, discover, measure_grammar
from functor_gnn.molecular_state import AtomState, BondState, MolecularState
from functor_gnn.reuse_validation import _semantics_digest, REVIEWED_SEMANTICS


@pytest.mark.parametrize("name,composition", [
    ("methane", {"C": 1, "H": 4}), ("water", {"O": 1, "H": 2}),
    ("ammonia", {"N": 1, "H": 3}), ("ethane", {"C": 2, "H": 6}),
    ("ethene", {"C": 2, "H": 4}), ("ethyne", {"C": 2, "H": 2}),
    ("methanol", {"C": 1, "O": 1, "H": 4}),
    ("ethanol", {"C": 2, "O": 1, "H": 6}),
    ("dimethyl_ether", {"C": 2, "O": 1, "H": 6}),
    ("methanal", {"C": 1, "O": 1, "H": 2}),
])
def test_constructed_compositions_and_independent_valence_invariant(name, composition):
    result = construct(example_terms()[name])
    assert dict(inventory(result.state)[0]) == composition
    assert inventory(result.state)[1] == 0
    assert valence_invariant(result.state)
    assert result.state.stereochemistry == "unknown"
    assert result.state.conformational_state_ref is None
    assert all(not json.loads(e)["prediction_reuse_authorized"] for e in result.evidence)
    # Independent heavy-skeleton valence arithmetic, not constructor capacities.
    atoms = result.state.atoms
    heavy_sum = sum(4 if a.symbol == "C" else 3 if a.symbol == "N" else 2
                    for a in atoms if a.symbol != "H")
    order = {"single": 1, "double": 2, "triple": 3}
    heavy_bonds = sum(order[b.kind] for b in result.state.bonds
                      if atoms[b.source].symbol != "H" and atoms[b.target].symbol != "H")
    assert composition["H"] == heavy_sum - 2 * heavy_bonds


def test_open_fragments_are_disjoint_construction_slots_not_shared_atoms():
    carbon = OpenFragment((AtomState("C"),))
    output = PureVariant(Operation.JOIN).apply(carbon, carbon, parameter=JoinPorts(0, 0)).output
    assert len(output.atoms) == 2 and output.bonds == (BondState(0, 1, "single"),)
    assert carbon.ports == ((0, 4),)
    assert inventory(output) == ((("C", 2),), 0)
    assert PureVariant(Operation.CAP).apply(output).output == construct(example_terms()["ethane"]).state


def test_bijective_reindex_composition_preserves_nuclei_charge_and_context():
    state = replace(construct(example_terms()["ethanol"]).state, environment_ref="opaque:fixture")
    p = ReindexMap(tuple(reversed(range(len(state.atoms)))))
    q = ReindexMap(tuple(range(1, len(state.atoms))) + (0,))
    variant = PureVariant(Operation.REINDEX)
    first = variant.apply(state, parameter=p).output
    sequential = variant.apply(first, parameter=q).output
    composed = variant.apply(state, parameter=p.then(q)).output
    assert sequential == composed
    assert inventory(state) == inventory(sequential)
    assert sequential.environment_ref == state.environment_ref
    assert valence_invariant(sequential)
    assert verify_variant(Operation.REINDEX, (state,), p.then(q), sequential)
    assert transformation_relation(p.then(q), p.then(q)).status == "equivalent"
    assert structural_relation(state, sequential).status == "equivalent"
    assert not structural_relation(state, sequential).prediction_reuse_authorized


def test_formula_is_not_isomorphism_chemical_or_behavioral_equivalence():
    ethanol = construct(example_terms()["ethanol"])
    ether = construct(example_terms()["dimethyl_ether"])
    assert inventory(ethanol.state) == inventory(ether.state)
    assert structural_relation(ethanol.state, ether.state).status == "not_equivalent"
    assert chemical_relation(ethanol.state, ether.state).status == "unsupported"
    assert not chemical_relation(ethanol.state, ether.state).prediction_reuse_authorized


def test_structurally_equivalent_outputs_do_not_prove_operator_equivalence():
    state = construct(example_terms()["water"]).state
    p, q = ReindexMap((0, 1, 2)), ReindexMap((0, 2, 1))
    left = PureVariant(Operation.REINDEX).apply(state, parameter=p).output
    right = PureVariant(Operation.REINDEX).apply(state, parameter=q).output
    assert structural_relation(left, right).status == "equivalent"
    assert transformation_relation(p, q).status == "not_equivalent"
    assert transformation_relation("unspecified", q).status == "unsupported"


@pytest.mark.parametrize("atoms,bonds", [
    ((AtomState("S"),), ()), ((AtomState("F"),), ()),
    ((AtomState("C", 1),), ()), ((AtomState("C", aromatic=True),), ()),
    ((AtomState("C"),) * 3, (BondState(0, 1, "single"), BondState(1, 2, "single"), BondState(2, 0, "single"))),
    ((AtomState("C"),) * 2, ()),
    ((AtomState("O"), AtomState("C")), (BondState(0, 1, "triple"),)),
    ((AtomState("C"),) * 2, (BondState(0, 1, "aromatic"),)),
    ((AtomState("C"),) * 2, (BondState(0, 1, "single"), BondState(1, 0, "single"))),
    ((AtomState("H"), AtomState("C")), (BondState(0, 1, "double"),)),
])
def test_invalid_and_unsupported_compositions_fail_closed(atoms, bonds):
    with pytest.raises(ValueError):
        OpenFragment(atoms, bonds)


def test_unsupported_attributes_are_not_silently_discarded():
    with pytest.raises(TypeError):
        AtomState(symbol="C", isotope=13)
    with pytest.raises(TypeError):
        BondState(0, 1, "double", stereo="E")
    with pytest.raises(ValueError):
        AtomTerm("Cl")
    with pytest.raises(ValueError):
        OpenFragment([AtomState("C")])
    with pytest.raises(ValueError):
        OpenFragment((AtomState("C"),), (BondState(0, 0, "single"),))


def test_contract_arity_types_versions_ports_and_obligations_are_enforced():
    c = OpenFragment((AtomState("C"),))
    closed = construct(example_terms()["methane"]).state
    for call in [
        lambda: PureVariant("join_ports"), lambda: PureVariant(Operation.JOIN, "2"),
        lambda: PureVariant(Operation.JOIN).apply(c, parameter=JoinPorts(0, 0)),
        lambda: PureVariant(Operation.JOIN).apply(c, c, parameter=JoinPorts(1, 0)),
        lambda: PureVariant(Operation.CAP).apply(closed),
        lambda: PureVariant(Operation.CAP).apply(c, parameter=JoinPorts(0, 0)),
        lambda: PureVariant(Operation.REINDEX).apply(closed, parameter=ReindexMap((0,))),
        lambda: PureVariant(Operation.JOIN).apply(OpenFragment(closed.atoms, closed.bonds), c,
                                                parameter=JoinPorts(0, 0)),
    ]:
        with pytest.raises(ValueError):
            call()
    output = PureVariant(Operation.JOIN).apply(c, c, parameter=JoinPorts(0, 0)).output
    forged = OpenFragment(output.atoms, (BondState(0, 1, "double"),))
    with pytest.raises(ValueError, match="preservation"):
        verify_variant(Operation.JOIN, (c, c), JoinPorts(0, 0), forged)
    with pytest.raises(ValueError, match="preservation"):
        verify_variant(Operation.CAP, (c,), None, replace(closed, environment_ref="invented"))
    with pytest.raises(ValueError, match="preservation"):
        verify_variant(Operation.REINDEX, (closed,), ReindexMap((0, 1, 2, 3, 4)),
                       construct(example_terms()["water"]).state)


@pytest.mark.parametrize("permutation", [(0, 0), (1,), (), (True,), [0]])
def test_invalid_permutations(permutation):
    with pytest.raises(ValueError):
        ReindexMap(permutation)


def test_typed_ast_rejects_invalid_compositions_and_resource_exhaustion():
    with pytest.raises(ValueError):
        JoinTerm(MoleculeTerm(AtomTerm("C")), AtomTerm("O"), JoinPorts(0, 0))
    with pytest.raises(ValueError):
        MoleculeTerm("C")
    term = example_terms()["ethanol"]
    for options in (dict(max_nodes=1), dict(max_depth=1), dict(max_nodes=True)):
        with pytest.raises(ValueError):
            construct(term, **options)
    with pytest.raises(ValueError):
        ReindexMap((0,)).then(ReindexMap((0, 1)))


def test_grammar_ids_are_hints_incomplete_and_not_authority():
    terms = example_terms()
    a, b, ether = (construct(terms[name]) for name in ("ethanol", "ethanol_other_recipe", "dimethyl_ether"))
    assert a.construction_identity != b.construction_identity
    assert structural_relation(a.state, b.state).status == "equivalent"
    candidates = [a, b, replace(ether, construction_identity=a.construction_identity)]
    result = discover(candidates, [c.state.to_graph() for c in candidates], "grammar_then_wl")
    assert result["classes"] == 2
    assert result["assignments"] == [0, 0, 2]
    assert _semantics_digest() == REVIEWED_SEMANTICS  # certified system source untouched


def test_benchmark_partitions_and_no_certification_claims():
    result = measure_grammar(samples=1)
    assert result["recipes"] == 11 and result["candidates"] == 44
    assert result["structural_classes"] == 10
    assert result["forged_identity_classes"] == 2
    assert result["invariant_all_closed_valences"]
    assert result["methods"]["linear"]["assignments"] == result["methods"]["grammar_then_wl"]["assignments"]
    assert result["methods"]["wl"]["fingerprint_calls"] > result["methods"]["grammar_then_wl"]["fingerprint_calls"]
    with pytest.raises(ValueError):
        measure_grammar(samples=0)


def test_an_invariant_is_necessary_not_sufficient_for_this_grammar():
    # A saturated ring obeys the valence invariant but is outside the tree grammar.
    atoms = (AtomState("C"),) * 3 + (AtomState("H"),) * 6
    bonds = (BondState(0, 1, "single"), BondState(1, 2, "single"), BondState(2, 0, "single"))
    bonds += tuple(BondState(i, 3 + 2*i + j, "single") for i in range(3) for j in range(2))
    ring = MolecularState(atoms, bonds)
    assert valence_invariant(ring)
    with pytest.raises(ValueError, match="Cyclic"):
        PureVariant(Operation.REINDEX).apply(ring, parameter=ReindexMap(tuple(range(9))))


def test_grammar_candidates_and_ids_do_not_enter_existing_authorization():
    from functor_gnn.canonical_execution import CANONICAL_PREPROCESSING_VERSION
    from functor_gnn.equivalence import EquivalenceContext
    from functor_gnn.equivalence_policy import ProjectionEquivalencePolicy, ReuseRequest, projection_definition_digest
    from functor_gnn.equivalence_registry import EquivalenceRegistry
    from functor_gnn.projection import get_projection
    result = construct(example_terms()["ethanol"])
    projection = get_projection("assay_charge")
    request = ReuseRequest(EquivalenceContext(
        task="contains_hetero_atom", projection_id=projection.projection_id,
        projection_digest=projection_definition_digest(projection), model_commit="not-a-real-commit", seed=42),
        CANONICAL_PREPROCESSING_VERSION, "single-thread-cpu-v1")
    policy = ProjectionEquivalencePolicy("unchanged-policy", "1", projection.projection_id,
                                         request.context.projection_digest, request.context.task)
    decision = policy.evaluate(result.state, result.state, source=request, target=request)
    assert decision.outcome == "undetermined"  # unknown stereo/physical context
    assert not decision.prediction_reuse_authorized
    registry = EquivalenceRegistry(policy=policy, request=request, projection=projection, store=None, model_config={})
    with pytest.raises(ValueError, match="validated MolecularState"):
        registry.certify(result)
    graph = result.state.to_graph()
    graph["construction_identity"] = result.construction_identity
    with pytest.raises(ValueError, match="Unsupported molecular metadata"):
        MolecularState.from_graph(graph)
