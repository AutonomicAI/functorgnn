"""Not a Contribution. Persisted checksums/ancestry are not replay authority."""

from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functor_gnn import chemical_grammar as grammar
from functor_gnn.chemical_grammar import ReindexMap, construct, PureVariant
from functor_gnn.chemical_taxonomy import ChemicalOntology, Taxonomy, Taxon
from functor_gnn.chemical_derivation import (
    DerivationRecord, VerifiedDerivation, create_derivation, verify_derivation, load_verified_derivation,
    compare_derivations, check_labeled_witness,
)
from functor_gnn.derivation_benchmark import (discover_derivations, discover_verified_derivations, _discover_verified, measure_derivations)
from functor_gnn.grammar_benchmark import example_terms


def record(name="ethanol", transformed=False):
    term = example_terms()[name]
    if not transformed:
        return create_derivation(term)
    n = len(construct(term).state.atoms)
    return create_derivation(term, transformations=(ReindexMap(tuple(reversed(range(n)))),))


def changed(original, mutation):
    value = original.to_dict()
    mutation(value)
    return DerivationRecord.from_dict(value)


@pytest.mark.parametrize("name", list(example_terms()))
def test_persisted_replay_matches_grammar_and_is_immutable(name, tmp_path):
    original = record(name)
    path = tmp_path / "derivation.json"
    original.save(path)
    loaded = DerivationRecord.load(path)
    proof = load_verified_derivation(path)
    assert original == loaded
    assert proof.state == construct(example_terms()[name]).state
    assert proof.construction_state == proof.state
    assert proof.record_digest == original.digest
    assert not proof.prediction_reuse_authorized
    with pytest.raises(FrozenInstanceError):
        loaded.payload_json = "{}"
    with pytest.raises(FrozenInstanceError):
        proof.state = None
    copy = loaded.to_dict()
    copy["result"]["state"]["atoms"][0]["symbol"] = "Xe"
    assert copy != loaded.to_dict()


def test_checker_replays_independently_without_producer_methods(monkeypatch):
    original = record(transformed=True)

    def forbidden(*args, **kwargs):
        raise AssertionError("Independent replay must not call producer.")

    monkeypatch.setattr(PureVariant, "apply", forbidden)
    monkeypatch.setattr(grammar, "construct", forbidden)
    assert verify_derivation(original).state.atoms


@pytest.mark.parametrize("mutation", [
    lambda v: v.update(schema_version="2"),
    lambda v: v["definitions"].update(grammar_version="future"),
    lambda v: v["definitions"].update(definition_digest="forged"),
    lambda v: v["definitions"].update(checker_digest="old"),
    lambda v: v["definitions"].update(verification_version="old"),
    lambda v: v["limits"].update(max_atoms=10_000),
    lambda v: v.update(verified=True),
    lambda v: v["steps"][0].update(rule_version="2"),
    lambda v: v["steps"][0].update(rule="unknown"),
    lambda v: v["steps"][0]["parameters"].update(symbol="S"),
    lambda v: v["steps"][0]["parameters"].update(isotope=13),
    lambda v: v["steps"][0]["output"]["value"]["atoms"][0].update(stereo="R"),
    lambda v: v["steps"][0]["output"]["value"]["atoms"][0].update(symbol="N"),
    lambda v: v["steps"][2]["parameters"].update(bond="aromatic"),
    lambda v: v["steps"][2].update(inputs=[2, 0]),
    lambda v: v["steps"][2].update(inputs=[1000, 0]),
    lambda v: v["steps"][2].update(inputs=[True, 0]),
    lambda v: v["steps"][2].update(effect="constitution-preserving"),
    lambda v: v["steps"][2]["contract"].update(preservation_obligations=[]),
    lambda v: v["steps"][2].update(input_digests=["forged", "forged"]),
    lambda v: v["steps"][-1].update(inputs=[]),
    lambda v: v["result"]["state"].update(environment_ref="invented"),
    lambda v: v["result"]["encoded_graph"]["x"][0].__setitem__(0, 99.0),
    lambda v: v.update(construction_identity="same-composition"),
    lambda v: v["taxonomy"].update(closure=["unknown"]),
    lambda v: v["taxonomy"].update(seeds=["chem:oxygen-free"]),
])
def test_tampered_or_unsupported_derivations_fail_closed(mutation):
    with pytest.raises(ValueError):
        verify_derivation(changed(record(), mutation))


def test_recomputed_envelope_checksum_is_not_independent_validity(tmp_path):
    original = record()
    path = tmp_path / "evidence.json"
    original.save(path)
    data = json.loads(path.read_text())
    data["payload"]["steps"][0]["output"]["value"]["atoms"][0]["symbol"] = "O"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="checksum"):
        DerivationRecord.load(path)
    forged = DerivationRecord.from_dict(data["payload"])
    forged.save(path)  # A checksum can be recomputed by anyone.
    assert DerivationRecord.load(path) == forged
    with pytest.raises(ValueError):
        load_verified_derivation(path)


def test_grammar_version_definition_and_live_proof_invalidation(monkeypatch):
    import functor_gnn.chemical_derivation as module
    original = record()
    proof = verify_derivation(original)
    monkeypatch.setattr(grammar, "GRAMMAR_VERSION", "neutral-chon-trees-v2")
    with pytest.raises(ValueError, match="Unreviewed"):
        verify_derivation(original)
    with pytest.raises(ValueError):
        _discover_verified([proof], [proof.state.to_graph()])


def test_definition_source_change_invalidates_even_with_same_version(monkeypatch):
    original = record()
    monkeypatch.setattr("functor_gnn.chemical_derivation.definition_digest", lambda: "changed-source")
    with pytest.raises(ValueError, match="Unreviewed"):
        verify_derivation(original)


def test_constructive_history_is_not_constitution_preservation():
    proof = verify_derivation(record(transformed=True))
    data = record(transformed=True).to_dict()
    assert all(step["effect"] == "construction" for step in data["steps"][:-1])
    assert data["steps"][-1]["effect"] == "constitution-preserving"
    assert check_labeled_witness(proof.state, proof.construction_state, proof.final_to_construction)
    assert proof.state.stereochemistry == "unknown"
    assert proof.state.environment_ref is None


def test_sequential_reindex_history_is_composed_and_each_step_checked():
    term = example_terms()["ethanol"]
    n = len(construct(term).state.atoms)
    p = ReindexMap(tuple(reversed(range(n))))
    q = ReindexMap(tuple(range(1, n)) + (0,))
    sequential = create_derivation(term, transformations=(p, q))
    direct = create_derivation(term, transformations=(p.then(q),))
    left, right = verify_derivation(sequential), verify_derivation(direct)
    assert left.state == right.state
    assert left.final_to_construction == right.final_to_construction
    assert compare_derivations(sequential, direct)["structurally_equivalent"]
    assert sequential.digest != direct.digest


def test_reusable_source_fragment_dag_is_disjoint_not_shared_atoms():
    original = record("ethane").to_dict()
    # Two equal C source nodes can be replaced by one referenced twice.
    original["steps"].pop(1)
    original["steps"][1].update(step_id=1, inputs=[0, 0])
    original["steps"][2].update(step_id=2, inputs=[1])
    original["root"] = 2
    proof = verify_derivation(DerivationRecord.from_dict(original))
    assert len(proof.state.atoms) == 8
    assert proof.state.atoms[:2] == (grammar.AtomState("C"),) * 2


def test_orphan_steps_are_not_a_valid_ancestry():
    original = record(transformed=True).to_dict()
    orphan = json.loads(json.dumps(original["steps"][0]))
    orphan["step_id"] = len(original["steps"])-1
    final = original["steps"][-1]
    final["step_id"] += 1
    original["steps"][-1:] = [orphan, final]
    original["root"] += 1
    with pytest.raises(ValueError, match="Orphaned"):
        verify_derivation(DerivationRecord.from_dict(original))


def test_alternate_paths_require_search_and_isomers_never_merge():
    original = record()
    alternate = record("ethanol_other_recipe")
    other = record("dimethyl_ether")
    assert compare_derivations(original, record(transformed=True))["method"] == "checked-derivation-witness"
    comparison = compare_derivations(original, alternate)
    assert comparison["structurally_equivalent"]
    assert comparison["method"] == "exact-isomorphism-search"
    assert not compare_derivations(original, other)["structurally_equivalent"]
    assert not compare_derivations(original, other)["prediction_reuse_authorized"]


def test_recipe_hash_collision_cannot_be_used_as_proof(monkeypatch):
    monkeypatch.setattr(grammar, "_digest", lambda _: "forced-collision")
    left, right = record(), record("dimethyl_ether")
    assert verify_derivation(left).construction_identity == verify_derivation(right).construction_identity
    assert not compare_derivations(left, right)["structurally_equivalent"]


@pytest.mark.parametrize("mapping", [(0,), (True,), (), (0, 0), "not-a-map"])
def test_invalid_bijection_witness_is_not_accepted(mapping):
    proof = verify_derivation(record())
    assert not check_labeled_witness(proof.state, proof.state, mapping)


def test_witness_checks_every_atom_and_bond_attribute():
    left = verify_derivation(record("ethanol"))
    right = verify_derivation(record("dimethyl_ether"))
    assert not check_labeled_witness(left.state, right.state, tuple(range(9)))


def test_persisted_ontology_conflicts_and_union_cycles_fail_closed():
    original = record().to_dict()
    # Individually acyclic second taxonomy now opposes a first-taxonomy edge.
    original["taxonomy"]["declarations"]["taxonomies"][1]["edges"].append(["chem:carbon", "chem:molecule"])
    with pytest.raises(ValueError, match="cycle"):
        verify_derivation(DerivationRecord.from_dict(original))
    original = record().to_dict()
    original["taxonomy"]["declarations"]["taxonomies"][1]["nodes"][0]["definition"] = "Conflicting meaning"
    with pytest.raises(ValueError, match="Conflicting"):
        verify_derivation(DerivationRecord.from_dict(original))


def test_custom_overlapping_declarations_have_logical_not_chemical_semantics():
    common = Taxon("shared", "Curated shared category.")
    child = Taxon("child", "Curated child category.", requires=("shared",))
    ontology = ChemicalOntology((Taxonomy("left", (common, child)),
                                 Taxonomy("right", (common,))))
    result = create_derivation(example_terms()["water"], ontology=ontology, membership_seeds=("child",))
    proof = verify_derivation(result)
    assert proof.taxonomy_mode == "curated-closure-only"
    assert result.to_dict()["taxonomy"]["closure"] == ["child", "shared"]
    assert not proof.prediction_reuse_authorized


def test_strict_loading_rejects_extra_envelope_fields_duplicates_and_large_files(tmp_path):
    path = tmp_path / "invalid.json"
    original = record()
    original.save(path)
    raw = path.read_text()
    path.write_text('{"sha256":"untrusted",' + raw[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        DerivationRecord.load(path)
    path.write_text("x" * 4_194_305)
    with pytest.raises(ValueError, match="budget"):
        DerivationRecord.load(path)
    with pytest.raises(ValueError):
        DerivationRecord("[]")
    with pytest.raises(ValueError):
        DerivationRecord('{"x":NaN}')


def test_budget_and_type_contracts():
    with pytest.raises(ValueError):
        create_derivation("C")
    with pytest.raises(ValueError):
        create_derivation(example_terms()["water"], transformations=("unvalidated",))
    with pytest.raises(ValueError):
        verify_derivation({"verified": True})
    with pytest.raises(TypeError):
        VerifiedDerivation(state=construct(example_terms()["water"]).state)


def test_verified_discovery_retains_exact_structural_authority():
    records = [record(), record(transformed=True), record("dimethyl_ether"), record("ethanol_other_recipe")]
    result = discover_derivations(records)
    assert result["classes"] == 2
    assert result["assignments"] == [0, 0, 2, 0]
    assert result["witness_checks"] == 1 and result["exact_searches"] == 1
    assert not result["prediction_reuse_authorized"]
    for edge in result["witness_edges"]:
        proofs = [verify_derivation(r) for r in records]
        assert check_labeled_witness(proofs[edge["source"]].state, proofs[edge["target"]].state, tuple(edge["mapping"]))


def test_benchmark_separates_replay_discovery_and_existing_certification():
    result = measure_derivations(samples=1)
    assert result["records"] == 44 and result["structural_classes"] == 10
    assert result["exact_work"] == dict(wl_searches=34, recipe_searches=34, verified_searches=1, verified_witness_checks=33)
    assert result["numerical_certification"]["forwards_per_member"] == 8
    assert not result["numerical_certification"]["reduced"]
    assert all(value > 0 for value in result["cost_ns"].values())
    with pytest.raises(ValueError):
        measure_derivations(samples=0)


def test_checked_in_example_can_be_independently_reverified():
    path = Path(__file__).resolve().parents[1] / "derivations" / "ethanol_reindexed.v1.json"
    proof = load_verified_derivation(path)
    assert len(proof.state.atoms) == 9
    assert proof.final_to_construction == tuple(reversed(range(9)))
    assert not proof.prediction_reuse_authorized


def test_atomic_derivation_replacement_never_exposes_torn_evidence(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    a, b = record(), record(transformed=True)
    path = tmp_path / "derivation.json"
    a.save(path)

    def operation(i):
        if i % 2:
            (a if i % 3 else b).save(path)
            return True
        return load_verified_derivation(path).record_digest in (a.digest, b.digest)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert all(pool.map(operation, range(12)))


def test_even_a_false_positive_search_result_needs_a_valid_witness(monkeypatch):
    left, right = record(), record("dimethyl_ether")
    monkeypatch.setattr("functor_gnn.equivalence.find_labeled_graph_isomorphism",
                        lambda *args: tuple(range(9)))
    with pytest.raises(ValueError, match="witness"):
        compare_derivations(left, right)


def test_only_current_live_proofs_can_amortize_derivation_replay(monkeypatch):
    records = [record(), record(transformed=True)]
    proofs = [verify_derivation(r) for r in records]
    import functor_gnn.derivation_discovery as module

    def forbidden(*args):
        raise AssertionError("Already verified immutable proof should not be replayed.")

    monkeypatch.setattr(module, "verify_derivation", forbidden)
    result = discover_verified_derivations(proofs)
    assert result["classes"] == 1 and result["witness_checks"] == 1
    with pytest.raises(ValueError):
        discover_verified_derivations(records)
    monkeypatch.setattr(grammar, "GRAMMAR_VERSION", "future")
    with pytest.raises(ValueError):
        discover_verified_derivations(proofs)
