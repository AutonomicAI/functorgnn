"""Not a Contribution. Checksums and self-declared symmetry are not proofs."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functor_gnn import chemical_symmetry as chemistry, chemical_grammar as grammar, symmetry_evidence as evidence
from functor_gnn.chemical_symmetry import benzene_problem, tetrahedral_problem, chon_problem
from functor_gnn.symmetry_evidence import (SymmetryRecord, VerifiedSymmetry, create_symmetry_record,
                                         verify_symmetry_record, load_verified_symmetry)
from functor_gnn.finite_group import FiniteGroup


@pytest.mark.parametrize("problem,expected", [(benzene_problem(), 3), (tetrahedral_problem(False), 1),
                                              (tetrahedral_problem(True), 2), (chon_problem(), 4)])
def test_persisted_independent_proof_and_non_authorization(problem, expected, tmp_path):
    record = create_symmetry_record(problem)
    path = tmp_path / "proof.json"
    record.save(path)
    result = load_verified_symmetry(path)
    assert SymmetryRecord.load(path) == record
    assert result.group_orbits == result.structural_contract_classes == expected
    assert result.explicit_graph_witness_checks == result.configurations
    assert result.record_digest == record.digest
    assert not result.prediction_reuse_authorized
    assert not result.numerical_replay_reduction_authorized
    assert not result.behavioral_equivalence_established
    with pytest.raises(FrozenInstanceError):
        record.payload_json = "{}"
    with pytest.raises(FrozenInstanceError):
        result.group_orbits = 0
    with pytest.raises(ValueError):
        VerifiedSymmetry()


def test_checker_does_not_call_producers_or_variant_apply(monkeypatch):
    record = create_symmetry_record(chon_problem())

    def forbidden(*a, **kw):
        raise AssertionError("Independent checker invoked producer.")

    for module, name in ((chemistry, "construct_configuration"), (chemistry, "plan_orbits"),
                         (evidence, "construct_configuration"), (evidence, "plan_orbits"),
                         (grammar, "construct"), (grammar.PureVariant, "apply")):
        monkeypatch.setattr(module, name, forbidden)
    assert verify_symmetry_record(record).group_orbits == 4


@pytest.mark.parametrize("mutation", [
    lambda v: v.update(version="future"),
    lambda v: v["definitions"].update(group="old"),
    lambda v: v["definitions"].update(source_sha256="f"*64),
    lambda v: v["definitions"]["derivation"].update(grammar_version="future"),
    lambda v: v["problem"].update(production="untrusted"),
    lambda v: v["problem"].update(version="old"),
    lambda v: v["problem"]["action"].update(version="old"),
    lambda v: v["problem"]["action"].update(group_version="old"),
    lambda v: v["problem"]["action"].update(mode="physical-equivalence"),
    lambda v: v["problem"]["action"]["elements"].append([0, 0, 0, 0]),
    lambda v: v["problem"]["action"]["scaffold"]["atoms"][0].update(formal_charge=1),
    lambda v: v["problem"]["action"]["scaffold"]["atoms"][0].update(isotope=13),
    lambda v: v["problem"]["action"]["scaffold"].update(stereochemistry="R"),
    lambda v: v["representatives"][0]["state"]["atoms"][0].update(symbol="N"),
    lambda v: v["representatives"][0]["state"].update(environment_ref="other"),
    lambda v: v["representatives"][0]["derivation"].update(schema_version="future"),
    lambda v: v["representatives"].append(v["representatives"][0]),
    lambda v: v["coverage"].pop(),
    lambda v: v["coverage"].append(v["coverage"][0]),
    lambda v: v["coverage"][0].update(representative=True),
    lambda v: v["coverage"][0].update(representative=1000),
    lambda v: v["coverage"][0].update(witness=[0, 0, 0, 0]),
    lambda v: v["coverage"][0].update(witness=[1, 0, 2, 3]),
    lambda v: v["coverage"][0]["configuration"].update(version="future"),
    lambda v: v["counts"].update(group_orbits=1),
    lambda v: v["counts"].update(configurations=True),
    lambda v: v.update(prediction_reuse_authorized=True),
])
def test_forged_evidence_rejected_even_with_recomputed_checksum(mutation, tmp_path):
    value = create_symmetry_record(chon_problem()).to_dict()
    mutation(value)
    with pytest.raises(ValueError):
        record = SymmetryRecord.from_dict(value)
        record.save(tmp_path / "forged.json")
        load_verified_symmetry(tmp_path / "forged.json")


def test_odd_witness_cannot_merge_oriented_enantiomer_sectors():
    value = create_symmetry_record(tetrahedral_problem(True)).to_dict()
    # Replace the A4 action by S4 while retaining the oriented contract.
    value["problem"]["action"]["elements"] = tetrahedral_problem(False).action.to_dict()["elements"]
    with pytest.raises(ValueError, match="even"):
        verify_symmetry_record(SymmetryRecord.from_dict(value))


def test_incomplete_subgroup_proof_keeps_orbit_and_structural_counts_separate():
    problem = chon_problem()
    problem = replace(problem, action=replace(problem.action, group=FiniteGroup.generated(4, ())))
    result = verify_symmetry_record(create_symmetry_record(problem))
    assert result.group_orbits == 6 and result.structural_contract_classes == 4
    assert result.fallback_exact_searches > 0


def test_corruption_duplicate_keys_and_size_limits(tmp_path):
    path = tmp_path / "proof.json"
    record = create_symmetry_record(chon_problem())
    record.save(path)
    value = json.loads(path.read_text())
    value["payload"]["counts"]["group_orbits"] = 0
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="checksum"):
        SymmetryRecord.load(path)
    for text in ('{"version":1,"version":2}', '{"x":NaN}', '{'):
        with pytest.raises(ValueError):
            SymmetryRecord(text)
    path.write_bytes(b" "*4_194_305)
    with pytest.raises(ValueError, match="budget"):
        SymmetryRecord.load(path)


def test_definition_and_grammar_change_invalidate_evidence(monkeypatch):
    record = create_symmetry_record(chon_problem())
    with monkeypatch.context() as patch:
        patch.setattr(evidence, "EVIDENCE_VERSION", "future")
        with pytest.raises(ValueError, match="Stale"):
            verify_symmetry_record(record)
    with monkeypatch.context() as patch:
        patch.setattr(grammar, "GRAMMAR_VERSION", "future")
        with pytest.raises(ValueError, match="Unreviewed"):
            verify_symmetry_record(record)
    read = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda path: read(path)+(b"\n# changed" if path.name == "finite_group.py" else b""))
    with pytest.raises(ValueError, match="since import"):
        verify_symmetry_record(record)


def test_concurrent_atomic_persistence(tmp_path):
    record = create_symmetry_record(chon_problem())
    path = tmp_path / "proof.json"
    record.save(path)

    def work(i):
        if i % 2 == 0:
            record.save(path)
        return load_verified_symmetry(path).record_digest

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert set(pool.map(work, range(8))) == {record.digest}


def test_forged_explicit_atom_mapping_is_rejected():
    value = create_symmetry_record(chon_problem()).to_dict()
    value["coverage"][0]["atom_mapping"][0] = True
    with pytest.raises(ValueError, match="atom witness"):
        verify_symmetry_record(SymmetryRecord.from_dict(value))


def test_symmetry_never_calls_or_modifies_prediction_certification(monkeypatch):
    from functor_gnn import reuse_validation
    from functor_gnn.model import FunctorGNN

    assert reuse_validation._semantics_digest() == reuse_validation.REVIEWED_SEMANTICS

    def forbidden(*args, **kwargs):
        raise AssertionError("Mathematical enumeration must not invoke prediction certification.")

    monkeypatch.setattr(FunctorGNN, "forward", forbidden)
    monkeypatch.setattr(reuse_validation, "build_validation_artifact", forbidden)
    monkeypatch.setattr(reuse_validation, "authorize_inference_reuse", forbidden)
    proof = verify_symmetry_record(create_symmetry_record(chon_problem()))
    assert not proof.prediction_reuse_authorized


@pytest.mark.parametrize("name,expected", [("benzene_dichloro", 3), ("tetrahedral_a4", 2), ("chon_c4_oh2", 4)])
def test_shipped_example_replays_with_current_trusted_definitions(name, expected):
    path = Path(__file__).resolve().parents[1] / "symmetry_evidence" / (name+".v1.json")
    proof = load_verified_symmetry(path)
    assert proof.group_orbits == proof.structural_contract_classes == expected


def test_persisted_overlapping_ontology_dependency_cycle_fails_closed():
    value = create_symmetry_record(chon_problem()).to_dict()
    a = dict(node_id="a", definition="A", requires=["b"], excludes=[])
    b = dict(node_id="b", definition="B", requires=["a"], excludes=[])
    value["problem"]["action"]["ontology"] = dict(version="1", taxonomies=[
        dict(taxonomy_id="one", nodes=[a, b], edges=[]),
        dict(taxonomy_id="overlap", nodes=[a, b], edges=[])])
    value["problem"]["action"]["membership_seeds"] = [[], [], [], []]
    with pytest.raises(ValueError, match="cycle"):
        verify_symmetry_record(SymmetryRecord.from_dict(value))
