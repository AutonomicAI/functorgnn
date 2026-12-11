"""Not a Contribution. Local generator theorems versus exhaustive graph audits."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functor_gnn import compositional_symmetry as comp, chemical_symmetry as chemistry
from functor_gnn import symmetry_evidence as legacy, chemical_grammar as grammar
from functor_gnn.finite_group import FiniteGroup, Permutation
from functor_gnn.chemical_symmetry import (benzene_problem, tetrahedral_problem, chon_problem,
                                         SiteConfiguration, construct_configuration, lift_witness, restrict_taxonomy)
from functor_gnn.chemical_derivation import check_labeled_witness
from functor_gnn.chemical_taxonomy import Taxon, Taxonomy, ChemicalOntology
from functor_gnn.compositional_symmetry import (
    TransportCertificate, VerifiedTransport, CompositionalAudit, build_transport_certificate,
    verify_transport_certificate, make_group_proof, check_group_proof, audit_with_transport,
    induced_atom_mapping, inspect_transport, inspect_audit,
)


@pytest.mark.parametrize("problem,expected", [(benzene_problem(), 3), (tetrahedral_problem(False), 1),
                                              (tetrahedral_problem(True), 2), (chon_problem(), 4), (chon_problem(8, 4), 38)])
def test_same_claimed_record_full_audit_and_compositional_audit_agree(problem, expected, tmp_path):
    certificate = build_transport_certificate(problem)
    proof = verify_transport_certificate(certificate)
    record = legacy.create_symmetry_record(problem)
    old = legacy.verify_symmetry_record(record)
    new = audit_with_transport(record, proof)
    assert old.group_orbits == new.group_orbits == expected
    assert old.structural_contract_classes == new.structural_contract_classes
    assert new.record_digest == old.record_digest == record.digest
    assert new.member_reconstructions == 0
    assert new.representative_reconstructions == expected
    assert new.algebraic_member_map_checks == old.explicit_graph_witness_checks
    assert new.member_reconstruction_shortcut_authorized
    assert not new.prediction_reuse_authorized and not new.numerical_replay_reduction_authorized
    assert not new.behavioral_equivalence_established
    assert len(inspect_transport(proof, problem)) == expected
    assert inspect_audit(new, record) is new
    path = tmp_path / "certificate.json"
    certificate.save(path)
    assert TransportCertificate.load(path) == certificate
    assert verify_transport_certificate(TransportCertificate.load(path)).certificate_digest == proof.certificate_digest
    with pytest.raises(FrozenInstanceError):
        proof.representatives = ()
    with pytest.raises(FrozenInstanceError):
        new.member_reconstructions = 100
    for cls in (VerifiedTransport, CompositionalAudit):
        with pytest.raises(ValueError):
            cls()


def _image(configuration, p):
    points = [None]*len(configuration.labels)
    for i, j in enumerate(p.images):
        points[j] = configuration.labels[i]
    return SiteConfiguration(tuple(points))


@pytest.mark.parametrize("problem", [benzene_problem(), tetrahedral_problem(True), tetrahedral_problem(False),
                                     chon_problem(), chon_problem(3, 1)])
def test_exhaustive_all_colorings_all_group_elements_match_independent_full_graph_witness(problem):
    proof = verify_transport_certificate(build_transport_certificate(problem))
    states = {c: construct_configuration(problem, c) for c in problem.configurations()}
    for c, state in states.items():
        for p in problem.action.group.elements:
            target = _image(c, p)
            actual = induced_atom_mapping(proof, c, target, p)
            expected = lift_witness(problem, c, target, p, state, states[target])
            assert actual == expected
            assert check_labeled_witness(state, states[target], actual)


@pytest.mark.parametrize("problem", [benzene_problem(), tetrahedral_problem(True), chon_problem()])
def test_lifted_composition_and_cayley_relations_hold_fiberwise_exhaustively(problem):
    proof = verify_transport_certificate(build_transport_certificate(problem))
    gens = check_group_proof(problem.action.group, build_transport_certificate(problem).to_dict()["group_proof"])
    for c in problem.configurations():
        for p in problem.action.group.elements:
            pc = _image(c, p)
            left = induced_atom_mapping(proof, c, pc, p)
            for q in gens:
                qpc = _image(pc, q)
                right = induced_atom_mapping(proof, pc, qpc, q)
                direct = induced_atom_mapping(proof, c, qpc, p.then(q))
                assert tuple(right[i] for i in left) == direct
    # The proof checks all g*s transitions, not an arbitrary incomplete list of relators.
    assert proof.relation_count == len(problem.action.group.elements)*len(gens)


def test_generator_certificate_does_not_invoke_member_construction_or_producer(monkeypatch):
    problem = chon_problem()
    certificate = build_transport_certificate(problem)

    def forbidden(*a, **kw):
        raise AssertionError("Generator/local checker called a graph/member producer.")

    for module, name in ((comp, "build_transport_certificate"), (comp, "_producer_cases"),
                         (comp, "plan_orbits"), (chemistry, "construct_configuration"),
                         (grammar, "construct"), (grammar.PureVariant, "apply"),
                         (legacy, "_independent_construction")):
        monkeypatch.setattr(module, name, forbidden)
    assert len(verify_transport_certificate(certificate).representatives) == 4


def test_bound_audit_keeps_all_representative_checks_but_no_member_reconstructions(monkeypatch):
    problem = chon_problem()
    proof = verify_transport_certificate(build_transport_certificate(problem))
    record = legacy.create_symmetry_record(problem)
    original, calls = legacy._independent_construction, []

    def counted(p, c):
        calls.append(c)
        return original(p, c)

    monkeypatch.setattr(legacy, "_independent_construction", counted)
    assert audit_with_transport(record, proof).representative_reconstructions == len(calls) == 4
    calls.clear()
    legacy.verify_symmetry_record(record)
    assert len(calls) == 4+6  # Same four reps PLUS all six covered members.


@pytest.mark.parametrize("mutation", [
    lambda v: v.update(version="future"),
    lambda v: v["definitions"].update(scheme="future"),
    lambda v: v["definitions"]["legacy"].update(source_sha256="f"*64),
    lambda v: v["problem"].update(production="arbitrary-join-or-reaction"),
    lambda v: v["problem"]["action"]["scaffold"]["atoms"][0].update(formal_charge=1),
    lambda v: v["problem"]["action"]["scaffold"]["atoms"][0].update(isotope=13),
    lambda v: v["problem"]["action"]["scaffold"].update(stereochemistry="R"),
    lambda v: v["problem"]["action"]["scaffold"]["bonds"][0].update(kind="double"),
    lambda v: v["problem"]["action"].update(mode="actual-physical-molecular-transformations"),
    lambda v: v["group_proof"].update(version="future"),
    lambda v: v["group_proof"]["words"].pop(),
    lambda v: v["group_proof"]["words"][1].clear(),
    lambda v: v["group_proof"]["words"][0].append(True),
    lambda v: v["group_proof"]["transitions"][0].__setitem__(0, 0),
    lambda v: v["group_proof"]["transitions"][0].__setitem__(0, True),
    lambda v: v["group_proof"]["inverses"].__setitem__(0, 0),
    lambda v: v["group_proof"]["generators"][0].__setitem__(0, 0),
    lambda v: v["scheme"].update(version="future"),
    lambda v: v["scheme"].update(independent_sites=False),
    lambda v: v["scheme"].update(lift="arbitrary-hydrogen-permutation"),
    lambda v: v["scheme"].update(cross_site_bonds=[[0, 1]]),
    lambda v: v["scheme"]["cases"].pop(),
    lambda v: v["scheme"]["cases"][0].pop(),
    lambda v: v["scheme"]["cases"][0][0].update(core_h=100),
    lambda v: v["scheme"]["cases"][0][0].update(core_h=True),
    lambda v: v["scheme"]["cases"][0][1].update(decoration=["N", 0, False]),
    lambda v: v["scheme"]["cases"][0][1].update(decoration_h=2),
    lambda v: v["scheme"]["cases"][0][1].update(bond="double"),
    lambda v: v["representatives"].pop(),
    lambda v: v["representatives"].append(v["representatives"][0]),
    lambda v: v["counts"].update(orbits=True),
    lambda v: v.update(member_reconstruction_shortcut_authorized=True),
])
def test_forged_or_incomplete_transport_proofs_fail_closed_with_new_checksums(mutation, tmp_path):
    value = build_transport_certificate(chon_problem()).to_dict()
    mutation(value)
    with pytest.raises(ValueError):
        certificate = TransportCertificate.from_dict(value)
        certificate.save(tmp_path / "forged.json")
        verify_transport_certificate(TransportCertificate.load(tmp_path / "forged.json"))


@pytest.mark.parametrize("mutation", [
    lambda v: v["coverage"].pop(),
    lambda v: v["coverage"].append(v["coverage"][0]),
    lambda v: v["coverage"][0].update(representative=True),
    lambda v: v["coverage"][0].update(atom_mapping=[0]),
    lambda v: v["coverage"][0]["atom_mapping"].__setitem__(0, True),
    lambda v: v["coverage"][0].update(witness=[0, 0, 0, 0]),
    lambda v: v["representatives"][0]["state"]["atoms"][0].update(symbol="N"),
    lambda v: v["representatives"][0]["state"].update(environment_ref="changed"),
    lambda v: v["representatives"][0]["derivation"].update(schema_version="future"),
    lambda v: v["representatives"][0]["derivation"]["steps"][1].update(rule="untrusted-reaction"),
    lambda v: v["counts"].update(structural_contract_classes=1),
    lambda v: v["definitions"].update(source_sha256="f"*64),
    lambda v: v["problem"]["action"].update(palette=["OH", "H"]),
])
def test_mutated_same_legacy_record_is_rejected_by_both_auditors(mutation):
    problem = chon_problem()
    proof = verify_transport_certificate(build_transport_certificate(problem))
    value = legacy.create_symmetry_record(problem).to_dict()
    mutation(value)
    with pytest.raises(ValueError):
        legacy.verify_symmetry_record(legacy.SymmetryRecord.from_dict(value))
    with pytest.raises(ValueError):
        audit_with_transport(legacy.SymmetryRecord.from_dict(value), proof)


def test_incomplete_group_and_overlapping_taxonomy_constraints_keep_exact_fallback():
    problem = chon_problem()
    partial = replace(problem, action=replace(problem.action, group=FiniteGroup.generated(4, ())))
    proof = verify_transport_certificate(build_transport_certificate(partial))
    assert proof.generator_count == proof.relation_count == 0
    result = audit_with_transport(legacy.create_symmetry_record(partial), proof)
    assert result.group_orbits == 6 and result.structural_contract_classes == 4 and result.fallback_exact_searches > 0
    common = Taxon("site:carbon", "Carbon construction site")
    anchor = Taxon("site:anchor", "Distinguished site", requires=("site:carbon",))
    ontology = ChemicalOntology((Taxonomy("one", (common, anchor)), Taxonomy("two", (common, anchor))))
    action = restrict_taxonomy(problem.action, ontology, (("site:anchor",), ("site:carbon",), ("site:carbon",), ("site:carbon",)))
    restricted = replace(problem, action=action)
    scoped = verify_transport_certificate(build_transport_certificate(restricted))
    result = audit_with_transport(legacy.create_symmetry_record(restricted), scoped)
    assert result.group_orbits == result.structural_contract_classes == 6
    with pytest.raises(ValueError, match="context"):
        inspect_transport(proof, restricted)


def test_odd_permutations_cannot_be_hidden_by_a_tetrahedral_generator_presentation():
    value = build_transport_certificate(tetrahedral_problem(True)).to_dict()
    s4 = tetrahedral_problem(False)
    value["problem"]["action"]["elements"] = s4.action.to_dict()["elements"]
    value["group_proof"] = make_group_proof(s4.action.group)
    with pytest.raises(ValueError, match="even"):
        verify_transport_certificate(TransportCertificate.from_dict(value))


def test_fresh_and_repeated_use_reject_stale_forged_or_wrong_context_evidence(monkeypatch):
    problem = chon_problem()
    certificate = build_transport_certificate(problem)
    transport = verify_transport_certificate(certificate)
    record = legacy.create_symmetry_record(problem)
    audit = audit_with_transport(record, transport)
    for proof in (object(), object.__new__(VerifiedTransport)):
        with pytest.raises(ValueError):
            inspect_transport(proof, problem)
    with pytest.raises(ValueError):
        inspect_audit(object.__new__(CompositionalAudit), record)
    with pytest.raises(ValueError):
        inspect_audit(audit, legacy.create_symmetry_record(chon_problem(5, 2)))
    with pytest.raises(ValueError):
        audit_with_transport(record, verify_transport_certificate(build_transport_certificate(chon_problem(5, 2))))
    with monkeypatch.context() as patch:
        patch.setattr(comp, "SCHEME_VERSION", "future")
        for call in (lambda: inspect_transport(transport, problem), lambda: inspect_audit(audit, record),
                     lambda: verify_transport_certificate(certificate), lambda: audit_with_transport(record, transport)):
            with pytest.raises(ValueError):
                call()
    with monkeypatch.context() as patch:
        patch.setattr(grammar, "GRAMMAR_VERSION", "future")
        with pytest.raises(ValueError):
            inspect_audit(audit, record)
    read = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: read(p)+(b"\n# changed" if p.name == "compositional_symmetry.py" else b""))
    with pytest.raises(ValueError, match="since import"):
        inspect_transport(transport, problem)


def test_no_prediction_or_numerical_certification_path_is_called(monkeypatch):
    from functor_gnn import reuse_validation
    from functor_gnn.model import FunctorGNN
    assert reuse_validation._semantics_digest() == reuse_validation.REVIEWED_SEMANTICS

    def forbidden(*args, **kwargs):
        raise AssertionError("Structural transport cannot replace/invoke numerical verification.")

    monkeypatch.setattr(FunctorGNN, "forward", forbidden)
    monkeypatch.setattr(reuse_validation, "build_validation_artifact", forbidden)
    monkeypatch.setattr(reuse_validation, "authorize_inference_reuse", forbidden)
    p = chon_problem()
    proof = verify_transport_certificate(build_transport_certificate(p))
    assert not audit_with_transport(legacy.create_symmetry_record(p), proof).prediction_reuse_authorized


def test_corruption_and_concurrent_immutable_certificate_readers(tmp_path):
    problem = chon_problem()
    certificate = build_transport_certificate(problem)
    path = tmp_path / "transport.json"
    certificate.save(path)

    def run(i):
        if i % 2:
            certificate.save(path)
        return verify_transport_certificate(TransportCertificate.load(path)).certificate_digest

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert set(pool.map(run, range(8))) == {certificate.digest}
    raw = path.read_text().replace('"local-gadget-generator-transport-v1"', '"future"')
    path.write_text(raw)
    with pytest.raises(ValueError, match="checksum"):
        TransportCertificate.load(path)
    with pytest.raises(ValueError):
        TransportCertificate('{"version":1,"version":2}')


def test_receipt_uses_full_immutable_record_bytes_not_a_hash_match(monkeypatch):
    problem = chon_problem()
    transport = verify_transport_certificate(build_transport_certificate(problem))
    record = legacy.create_symmetry_record(problem)
    audit = audit_with_transport(record, transport)
    assert audit.record_json is record.payload_json
    bad = record.to_dict()
    bad["counts"]["configurations"] += 1
    changed = legacy.SymmetryRecord.from_dict(bad)
    monkeypatch.setattr(legacy.SymmetryRecord, "digest", property(lambda self: audit.record_digest))
    assert inspect_audit(audit, record) is audit
    with pytest.raises(ValueError, match="different record"):
        inspect_audit(audit, changed)


def test_all_bounded_chon_normal_form_inputs_have_exact_generator_lifts():
    checked = 0
    for n in range(2, 9):
        for k in range(n+1):
            problem = chon_problem(n, k)
            certificate = build_transport_certificate(problem)
            proof = verify_transport_certificate(certificate)
            generators = check_group_proof(problem.action.group, certificate.to_dict()["group_proof"])
            states = {c: construct_configuration(problem, c) for c in problem.configurations()}
            for c, state in states.items():
                assert state == legacy._independent_construction(problem, c)
                for generator in generators:
                    target = _image(c, generator)
                    mapping = induced_atom_mapping(proof, c, target, generator)
                    assert check_labeled_witness(state, states[target], mapping)
                checked += 1
    assert checked == sum(2**n for n in range(2, 9)) == 508


@pytest.mark.parametrize("kind", ["omitted", "duplicate", "wrong-colors"])
def test_domain_completeness_is_checked_not_asserted_by_an_enumerator(monkeypatch, kind):
    problem = chon_problem()
    certificate = build_transport_certificate(problem)
    original = comp.colorings(problem.action.palette, problem.counts)
    if kind == "omitted":
        forged = original[:-1]
    elif kind == "duplicate":
        forged = original[:-1]+(original[0],)
    else:
        forged = tuple(tuple("untrusted" if c == "H" else c for c in row) for row in original)
    monkeypatch.setattr(comp, "colorings", lambda *args: forged)
    with pytest.raises(ValueError):
        verify_transport_certificate(certificate)


def test_true_relations_without_generated_group_reachability_are_insufficient():
    group = benzene_problem().action.group
    proof = make_group_proof(group)
    identity = Permutation.identity(group.degree)
    proof["generators"] = [list(identity.images)]
    proof["words"] = [[] for _ in group.elements]
    proof["transitions"] = [[i] for i in range(len(group.elements))]  # Every supplied g*1=g relation is true.
    proof["inverses"] = [group.elements.index(identity)]
    with pytest.raises(ValueError, match="reachability"):
        check_group_proof(group, proof)


def test_unused_local_case_still_requires_the_complete_transport_contract():
    value = build_transport_certificate(chon_problem(4, 0)).to_dict()
    value["scheme"]["cases"][0][1]["decoration"] = ["N", 0, False]  # OH is unused in this inventory.
    with pytest.raises(ValueError, match="obligations"):
        verify_transport_certificate(TransportCertificate.from_dict(value))


def test_persisted_conflicting_ontology_dependencies_cannot_be_certified():
    value = build_transport_certificate(chon_problem()).to_dict()
    a = dict(node_id="a", definition="A", requires=["b"], excludes=[])
    b = dict(node_id="b", definition="B", requires=["a"], excludes=[])
    value["problem"]["action"]["ontology"] = dict(version="1", taxonomies=[
        dict(taxonomy_id="one", nodes=[a, b], edges=[]), dict(taxonomy_id="overlap", nodes=[a, b], edges=[])])
    value["problem"]["action"]["membership_seeds"] = [[], [], [], []]
    with pytest.raises(ValueError, match="cycle"):
        verify_transport_certificate(TransportCertificate.from_dict(value))


@pytest.mark.parametrize("name,expected", [("benzene_dichloro", 3), ("tetrahedral_a4", 2), ("chon_c4_oh2", 4)])
def test_shipped_certificate_checks_the_same_existing_persisted_record(name, expected):
    root = Path(__file__).resolve().parents[1]
    certificate = TransportCertificate.load(root / "compositional_evidence" / (name+".v1.json"))
    record = legacy.SymmetryRecord.load(root / "symmetry_evidence" / (name+".v1.json"))
    proof = audit_with_transport(record, verify_transport_certificate(certificate))
    assert proof.structural_contract_classes == proof.group_orbits == expected
    assert not proof.prediction_reuse_authorized


def test_transport_does_not_assert_full_scaffold_symmetry_of_a_fixed_decorated_prefix():
    problem = chon_problem(4, 1)
    proof = verify_transport_certificate(build_transport_certificate(problem))
    source = SiteConfiguration(("OH", "H", "H", "H"))
    reverse = Permutation((3, 2, 1, 0))
    with pytest.raises(ValueError, match="site-action witness"):
        induced_atom_mapping(proof, source, source, reverse)
    target = _image(source, reverse)
    left, right = construct_configuration(problem, source), construct_configuration(problem, target)
    assert check_labeled_witness(left, right, induced_atom_mapping(proof, source, target, reverse))
