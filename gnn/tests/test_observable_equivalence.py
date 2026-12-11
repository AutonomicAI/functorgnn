"""Not a Contribution. Context-specific exact observables are not biological endpoints."""

from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
from itertools import permutations
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functor_gnn import observable_equivalence as obs
from functor_gnn.chemical_symmetry import benzene_problem, tetrahedral_problem, SiteConfiguration
from functor_gnn.compositional_symmetry import build_transport_certificate
from functor_gnn.finite_group import Permutation
from functor_gnn.molecular_geometry import LengthUnit, MolecularState3D
from functor_gnn.molecular_state import MolecularState
from functor_gnn.rigid_geometry import Translation, ProperRotation, create_chain, RigidChainRecord
from functor_gnn.accuracy_study import geometry_fixture
from functor_gnn.observable_equivalence import (
    EquivalenceScope, SiteObservableContext, GeometryObservableContext, ContextGroupEvidence,
    structural_assessment, unspecified_stereo_assessment, behavioral_assessment,
    squared_distances, oriented_volume6, context_group, site_preservation,
    rigid_observable_assessment, classification_counts,
)


def _move(c, p):
    output = [None]*len(c.labels)
    for i, j in enumerate(p.images):
        output[j] = c.labels[i]
    return SiteConfiguration(tuple(output))


def _leibniz_det(points):
    # Independent 3x3 determinant via all six terms, not the production expansion.
    edges = [[Fraction(points[i+1][j])-Fraction(points[0][j]) for j in range(3)] for i in range(3)]
    result = Fraction(0)
    for p in permutations(range(3)):
        parity = sum(p[i] > p[j] for i in range(3) for j in range(i+1, 3)) % 2
        term = edges[0][p[0]]*edges[1][p[1]]*edges[2][p[2]]
        result += -term if parity else term
    return result


def test_independent_gram_matrix_and_determinant_references():
    points = ((Fraction(1, 3), 2, -1), (0, -1, 4), (2, 3, 0), (-2, Fraction(1, 7), 1))
    gram = [[sum(Fraction(a)*Fraction(b) for a, b in zip(p, q)) for q in points] for p in points]
    reference = tuple(gram[i][i]+gram[j][j]-2*gram[i][j] for i in range(4) for j in range(i+1, 4))
    assert squared_distances(points) == reference
    assert oriented_volume6(points) == _leibniz_det(points)
    mirrored = tuple((-p[0], p[1], p[2]) for p in points)
    assert squared_distances(points) == squared_distances(mirrored)
    assert oriented_volume6(points) == -oriented_volume6(mirrored)


def test_scopes_cannot_be_promoted_and_missing_scientific_evidence_is_unknown():
    root = geometry_fixture()
    structural = structural_assessment(root.constitution, root.constitution)
    assert structural.scope is EquivalenceScope.STRUCTURAL and structural.status == "equivalent"
    assert unspecified_stereo_assessment(root.constitution, root.constitution).status == "unsupported"
    assert structural_assessment(root, root).status == "unsupported"  # No implicit coordinate/stereo downgrade.
    assert behavioral_assessment(endpoint="toxicity", context_ref="no-assay").status == "unsupported"
    assert not structural.prediction_reuse_authorized and not structural.biological_equivalence_established
    for endpoint, context in (("", "test"), ("binding", None)):
        with pytest.raises(ValueError):
            behavioral_assessment(endpoint=endpoint, context_ref=context)


def test_chiral_context_filters_s4_to_a4_and_retains_counterexamples():
    p = tetrahedral_problem(False)
    certificate = build_transport_certificate(p)
    inventory = context_group(certificate, SiteObservableContext("inventory", "counts"))
    context = SiteObservableContext("ideal-tetrahedral-handedness", "ideal:oriented-frame")
    evidence = context_group(certificate, context)
    assert len(inventory.group.elements) == 24 and len(evidence.group.elements) == 12
    assert len(evidence.exclusions) == 12
    # Independent sign: inversion count, not FiniteGroup.parity or determinant.
    for member in evidence.group.elements:
        assert sum(member.images[i] > member.images[j] for i in range(4) for j in range(i+1, 4)) % 2 == 0
    for member, source, target in evidence.exclusions:
        assert site_preservation(certificate, inventory, source, target, member).status == "equivalent"
        assert site_preservation(certificate, evidence, source, target, member).status == "not_equivalent"
        assert site_preservation(certificate, evidence, source, target, member, target_context=inventory.context).status == "unsupported"
    with pytest.raises(FrozenInstanceError):
        evidence.context = inventory.context
    with pytest.raises(ValueError):
        ContextGroupEvidence()


def test_fixed_external_site_breaks_benzene_symmetry_universally_not_just_at_one_input():
    p = benzene_problem()
    certificate = build_transport_certificate(p)
    context = SiteObservableContext("fixed-site-occupancy", "external:anchored", site=0, color="Cl")
    evidence = context_group(certificate, context)
    assert len(evidence.group.elements) == 2
    assert all(g.images[0] == 0 for g in evidence.group.elements)
    accidental = 0
    for member in p.action.group.elements:
        for source in p.configurations():
            target = _move(source, member)
            decision = site_preservation(certificate, evidence, source, target, member)
            same = (source.labels[0] == "Cl") == (target.labels[0] == "Cl")
            if member not in evidence.group.elements and same:
                assert decision.status == "unsupported" and decision.numerical_agreement
                accidental += 1
            elif not same:
                assert decision.status == "not_equivalent"
            else:
                assert decision.status == "equivalent"
    assert accidental == 70


@pytest.mark.parametrize("changes", [dict(observable="binding"), dict(version="future"), dict(context_ref=""),
                                     dict(site=0), dict(color="Cl"), dict(observable="fixed-site-occupancy"),
                                     dict(observable="fixed-site-occupancy", site=True, color="Cl")])
def test_site_context_contracts_fail_closed(changes):
    values = dict(observable="inventory", context_ref="test")
    values.update(changes)
    with pytest.raises(ValueError):
        SiteObservableContext(**values)


def test_unsupported_handedness_domains_and_anchors_are_not_approximated():
    for problem in (benzene_problem(), tetrahedral_problem(True, (2, 1, 1, 0))):
        with pytest.raises(ValueError):
            context_group(build_transport_certificate(problem), SiteObservableContext("ideal-tetrahedral-handedness", "test"))
    certificate = build_transport_certificate(benzene_problem())
    for ctx in (SiteObservableContext("fixed-site-occupancy", "test", site=6, color="Cl"),
                SiteObservableContext("fixed-site-occupancy", "test", site=0, color="unsupported-isotope")):
        with pytest.raises(ValueError):
            context_group(certificate, ctx)


def test_context_evidence_is_bound_to_full_certificate_bytes_and_definitions(monkeypatch):
    p = benzene_problem()
    certificate = build_transport_certificate(p)
    evidence = context_group(certificate, SiteObservableContext("inventory", "test"))
    c = p.configurations()[0]
    identity = Permutation.identity(6)
    for forged in (object(), object.__new__(ContextGroupEvidence)):
        with pytest.raises(ValueError):
            site_preservation(certificate, forged, c, c, identity)
    changed = build_transport_certificate(benzene_problem(3))
    monkeypatch.setattr(type(certificate), "digest", property(lambda self: evidence.certificate_digest))
    with pytest.raises(ValueError):
        site_preservation(changed, evidence, c, c, identity)
    with monkeypatch.context() as patch:
        patch.setattr(obs, "OBSERVABLE_VERSION", "future")
        with pytest.raises(ValueError):
            site_preservation(certificate, evidence, c, c, identity)
        with pytest.raises(ValueError):
            context_group(certificate, evidence.context)


def test_intrinsic_distances_and_oriented_volume_preserve_only_under_their_contracts():
    root = geometry_fixture()
    record = create_chain(root, (Translation((8., -4., 2.), root.unit), ProperRotation.from_quaternion((1, 0, 0, 1))))
    for name, atoms in (("squared-distances", ()), ("oriented-volume", (1, 2, 3, 4))):
        context = GeometryObservableContext(name, root.unit, root.provenance.frame_id, "synthetic:isolated", atoms=atoms)
        decision = rigid_observable_assessment(record, context)
        assert decision.status == "equivalent" and decision.mathematical_preservation and decision.numerical_agreement
        assert decision.scope is EquivalenceScope.GEOMETRIC
        assert not decision.prediction_reuse_authorized
        assert rigid_observable_assessment(record, context, replace(context, environment_ref="changed")).status == "unsupported"
        assert rigid_observable_assessment(record, replace(context, unit=LengthUnit.NANOMETER)).status == "unsupported"
        assert rigid_observable_assessment(record, replace(context, frame_ref="wrong-frame")).status == "unsupported"
        assert rigid_observable_assessment(record, replace(context, environment_ref="wrong-known-environment")).status == "unsupported"


def test_active_rigid_motion_is_not_a_symmetry_of_a_fixed_probe_unless_it_fixes_that_probe():
    root = geometry_fixture(tetrahedral=False)
    probe = GeometryObservableContext("fixed-probe-distance", root.unit, root.provenance.frame_id,
                                      "synthetic:isolated", atoms=(1,), probe=(Fraction(0),)*3)
    translation = create_chain(root, (Translation((1., 0., 0.), root.unit),))
    rotation = create_chain(root, (ProperRotation.from_quaternion((1, 0, 0, 1)),))
    assert rigid_observable_assessment(translation, probe).status == "not_equivalent"
    assert rigid_observable_assessment(rotation, probe).status == "equivalent"
    # Composition around a nonzero probe: translate to origin, rotate, translate back.
    nonzero_probe = replace(probe, probe=(Fraction(1), Fraction(0), Fraction(0)))
    around_probe = create_chain(root, (Translation((-1., 0., 0.), root.unit),
                                       ProperRotation.from_quaternion((1, 0, 0, 1)), Translation((1., 0., 0.), root.unit)))
    assert rigid_observable_assessment(around_probe, nonzero_probe).status == "equivalent"


def test_accidental_probe_equality_and_rounded_coordinates_abstain_not_infer_a_theorem():
    # Atom 1 is halfway between origins before and after translation: same
    # distance accidentally, but the active map does not fix the probe.
    root = geometry_fixture(tetrahedral=False, points=((0., 0., 0.), (-1., 0., 0.)))
    record = create_chain(root, (Translation((2., 0., 0.), root.unit),))
    context = GeometryObservableContext("fixed-probe-distance", root.unit, root.provenance.frame_id,
                                      "synthetic:isolated", atoms=(1,), probe=(Fraction(0),)*3)
    decision = rigid_observable_assessment(record, context)
    assert decision.status == "unsupported" and decision.numerical_agreement and not decision.mathematical_preservation
    # Coincident points retain exact zero distances after rounding, but the
    # current coordinate-realization proof is still not available.
    root = geometry_fixture(tetrahedral=False, points=((1., 0., 0.), (1., 0., 0.)))
    record = create_chain(root, (Translation((1e20, 0., 0.), root.unit),))
    context = GeometryObservableContext("squared-distances", root.unit, root.provenance.frame_id, "synthetic:isolated")
    decision = rigid_observable_assessment(record, context)
    assert decision.status == "unsupported" and decision.numerical_agreement


def test_roundoff_breaks_numerical_equality_without_breaking_the_ideal_theorem():
    root = geometry_fixture(tetrahedral=False)
    context = GeometryObservableContext("squared-distances", root.unit, root.provenance.frame_id, "synthetic:isolated")
    for operations in ((Translation((1e16, 0., 0.), root.unit), Translation((-1e16, 0., 0.), root.unit)),
                       (ProperRotation.from_quaternion((1, 2, 3, 4)),)):
        decision = rigid_observable_assessment(create_chain(root, operations), context)
        assert decision.status == "not_equivalent" and decision.mathematical_preservation and not decision.numerical_agreement


@pytest.mark.parametrize("changes", [dict(observable="toxicity"), dict(version="future"), dict(unit="angstrom"),
                                     dict(frame_ref=""), dict(environment_ref=None), dict(atoms=(True,)),
                                     dict(observable="oriented-volume", atoms=(0, 1, 1, 2)),
                                     dict(observable="oriented-volume", atoms=(0, 1, 2)),
                                     dict(observable="fixed-probe-distance", atoms=(1,), probe=(0., 0., 0.))])
def test_geometry_contexts_are_explicit_and_typed(changes):
    values = dict(observable="squared-distances", unit=LengthUnit.ANGSTROM, frame_ref="test", environment_ref="test")
    values.update(changes)
    with pytest.raises(ValueError):
        GeometryObservableContext(**values)


def test_false_equivalence_false_rejection_abstention_and_unknown_are_separate():
    rows = [dict(id="tp", reference_equal=True, decision="equivalent"),
            dict(id="tn", reference_equal=False, decision="not_equivalent"),
            dict(id="fp", reference_equal=False, decision="equivalent"),
            dict(id="fn", reference_equal=True, decision="not_equivalent"),
            dict(id="abstain-positive", reference_equal=True, decision="unsupported"),
            dict(id="abstain-negative", reference_equal=False, decision="unsupported"),
            dict(id="unknown", reference_equal=None, decision="unsupported"),
            dict(id="unscored", reference_equal=None, decision="equivalent")]
    result = classification_counts(rows)
    assert result["false_equivalence"] == result["false_rejection"] == 1
    assert result["unsupported_positive"] == result["unsupported_negative"] == 1
    assert result["unknown_reference"] == 2 and result["unscored_claims"] == 1
    assert result["answered_known"] == 4 and result["known_reference_coverage"] == 4/6
    assert classification_counts([])["known_reference_coverage"] is None
    for bad in (rows+[rows[0]], [dict(id="bad", reference_equal=1, decision="equivalent")],
                [dict(id="bad", reference_equal=True, decision="approximate")]):
        with pytest.raises(ValueError):
            classification_counts(bad)


def test_search_budget_exhaustion_is_abstention_not_false_rejection():
    root = geometry_fixture().constitution
    assert structural_assessment(root, root, max_states=1).status == "unsupported"
    assert structural_assessment(root, root).status == "equivalent"
    for budget in (True, 0, 1_000_001):
        with pytest.raises(ValueError):
            structural_assessment(root, root, max_states=budget)


def test_passive_joint_reference_change_is_not_silently_treated_as_an_active_fixed_probe_rule():
    root = geometry_fixture(tetrahedral=False)
    record = create_chain(root, (Translation((2., 0., 0.), root.unit),))
    source = GeometryObservableContext("fixed-probe-distance", root.unit, root.provenance.frame_id,
                                       "synthetic:isolated", atoms=(1,), probe=(Fraction(0),)*3)
    # Co-transforming the probe would preserve the relative distance, but that
    # is a DIFFERENT rule/context requiring explicit frame-transport evidence.
    target = replace(source, probe=(Fraction(2), Fraction(0), Fraction(0)))
    assert (Fraction(1)-source.probe[0])**2 == (Fraction(3)-target.probe[0])**2
    assert rigid_observable_assessment(record, source, target).status == "unsupported"


def test_nonrigid_atom_displacement_cannot_be_hidden_as_a_rigid_chain_operation():
    root = geometry_fixture(tetrahedral=False)
    value = create_chain(root, (Translation((0., 0., 0.), root.unit),)).to_dict()
    value["steps"][0]["operation"] = dict(kind="per-atom-jitter", atom=1, delta=[1e-16, 0., 0.])
    context = GeometryObservableContext("squared-distances", root.unit, root.provenance.frame_id, "synthetic:isolated")
    with pytest.raises(ValueError):
        rigid_observable_assessment(RigidChainRecord.from_dict(value), context)


def test_stale_observable_version_and_edited_checker_do_not_silently_validate(monkeypatch):
    root = geometry_fixture(tetrahedral=False)
    record = create_chain(root, (Translation((0., 0., 0.), root.unit),))
    context = GeometryObservableContext("squared-distances", root.unit, root.provenance.frame_id, "synthetic:isolated")
    with monkeypatch.context() as patch:
        patch.setattr(obs, "OBSERVABLE_VERSION", "future")
        with pytest.raises(ValueError):
            rigid_observable_assessment(record, context)
    read = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: read(p)+(b"\n# changed" if p.name == "observable_equivalence.py" else b""))
    with pytest.raises(ValueError, match="since import"):
        rigid_observable_assessment(record, context)
