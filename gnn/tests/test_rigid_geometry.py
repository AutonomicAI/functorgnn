"""Not a Contribution. Mathematical rigid invariance is not FP/chemical identity."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functor_gnn import rigid_geometry as geometry
from functor_gnn.molecular_geometry import MolecularState3D, LengthUnit
from functor_gnn.molecular_state import MolecularState, AtomState
from functor_gnn.equivalence_registry import candidate_fingerprint
from functor_gnn.rigid_geometry import (
    ProperRotation, Translation, apply_transform, create_chain, verify_chain,
    RigidChainRecord, VerifiedRigidChain, VerifiedDistances, GeometricTransfer,
    exact_squared_distances, verify_distances, reuse_exact_distances, binary64_squared_distances,
    load_verified_chain,
)
from test_molecular_geometry import state3d


def operations():
    return (Translation((8., -4., 2.), LengthUnit.ANGSTROM),
            ProperRotation.from_quaternion((1, 0, 0, 1)),
            Translation((-3., 5., 7.), LengthUnit.ANGSTROM))


def record():
    return create_chain(state3d(), operations())


def mutate(mutation):
    value = record().to_dict()
    mutation(value)
    return RigidChainRecord.from_dict(value)


@pytest.mark.parametrize("q", [(1, 0, 0, 0), (1, 0, 0, 1), (1, 2, 3, 4), (0, 1, 0, 0), (-2, 3, -4, 5)])
def test_exact_so3_quaternions_preserve_ideal_distances(q):
    rotation = ProperRotation.from_quaternion(q)
    a, b = ((Fraction(1, 3), Fraction(-4), Fraction(2, 9)), (Fraction(-2), Fraction(7), Fraction(11)))
    transform = lambda p: tuple(sum((v*x for v, x in zip(row, p)), Fraction(0)) for row in rotation.matrix)
    squared = lambda a, b: sum((x-y)**2 for x, y in zip(a, b))
    assert squared(a, b) == squared(transform(a), transform(b))
    assert all(type(v) is Fraction for row in rotation.matrix for v in row)
    with pytest.raises(FrozenInstanceError):
        rotation.matrix = ()


@pytest.mark.parametrize("matrix", [
    ((-1, 0, 0), (0, 1, 0), (0, 0, 1)),  # Reflection.
    ((1, 1, 0), (0, 1, 0), (0, 0, 1)),   # Shear.
    ((2, 0, 0), (0, 2, 0), (0, 0, 2)),   # Scale.
    ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)),
    ((True, 0, 0), (0, 1, 0), (0, 0, 1)),
    ((Fraction(2**129), 0, 0), (0, 1, 0), (0, 0, 1)),
    ((1, 0), (0, 1)), [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    ((Fraction(10**12-1, 10**12), 0, 0), (0, 1, 0), (0, 0, 1)),  # Not close-enough.
])
def test_invalid_or_approximate_rotations_rejected(matrix):
    with pytest.raises(ValueError):
        ProperRotation(matrix)


@pytest.mark.parametrize("q", [(0, 0, 0, 0), (1., 0, 0, 0), (True, 0, 0, 0), (1, 0, 0), (10**7, 0, 0, 0), [1, 0, 0, 0]])
def test_invalid_quaternions(q):
    with pytest.raises(ValueError):
        ProperRotation.from_quaternion(q)


@pytest.mark.parametrize("offset,unit", [((0., 1.), LengthUnit.ANGSTROM), ((True, 1., 0.), LengthUnit.ANGSTROM),
                                        ((float("inf"), 0., 0.), LengthUnit.ANGSTROM), ((0., 0., 0.), "angstrom")])
def test_invalid_translations(offset, unit):
    with pytest.raises(ValueError):
        Translation(offset, unit)


def test_active_ordered_chain_preserves_constitution_and_replays_independently(monkeypatch, tmp_path):
    original = record()
    path = tmp_path / "chain.json"
    original.save(path)
    loaded = RigidChainRecord.load(path)
    assert loaded == original

    def forbidden(*a, **kw):
        raise AssertionError("Replay called the producer.")

    monkeypatch.setattr(geometry, "apply_transform", forbidden)
    monkeypatch.setattr(geometry, "_output", forbidden)
    checked = verify_chain(loaded)
    assert checked.step_coordinates_exact == (True, True, True)
    assert checked.source == state3d()
    assert checked.source.constitution == checked.target.constitution
    assert checked.target.coordinates == ((1., 13., 9.), (1., 14., 9.), (0., 13., 9.))
    assert checked.source.conformer_id == checked.target.conformer_id  # Label lineage only.
    assert not checked.prediction_reuse_authorized
    assert not checked.behavioral_equivalence_established
    assert not checked.conformational_equivalence_established
    assert not checked.binding_equivalence_established
    assert exact_squared_distances(checked.source).values == exact_squared_distances(checked.target).values
    with pytest.raises(FrozenInstanceError):
        checked.target_digest = "changed"
    with pytest.raises(ValueError):
        candidate_fingerprint(checked.target)  # Existing schema-1 registry stays closed.


@pytest.mark.parametrize("mutation", [
    lambda v: v.update(version="future"),
    lambda v: v["definitions"].update(checker="old"),
    lambda v: v["definitions"].update(source_digest="0"*64),
    lambda v: v["definitions"].update(observable="binary64-distance"),
    lambda v: v["steps"][0].update(input_digest="0"*64),
    lambda v: v["steps"][0]["operation"].update(unit="nanometer"),
    lambda v: v["steps"][0]["operation"]["offset"].__setitem__(0, 9.),
    lambda v: v["steps"][0]["operation"].update(verified=True),
    lambda v: v["steps"][0]["operation"].update(kind="conformer-generation"),
    lambda v: v["steps"][0]["output"]["coordinates"][0].__setitem__(0, 9.),
    lambda v: v["steps"][0]["output"]["constitution"]["atoms"][0].update(symbol="N"),
    lambda v: v["steps"][0]["output"]["constitution"]["bonds"][0].update(kind="double"),
    lambda v: v["steps"][0]["output"]["constitution"].update(environment_ref="other"),
    lambda v: v["steps"][0]["output"].update(conformer_id="other"),
    lambda v: v["steps"][0]["output"].update(unit="nanometer"),
    lambda v: v["steps"][0]["output"]["provenance"].update(parent_state_digest="0"*64),
    lambda v: v["steps"][0]["output"]["provenance"].update(source_id="fabricated"),
    lambda v: v["steps"][1]["operation"]["matrix"][0][1].__setitem__(0, 1),  # Reflection.
    lambda v: v["steps"][1]["operation"]["matrix"][0][1].__setitem__(1, 0),
    lambda v: v["steps"][1]["operation"]["matrix"][0][1].__setitem__(0, True),
    lambda v: v["steps"][1]["operation"]["matrix"][0].__setitem__(0, [0, 2]),  # Noncanonical rational.
    lambda v: v["steps"].reverse(),
    lambda v: v.update(verified=True),
])
def test_tampering_fails_independent_replay_even_with_new_checksum(mutation, tmp_path):
    with pytest.raises((ValueError, TypeError)):
        forged = mutate(mutation)
        # Save generates a VALID checksum; replay must still reject false claims.
        forged.save(tmp_path / "forged.json")
        verify_chain(RigidChainRecord.load(tmp_path / "forged.json"))


def test_checksum_corruption_and_malformed_persistence(tmp_path):
    path = tmp_path / "chain.json"
    record().save(path)
    value = json.loads(path.read_text())
    value["payload"]["root"]["coordinates"][0][0] = 4.
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="checksum"):
        RigidChainRecord.load(path)
    for raw in ('{"payload":{},"payload":{},"sha256":"x"}', '{"payload":NaN}', '{', '\udcff'):
        if raw == '\udcff':
            path.write_bytes(b"\xff")
        else:
            path.write_text(raw)
        with pytest.raises(ValueError):
            RigidChainRecord.load(path)
    path.write_bytes(b" "*(geometry.MAX_BYTES+1))
    with pytest.raises(ValueError, match="budget"):
        RigidChainRecord.load(path)


def test_units_and_overflow_fail_closed():
    with pytest.raises(ValueError, match="unit"):
        apply_transform(state3d(), Translation((0., 0., 0.), LengthUnit.NANOMETER))
    huge = replace(state3d(), coordinates=((1e308, 0., 0.),)*3)
    with pytest.raises(ValueError, match="finite"):
        apply_transform(huge, Translation((1e308, 0., 0.), LengthUnit.ANGSTROM))
    for ops in ((), [], operations()*11, (object(),)):
        with pytest.raises(ValueError):
            create_chain(state3d(), ops)


def test_chain_composition_order_inverse_and_nanometer_support():
    source = state3d(unit=LengthUnit.NANOMETER)
    move = Translation((4., -2., 1.), LengthUnit.NANOMETER)
    inverse = Translation((-4., 2., -1.), LengthUnit.NANOMETER)
    rotated = ProperRotation.from_quaternion((1, 0, 0, 1))
    restored = verify_chain(create_chain(source, (move, inverse)))
    assert restored.target.coordinates == source.coordinates
    assert restored.final_coordinates_exact
    before = verify_chain(create_chain(source, (move, rotated)))
    after = verify_chain(create_chain(source, (rotated, move)))
    assert before.target.coordinates != after.target.coordinates
    for chain in (before, after):
        distances = verify_distances(source, exact_squared_distances(source))
        assert reuse_exact_distances(chain, distances).observable.unit_squared == "nanometer^2"
        assert chain.ideal_distance_invariance_proved
        assert chain.stored_target_rigid_realization_verified


def test_source_definition_change_invalidates_preverified_evidence(monkeypatch):
    checked = verify_chain(record())
    distances = verify_distances(checked.source, exact_squared_distances(checked.source))
    old = geometry.definitions()
    monkeypatch.setattr(geometry, "definitions", lambda: dict(old, source_digest="f"*64))
    with pytest.raises(ValueError, match="Stale"):
        reuse_exact_distances(checked, distances)


def test_disk_code_edits_require_restart_not_just_new_self_declared_evidence(monkeypatch):
    checked = verify_chain(record())
    distances = verify_distances(checked.source, exact_squared_distances(checked.source))
    read = Path.read_bytes

    def edited(path):
        result = read(path)
        return result+b"\n# edited since import\n" if path.name == "rigid_geometry.py" else result

    monkeypatch.setattr(Path, "read_bytes", edited)
    with pytest.raises(ValueError, match="since import"):
        reuse_exact_distances(checked, distances)
    with pytest.raises(ValueError, match="since import"):
        create_chain(state3d(), operations())


def test_rounded_general_rotation_is_not_exact_target_authority():
    checked = verify_chain(create_chain(state3d(), (ProperRotation.from_quaternion((1, 2, 3, 4)),)))
    assert not checked.final_coordinates_exact
    source = verify_distances(checked.source, exact_squared_distances(checked.source))
    assert source.observable.values != exact_squared_distances(checked.target).values
    with pytest.raises(ValueError, match="Rounded"):
        reuse_exact_distances(checked, source)


def test_large_translation_collapses_points_despite_mathematical_invariance():
    checked = verify_chain(create_chain(state3d(), (Translation((1e20, 1e20, 1e20), LengthUnit.ANGSTROM),)))
    assert len(set(checked.target.coordinates)) == 1
    assert not checked.final_coordinates_exact
    assert exact_squared_distances(checked.target).values == (0, 0, 0)
    with pytest.raises(ValueError, match="Rounded"):
        reuse_exact_distances(checked, verify_distances(checked.source, exact_squared_distances(checked.source)))


def test_floating_accumulation_can_change_even_when_coordinates_realize_exact_rotation():
    # SO(3) cyclic axis permutation: exact coordinates, different addition order.
    source = state3d(constitution=MolecularState((AtomState("H"),)*2, ()), coordinates=((0., 0., 0.), (1e8, 1., 1.)))
    rotation = ProperRotation(((0, 1, 0), (0, 0, 1), (1, 0, 0)))
    checked = verify_chain(create_chain(source, (rotation,)))
    assert checked.final_coordinates_exact
    assert binary64_squared_distances(source) == (1e16,)
    assert binary64_squared_distances(checked.target) == (1e16+2,)
    exact = exact_squared_distances(source)
    assert exact.values == (Fraction(10**16+2),)
    result = reuse_exact_distances(checked, verify_distances(source, exact))
    assert result.observable.values == exact_squared_distances(checked.target).values
    assert result.observable_semantics == "exact-pairwise-squared-distance-v1"
    assert not result.prediction_reuse_authorized


def test_no_quadratic_recomputation_on_authorized_transfer(monkeypatch):
    checked = verify_chain(record())
    direct = exact_squared_distances(checked.source)
    distances = verify_distances(checked.source, direct)

    def forbidden(*a, **kw):
        raise AssertionError("No direct recomputation on geometric transfer.")

    monkeypatch.setattr(geometry, "exact_squared_distances", forbidden)
    monkeypatch.setattr(geometry, "verify_distances", forbidden)
    result = reuse_exact_distances(checked, distances)
    assert result.geometric_reuse_authorized
    assert result.observable is direct
    assert result.observable.values is direct.values
    assert result.target_digest == checked.target_digest
    assert result.observable.source_digest == checked.source_digest  # Never relabel origin.


def test_observable_checker_is_independent(monkeypatch):
    source = state3d()
    observable = exact_squared_distances(source)
    monkeypatch.setattr(geometry, "exact_squared_distances", lambda *a: (_ for _ in ()).throw(AssertionError()))
    assert verify_distances(source, observable).observable == observable


@pytest.mark.parametrize("changes", [
    {"source_digest": "0"*64}, {"version": "float64"}, {"unit_squared": "nanometer^2"}, {"atom_count": True},
    {"values": (Fraction(99), Fraction(1), Fraction(2))}, {"values": (Fraction(1),)},
    {"values": (1., 1., 2.)}, {"values": [Fraction(1), Fraction(1), Fraction(2)]},
    {"values": (Fraction(-1), Fraction(1), Fraction(2))},
])
def test_forged_observable_values_cannot_authorize_reuse(changes):
    source = state3d()
    with pytest.raises(ValueError):
        verify_distances(source, replace(exact_squared_distances(source), **changes))


def test_forged_evidence_and_stale_versions_fail_closed(monkeypatch):
    original = record()
    checked = verify_chain(record())
    distances = verify_distances(checked.source, exact_squared_distances(checked.source))
    for cls in (VerifiedRigidChain, VerifiedDistances, GeometricTransfer):
        with pytest.raises(ValueError):
            cls()
    for chain, observable in ((object(), distances), (checked, object()),
                              (object.__new__(VerifiedRigidChain), distances),
                              (checked, object.__new__(VerifiedDistances))):
        with pytest.raises(ValueError):
            reuse_exact_distances(chain, observable)
    for version in ("CHAIN_VERSION", "CHECKER_VERSION", "OBSERVABLE_VERSION", "RELATION_VERSION"):
        with monkeypatch.context() as patch:
            patch.setattr(geometry, version, "future")
            with pytest.raises(ValueError, match="Stale"):
                reuse_exact_distances(checked, distances)
            with pytest.raises(ValueError, match="Stale"):
                verify_chain(original)


def test_same_conformer_label_does_not_allow_transfer_from_other_state():
    checked = verify_chain(record())
    other = replace(checked.source, coordinates=((2., 0., 0.),)+checked.source.coordinates[1:])
    with pytest.raises(ValueError, match="different ordered source"):
        reuse_exact_distances(checked, verify_distances(other, exact_squared_distances(other)))
    # Even an isomorphic atom reordering needs its own explicitly aligned evidence.
    reordered = replace(checked.source, coordinates=tuple(reversed(checked.source.coordinates)))
    with pytest.raises(ValueError):
        reuse_exact_distances(checked, verify_distances(reordered, exact_squared_distances(reordered)))


def test_zero_signed_zero_and_degenerate_points_are_geometric_not_chemical_claims():
    source = replace(state3d(), coordinates=((-0., 0., 0.),)*3)
    checked = verify_chain(create_chain(source, (ProperRotation.from_quaternion((1, 0, 0, 0)),)))
    assert checked.final_coordinates_exact
    assert exact_squared_distances(checked.target).values == (0, 0, 0)
    assert not checked.conformational_equivalence_established
    value = create_chain(source, (Translation((-0., -0., -0.), LengthUnit.ANGSTROM),)).to_dict()
    assert value["steps"][0]["output"]["coordinates"][0][0] == -0.
    value["steps"][0]["output"]["coordinates"][0][0] = 0.
    with pytest.raises(ValueError, match="replay"):
        verify_chain(RigidChainRecord.from_dict(value))


def test_concurrent_readers_and_atomic_record_replacements(tmp_path):
    path = tmp_path / "chain.json"
    original = record()
    original.save(path)
    proof = verify_chain(original)
    distances = verify_distances(proof.source, exact_squared_distances(proof.source))

    def run(i):
        if i % 3 == 0:
            original.save(path)
        checked = verify_chain(RigidChainRecord.load(path))
        return reuse_exact_distances(checked, distances).target_digest

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert set(pool.map(run, range(24))) == {proof.target_digest}


def test_persisted_example_requires_current_definitions_and_independent_check():
    path = Path(__file__).resolve().parents[1] / "transformations" / "water_rigid.v1.json"
    proof = load_verified_chain(path)
    assert proof.final_coordinates_exact
    assert len(proof.source.constitution.atoms) == 3
    assert proof.source.provenance.method == "synthetic-not-physical"
    observable = exact_squared_distances(proof.source)
    result = reuse_exact_distances(proof, verify_distances(proof.source, observable))
    assert result.observable.values == exact_squared_distances(proof.target).values


def test_geometry_never_calls_numerical_prediction_authorization(monkeypatch):
    from functor_gnn import reuse_validation
    from functor_gnn.model import FunctorGNN

    def forbidden(*args, **kwargs):
        raise AssertionError("Geometric evidence cannot invoke or replace prediction certification.")

    assert reuse_validation._semantics_digest() == reuse_validation.REVIEWED_SEMANTICS
    monkeypatch.setattr(FunctorGNN, "forward", forbidden)
    monkeypatch.setattr(reuse_validation, "build_validation_artifact", forbidden)
    monkeypatch.setattr(reuse_validation, "authorize_inference_reuse", forbidden)
    proof = verify_chain(record())
    result = reuse_exact_distances(proof, verify_distances(proof.source, exact_squared_distances(proof.source)))
    assert not result.prediction_reuse_authorized
