"""Not a Contribution. Exact orientation, persistence and fail-closed controls."""
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
from itertools import permutations
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functor_gnn import stereo_state as ss
from functor_gnn.stereo_validation import assigned_fixture, abstention_fixtures
from functor_gnn.chemical_grammar import ReindexMap
from functor_gnn.molecular_state import MolecularState, AtomState, BondState
from functor_gnn.molecular_geometry import MolecularState3D
from functor_gnn.rigid_geometry import (ProperRotation, Translation, RigidChainRecord,
                                      create_chain, verify_chain)
from functor_gnn.stereo_preparation import canonical_stereo_key, canonicalize_stereo_state


def assign(geometry, ids=None, bound=Fraction(0), **kwargs):
    return ss.StereoMolecularState.from_geometry(geometry, ids or tuple(f'a:{i}' for i in range(5)),
                source_ref='test:synthetic-not-a-conformer', coordinate_error_bound=bound, **kwargs)


def test_versioned_immutable_full_roundtrip_and_unspecified_is_not_assigned():
    s = assigned_fixture()
    assert s.schema_version == '3' and s.stereo_status == 'assigned'
    assert ss.StereoMolecularState.from_dict(json.loads(json.dumps(s.to_dict()))) == s
    assert s.canonical_orientation == -1
    unknown = ss.StereoMolecularState(s.constitution, s.atom_ids, geometry=s.geometry)
    assert unknown.stereo_status == 'unspecified' and unknown.tetrahedra == ()
    assert canonical_stereo_key(unknown) != canonical_stereo_key(s)
    with pytest.raises(ss.StereoAbstention):
        _ = unknown.canonical_orientation
    with pytest.raises(FrozenInstanceError):
        s.stereo_status = 'unspecified'
    for loader in (MolecularState.from_dict, MolecularState3D.from_dict):
        with pytest.raises(ValueError):
            loader(s.to_dict())
    assert not hasattr(s, 'to_graph')  # no implicit information-losing adapter


@pytest.mark.parametrize('p', list(permutations(range(5))))
def test_all_atom_reindexings_keep_identity_handedness_and_geometry_witness(p):
    s = assigned_fixture()
    r = s.reindex(ReindexMap(p))
    restored = ss.StereoMolecularState.from_dict(r.to_dict())
    assert restored.canonical_orientation == s.canonical_orientation
    assert restored.atom_ids == tuple(s.atom_ids[i] for i in p)
    assert restored.geometry.coordinates == tuple(s.geometry.coordinates[i] for i in p)
    assert restored.tetrahedra[0].center_id == s.tetrahedra[0].center_id
    assert restored.tetrahedra[0].neighbor_ids == s.tetrahedra[0].neighbor_ids
    assert restored.tetrahedra[0].provenance.geometry_digest == restored.geometry.digest
    assert canonical_stereo_key(restored) == canonical_stereo_key(s)
    canonical = canonicalize_stereo_state(restored)
    assert canonical.canonical_orientation == s.canonical_orientation
    assert canonical_stereo_key(canonical) == canonical_stereo_key(s)
    inverse = tuple(p.index(i) for i in range(5))
    back = restored.reindex(ReindexMap(inverse))
    assert back.atom_ids == s.atom_ids and back.geometry.coordinates == s.geometry.coordinates
    if p != tuple(range(5)):
        assert restored.digest != s.digest  # lineage retained, not mistaken for class identity
        assert restored.tetrahedra[0].provenance.parent_stereo_digest == s.digest


@pytest.mark.parametrize('p', list(permutations(range(4))))
def test_neighbor_order_is_an_orientation_convention_not_atom_index_parity(p):
    s = assigned_fixture()
    n = s.tetrahedra[0].neighbor_ids
    r = assign(s.geometry, s.atom_ids, neighbor_ids=tuple(n[i] for i in p))
    parity = (-1)**sum(p[i] > p[j] for i in range(4) for j in range(i+1, 4))
    assert r.tetrahedra[0].orientation == s.tetrahedra[0].orientation * parity
    assert r.canonical_orientation == s.canonical_orientation
    assert canonical_stereo_key(r) == canonical_stereo_key(s)


def test_renamed_ids_and_provenance_do_not_change_stereo_class_but_bindings_change():
    s = assigned_fixture()
    other = assign(s.geometry, tuple(f'renamed:{i}' for i in range(5)))
    assert s.digest != other.digest
    assert canonical_stereo_key(s) == canonical_stereo_key(other)
    assert s.canonical_orientation == other.canonical_orientation
    mirror = assigned_fixture(True)
    assert mirror.constitution == s.constitution
    assert mirror.canonical_orientation == -s.canonical_orientation
    assert canonical_stereo_key(s) != canonical_stereo_key(mirror)


@pytest.mark.parametrize('name', list(abstention_fixtures()))
def test_unsupported_symmetric_and_ambiguous_geometry_abstains(name):
    geometry, bound = abstention_fixtures()[name]
    with pytest.raises(ss.StereoAbstention):
        assign(geometry, bound=bound)


@pytest.mark.parametrize('kind', ['charge', 'aromatic', 'double', 'connectivity', 'not_applicable', 'element'])
def test_chemistry_outside_exact_validated_profile_cannot_be_assigned(kind):
    s = assigned_fixture()
    base = s.constitution
    if kind in ('charge', 'aromatic', 'element'):
        atom = replace(base.atoms[1], **{'charge': {'formal_charge': 1}, 'aromatic': {'aromatic': True},
                                       'element': {'symbol': 'O'}}[kind])
        base = replace(base, atoms=(base.atoms[0], atom)+base.atoms[2:])
    elif kind == 'double':
        base = replace(base, bonds=(replace(base.bonds[0], kind='double'),)+base.bonds[1:])
    elif kind == 'connectivity':
        base = replace(base, bonds=(BondState(1, 2, 'single'),)+base.bonds[1:])
    else:
        base = replace(base, stereochemistry='not_applicable')
    with pytest.raises(ss.StereoAbstention):
        assign(replace(s.geometry, constitution=base))


@pytest.mark.parametrize('bound', [None, 0, 0., -1, Fraction(-1), True, Fraction(1, 2**4097)])
def test_explicit_bounded_rational_coordinate_uncertainty_required(bound):
    with pytest.raises(ss.StereoAbstention):
        assign(assigned_fixture().geometry, bound=bound)


@pytest.mark.parametrize('ids', [('x',)*5, ('a','b','c','d'), ('a','b','c','d',1), ('a','b','c','d',[]),
                                ('a','b','c','d',' '), ['a','b','c','d','e']])
def test_malformed_stable_identities_fail_closed(ids):
    with pytest.raises(ss.StereoAbstention):
        ss.StereoMolecularState(assigned_fixture().constitution, ids)


@pytest.mark.parametrize('case', ['schema', 'profile', 'extra', 'sign', 'bool_sign', 'neighbor', 'convention',
                                 'method', 'policy', 'digest', 'uncertainty', 'noncanonical', 'status', 'missing_geometry', 'mirror_geometry'])
def test_persisted_stereo_tampering_cannot_pass_replay(case):
    value = assigned_fixture().to_dict()
    t = value['tetrahedra'][0]
    if case == 'schema': value['schema_version'] = '4'
    elif case == 'profile': value['stereo_profile'] = 'general-CIP'
    elif case == 'extra': value['E/Z'] = 'E'
    elif case == 'sign': t['orientation'] *= -1
    elif case == 'bool_sign': t['orientation'] = True
    elif case == 'neighbor': t['neighbor_ids'][0] = t['neighbor_ids'][1]
    elif case == 'convention': t['convention'] = 'unversioned'
    elif case == 'method': t['provenance']['method'] = 'self-declared'
    elif case == 'policy': t['provenance']['geometry_policy'] = 'tolerance'
    elif case == 'digest': t['provenance']['geometry_digest'] = '0'*64
    elif case == 'uncertainty': t['provenance']['coordinate_error_bound'] = [1, 1]
    elif case == 'noncanonical': t['provenance']['coordinate_error_bound'] = [0, 2]
    elif case == 'status': value['stereo_status'] = 'unspecified'
    elif case == 'missing_geometry': value['geometry'] = None
    else:
        value['geometry'] = assigned_fixture(True).geometry.to_dict()
        # Recompute the untrusted digest: chemistry replay still rejects forged sign.
        t['provenance']['geometry_digest'] = assigned_fixture(True).geometry.digest
    with pytest.raises(ValueError):
        ss.StereoMolecularState.from_dict(value)


def test_exact_interval_sign_agrees_with_independent_expanded_determinant():
    points = assigned_fixture().geometry.coordinates[1:]
    a, b, c = [tuple(Fraction(p[j])-Fraction(points[0][j]) for j in range(3)) for p in points[1:]]
    direct = a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0])
    assert ss._determinant_interval(points, Fraction(0)) == (direct, direct)
    lo, hi = ss._determinant_interval(points, Fraction(1, 100))
    # Sample independent corners inside the declared error box.
    for axis in range(3):
        for direction in (-1, 1):
            shifted = [list(p) for p in points]
            shifted[axis][axis] += Fraction(direction, 100)
            d, _ = ss._determinant_interval(shifted, Fraction(0))
            assert lo <= d <= hi


def test_inside_test_rejects_center_outside_even_when_volume_separation_passes():
    s = assigned_fixture()
    coordinates = ((1.5,0.,0.),)+s.geometry.coordinates[1:]
    with pytest.raises(ss.StereoAbstention, match='outside/ambiguous'):
        assign(replace(s.geometry, coordinates=coordinates))


def test_proper_rotation_and_translation_transport_but_reflection_is_not_rotation():
    s = assigned_fixture()
    rotation = ProperRotation.from_quaternion((1,0,0,1))
    record = create_chain(s.geometry, (rotation, Translation((2.,-1.,0.), s.geometry.unit)))
    result = ss.transport_stereo_rigid(s, record)
    assert result.canonical_orientation == s.canonical_orientation
    assert result.tetrahedra[0].provenance.parent_stereo_digest == s.digest
    with pytest.raises(ValueError, match='proper rotations'):
        ProperRotation(((-1,0,0), (0,1,0), (0,0,1)))
    forged = record.to_dict()
    forged['steps'][0]['operation']['matrix'] = [[[-1,1],[0,1],[0,1]], [[0,1],[1,1],[0,1]], [[0,1],[0,1],[1,1]]]
    with pytest.raises(ValueError):
        ss.transport_stereo_rigid(s, RigidChainRecord.from_dict(forged))
    with pytest.raises(ss.StereoAbstention):
        ss.transport_stereo_rigid(assigned_fixture(True), record)


def test_rounded_rotation_abstains_and_nonzero_uncertainty_is_propagated_conservatively():
    s = assigned_fixture()
    rounded = create_chain(s.geometry, (ProperRotation.from_quaternion((1,2,3,4)),))
    assert not verify_chain(rounded).final_coordinates_exact
    with pytest.raises(ss.StereoAbstention, match='rounded/foreign'):
        ss.transport_stereo_rigid(s, rounded)
    # This non-axis rational rotation acts exactly on coordinates scaled by5.
    geometry = replace(s.geometry, coordinates=tuple(tuple(5*x for x in row) for row in s.geometry.coordinates))
    uncertain = assign(geometry, bound=Fraction(1, 10000))
    rotation = ProperRotation.from_quaternion((2,0,0,1))  # row sums 7/5
    chain = create_chain(geometry, (rotation,))
    assert verify_chain(chain).final_coordinates_exact
    out = ss.transport_stereo_rigid(uncertain, chain)
    assert out.tetrahedra[0].provenance.coordinate_error_bound == Fraction(7, 50000)
    assert out.canonical_orientation == uncertain.canonical_orientation


def test_stale_stereo_definitions_fail_closed(monkeypatch):
    original = Path.read_bytes
    monkeypatch.setattr(Path, 'read_bytes', lambda p: original(p)+(b' ' if p.name == 'stereo_state.py' else b''))
    with pytest.raises(ss.StereoAbstention, match='changed since import'):
        ss.definitions()
