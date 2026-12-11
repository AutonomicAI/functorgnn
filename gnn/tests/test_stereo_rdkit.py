"""Not a Contribution. Optional chemically independent references, never cache authority."""
from dataclasses import replace
from fractions import Fraction
import builtins
import importlib.util
from pathlib import Path
import random
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functor_gnn import stereo_rdkit as ref
from functor_gnn.stereo_state import StereoMolecularState, StereoAbstention
from functor_gnn.stereo_validation import assigned_fixture, abstention_fixtures
from functor_gnn.chemical_grammar import ReindexMap

has_rdkit = importlib.util.find_spec('rdkit') is not None
requires_reference = pytest.mark.skipif(not has_rdkit, reason='optional independent RDKit reference is not installed')


@requires_reference
def test_independent_isomeric_smiles_and_raw3d_controls_agree_without_local_tags():
    controls = ref.smiles_references()
    assert controls['reference_version'] == ref.REFERENCE_VERSION
    molecules = controls['molecules']
    assert {m['centers'][0]['assignment'] for m in molecules} == {'R','S'}
    assert molecules[0]['constitution_smiles'] == molecules[1]['constitution_smiles']
    assert molecules[0]['isomeric_smiles'] != molecules[1]['isomeric_smiles']
    for mirror in (False, True):
        s = assigned_fixture(mirror)
        actual = ref.geometry_reference(s.geometry)
        assert actual['centers'] == [{'atom': 0, 'assignment': 'R' if mirror else 'S'}]
        assert actual['constitution_smiles'] == molecules[0]['constitution_smiles']
        with pytest.raises(ValueError): ref.geometry_reference(s)  # no importing local chiral tags


@requires_reference
@pytest.mark.parametrize('p', [(0,1,2,3,4), (4,3,2,1,0), (2,0,4,1,3), (0,2,1,3,4)])
@pytest.mark.parametrize('mirror', [False, True])
def test_reference_perceives_same_assignment_under_odd_and_even_atom_reindexings(p, mirror):
    s = assigned_fixture(mirror).reindex(ReindexMap(p))
    answer = ref.geometry_reference(s.geometry, bond_order=(3,1,0,2))
    assert answer['centers'] == [{'atom': p.index(0), 'assignment': 'R' if mirror else 'S'}]
    assert s.canonical_orientation == (1 if mirror else -1)


@requires_reference
def test_reference_symmetric_and_degenerate_geometries_are_not_used_to_force_assignment():
    cases = abstention_fixtures()
    assert ref.geometry_reference(cases['symmetric_ligands'][0])['centers'] == []
    for name in ('planar','poorly_separated','coincident'):
        assert ref.geometry_reference(cases[name][0])['centers'] == [{'atom': 0, 'assignment': '?'}]
    for name, (geometry,bound) in cases.items():
        with pytest.raises(StereoAbstention):
            StereoMolecularState.from_geometry(geometry, tuple(str(i) for i in range(5)),
                                               source_ref='test:adversarial', coordinate_error_bound=bound)
    # RDKit may assign from nominal coordinates while the uncertainty-aware
    # local policy abstains. Report, do not count this as accepted-case agreement.
    assert ref.geometry_reference(cases['uncertain_orientation'][0])['centers'][0]['assignment'] == 'S'


@requires_reference
def test_reference_seeded_regular_distortions_and_mirrors():
    rng = random.Random(20261211)
    s = assigned_fixture()
    for i in range(24):
        # Independent positive determinant affine shear/translation, not
        # claimed to preserve interatomic distances or conformer identity.
        shear = Fraction(rng.randrange(-4,5), 16)
        offset = tuple(rng.randrange(-3,4) for _ in range(3))
        coords = tuple((x+float(shear)*y+offset[0], y+offset[1], z+offset[2]) for x,y,z in s.geometry.coordinates)
        for mirror in (False, True):
            points = tuple((-x,y,z) if mirror else (x,y,z) for x,y,z in coords)
            geometry = replace(s.geometry, coordinates=points)
            local = StereoMolecularState.from_geometry(geometry, s.atom_ids, source_ref=f'test:shear:{i}',
                                                      coordinate_error_bound=Fraction(0))
            answer = ref.geometry_reference(geometry)
            assert answer['centers'] == [{'atom':0, 'assignment': 'R' if mirror else 'S'}]
            assert local.canonical_orientation == (1 if mirror else -1)


@pytest.mark.parametrize('order', [(0,0,1,2), (0,1,2), (0,1,2,4), [0,1,2,3], (False,1,2,3)])
@requires_reference
def test_reference_rejects_nonbijective_or_untyped_bond_order(order):
    with pytest.raises(ValueError): ref.geometry_reference(assigned_fixture().geometry, bond_order=order)


def test_optional_reference_import_failure_is_explicit_not_false_agreement(monkeypatch):
    original = builtins.__import__
    def without_rdkit(name, *args, **kwargs):
        if name == 'rdkit' or name.startswith('rdkit.'):
            raise ImportError('test:optional-dependency-unavailable')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', without_rdkit)
    with pytest.raises(ref.RDKitUnavailable, match='no independent agreement'):
        ref.smiles_references()
    with pytest.raises(ref.RDKitUnavailable):
        ref.geometry_reference(assigned_fixture().geometry)


def test_core_imports_do_not_load_optional_reference_dependency():
    script = """
import builtins, sys
original = builtins.__import__
def guard(name, *args, **kwargs):
    if name == 'rdkit' or name.startswith('rdkit.'):
        raise AssertionError('Core preparation must not load optional RDKit')
    return original(name, *args, **kwargs)
builtins.__import__ = guard
from functor_gnn.stereo_preparation import StereoInputRequirements, prepare_stereo_input
from functor_gnn.stereo_validation import assigned_fixture
p = prepare_stereo_input(assigned_fixture(), requirements=StereoInputRequirements('test:core'))
assert len(p.features[0]) == 15
assert 'rdkit' not in sys.modules
"""
    result = subprocess.run([sys.executable, '-c', script], cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
