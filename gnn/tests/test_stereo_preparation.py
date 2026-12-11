"""Not a Contribution. Explicit opt-in, information preservation and cache exclusion."""
from dataclasses import replace, FrozenInstanceError
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functor_gnn import stereo_preparation as sp
from functor_gnn import reuse_validation
from functor_gnn.stereo_state import StereoMolecularState, StereoAbstention
from functor_gnn.stereo_validation import assigned_fixture
from functor_gnn.projection import PROJECTIONS, apply_projection_features
from functor_gnn.model import FunctorGNN
from functor_gnn.equivalence_registry import candidate_fingerprint, EquivalenceRegistry
from functor_gnn.chemical_grammar import ReindexMap

REQ = sp.StereoInputRequirements('test:requires-handedness-not-an-assay')


def prepare(s=None, p=None):
    return sp.prepare_stereo_input(s or assigned_fixture(), p, requirements=REQ)


@pytest.mark.parametrize('projection', [None]+list(PROJECTIONS.values()))
def test_mirror_distinction_survives_all_projections_and_full_serialized_pipeline(projection):
    s, mirror = assigned_fixture(), assigned_fixture(True)
    left, right = prepare(s, projection), prepare(mirror, projection)
    x, adj, edge = left.tensors()
    xr, ar, er = right.tensors()
    assert x.shape == (5, 15) and edge.shape == (5, 5, 4)
    assert torch.equal(adj, ar) and torch.equal(edge, er)
    assert torch.equal(x[:,:13], xr[:,:13]) and not torch.equal(x[:,13:], xr[:,13:])
    assert x[:,13].sum() == 1 and set(x[:,14].tolist()) == {0., -1.}
    assert xr[:,13].sum() == 1 and set(xr[:,14].tolist()) == {0., 1.}
    assert left.semantic_stereo_key != right.semantic_stereo_key
    assert left.binding_digest != right.binding_digest
    restored = sp.StereoPreparedInput.from_dict(json.loads(json.dumps(left.to_dict())))
    assert restored.to_dict() == left.to_dict()
    # Projection acts only on the original13 channels; stereo never truncated/padded.
    identity = prepare(s).tensors()[0]
    assert torch.equal(x[:,:13], apply_projection_features(identity[:,:13], projection))
    assert torch.equal(x[:,13:], identity[:,13:])
    r = s.reindex(ReindexMap((4,2,0,1,3)))
    canonical = sp.canonicalize_stereo_state(StereoMolecularState.from_dict(r.to_dict()))
    reordered = prepare(canonical, projection)
    assert all(torch.equal(a.view(torch.int32), b.view(torch.int32)) for a,b in zip(left.tensors(), reordered.tensors()))
    assert reordered.source.tetrahedra and reordered.canonical_atom_ids


def test_all_zero_base_projection_cannot_erase_mask_or_sign():
    p = replace(next(iter(PROJECTIONS.values())), feature_weights=(0.,)*13)
    left, right = prepare(p=p), prepare(assigned_fixture(True),p)
    assert not left.tensors()[0][:,:13].any()
    assert left.features != right.features and left.semantic_stereo_key != right.semantic_stereo_key


@pytest.mark.parametrize('weights', [(0.,)*15, (1.,)*12, (), (float('nan'),)*13, (float('inf'),)*13,
                                     (True,)*13, [1.]*13, (1e300,)*13])
def test_projection_cannot_drop_weight_or_overflow_stereo_channels(weights):
    p = replace(next(iter(PROJECTIONS.values())), feature_weights=weights)
    with pytest.raises((ValueError, RuntimeError)):
        prepare(p=p)


def test_unspecified_not_inferred_from_geometry_and_missing_endpoint_information_abstains():
    s = assigned_fixture()
    unspecified = StereoMolecularState(s.constitution, s.atom_ids, geometry=s.geometry)
    with pytest.raises(StereoAbstention, match='requires explicit supported stereo'):
        prepare(unspecified)
    optional = sp.StereoInputRequirements('test:optional-stereo', requires_tetrahedral=False)
    encoded = sp.prepare_stereo_input(unspecified, requirements=optional)
    assert not encoded.tensors()[0][:,13:].any()
    assert encoded.semantic_stereo_key != prepare(s).semantic_stereo_key
    assert sp.compare_stereo_states(s, unspecified).status == 'unsupported'
    for unsupported in (s.constitution, s.geometry, s.constitution.to_graph()):
        with pytest.raises(StereoAbstention):
            sp.prepare_stereo_input(unsupported, requirements=REQ)
        assert sp.compare_stereo_states(s, unsupported).status == 'unsupported'
    with pytest.raises(TypeError):
        sp.prepare_stereo_input(s)  # endpoint requirements cannot be implicit


@pytest.mark.parametrize('kwargs', [dict(additional_dimensions=('E/Z',)), dict(additional_dimensions=('conformer',)),
                                   dict(requires_tetrahedral=1), dict(version='legacy'), dict(endpoint_ref='')])
def test_unsupported_endpoint_dimensions_or_versions_fail_closed(kwargs):
    with pytest.raises(ValueError):
        sp.StereoInputRequirements(**({'endpoint_ref': 'test:scope'} | kwargs))


@pytest.mark.parametrize('case', ['version', 'feature_schema', 'definitions', 'projection', 'requirements',
                                 'features', 'drop_channels', 'adj', 'bond', 'identities', 'order', 'key', 'binding', 'source', 'extra'])
def test_untrusted_prepared_evidence_is_independently_reconstructed_not_trusted(case):
    value = prepare(p=next(iter(PROJECTIONS.values()))).to_dict()
    if case == 'version': value['input_version'] = 'legacy'
    elif case == 'feature_schema': value['feature_schema'] = '13d'
    elif case == 'definitions': value['definitions']['source_sha256'] = '0'*64
    elif case == 'projection': value['projection']['assay_context'] += ':changed'
    elif case == 'requirements': value['requirements']['endpoint_ref'] += ':changed'
    elif case == 'features': value['features'][0][-1] += 1
    elif case == 'drop_channels': value['features'] = [row[:13] for row in value['features']]
    elif case == 'adj': value['normalized_adjacency'][0][0] += 1
    elif case == 'bond': value['edge_attributes'][0][1][0] += 1
    elif case == 'identities': value['canonical_atom_ids'].reverse()
    elif case == 'order': value['canonical_to_source'].reverse()
    elif case == 'key': value['semantic_stereo_key'] = '0'*64
    elif case == 'binding': value['binding_digest'] = '0'*64
    elif case == 'source': value['source'] = assigned_fixture(True).to_dict()
    else: value['confidence'] = 1.
    with pytest.raises(ValueError):
        sp.StereoPreparedInput.from_dict(value)


def test_tensor_mutation_cannot_corrupt_later_consumers_and_forged_records_fail():
    p = prepare()
    original = p.tensors()
    p.tensors()[0][:,13:] = 0
    assert all(torch.equal(a,b) for a,b in zip(original, p.tensors()))
    with pytest.raises(FrozenInstanceError):
        p.features = ()
    with pytest.raises(StereoAbstention):
        sp.StereoPreparedInput()
    with pytest.raises(StereoAbstention):
        sp.validate_prepared(object.__new__(sp.StereoPreparedInput))


def test_same_model_equations_explicit15_only_no_old_weights_migrated():
    with torch.random.fork_rng(devices=[]):
        legacy = FunctorGNN(in_dim=13).eval()
        original = {k:v.clone() for k,v in legacy.state_dict().items()}
        with pytest.raises(StereoAbstention, match='legacy weights are not migrated'):
            sp.stereo_forward(legacy, prepare())
        assert all(torch.equal(original[k],v) for k,v in legacy.state_dict().items())
        model = FunctorGNN(in_dim=15).eval()
        left, right = prepare(), prepare(assigned_fixture(True))
        assert torch.equal(sp.stereo_forward(model,left), model(*left.tensors()))
        assert left.features != right.features
        with torch.no_grad():
            for parameter in model.parameters(): parameter.zero_()
        assert torch.equal(sp.stereo_forward(model,left),sp.stereo_forward(model,right))
        with pytest.raises(StereoAbstention):
            sp.stereo_forward(model.double(), left)


def test_context_and_provenance_bind_preparation_but_constitution_comparison_not_behavior():
    s = assigned_fixture()
    base = replace(s.constitution, environment_ref='test:chiral-receptor')
    geometry = replace(s.geometry, constitution=base)
    alternate = StereoMolecularState.from_geometry(geometry, s.atom_ids, source_ref='test:changed-context',
                                                   coordinate_error_bound=s.tetrahedra[0].provenance.coordinate_error_bound)
    a, b = prepare(s), prepare(alternate)
    assert a.binding_digest != b.binding_digest and a.semantic_stereo_key != b.semantic_stereo_key
    result = sp.compare_stereo_states(s, alternate)
    assert result.status == 'equivalent' and 'constitution' in result.scope
    assert not result.biological_equivalence_established and not result.prediction_reuse_authorized
    assert not result.numerical_replay_reduction_authorized
    assert sp.compare_stereo_states(s, assigned_fixture(True)).status == 'not_equivalent'
    changed_endpoint = sp.prepare_stereo_input(s, requirements=replace(REQ, endpoint_ref='test:different-endpoint'))
    assert a.binding_digest != changed_endpoint.binding_digest


def test_new_stereo_state_not_accepted_by_legacy_cache_or_graph_only_fingerprint(monkeypatch):
    s = assigned_fixture()
    with pytest.raises(ValueError): candidate_fingerprint(s)
    assert reuse_validation._semantics_digest() == reuse_validation.REVIEWED_SEMANTICS
    def forbidden(*args, **kwargs):
        raise AssertionError('New stereo path must not authorize cache or reduce replay')
    monkeypatch.setattr(reuse_validation, 'authorize_inference_reuse', forbidden)
    monkeypatch.setattr(reuse_validation, 'build_validation_artifact', forbidden)
    monkeypatch.setattr(EquivalenceRegistry, 'certify', forbidden)
    p = prepare(s)
    assert not p.prediction_reuse_authorized and not p.numerical_replay_reduction_authorized
    assert not p.biological_accuracy_validated
    assert p.source.tetrahedra


def test_semantic_key_not_authority_exact_relation_does_not_consult_hash_match(monkeypatch):
    monkeypatch.setattr(sp, 'canonical_stereo_key', lambda *args: '0'*64)
    s, m = assigned_fixture(), assigned_fixture(True)
    assert sp.compare_stereo_states(s,m).status == 'not_equivalent'
    assert sp.compare_stereo_states(s,s.reindex(ReindexMap((4,3,2,1,0)))).status == 'equivalent'


def test_nonfloat32_and_autocast_domains_abstain():
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        with pytest.raises(StereoAbstention, match='CPU float32'): prepare()
    finally:
        torch.set_default_dtype(dtype)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        with pytest.raises(StereoAbstention): prepare()


def test_source_invalidation_affects_prepared_use_and_deserialization(monkeypatch):
    p = prepare()
    data = p.to_dict()
    original = Path.read_bytes
    monkeypatch.setattr(Path, 'read_bytes', lambda path: original(path)+(b' ' if path.name == 'stereo_preparation.py' else b''))
    with pytest.raises(StereoAbstention, match='changed since import'): p.tensors()
    with pytest.raises(StereoAbstention): sp.StereoPreparedInput.from_dict(data)


@pytest.mark.parametrize('field', ['projection_id','task','assay_context','reference_frame'])
def test_mutable_or_missing_projection_metadata_cannot_enter_immutable_binding(field):
    for value in ([], {}, '', None):
        p = replace(next(iter(PROJECTIONS.values())), **{field:value})
        with pytest.raises(ValueError): prepare(p=p)
