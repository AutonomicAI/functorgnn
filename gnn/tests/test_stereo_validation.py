"""Not a Contribution. Accuracy-fixture counts are not endpoint accuracy estimates."""
from pathlib import Path
import sys
import importlib.util

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functor_gnn import stereo_validation as study
from functor_gnn import stereo_rdkit as reference
from functor_gnn import reuse_validation


@pytest.fixture(scope='module')
def report():
    before_rng = torch.random.get_rng_state().clone()
    threads, deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    output = study.run_stereo_validation()
    assert torch.equal(before_rng, torch.random.get_rng_state())
    assert torch.get_num_threads() == threads and torch.are_deterministic_algorithms_enabled() == deterministic
    return output


def test_controlled_false_equivalences_corrected_no_false_rejections_across_all_projections(report):
    assert len(report['projection_results']) == 8
    for row in report['projection_results']:
        assert row['mirror_prepared_inputs_distinct']
        assert row['before']['false_equivalence'] == 144
        assert row['before']['true_equivalence'] == 132
        for label in ('after','stereo_relation'):
            assert row[label]['false_equivalence'] == row[label]['false_rejection'] == 0
            assert row[label]['true_equivalence'] == 132
            assert row[label]['true_distinction'] == 144
            assert row[label]['known_reference_coverage'] == 1


def test_complete_preprocessing_counts_abstentions_and_no_accuracy_or_cache_overclaim(report):
    assert report['pipeline']['atom_reindex_serialization_canonicalization_projection_passes'] == 120
    assert report['pipeline']['neighbor_order_convention_passes'] == 24
    assert report['pipeline']['projections_per_reindexing'] == 8
    assert report['pipeline']['prepared_input_roundtrips'] == 960
    assert len(report['abstentions']) == 7
    assert all(row['status'] == 'abstained' for row in report['abstentions'])
    assert report['input_dimensions'] == {'legacy':13,'opt_in_stereo':15}
    assert report['manual_review_required'] and not report['legacy_weights_migrated']
    for label in ('prediction_reuse_authorized', 'numerical_replay_reduction_authorized',
                  'biological_or_toxicological_accuracy_validated'):
        assert report[label] is False
    assert not report['inference']['trained'] and report['inference']['config']['in_dim'] == 15
    assert report['inference']['zero_weight_negative_control_outputs_equal']
    assert reuse_validation._semantics_digest() == reuse_validation.REVIEWED_SEMANTICS


def test_reference_counts_are_independent_and_missing_dependency_not_claimed_as_success(report):
    row = report['rdkit']
    if importlib.util.find_spec('rdkit') is None:
        assert row['status'] == 'not_run_optional_dependency_missing'
        assert not row['reference_checks_complete'] and row['geometry_comparisons'] == 0
    else:
        assert row['status'] == 'completed'
        assert row['geometry_comparisons'] == row['agreements'] == 336
        assert row['disagreements'] == []
        assert row['reference_checks_complete'] == (row['rdkit_version'] in reference.VALIDATED_RDKIT_VERSIONS)


@pytest.mark.parametrize('value', [0,1,None,'yes'])
def test_reference_requirement_is_explicit(value):
    with pytest.raises(ValueError): study.run_stereo_validation(require_rdkit=value)


def test_study_source_evidence_invalidation(monkeypatch):
    original = Path.read_bytes
    monkeypatch.setattr(Path, 'read_bytes', lambda p: original(p)+(b' ' if p.name == 'stereo_rdkit.py' else b''))
    with pytest.raises(ValueError, match='changed since import'): study.definitions()


@pytest.mark.parametrize('failure', ['missing','unreviewed','disagreement'])
def test_required_reference_cannot_succeed_after_missing_unreviewed_or_disagreeing_evidence(monkeypatch, failure):
    if failure != 'missing' and importlib.util.find_spec('rdkit') is None:
        pytest.skip('optional RDKit reference is not installed')
    if failure == 'missing':
        def unavailable(): raise reference.RDKitUnavailable('test:missing')
        monkeypatch.setattr(reference, 'smiles_references', unavailable)
        error = reference.RDKitUnavailable
    elif failure == 'unreviewed':
        original = reference.smiles_references
        def unreviewed():
            value = original()
            value['validated_version'] = False
            value['rdkit_version'] = 'unreviewed:test'
            return value
        monkeypatch.setattr(reference, 'smiles_references', unreviewed)
        error = ValueError
    else:
        original = reference.geometry_reference
        def disagreement(*args, **kwargs):
            value = original(*args, **kwargs)
            for center in value['centers']:
                if center['assignment'] == 'R': center['assignment'] = 'S'
                elif center['assignment'] == 'S': center['assignment'] = 'R'
            return value
        monkeypatch.setattr(reference, 'geometry_reference', disagreement)
        error = ValueError
    with pytest.raises(error):
        study.run_stereo_validation(require_rdkit=True)
