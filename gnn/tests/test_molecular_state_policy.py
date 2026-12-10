"""Not a Contribution. Schema boundaries and fail-closed policy decisions."""

from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functor_gnn.chemistry import build_molecule_graph
from functor_gnn.equivalence import EquivalenceContext
from functor_gnn.equivalence_policy import (
    ProjectionEquivalencePolicy, ReuseRequest, projection_definition_digest,
)
from functor_gnn.molecular_state import AtomState, BondState, MolecularState
from functor_gnn.projection import get_projection

PROJECTION = get_projection("assay_charge")
DIGEST = projection_definition_digest(PROJECTION)
POLICY = ProjectionEquivalencePolicy("strict-state", "1", PROJECTION.projection_id,
                                    DIGEST, "toxicity", ("assay",))
REQUEST = ReuseRequest(
    EquivalenceContext(task="toxicity", projection_id=PROJECTION.projection_id,
                       projection_digest=DIGEST, model_commit="commit-a", seed=42,
                       conditions=(("assay", "assay:fixture"), ("temperature_K", "298.15"))),
    "explicit-encoding-v1", "torch-cpu-fixture-v1",
)


def state(**kwargs):
    return MolecularState((AtomState("C"), AtomState("O")),
                          (BondState(0, 1, "single"),), **kwargs)


def known():
    return state(stereochemistry="not_applicable",
                 conformational_state_ref="fixture:conformer-1",
                 environment_ref="fixture:environment-1",
                 interaction_state_ref="fixture:no-target",
                 temporal_state_ref="fixture:static")


def evaluate(left=None, right=None, source=REQUEST, target=REQUEST, **kwargs):
    return POLICY.evaluate(left or known(), right or known(), source=source, target=target, **kwargs)


def test_state_roundtrip_is_immutable_and_versioned():
    original = known()
    restored = MolecularState.from_dict(json.loads(json.dumps(original.to_dict())))
    assert restored == original
    assert restored.digest == original.digest
    assert len(original.digest) == 64
    with pytest.raises(FrozenInstanceError):
        original.environment_ref = "changed"
    with pytest.raises(FrozenInstanceError):
        original.atoms[0].symbol = "N"
    tensors = original.to_graph()
    tensors["x"].zero_()
    assert not torch.equal(original.to_graph()["x"], tensors["x"])


def test_graph_import_validates_metadata_and_copies_mutable_inputs():
    graph = known().to_graph()
    original = MolecularState.from_graph(graph)
    graph["atoms"][0]["symbol"] = "N"
    assert original.atoms[0].symbol == "C"
    with pytest.raises(ValueError, match="disagree"):
        MolecularState.from_graph(graph)
    graph = known().to_graph()
    del graph["atoms"]
    with pytest.raises(KeyError):
        MolecularState.from_graph(graph)


@pytest.mark.parametrize("mutation", [
    lambda d: d.update(schema_version="2"),
    lambda d: d.pop("schema_version"),
    lambda d: d.update(coordinates=[]),
    lambda d: d["atoms"][0].update(isotope=13),
    lambda d: d["bonds"][0].update(stereo="E"),
    lambda d: d.update(stereochemistry="R"),
    lambda d: d.update(environment_ref=""),
    lambda d: d["atoms"][0].update(formal_charge=0.5),
])
def test_strict_load_rejects_unsupported_or_lossy_state(mutation):
    payload = known().to_dict()
    mutation(payload)
    with pytest.raises((ValueError, TypeError)):
        MolecularState.from_dict(payload)


def test_invalid_and_mutable_state_construction_is_rejected():
    with pytest.raises(ValueError):
        MolecularState([AtomState("C")], ())
    with pytest.raises(ValueError):
        MolecularState((AtomState("Xe"),), ())
    with pytest.raises(ValueError):
        MolecularState((AtomState("C"),), (BondState(0, 0, "single"),))
    with pytest.raises(ValueError):
        MolecularState.from_graph(known().to_graph(), unsupported="value")


def test_full_projection_definition_not_just_id_is_bound():
    for changes in [
        {"probe_weights": (0.0,)}, {"feature_weights": (0.0,)},
        {"assay_context": "changed"}, {"task": "changed"}, {"reference_frame": "changed"},
        {"projection_id": "changed"},
    ]:
        assert projection_definition_digest(replace(PROJECTION, **changes)) != DIGEST
    with pytest.raises(ValueError):
        projection_definition_digest(replace(PROJECTION, feature_weights=(float("nan"),)))


def test_structural_state_equality_never_authorizes_reuse():
    result = evaluate()
    assert result.outcome == "eligible_for_validation"
    assert result.structural_evidence.status == "equivalent"
    assert not result.prediction_reuse_authorized
    record = json.loads(json.dumps(result.to_dict()))
    assert record["required_reuse_evidence"]
    assert record["source_request"]["context"]["model_commit"] == "commit-a"
    assert record["policy_digest"] == POLICY.digest
    assert record["left_state_digest"] == known().digest
    assert record["prediction_reuse_authorized"] is False
    assert record["structural_evidence"]["prediction_reuse_authorized"] is False


def test_reordered_atoms_pass_structure_but_have_distinct_representation_digests():
    left = known()
    right = replace(left, atoms=tuple(reversed(left.atoms)))
    result = evaluate(left, right)
    assert result.outcome == "eligible_for_validation"
    assert result.structural_evidence.atom_mapping == (1, 0)
    assert result.left_state_digest != result.right_state_digest


@pytest.mark.parametrize("field", [
    "stereochemistry", "conformational_state_ref", "environment_ref",
    "interaction_state_ref", "temporal_state_ref",
])
def test_unknown_is_not_equal_even_to_itself_for_behavior(field):
    value = "unknown" if field == "stereochemistry" else None
    incomplete = replace(known(), **{field: value})
    result = evaluate(incomplete, incomplete)
    assert result.outcome == "undetermined"
    assert field in result.reasons[0]
    assert not result.prediction_reuse_authorized


@pytest.mark.parametrize("field", [
    "conformational_state_ref", "environment_ref", "interaction_state_ref", "temporal_state_ref",
])
def test_state_context_difference_is_not_erased_by_projection(field):
    right = replace(known(), **{field: "fixture:different"})
    result = evaluate(right=right)
    assert result.outcome == "denied"
    assert result.structural_evidence.status == "equivalent"
    assert right.digest != known().digest


@pytest.mark.parametrize("field,value", [
    ("task", "solubility"), ("projection_id", "other"), ("projection_digest", "changed"),
    ("model_commit", "commit-b"), ("seed", 43),
    ("conditions", (("assay", "other"), ("temperature_K", "298.15"))),
])
def test_request_differences_deny_reuse(field, value):
    target = replace(REQUEST, context=replace(REQUEST.context, **{field: value}))
    assert evaluate(target=target).outcome == "denied"


@pytest.mark.parametrize("field", ["preprocessing_version", "execution_version"])
def test_execution_and_preprocessing_are_bound(field):
    assert evaluate(target=replace(REQUEST, **{field: "different"})).outcome == "denied"


def test_conditions_order_does_not_change_comparison_but_missing_condition_is_unknown():
    target = replace(REQUEST, context=replace(
        REQUEST.context, conditions=tuple(reversed(REQUEST.context.conditions))))
    assert evaluate(target=target).outcome == "eligible_for_validation"
    target = replace(REQUEST, context=replace(REQUEST.context, conditions=()))
    assert evaluate(target=target).outcome == "undetermined"


def test_complete_provenance_required():
    for field in ["task", "projection_id", "projection_digest", "model_commit", "seed"]:
        with pytest.raises(ValueError):
            replace(REQUEST, context=replace(REQUEST.context, **{field: None}))
    with pytest.raises(ValueError):
        replace(REQUEST, preprocessing_version="")
    with pytest.raises(ValueError):
        replace(REQUEST, context=replace(REQUEST.context, seed=True))
    for conditions in [(("assay", "a"), ("assay", "b")), (("", "value"),), [["assay", "a"]]]:
        with pytest.raises(ValueError):
            replace(REQUEST, context=replace(REQUEST.context, conditions=conditions))


def test_unsupported_policy_relations_versions_and_unbound_identity_rejected():
    for changes in [{"schema_version": "2"}, {"relation_id": "same-toxicity"},
                    {"relation_version": "2"}, {"projection_digest": ""},
                    {"required_conditions": ("assay", "assay")}]:
        with pytest.raises(ValueError):
            replace(POLICY, **changes)
    assert replace(POLICY, policy_version="2").digest != POLICY.digest


def test_non_equivalent_structure_and_search_exhaustion_are_distinct():
    right = replace(known(), bonds=(BondState(0, 1, "double"),))
    result = evaluate(right=right)
    assert result.outcome == "denied"
    assert result.structural_evidence.status == "not_equivalent"
    result = evaluate(max_states=1)
    assert result.outcome == "undetermined"
    assert result.structural_evidence.status == "undetermined"
