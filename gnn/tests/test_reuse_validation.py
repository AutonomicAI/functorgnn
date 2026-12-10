"""Not a Contribution. Positive grants require independently replayed evidence."""

from dataclasses import replace
import copy
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functor_gnn.chemistry import toy_molecule_dataset
from functor_gnn.commit_store import CommitStore
from functor_gnn.equivalence import EquivalenceContext
from functor_gnn.equivalence_policy import (
    ProjectionEquivalencePolicy, ReuseRequest, projection_definition_digest,
)
from functor_gnn.inference import run_inference
from functor_gnn.model import FunctorGNN
from functor_gnn.molecular_state import MolecularState, AtomState, BondState
from functor_gnn.projection import get_projection
from functor_gnn.reuse_validation import (
    ValidationArtifact, authorize_inference_reuse, build_validation_artifact,
    deterministic_validation_environment,
)


@pytest.fixture
def inputs(tmp_path):
    with deterministic_validation_environment():
        store = CommitStore(tmp_path / "commits")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            model = FunctorGNN(in_dim=13)
        commit = store.commit(model)
        graph = next(g for g in toy_molecule_dataset() if g["graph_id"] == "water")
        left = MolecularState.from_graph(
            graph, stereochemistry="not_applicable", conformational_state_ref="fixture:static",
            environment_ref="fixture:vacuum", interaction_state_ref="fixture:no-target",
            temporal_state_ref="fixture:static",
        )
        right = replace(left, atoms=tuple(reversed(left.atoms)),
                        bonds=(BondState(2, 1, "single"), BondState(2, 0, "single")))
        projection = get_projection("assay_charge")
        digest = projection_definition_digest(projection)
        policy = ProjectionEquivalencePolicy("computational-only", "1", projection.projection_id,
                                             digest, "contains_hetero_atom")
        request = ReuseRequest(EquivalenceContext(
            task=policy.task, projection_id=projection.projection_id,
            projection_digest=digest, model_commit=commit, seed=42),
            "legacy-order-v1", "single-thread-cpu-v1")
        yield dict(left=left, right=right, policy=policy, source=request, target=request,
                   projection=projection, store=store, model_config=model.config)


def evidence(inputs):
    artifact = build_validation_artifact(**inputs)
    prediction = artifact.to_dict()["payload"]["evidence"]["runs"][0]["prediction"]
    return artifact, prediction


def test_positive_independently_verified_and_serializable(inputs, monkeypatch):
    rng = torch.random.get_rng_state().clone()
    artifact, prediction = evidence(inputs)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert artifact.to_dict()["payload"]["policy"]["structural_evidence"]["status"] == "equivalent"
    # This is NOT authorization through the old structural-policy flag.
    assert artifact.to_dict()["payload"]["policy"]["prediction_reuse_authorized"] is False
    restored = ValidationArtifact.from_dict(json.loads(json.dumps(artifact.to_dict())))
    result = authorize_inference_reuse(restored, source_prediction=prediction, **inputs)
    assert result.prediction_reuse_authorized
    assert result.artifact_digest == artifact.digest
    assert torch.equal(rng, torch.random.get_rng_state())

    monkeypatch.setattr("functor_gnn.inference.log_inference_event", lambda _: None)
    model = FunctorGNN(**inputs["model_config"])
    graph = inputs["right"].to_graph()
    graph["task"] = inputs["target"].context.task
    actual = run_inference(model, inputs["store"], inputs["target"].context.model_commit,
                           graph, 42, projection=inputs["projection"])
    assert {k: actual[k] for k in prediction} == prediction


@pytest.mark.parametrize("mutation", [
    lambda p: p.update(validation_version="v2"),
    lambda p: p.update(proof_version="self-declared-proof"),
    lambda p: p.update(semantics_digest="forged"),
    lambda p: p["evidence"].update(pair_bitwise_equal=False),
    lambda p: p["evidence"]["runs"][0].update(raw_logits_hex="00"),
    lambda p: p["execution_environment"].update(torch="other"),
    lambda p: p["policy"].update(policy_version="2"),
    lambda p: p["policy"].update(left_state_digest="unbound"),
])
def test_tampered_evidence_never_authorizes(inputs, mutation):
    artifact, prediction = evidence(inputs)
    value = artifact.to_dict()
    mutation(value["payload"])
    tampered = ValidationArtifact.from_dict(value)
    assert not authorize_inference_reuse(tampered, source_prediction=prediction, **inputs).prediction_reuse_authorized


@pytest.mark.parametrize("field,value", [
    ("model_commit", "0" * 16), ("projection_digest", "changed"),
    ("projection_id", "changed"), ("seed", 43), ("task", "esol"),
    ("conditions", (("solvent", "changed"),)),
])
def test_changed_requests_invalidate(inputs, field, value):
    artifact, prediction = evidence(inputs)
    changed = dict(inputs, target=replace(inputs["target"], context=replace(
        inputs["target"].context, **{field: value})))
    assert not authorize_inference_reuse(artifact, source_prediction=prediction, **changed).prediction_reuse_authorized


@pytest.mark.parametrize("change", ["atoms", "bond", "state", "policy", "preprocess", "execution", "projection"])
def test_changed_attributes_and_semantics_invalidate(inputs, change):
    artifact, prediction = evidence(inputs)
    changed = dict(inputs)
    if change == "atoms":
        changed["right"] = replace(inputs["right"], atoms=(AtomState("N"),) + inputs["right"].atoms[1:])
    elif change == "bond":
        changed["right"] = replace(inputs["right"], bonds=(BondState(2, 1, "double"), BondState(2, 0, "single")))
    elif change == "state":
        changed["right"] = replace(inputs["right"], environment_ref="other")
    elif change == "policy":
        changed["policy"] = replace(inputs["policy"], policy_version="2")
    elif change == "projection":
        changed["projection"] = replace(inputs["projection"], probe_weights=(0.0,))
    else:
        field = "preprocessing_version" if change == "preprocess" else "execution_version"
        changed["source"] = changed["target"] = replace(inputs["source"], **{field: "v2"})
    assert not authorize_inference_reuse(artifact, source_prediction=prediction, **changed).prediction_reuse_authorized


def test_source_result_must_be_independently_checked(inputs):
    artifact, prediction = evidence(inputs)
    forged = copy.deepcopy(prediction)
    forged["probs"][0] += 0.1
    assert not authorize_inference_reuse(artifact, source_prediction=forged, **inputs).prediction_reuse_authorized


def test_weight_corruption_invalidates_even_with_same_commit_label(inputs):
    artifact, prediction = evidence(inputs)
    store = inputs["store"]
    commit = inputs["source"].context.model_commit
    weights = store.project(commit)
    weights["head.bias"].add_(1)
    torch.save(weights, store.store_dir / f"{commit}.pt")
    result = authorize_inference_reuse(artifact, source_prediction=prediction, **inputs)
    assert not result.prediction_reuse_authorized
    assert "contents" in result.reason


def test_environment_and_reviewed_code_invalidation(inputs, monkeypatch):
    artifact, prediction = evidence(inputs)
    torch.use_deterministic_algorithms(False)
    assert not authorize_inference_reuse(artifact, source_prediction=prediction, **inputs).prediction_reuse_authorized
    torch.use_deterministic_algorithms(True)
    monkeypatch.setattr("functor_gnn.reuse_validation._semantics_digest", lambda: "changed-code")
    assert not authorize_inference_reuse(artifact, source_prediction=prediction, **inputs).prediction_reuse_authorized


def test_numerical_reproducibility_is_not_inferred_from_theorem(inputs, monkeypatch):
    import functor_gnn.reuse_validation as validation
    original = validation._execute

    def different_on_right(model, state, projection, task):
        result = original(model, state, projection, task)
        if state == inputs["right"]:
            # A sub-rounding raw difference must deny even if output fields agree.
            result["raw_logits_hex"] = "different"
        return result

    monkeypatch.setattr(validation, "_execute", different_on_right)
    artifact, prediction = evidence(inputs)
    assert artifact.to_dict()["payload"]["evidence"]["deterministic_repeats_equal"]
    assert not artifact.to_dict()["payload"]["evidence"]["pair_bitwise_equal"]
    assert not authorize_inference_reuse(artifact, source_prediction=prediction, **inputs).prediction_reuse_authorized


def test_repeat_instability_denies(inputs, monkeypatch):
    import functor_gnn.reuse_validation as validation
    original = validation._execute
    count = 0

    def unstable(*args):
        nonlocal count
        result = original(*args)
        count += 1
        result["raw_logits_hex"] = str(count)
        return result

    monkeypatch.setattr(validation, "_execute", unstable)
    artifact, prediction = evidence(inputs)
    assert not artifact.to_dict()["payload"]["evidence"]["deterministic_repeats_equal"]
    assert not authorize_inference_reuse(artifact, source_prediction=prediction, **inputs).prediction_reuse_authorized


def test_unknown_versions_empty_evidence_and_nonconcrete_model_rejected(inputs):
    artifact, prediction = evidence(inputs)
    for invalid in (replace(artifact, schema_version="2"), ValidationArtifact("{}"),
                    ValidationArtifact("not-json")):
        assert not authorize_inference_reuse(invalid, source_prediction=prediction, **inputs).prediction_reuse_authorized
    with pytest.raises(ValueError):
        ValidationArtifact.from_dict({"schema_version": "2", "payload": {}})
    for config in (dict(inputs["model_config"], in_dim=10),
                   dict(inputs["model_config"], num_layers=0)):
        with pytest.raises(ValueError):
            build_validation_artifact(**dict(inputs, model_config=config))


def test_validation_settings_restore():
    before = (torch.are_deterministic_algorithms_enabled(), torch.get_num_threads())
    with deterministic_validation_environment():
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.get_num_threads() == 1
    assert before == (torch.are_deterministic_algorithms_enabled(), torch.get_num_threads())


def test_regression_prediction_fields_have_positive_replay_evidence(inputs):
    with torch.random.fork_rng(devices=[]):
        model = FunctorGNN(in_dim=13, num_classes=1)
    commit = inputs["store"].commit(model)
    policy = replace(inputs["policy"], task="esol")
    request = replace(inputs["source"], context=replace(inputs["source"].context,
                                                       task="esol", model_commit=commit))
    changed = dict(inputs, policy=policy, source=request, target=request, model_config=model.config)
    artifact, prediction = evidence(changed)
    assert set(prediction) == {"prediction"}
    assert authorize_inference_reuse(artifact, source_prediction=prediction, **changed).prediction_reuse_authorized


def test_actual_new_commit_and_environment_change_revoke_old_grant(inputs):
    artifact, prediction = evidence(inputs)
    with torch.random.fork_rng(devices=[]):
        model = FunctorGNN(**inputs["model_config"])
    new_commit = inputs["store"].commit(model)
    request = replace(inputs["source"], context=replace(inputs["source"].context,
                                                       model_commit=new_commit))
    changed = dict(inputs, source=request, target=request)
    assert not authorize_inference_reuse(artifact, source_prediction=prediction, **changed).prediction_reuse_authorized
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("medium" if precision != "medium" else "highest")
        assert not authorize_inference_reuse(artifact, source_prediction=prediction, **inputs).prediction_reuse_authorized
    finally:
        torch.set_float32_matmul_precision(precision)


def test_nonobject_artifact_payload_is_denied(inputs):
    assert not authorize_inference_reuse(
        ValidationArtifact("[]"), source_prediction={}, **inputs).prediction_reuse_authorized


def test_new_projection_definition_in_both_requests_invalidates_old_evidence(inputs):
    artifact, prediction = evidence(inputs)
    projection = replace(inputs["projection"], probe_weights=(0.0,))
    digest = projection_definition_digest(projection)
    policy = replace(inputs["policy"], projection_digest=digest)
    request = replace(inputs["source"], context=replace(inputs["source"].context,
                                                       projection_digest=digest))
    changed = dict(inputs, policy=policy, source=request, target=request, projection=projection)
    assert not authorize_inference_reuse(artifact, source_prediction=prediction, **changed).prediction_reuse_authorized


def test_nonfinite_weights_are_rejected(inputs):
    weights = inputs["store"].project(inputs["source"].context.model_commit)
    weights["head.bias"][0] = float("nan")
    # Commit ID must also be internally consistent, not merely a file label.
    from functor_gnn.commit_store import _hash_state
    commit = _hash_state(weights)
    torch.save(weights, inputs["store"].store_dir / f"{commit}.pt")
    inputs["store"]._registry["commits"].append({"commit_id": commit})
    request = replace(inputs["source"], context=replace(inputs["source"].context,
                                                       model_commit=commit))
    with pytest.raises(ValueError, match="finite"):
        build_validation_artifact(**dict(inputs, source=request, target=request))


def test_canonical_execution_is_opt_in_and_cannot_reuse_legacy_evidence(inputs):
    from functor_gnn.canonical_execution import CANONICAL_PREPROCESSING_VERSION
    old, old_prediction = evidence(inputs)
    request = replace(inputs["source"], preprocessing_version=CANONICAL_PREPROCESSING_VERSION)
    canonical_inputs = dict(inputs, source=request, target=request, execution_order="canonical")
    artifact, prediction = evidence(canonical_inputs)
    assert artifact.to_dict()["payload"]["execution_order"] == "canonical"
    assert authorize_inference_reuse(artifact, source_prediction=prediction,
                                     **canonical_inputs).prediction_reuse_authorized
    assert not authorize_inference_reuse(old, source_prediction=old_prediction,
                                         **canonical_inputs).prediction_reuse_authorized
    with pytest.raises(ValueError, match="distinct preprocessing"):
        build_validation_artifact(**dict(inputs, execution_order="canonical"))
    with pytest.raises(ValueError, match="cannot authorize legacy"):
        build_validation_artifact(**dict(inputs, source=request, target=request))
    with pytest.raises(ValueError, match="Unsupported execution"):
        build_validation_artifact(**dict(inputs, execution_order="unreviewed"))
    payload = artifact.to_dict()
    payload["payload"]["validation_version"] = "exact-isomorphism-cpu-replay-v1"
    assert not authorize_inference_reuse(ValidationArtifact.from_dict(payload),
                                         source_prediction=prediction,
                                         **canonical_inputs).prediction_reuse_authorized
