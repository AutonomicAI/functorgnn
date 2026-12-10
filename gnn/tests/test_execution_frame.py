"""Not a Contribution. Frame identity is necessary, not native-backend purity."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functor_gnn.canonical_execution import CANONICAL_PREPROCESSING_VERSION
from functor_gnn.chemical_derivation import create_derivation, verify_derivation
from functor_gnn.chemical_grammar import ReindexMap
from functor_gnn.commit_store import CommitStore
from functor_gnn.equivalence import EquivalenceContext
from functor_gnn.equivalence_policy import ProjectionEquivalencePolicy, ReuseRequest, projection_definition_digest
from functor_gnn.execution_frame import (
    FrameCertificate, FrameInspectionSession, build_frame_certificate, check_frame_certificate,
    tensor_descriptor, frame_descriptor, _owned_frame, UNPROVEN,
)
from functor_gnn.grammar_benchmark import example_terms
from functor_gnn.model import FunctorGNN
from functor_gnn.projection import get_projection
from functor_gnn.reuse_validation import deterministic_validation_environment, prepare_execution


@pytest.fixture
def inputs(tmp_path):
    with deterministic_validation_environment(), torch.random.fork_rng(devices=[]):
        term = example_terms()["ethanol"]
        records = (create_derivation(term),
                   create_derivation(term, transformations=(ReindexMap(tuple(reversed(range(9)))),)))
        states = [replace(verify_derivation(record).state, stereochemistry="not_applicable",
                          conformational_state_ref="fixture:static", environment_ref="fixture:vacuum",
                          interaction_state_ref="fixture:no-target", temporal_state_ref="fixture:static")
                  for record in records]
        torch.manual_seed(123)
        model = FunctorGNN(in_dim=13).eval()
        store = CommitStore(tmp_path / "commits")
        commit = store.commit(model)
        projection = get_projection("assay_charge")
        request = ReuseRequest(EquivalenceContext(
            task="contains_hetero_atom", projection_id=projection.projection_id,
            projection_digest=projection_definition_digest(projection), model_commit=commit, seed=42),
            CANONICAL_PREPROCESSING_VERSION, "single-thread-cpu-v1")
        policy = ProjectionEquivalencePolicy("frame-test", "1", projection.projection_id,
                                             request.context.projection_digest, request.context.task)
        yield records, dict(left=states[0], right=states[1], source=request, target=request,
                            policy=policy, projection=projection, store=store, model_config=model.config)


def inspect_scope(values):
    return {k: values[k] for k in ("left", "right", "source", "target", "policy", "projection", "model_config")}


def test_certificate_persistence_independent_check_and_non_authorization(inputs, tmp_path):
    records, values = inputs
    before = torch.random.get_rng_state().clone()
    certificate = build_frame_certificate(*records, **values)
    path = tmp_path / "frame.json"
    certificate.save(path)
    restored = FrameCertificate.load(path)
    assert certificate == restored
    result = check_frame_certificate(restored, *records, **values)
    assert result["frame_identity_verified"] and result["observed_pair_replay_verified"]
    assert not result["prediction_reuse_authorized"] and not result["numerical_replay_reduction_authorized"]
    assert result["unproven_obligations"] == list(UNPROVEN)
    assert torch.equal(before, torch.random.get_rng_state())
    body = certificate.to_dict()
    assert body["frames"][0] == body["frames"][1]
    assert body["environment"]["selected_native_binaries"]
    assert not body["execution"]["absolute_addresses_bound"]


def test_full_checker_keeps_eight_forwards_and_repeated_inspection_has_none(inputs, monkeypatch):
    records, values = inputs
    certificate = build_frame_certificate(*records, **values)
    import functor_gnn.reuse_validation as original_verifier
    original, calls = original_verifier._execute, 0

    def counted(*args):
        nonlocal calls
        calls += 1
        return original(*args)

    monkeypatch.setattr(original_verifier, "_execute", counted)
    check_frame_certificate(certificate, *records, **values)
    assert calls == 8
    session = FrameInspectionSession(certificate, *records, **values)
    count = calls

    def forbidden(*args, **kwargs):
        raise AssertionError("Inspection is not numerical certification.")

    monkeypatch.setattr(original_verifier, "_execute", forbidden)
    result = session.inspect(**inspect_scope(values))
    assert result["frame_identity_verified"]
    assert not result["numerical_replay_reduction_authorized"]
    assert calls == count


@pytest.mark.parametrize("mutation", [
    lambda b: b.update(certificate_version="future"),
    lambda b: b.update(checker_digest="old"),
    lambda b: b.update(derivations=["forged", "forged"]),
    lambda b: b.update(operation_order=list(reversed(b["operation_order"]))),
    lambda b: b["frames"][0]["x"].update(strides=[1, 9]),
    lambda b: b["frames"][0]["x"].update(storage_offset=1),
    lambda b: b["frames"][0]["x"].update(bytes_hex="00"),
    lambda b: b["model"]["state"]["head.bias"].update(bytes_hex="00"),
    lambda b: b["environment"]["selected_native_binaries"][0].update(sha256="forged"),
    lambda b: b.update(unproven_obligations=[]),
    lambda b: b.update(prediction_reuse_authorized=True, numerical_replay_reduction_authorized=True),
    lambda b: b["baseline_artifact"]["payload"]["evidence"].update(pair_bitwise_equal=True, runs=[]),
])
def test_forged_evidence_or_self_declared_guarantees_fail(inputs, mutation):
    records, values = inputs
    body = build_frame_certificate(*records, **values).to_dict()
    mutation(body)
    with pytest.raises(ValueError):
        check_frame_certificate(FrameCertificate.from_dict(body), *records, **values)


def test_tensor_values_alone_do_not_establish_execution_identity():
    a = torch.arange(12, dtype=torch.float32).reshape(3, 4).clone()
    different_stride = a.T.contiguous().T
    assert torch.equal(a, different_stride)
    assert tensor_descriptor(a)["bytes_hex"] == tensor_descriptor(different_stride)["bytes_hex"]
    assert tensor_descriptor(a)["strides"] != tensor_descriptor(different_stride)["strides"]
    positive, negative = torch.tensor([0.]), torch.tensor([-0.])
    assert torch.equal(positive, negative)
    assert tensor_descriptor(positive)["bytes_hex"] != tensor_descriptor(negative)["bytes_hex"]
    view = torch.zeros(13)[1:].reshape(3, 4)
    assert tensor_descriptor(view)["storage_offset"] == 1
    with pytest.raises(ValueError):
        tensor_descriptor(torch.tensor([float("nan")]))
    with pytest.raises(ValueError):
        tensor_descriptor(torch.zeros(2, dtype=torch.float64))


def test_mutable_or_aliased_frame_layout_is_rejected(inputs, monkeypatch):
    _, values = inputs
    base = prepare_execution(values["left"], values["projection"], "canonical")
    x = base[0].T.contiguous().T
    monkeypatch.setattr("functor_gnn.execution_frame.prepare_execution", lambda *a: (x, *base[1:]))
    with pytest.raises(ValueError, match="owned"):
        _owned_frame(values["left"], values["projection"])


def test_owned_frames_and_weights_cannot_silently_change(inputs):
    records, values = inputs
    certificate = build_frame_certificate(*records, **values)
    session = FrameInspectionSession(certificate, *records, **values)
    session._frames[1][0][0, 0] += 1
    assert session.inspect(**inspect_scope(values))["status"] == "invalidated"
    session._frames[1][0][0, 0] -= 1
    assert session.inspect(**inspect_scope(values))["status"] == "invalidated"
    session = FrameInspectionSession(certificate, *records, **values)
    with torch.no_grad():
        session._model.head.bias.add_(1)
    assert session.inspect(**inspect_scope(values))["status"] == "invalidated"


def test_environment_context_model_and_projection_invalidation(inputs):
    records, values = inputs
    certificate = build_frame_certificate(*records, **values)
    session = FrameInspectionSession(certificate, *records, **values)
    scope = inspect_scope(values)
    for change in (
        dict(projection=replace(values["projection"], probe_weights=(0.,))),
        dict(source=replace(values["source"], execution_version="other")),
        dict(right=replace(values["right"], environment_ref="other")),
        dict(model_config=dict(values["model_config"], hidden_dim=16)),
    ):
        assert session.inspect(**dict(scope, **change))["status"] == "scope_mismatch"
    torch.use_deterministic_algorithms(False)
    assert session.inspect(**scope)["status"] == "invalidated"
    torch.use_deterministic_algorithms(True)
    assert session.inspect(**scope)["status"] == "invalidated"


def test_global_hooks_are_not_a_reviewed_backend(inputs):
    records, values = inputs
    hook = torch.nn.modules.module.register_module_forward_hook(lambda module, args, result: result)
    try:
        with pytest.raises(ValueError, match="hooks"):
            build_frame_certificate(*records, **values)
    finally:
        hook.remove()


def test_changed_model_commit_contents_and_unreviewed_native_binary(inputs, monkeypatch):
    records, values = inputs
    certificate = build_frame_certificate(*records, **values)
    session = FrameInspectionSession(certificate, *records, **values)
    import functor_gnn.execution_frame as module
    original = module._stamps
    monkeypatch.setattr(module, "_stamps", lambda paths: original(paths) + ("binary-changed",))
    assert session.inspect(**inspect_scope(values))["status"] == "invalidated"


def test_frame_equality_does_not_authorize_legacy_order_or_different_constructions(inputs):
    records, values = inputs
    request = replace(values["source"], preprocessing_version="legacy-order-v1")
    with pytest.raises(ValueError, match="canonical"):
        build_frame_certificate(*records, **dict(values, source=request, target=request))
    other_record = create_derivation(example_terms()["ethanol_other_recipe"])
    with pytest.raises(ValueError, match="literal construction"):
        build_frame_certificate(records[0], other_record, **values)


def test_floating_point_reordering_is_real_and_not_repaired_with_tolerance(inputs):
    _, values = inputs
    # Controlled legacy mean-pool accumulation counterexample, independent of
    # native Linear tile choices. Same multiset does not imply bitwise equality.
    a = torch.tensor([1e20, -1e20, 1., 1.])
    b = a[[0, 2, 1, 3]]
    assert a.mean().numpy().tobytes() != b.mean().numpy().tobytes()
    frame1 = prepare_execution(values["left"], values["projection"], "canonical")[:3]
    frame2 = prepare_execution(values["right"], values["projection"], "canonical")[:3]
    assert frame_descriptor(frame1) == frame_descriptor(frame2)


def test_changed_native_execution_flag_invalidates_certificate(inputs):
    records, values = inputs
    certificate = build_frame_certificate(*records, **values)
    original = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("medium" if original != "medium" else "highest")
        with pytest.raises(ValueError, match="invalidated"):
            check_frame_certificate(certificate, *records, **values)
    finally:
        torch.set_float32_matmul_precision(original)


def test_owned_module_hooks_order_and_config_changes_are_invalidated(inputs):
    records, values = inputs
    certificate = build_frame_certificate(*records, **values)
    session = FrameInspectionSession(certificate, *records, **values)
    hook = session._model.register_forward_hook(lambda module, args, out: out)
    try:
        assert session.inspect(**inspect_scope(values))["status"] == "invalidated"
    finally:
        hook.remove()
    session = FrameInspectionSession(certificate, *records, **values)
    session._model.config["num_layers"] = 100
    assert session.inspect(**inspect_scope(values))["status"] == "invalidated"


def test_weight_file_change_and_unverified_derived_state_are_denied(inputs):
    records, values = inputs
    certificate = build_frame_certificate(*records, **values)
    wrong = replace(values["right"], atoms=(values["right"].atoms[-1],) + values["right"].atoms[1:])
    with pytest.raises(ValueError, match="derivation"):
        build_frame_certificate(*records, **dict(values, right=wrong))
    weights = values["store"].project(values["source"].context.model_commit)
    weights["head.bias"].add_(1)
    path = values["store"].store_dir / f"{values['source'].context.model_commit}.pt"
    torch.save(weights, path)
    with pytest.raises(ValueError, match="Commit"):
        check_frame_certificate(certificate, *records, **values)
