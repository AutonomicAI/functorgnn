"""Not a Contribution. Runtime trust comes from offline exact/replay admission."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functor_gnn.canonical_execution import CANONICAL_PREPROCESSING_VERSION
from functor_gnn.chemistry import build_molecule_graph
from functor_gnn.commit_store import CommitStore
from functor_gnn.equivalence import EquivalenceContext
from functor_gnn.equivalence_policy import ProjectionEquivalencePolicy, ReuseRequest, projection_definition_digest
from functor_gnn.equivalence_registry import EquivalenceRegistry, candidate_fingerprint
from functor_gnn.model import FunctorGNN
from functor_gnn.molecular_state import MolecularState, AtomState, BondState
from functor_gnn.projection import get_projection
from functor_gnn.reuse_benchmark import controlled_states
from functor_gnn.reuse_validation import deterministic_validation_environment


@pytest.fixture
def scope(tmp_path):
    with deterministic_validation_environment(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        model = FunctorGNN(in_dim=13).eval()
        store = CommitStore(tmp_path / "commits")
        commit = store.commit(model)
        projection = get_projection("assay_charge")
        digest = projection_definition_digest(projection)
        request = ReuseRequest(EquivalenceContext(
            task="contains_hetero_atom", model_commit=commit, seed=42,
            projection_id=projection.projection_id, projection_digest=digest),
            CANONICAL_PREPROCESSING_VERSION, "single-thread-cpu-v1")
        policy = ProjectionEquivalencePolicy("registry-test", "1", projection.projection_id,
                                             digest, request.context.task)
        yield dict(policy=policy, request=request, projection=projection, store=store,
                   model_config=model.config)


def lookup(session, state, scope):
    return session.lookup(state, **{k: scope[k] for k in ("request", "policy", "projection")})


def test_offline_admission_and_runtime_do_no_forward_or_canonicalization(scope, monkeypatch):
    registry = EquivalenceRegistry(**scope)
    states = controlled_states()
    class_id = registry.certify(states[24])
    assert registry.certify(states[25]) == class_id
    session = registry.open_runtime()

    def forbidden(*args, **kwargs):
        raise AssertionError("Runtime must not canonicalize or execute GNN.")

    monkeypatch.setattr("functor_gnn.reuse_validation.canonical_execution_graph", forbidden)
    monkeypatch.setattr(FunctorGNN, "forward", forbidden)
    monkeypatch.setattr("functor_gnn.equivalence._match", forbidden)
    result = lookup(session, states[25], scope)
    assert result.prediction_reuse_authorized
    assert result.class_id == class_id and result.evidence_digest
    assert result.candidate_checks == 0
    assert "prediction" not in result.to_dict()


def test_unknown_isomorphic_representation_requires_certification(scope):
    registry = EquivalenceRegistry(**scope)
    a, b = controlled_states()[24:26]
    registry.certify(a)
    session = registry.open_runtime()
    assert lookup(session, b, scope).status == "needs_certification"
    assert not lookup(session, b, scope).prediction_reuse_authorized
    registry.certify(b)
    assert lookup(session, b, scope).status == "needs_certification"  # immutable snapshot
    assert lookup(registry.open_runtime(), b, scope).prediction_reuse_authorized


def _regular_graphs():
    cycle = build_molecule_graph("C6", ["C"] * 6,
                                [(i, (i + 1) % 6, "single") for i in range(6)], 0)
    triangles = build_molecule_graph("2C3", ["C"] * 6, [
        (0, 1, "single"), (1, 2, "single"), (2, 0, "single"),
        (3, 4, "single"), (4, 5, "single"), (5, 3, "single")], 0)
    known = dict(stereochemistry="not_applicable", conformational_state_ref="fixture:static",
                 environment_ref="fixture:vacuum", interaction_state_ref="fixture:no-target",
                 temporal_state_ref="fixture:static")
    return [MolecularState.from_graph(g, **known) for g in (cycle, triangles)]


def test_real_wl_collision_is_not_structural_or_numerical_proof(scope):
    a, b = _regular_graphs()
    assert candidate_fingerprint(a) == candidate_fingerprint(b)
    registry = EquivalenceRegistry(**scope)
    first_id = registry.certify(a)
    result = lookup(registry.open_runtime(), b, scope)
    assert result.status == "miss" and result.candidate_checks == 1
    assert not result.prediction_reuse_authorized
    assert registry.certify(b) != first_id
    assert len(registry.to_dict()["classes"]) == 2
    assert lookup(registry.open_runtime(), b, scope).prediction_reuse_authorized


def test_forced_membership_hash_collision_still_requires_full_state_equality(scope, monkeypatch):
    monkeypatch.setattr("functor_gnn.equivalence_registry._member_bucket", lambda _: 0)
    registry = EquivalenceRegistry(**scope)
    a, b = controlled_states()[24:26]
    registry.certify(a)
    session = registry.open_runtime()
    assert lookup(session, a, scope).prediction_reuse_authorized
    assert lookup(session, b, scope).status == "needs_certification"
    changed = replace(a, bonds=(BondState(0, 1, "double"),) + a.bonds[1:])
    assert not lookup(session, changed, scope).prediction_reuse_authorized


def test_fingerprints_are_reordering_invariant_but_preserve_supported_labels():
    states = controlled_states()
    for start in range(0, 44, 4):
        assert len({candidate_fingerprint(s) for s in states[start:start + 4]}) == 1
    a = states[24]
    assert candidate_fingerprint(replace(a, atoms=(AtomState("N"),) + a.atoms[1:])) != candidate_fingerprint(a)
    assert candidate_fingerprint(replace(a, bonds=(BondState(0, 1, "double"),) + a.bonds[1:])) != candidate_fingerprint(a)


def test_persistence_reverifies_every_artifact(scope, tmp_path, monkeypatch):
    registry = EquivalenceRegistry(**scope)
    state = controlled_states()[24]
    registry.certify(state)
    path = tmp_path / "registry.json"
    registry.save(path)
    restored = EquivalenceRegistry.load_verified(path, **scope)
    assert restored.to_dict() == registry.to_dict()
    assert lookup(restored.open_runtime(), state, scope).prediction_reuse_authorized
    import functor_gnn.equivalence_registry as module
    count = 0
    original = module.authorize_inference_reuse

    def count_verification(*args, **kwargs):
        nonlocal count
        count += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "authorize_inference_reuse", count_verification)
    EquivalenceRegistry.load_verified(path, **scope)
    assert count == 1


@pytest.mark.parametrize("mutation", [
    lambda v: v.update(schema_version="2"),
    lambda v: v.update(fingerprint_version="unknown"),
    lambda v: v["scope"]["request"]["context"].update(model_commit="bad"),
    lambda v: v["classes"][0]["members"][0]["artifact"]["payload"].update(validation_version="old"),
    lambda v: v["classes"][0]["members"][0]["artifact"]["payload"]["evidence"].update(pair_bitwise_equal=True,
        runs=[]),
    lambda v: v["classes"][0]["members"][0]["state"].update(environment_ref="changed"),
    lambda v: v["classes"][0]["members"][0]["state"]["atoms"][0].update(stereo="R"),
    lambda v: v["classes"][0].update(members=[]),
])
def test_untrusted_disk_flags_and_versions_cannot_authorize(scope, tmp_path, mutation):
    registry = EquivalenceRegistry(**scope)
    registry.certify(controlled_states()[24])
    data = registry.to_dict()
    mutation(data)
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(data))
    with pytest.raises((ValueError, TypeError, KeyError, IndexError)):
        EquivalenceRegistry.load_verified(path, **scope)


@pytest.mark.parametrize("field,value", [
    ("model_commit", "0" * 16), ("projection_id", "changed"),
    ("projection_digest", "changed"), ("task", "other"), ("seed", 17),
    ("conditions", (("solvent", "changed"),)),
])
def test_runtime_request_binding(scope, field, value):
    registry = EquivalenceRegistry(**scope)
    state = controlled_states()[24]
    registry.certify(state)
    session = registry.open_runtime()
    changed = dict(scope, request=replace(scope["request"], context=replace(
        scope["request"].context, **{field: value})))
    assert lookup(session, state, changed).status == "scope_mismatch"
    assert lookup(session, state, scope).prediction_reuse_authorized


def test_runtime_policy_projection_preprocessing_and_state_context_binding(scope):
    registry = EquivalenceRegistry(**scope)
    state = controlled_states()[24]
    registry.certify(state)
    session = registry.open_runtime()
    for change in [
        dict(policy=replace(scope["policy"], policy_version="2")),
        dict(projection=replace(scope["projection"], probe_weights=(0.,))),
        dict(request=replace(scope["request"], preprocessing_version="legacy-order-v1")),
        dict(request=replace(scope["request"], execution_version="different")),
    ]:
        assert lookup(session, state, dict(scope, **change)).status == "scope_mismatch"
    assert not lookup(session, replace(state, environment_ref="different"), scope).prediction_reuse_authorized
    assert not lookup(session, replace(state, stereochemistry="unknown"), scope).prediction_reuse_authorized


def test_commit_mutation_and_observed_environment_change_expire_session(scope):
    registry = EquivalenceRegistry(**scope)
    state = controlled_states()[24]
    registry.certify(state)
    session = registry.open_runtime()
    torch.use_deterministic_algorithms(False)
    assert lookup(session, state, scope).status == "invalidated"
    torch.use_deterministic_algorithms(True)
    assert lookup(session, state, scope).status == "invalidated"  # no silent revival
    session = registry.open_runtime()
    path = scope["store"].store_dir / f"{scope['request'].context.model_commit}.pt"
    path.write_bytes(path.read_bytes() + b"changed")
    assert lookup(session, state, scope).status == "invalidated"
    with pytest.raises(ValueError, match="invalidated"):
        registry.open_runtime()


def test_code_and_registry_file_changes_invalidate(scope, tmp_path):
    registry = EquivalenceRegistry(**scope)
    state = controlled_states()[24]
    registry.certify(state)
    path = tmp_path / "registry.json"
    registry.save(path)
    session = EquivalenceRegistry.load_verified(path, **scope).open_runtime()
    path.write_text(path.read_text() + " ")
    assert lookup(session, state, scope).status == "invalidated"


def test_changed_code_is_detected_without_writing_repository_sources(scope, monkeypatch):
    registry = EquivalenceRegistry(**scope)
    registry.certify(controlled_states()[24])
    session = registry.open_runtime()
    import functor_gnn.equivalence_registry as module
    original = module._stamps
    monkeypatch.setattr(module, "_stamps", lambda paths: original(paths) + ("changed",))
    assert lookup(session, controlled_states()[24], scope).status == "invalidated"


def test_unknown_chemistry_and_large_canonical_search_fail_closed(scope):
    registry = EquivalenceRegistry(**scope)
    state = controlled_states()[24]
    with pytest.raises(ValueError):
        registry.certify(state.to_graph())
    registry.certify(state)
    assert lookup(registry.open_runtime(), state.to_graph(), scope).status == "unsupported"
    graph = state.to_graph()
    graph["atoms"][0]["stereo"] = "R"
    with pytest.raises(ValueError):
        MolecularState.from_graph(graph)
    with pytest.raises(ValueError):
        registry.certify(replace(state, stereochemistry="unknown"))
    large = replace(state, atoms=(AtomState("C"),) * 10, bonds=())
    with pytest.raises(RuntimeError):
        registry.certify(large)


def test_registry_construction_and_activation_scope_fail_closed(scope):
    with pytest.raises(ValueError):
        EquivalenceRegistry(**dict(scope, request=replace(scope["request"], preprocessing_version="legacy")))
    registry = EquivalenceRegistry(**scope)
    with pytest.raises(ValueError):
        registry.open_runtime()
    registry.certify(controlled_states()[24])
    registry.model_config["hidden_dim"] += 1
    with pytest.raises(ValueError):
        registry.open_runtime()


def test_mutable_projection_input_cannot_change_a_sealed_runtime_scope(scope):
    mutable = replace(scope["projection"], feature_weights=list(scope["projection"].feature_weights))
    local = dict(scope, projection=mutable)
    registry = EquivalenceRegistry(**local)
    state = controlled_states()[24]
    registry.certify(state)
    session = registry.open_runtime()
    assert lookup(session, state, local).prediction_reuse_authorized
    mutable.feature_weights[0] *= 2
    assert lookup(session, state, local).status == "scope_mismatch"


def test_candidate_budget_overflow_is_unknown_not_proof(scope):
    registry = EquivalenceRegistry(**scope)
    a, b = controlled_states()[24:26]
    registry.certify(a)
    session = registry.open_runtime()
    session._candidates[candidate_fingerprint(b)] = [a] * 65
    assert lookup(session, b, scope).status == "undetermined"
    assert not lookup(session, b, scope).prediction_reuse_authorized


def test_load_rejects_an_equivalent_class_split_with_different_representative(scope, tmp_path):
    a, b = controlled_states()[24:26]
    left = EquivalenceRegistry(**scope)
    right = EquivalenceRegistry(**scope)
    left.certify(a)
    right.certify(b)
    combined = left.to_dict()
    combined["classes"] += right.to_dict()["classes"]
    path = tmp_path / "split.json"
    path.write_text(json.dumps(combined))
    with pytest.raises(ValueError, match="Duplicate"):
        EquivalenceRegistry.load_verified(path, **scope)


def test_native_numeric_mode_changes_invalidate_and_are_persisted(scope, tmp_path, monkeypatch):
    import functor_gnn.equivalence_registry as module
    registry = EquivalenceRegistry(**scope)
    state = controlled_states()[24]
    registry.certify(state)
    path = tmp_path / "registry.json"
    registry.save(path)
    assert registry.to_dict()["binding"]["numeric_mode_probe"] == module._numeric_modes()
    session = registry.open_runtime()
    changed = list(module._numeric_modes())
    changed[0] ^= 1
    monkeypatch.setattr(module, "_numeric_modes", lambda: changed)
    assert lookup(session, state, scope).status == "invalidated"
    with pytest.raises(ValueError, match="invalidated"):
        registry.open_runtime()
    with pytest.raises(ValueError, match="environment"):
        EquivalenceRegistry.load_verified(path, **scope)
