"""Not a Contribution. Stored values require live membership AND replay anchors."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import hmac
import json
from pathlib import Path
import sys
import threading

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functor_gnn.canonical_execution import CANONICAL_PREPROCESSING_VERSION
from functor_gnn.certified_results import CertifiedResultStore, ExecutionLease
from functor_gnn.commit_store import CommitStore
from functor_gnn.equivalence import EquivalenceContext
from functor_gnn.equivalence_policy import ProjectionEquivalencePolicy, ReuseRequest, projection_definition_digest
from functor_gnn.equivalence_registry import EquivalenceRegistry, _digest, _json
from functor_gnn.model import FunctorGNN
from functor_gnn.projection import get_projection
from functor_gnn.reuse_benchmark import controlled_states
from functor_gnn.reuse_validation import deterministic_validation_environment


@pytest.fixture
def setup(tmp_path):
    with deterministic_validation_environment(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        model = FunctorGNN(in_dim=13).eval()
        commits = CommitStore(tmp_path / "commits")
        commit = commits.commit(model)
        projection = get_projection("assay_charge")
        digest = projection_definition_digest(projection)
        request = ReuseRequest(EquivalenceContext(
            task="contains_hetero_atom", projection_id=projection.projection_id,
            projection_digest=digest, model_commit=commit, seed=42),
            CANONICAL_PREPROCESSING_VERSION, "single-thread-cpu-v1")
        policy = ProjectionEquivalencePolicy("result-test", "1", projection.projection_id, digest, request.context.task)
        registry = EquivalenceRegistry(policy=policy, request=request, projection=projection,
                                       store=commits, model_config=model.config)
        states = controlled_states()
        a, b, unseen = states[24], states[25], states[27]
        registry.certify(a)
        registry.certify(b)
        session = registry.open_runtime()
        lease = ExecutionLease.open(session)
        scope = dict(request=request, policy=policy, projection=projection)
        store = CertifiedResultStore(tmp_path / "results", lease)
        yield store, lease, scope, a, b, unseen, commits, registry


def path_for(store, state, scope):
    decision = store.lease.session.lookup(state, **scope)
    return store._path(decision.class_id)


def test_actual_store_hit_across_certified_isomorphs_without_evaluation(setup, monkeypatch):
    store, lease, scope, a, b, _, _, _ = setup
    assert store.get(a, **scope).status == "miss"
    assert store.put_certified(a, **scope).status == "stored"

    def forbidden(*args, **kwargs):
        raise AssertionError("A hit must not evaluate/canonicalize/check isomorphism.")

    monkeypatch.setattr(FunctorGNN, "forward", forbidden)
    monkeypatch.setattr("functor_gnn.reuse_validation.canonical_execution_graph", forbidden)
    monkeypatch.setattr("functor_gnn.equivalence._match", forbidden)
    result = store.get(b, **scope)
    assert result.status == "hit"
    assert not result.authenticated_writer  # SHA-256 alone is not authentication
    assert result.payload["raw_logits_hex"]
    payload = result.payload
    payload["prediction"]["logits"][0] += 1
    assert store.get(b, **scope).payload != payload
    assert len(list(store.directory.glob("*.json"))) == 1
    with pytest.raises(FrozenInstanceError):
        lease.binding_digest = "other"


def test_disk_is_actually_read_even_with_a_warm_anchor(setup):
    store, _, scope, a, _, _, _, _ = setup
    store.put_certified(a, **scope)
    assert store.get(a, **scope).status == "hit"
    path_for(store, a, scope).unlink()
    assert store.get(a, **scope).status == "miss"


@pytest.mark.parametrize("mutation,expected", [
    (lambda r: r["body"]["payload"]["prediction"]["logits"].__setitem__(0, 99), "corrupt"),
    (lambda r: r.update(body_sha256="0" * 64), "corrupt"),
    (lambda r: r.update(schema_version="0"), "stale"),
    (lambda r: r.update(mac="forged"), "authentication_failed"),
])
def test_accidental_corruption_and_unsupported_versions(setup, mutation, expected):
    store, _, scope, a, _, _, _, _ = setup
    store.put_certified(a, **scope)
    path = path_for(store, a, scope)
    record = json.loads(path.read_text())
    mutation(record)
    path.write_text(json.dumps(record))
    result = store.get(a, **scope)
    assert result.status == expected and result.payload is None


def test_recomputed_hashes_cannot_replace_independently_verified_outputs(setup):
    store, _, scope, a, _, _, _, _ = setup
    store.put_certified(a, **scope)
    path = path_for(store, a, scope)
    record = json.loads(path.read_text())
    record["body"]["payload"]["raw_logits_hex"] = "0" * len(record["body"]["payload"]["raw_logits_hex"])
    record["body"]["payload_sha256"] = _digest(record["body"]["payload"])
    record["body_sha256"] = _digest(record["body"])
    path.write_text(_json(record))
    assert store.get(a, **scope).status == "corrupt"


@pytest.mark.parametrize("field,value", [
    ("source_evidence_digest", "stale"), ("binding_digest", "stale"),
    ("representative_digest", "stale"), ("lease_version", "stale"),
    ("result_verifier_digest", "stale"),
])
def test_stale_provenance_denied_even_with_recomputed_hash(setup, field, value):
    store, _, scope, a, _, _, _, _ = setup
    store.put_certified(a, **scope)
    path = path_for(store, a, scope)
    record = json.loads(path.read_text())
    record["body"]["provenance"][field] = value
    record["body_sha256"] = _digest(record["body"])
    path.write_text(_json(record))
    assert store.get(a, **scope).status == "stale"


def test_hmac_authentication_key_rotation_and_no_downgrade(setup):
    base, lease, scope, a, _, _, _, _ = setup
    store = CertifiedResultStore(base.directory, lease, authentication_key=b"fixture-only-do-not-deploy-key-32!")
    store.put_certified(a, **scope)
    assert store.get(a, **scope).authenticated_writer
    wrong = CertifiedResultStore(base.directory, lease, authentication_key=b"x" * 32)
    assert wrong.get(a, **scope).status == "authentication_failed"
    assert base.get(a, **scope).status == "authentication_failed"
    path = path_for(store, a, scope)
    record = json.loads(path.read_text())
    record["mac"] = "0" * 64
    path.write_text(_json(record))
    assert store.get(a, **scope).status == "authentication_failed"
    with pytest.raises(ValueError):
        CertifiedResultStore(base.directory, lease, authentication_key=b"short")


def test_even_a_valid_writer_mac_is_not_proof_of_numerical_correctness(setup):
    base, lease, scope, a, _, _, _, _ = setup
    key = b"z" * 32
    store = CertifiedResultStore(base.directory, lease, authentication_key=key)
    store.put_certified(a, **scope)
    path = path_for(store, a, scope)
    record = json.loads(path.read_text())
    record["body"]["payload"]["prediction"]["logits"][0] += 1
    record["body"]["payload_sha256"] = _digest(record["body"]["payload"])
    record["body_sha256"] = _digest(record["body"])
    header = {k: record[k] for k in ("schema_version", "integrity", "body", "body_sha256")}
    record["mac"] = hmac.new(key, _json(header).encode(), hashlib.sha256).hexdigest()
    path.write_text(_json(record))
    assert store.get(a, **scope).status == "corrupt"


def test_unseen_state_and_context_changes_cannot_hit(setup):
    store, _, scope, a, b, unseen, _, _ = setup
    store.put_certified(a, **scope)
    assert store.get(unseen, **scope).status == "needs_certification"
    assert store.get(replace(b, environment_ref="different"), **scope).payload is None
    assert store.get(b.to_graph(), **scope).status == "unsupported"
    for field, value in [("model_commit", "0" * 16), ("task", "other"),
                         ("projection_digest", "other"), ("seed", 17)]:
        request = replace(scope["request"], context=replace(scope["request"].context, **{field: value}))
        assert store.get(b, **dict(scope, request=request)).status == "scope_mismatch"
    assert store.get(b, **dict(scope, request=replace(
        scope["request"], preprocessing_version="old"))).status == "scope_mismatch"
    assert store.get(b, **dict(scope, projection=replace(
        scope["projection"], probe_weights=(0.,)))).status == "scope_mismatch"


def test_mutation_during_retrieval_is_detected_before_return(setup, monkeypatch):
    store, _, scope, a, _, _, commits, _ = setup
    store.put_certified(a, **scope)
    original = store._read

    def mutate(path):
        result = original(path)
        weights = commits.store_dir / f"{scope['request'].context.model_commit}.pt"
        weights.write_bytes(weights.read_bytes() + b"changed")
        return result

    monkeypatch.setattr(store, "_read", mutate)
    result = store.get(a, **scope)
    assert result.status == "invalidated" and result.payload is None


def test_native_environment_change_during_retrieval_denies(setup, monkeypatch):
    store, _, scope, a, _, _, _, _ = setup
    store.put_certified(a, **scope)
    original = store._read

    def mutate(path):
        data = original(path)
        torch.use_deterministic_algorithms(False)
        return data

    monkeypatch.setattr(store, "_read", mutate)
    assert store.get(a, **scope).status == "invalidated"
    torch.use_deterministic_algorithms(True)
    assert store.get(a, **scope).status == "invalidated"


def test_concurrent_atomic_writers_and_readers_return_only_verified_values(setup):
    store, lease, scope, a, b, _, _, _ = setup
    second = CertifiedResultStore(store.directory, lease)

    def access(index):
        target = store if index % 2 else second
        return (target.put_certified(a, **scope).status if index % 3 == 0
                else target.get(b, **scope).status)

    store.put_certified(a, **scope)
    with ThreadPoolExecutor(max_workers=4) as pool:
        statuses = list(pool.map(access, range(32)))
    assert set(statuses) == {"stored", "hit"}
    assert not list(store.directory.glob("tmp*"))


def test_cooperative_revocation_is_linearizable(setup, monkeypatch):
    store, lease, scope, a, _, _, _, _ = setup
    store.put_certified(a, **scope)
    started, release, revoked = threading.Event(), threading.Event(), threading.Event()
    original = store._read

    def paused(path):
        started.set()
        assert release.wait(5)
        return original(path)

    monkeypatch.setattr(store, "_read", paused)
    with ThreadPoolExecutor(max_workers=2) as pool:
        read = pool.submit(store.get, a, **scope)
        assert started.wait(5)

        def revoke():
            lease.revoke()
            revoked.set()

        closed = pool.submit(revoke)
        assert not revoked.wait(.02)
        release.set()
        assert read.result(5).status == "hit"
        closed.result(5)
    assert store.get(a, **scope).status == "invalidated"


def test_concurrent_external_file_change_during_io_is_not_a_hit(setup, monkeypatch):
    store, _, scope, a, _, _, commits, _ = setup
    store.put_certified(a, **scope)
    started, release = threading.Event(), threading.Event()
    original = store._read

    def paused(path):
        started.set()
        assert release.wait(5)
        return original(path)

    monkeypatch.setattr(store, "_read", paused)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(store.get, a, **scope)
        assert started.wait(5)
        path = commits.store_dir / f"{scope['request'].context.model_commit}.pt"
        path.touch()
        release.set()
        result = future.result(5)
    assert result.status == "invalidated" and result.payload is None


@pytest.mark.parametrize("content", [b"{", b"null", b"[]", b"x" * 1_048_577])
def test_malformed_and_oversized_records_fail_closed(setup, content):
    store, _, scope, a, _, _, _, _ = setup
    store.put_certified(a, **scope)
    path_for(store, a, scope).write_bytes(content)
    result = store.get(a, **scope)
    assert result.status == "corrupt" and result.payload is None


def test_exact_byte_fast_path_and_full_verifier_have_identical_decisions(setup):
    fast, lease, scope, a, b, _, _, _ = setup
    strict = CertifiedResultStore(fast.directory, lease, exact_record_fast_path=False)
    fast.put_certified(a, **scope)
    assert fast.get(b, **scope).payload == strict.get(b, **scope).payload
    # Harmless reformatting cannot use the byte fast path, but remains verifiable.
    path = path_for(fast, a, scope)
    path.write_text(json.dumps(json.loads(path.read_text()), indent=2))
    assert fast.get(b, **scope).payload == strict.get(b, **scope).payload
    data = json.loads(path.read_text())
    data["body"]["payload"]["raw_logits_hex"] = "forged"
    data["body"]["payload_sha256"] = _digest(data["body"]["payload"])
    data["body_sha256"] = _digest(data["body"])
    path.write_text(_json(data))
    assert fast.get(b, **scope).status == strict.get(b, **scope).status == "corrupt"


def test_filling_with_an_actual_result_requires_exact_replay_equality(setup):
    store, _, scope, a, b, _, _, _ = setup
    decision = store.lease.session.lookup(a, **scope)
    payload = json.loads(store.lease.session._certified_results[decision.class_id][0])
    invalid = json.loads(_json(payload))
    invalid["raw_logits_hex"] = "forged"
    assert store.put_result(a, invalid, **scope).status == "unverified_result"
    assert store.get(b, **scope).status == "miss"
    assert store.put_result(a, payload, **scope).status == "stored"
    assert store.get(b, **scope).payload == payload


def test_failed_atomic_replace_preserves_previous_valid_record(setup, monkeypatch):
    store, _, scope, a, _, _, _, _ = setup
    store.put_certified(a, **scope)
    original = path_for(store, a, scope).read_bytes()

    def fail(*args):
        raise OSError("simulated disk write failure")

    monkeypatch.setattr("functor_gnn.certified_results.os.replace", fail)
    with pytest.raises(OSError):
        store.put_certified(a, **scope)
    assert path_for(store, a, scope).read_bytes() == original
    assert store.get(a, **scope).status == "hit"
    assert len(list(store.directory.iterdir())) == 1


def test_restricted_lease_creation_requires_a_live_registry(setup):
    store, lease, _, _, _, _, _, _ = setup
    with pytest.raises(ValueError):
        ExecutionLease.open(object())
    lease.revoke()
    with pytest.raises(ValueError):
        ExecutionLease.open(lease.session)


def test_duplicate_json_keys_are_not_a_valid_authenticated_record(setup):
    store, _, scope, a, _, _, _, _ = setup
    store.put_certified(a, **scope)
    path = path_for(store, a, scope)
    original = path.read_text()
    path.write_text('{"schema_version":"old",' + original[1:])
    assert store.get(a, **scope).status == "corrupt"
