"""Not a Contribution under Apache-2.0; proprietary to this session.

Pair-specific, replay-verified computational reuse. Trusted boundary: the local
verifier/interpreter and reviewed source, not a caller's assertion or signature.
No chemical validation, universal floating-point theorem, or cache is provided.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
import os
import re
import sys

import numpy as np
import torch

from .canonicalize import canonicalize_graph, canonicalize_edge_attr, normalize_adj
from .canonical_execution import canonical_execution_graph, CANONICAL_PREPROCESSING_VERSION
from .commit_store import CommitStore, _hash_state
from .equivalence_policy import ProjectionEquivalencePolicy, ReuseRequest, projection_definition_digest
from .model import FunctorGNN
from .molecular_state import MolecularState
from .projection import Projection, apply_projection_features

VALIDATION_VERSION = "exact-isomorphism-cpu-replay-v2"
PROOF_VERSION = "shared-message-passing-mean-pool-v1"
# Reviewed operations to which the proof in README applies. Source changes
# require review and an explicit validator/version update, not a new user flag.
REVIEWED_SEMANTICS = "92144bada08a272adc2ee404ca266912f066290b7e2c905e85646bf60c523285"


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _semantics_digest():
    h = hashlib.sha256()
    for name in ("model.py", "canonicalize.py", "projection.py", "inference.py", "chemistry.py",
                 "molecular_state.py", "equivalence.py", "equivalence_policy.py", "commit_store.py",
                 "canonical_execution.py"):
        h.update(name.encode())
        h.update(Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()


def execution_environment():
    """Concrete environment binding, not an arbitrary execution-version label."""
    if (not torch.are_deterministic_algorithms_enabled()
            or torch.is_deterministic_algorithms_warn_only_enabled()
            or torch.get_num_threads() != 1
            or torch.get_default_dtype() != torch.float32
            or str(torch.get_default_device()) != "cpu"
            or torch.is_autocast_enabled("cpu")):
        raise ValueError("Requires deterministic non-autocast CPU float32 execution with one thread.")
    return dict(python=sys.version, platform=platform.platform(), machine=platform.machine(),
                torch=torch.__version__, numpy=np.__version__, build=torch.__config__.show(),
                threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                deterministic=True, device="cpu", dtype="float32",
                cpu_capability=torch.backends.cpu.get_cpu_capability(),
                processor=platform.processor(), byteorder=sys.byteorder,
                runtime_environment={k: v for k, v in sorted(os.environ.items())
                                     if k.startswith(("OMP_", "MKL_", "OPENBLAS_", "TORCH_"))},
                mkldnn=torch.backends.mkldnn.enabled,
                mkldnn_deterministic=torch.backends.mkldnn.deterministic,
                matmul_precision=torch.get_float32_matmul_precision())


@contextmanager
def deterministic_validation_environment():
    """Explicit opt-in for local validation; restore prior process settings.

    Process-global flags: do not use concurrently with other execution.
    """
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    threads = torch.get_num_threads()
    try:
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)
        torch.set_num_threads(threads)


@dataclass(frozen=True)
class ValidationArtifact:
    """Versioned portable JSON evidence; untrusted until independently replayed."""
    payload_json: str
    schema_version: str = "1"

    def to_dict(self):
        return dict(schema_version=self.schema_version, payload=json.loads(self.payload_json))

    @classmethod
    def from_dict(cls, value):
        if (type(value) is not dict or set(value) != {"schema_version", "payload"}
                or value["schema_version"] != "1" or type(value["payload"]) is not dict):
            raise ValueError("Unsupported validation artifact schema.")
        return cls(_json(value["payload"]))

    @property
    def digest(self):
        return _digest(self.to_dict())


@dataclass(frozen=True)
class InferenceReuseAuthorization:
    prediction_reuse_authorized: bool
    reason: str
    artifact_digest: str | None = None
    scope: str = "pair-specific-computational-prediction-fields-only"


def prepare_execution(state, projection, execution_order="legacy"):
    """Prepare tensors only; legacy ordering remains the default everywhere."""
    graph = state.to_graph()
    x = apply_projection_features(graph["x"], projection)
    if execution_order == "canonical":
        x, adj, edge, perm = canonical_execution_graph(x, graph["adj"], graph["edge_attr"])
    elif execution_order == "legacy":
        x, adj, perm = canonicalize_graph(x, graph["adj"])
        edge = canonicalize_edge_attr(graph["edge_attr"], perm)
    else:
        raise ValueError("Unsupported execution order.")
    return x, normalize_adj(adj), edge, perm


def _execute(model, state, projection, task, execution_order="legacy"):
    x, adj, edge, _ = prepare_execution(state, projection, execution_order)
    with torch.no_grad():
        logits = model(x, adj, edge)
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite prediction cannot be validated.")
    if task == "esol":
        prediction = {"prediction": round(float(logits.view(-1)[0]), 8)}
    else:
        probs = torch.softmax(logits, dim=-1)
        prediction = dict(predicted_class=int(probs.argmax()),
                          logits=[round(float(v), 8) for v in logits.tolist()],
                          probs=[round(float(v), 8) for v in probs.tolist()])
    # Byte evidence distinguishes signed zeros and sub-rounding differences.
    return dict(raw_logits_hex=logits.contiguous().numpy().tobytes().hex(),
                raw_shape=list(logits.shape), prediction=prediction)


def build_validation_artifact(
    left: MolecularState, right: MolecularState, *, policy: ProjectionEquivalencePolicy,
    source: ReuseRequest, target: ReuseRequest, projection: Projection,
    store: CommitStore, model_config: dict, execution_order: str = "legacy",
) -> ValidationArtifact:
    """Generate checkable evidence for THIS pair, not a certificate for all graphs.

    Four actual forwards (L,R,L,R) check both repeatability and representation
    equality. A failed numerical comparison is recorded, never rounded away.
    Construction preserves caller RNG state and never trains/changes weights.
    """
    if _semantics_digest() != REVIEWED_SEMANTICS:
        raise ValueError("Unreviewed inference/preprocessing semantics.")
    if execution_order not in ("legacy", "canonical"):
        raise ValueError("Unsupported execution order.")
    if execution_order == "canonical" and (
        source.preprocessing_version != CANONICAL_PREPROCESSING_VERSION
        or target.preprocessing_version != CANONICAL_PREPROCESSING_VERSION
    ):
        raise ValueError("Canonical execution requires its distinct preprocessing version.")
    if execution_order == "legacy" and (
        source.preprocessing_version == CANONICAL_PREPROCESSING_VERSION
        or target.preprocessing_version == CANONICAL_PREPROCESSING_VERSION
    ):
        raise ValueError("Canonical preprocessing cannot authorize legacy execution.")
    environment = execution_environment()
    if type(store) is not CommitStore or type(projection) is not Projection:
        raise ValueError("Only the concrete local CommitStore and Projection are supported.")
    if projection_definition_digest(projection) != policy.projection_digest or projection.projection_id != policy.projection_id:
        raise ValueError("Projection definition does not match policy.")
    gate = policy.evaluate(left, right, source=source, target=target)
    if gate.outcome != "eligible_for_validation":
        raise ValueError("Policy gates failed: " + "; ".join(gate.reasons))
    expected = {"in_dim", "hidden_dim", "num_classes", "num_layers"}
    if (set(model_config) != expected or any(type(v) is not int or v <= 0 for v in model_config.values())
            or model_config["in_dim"] != 13
            or (source.context.task == "esol" and model_config["num_classes"] != 1)):
        raise ValueError("Unsupported concrete FunctorGNN configuration.")
    commit = source.context.model_commit
    if not re.fullmatch(r"[0-9a-f]{16}", commit) or store.get_commit(commit) is None:
        raise ValueError("Unknown committed model.")
    path = store.store_dir / f"{commit}.pt"
    weights = store.project(commit)
    if _hash_state(weights) != commit:
        raise ValueError("Committed weight contents do not match commit ID.")
    if any(v.dtype != torch.float32 or not torch.isfinite(v).all() for v in weights.values()):
        raise ValueError("Only finite CPU float32 committed weights are supported.")
    # No caller-supplied subclass, model hooks, dropout, or training-mode module.
    with torch.random.fork_rng(devices=[]):
        model = FunctorGNN(**model_config)
        model.load_state_dict(weights, strict=True)
        model.eval()
        if execution_order == "legacy":
            runs = [_execute(model, state, projection, source.context.task)
                    for state in (left, right, left, right)]
        else:
            runs = [_execute(model, state, projection, source.context.task, execution_order)
                    for state in (left, right, left, right)]
    repeatable = runs[0] == runs[2] and runs[1] == runs[3]
    equal = runs[0] == runs[1]
    return ValidationArtifact(_json(dict(
        validation_version=VALIDATION_VERSION, proof_version=PROOF_VERSION,
        execution_order=execution_order,
        claim="mathematical-inference-equivalence-not-chemical-behavior",
        semantics_digest=REVIEWED_SEMANTICS,
        verifier_digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        policy=gate.to_dict(), model_config=model_config,
        commit_file_digest=hashlib.sha256(path.read_bytes()).hexdigest(),
        execution_environment=environment,
        evidence=dict(runs=runs, deterministic_repeats_equal=repeatable,
                      pair_bitwise_equal=equal),
    )))


def authorize_inference_reuse(
    artifact: ValidationArtifact, *, source_prediction: dict, **validation_inputs,
) -> InferenceReuseAuthorization:
    """Recompute all evidence; a self-authored JSON record cannot grant reuse.

    Authorization covers only the named pair and verified prediction fields in
    this environment. It does NOT cover run IDs/timestamps, future commits,
    untested permutations, alternate backends, or a stored inference event.
    """
    try:
        if type(artifact) is not ValidationArtifact or artifact.schema_version != "1":
            raise ValueError("Unsupported validation artifact.")
        payload = json.loads(artifact.payload_json)
        if type(payload) is not dict or payload.get("validation_version") != VALIDATION_VERSION:
            raise ValueError("Validation version mismatch.")
        fresh = build_validation_artifact(**validation_inputs)
        if artifact.to_dict() != fresh.to_dict():
            raise ValueError("Artifact invalidated: inputs, evidence, semantics, or environment changed.")
        evidence = payload["evidence"]
        if not evidence["deterministic_repeats_equal"] or not evidence["pair_bitwise_equal"]:
            raise ValueError("Mathematical invariance is not bitwise numerical equality for this pair.")
        if source_prediction != evidence["runs"][0]["prediction"]:
            raise ValueError("Source prediction does not match independently replayed committed inference.")
        return InferenceReuseAuthorization(True, "Exact pair-specific replay evidence verified.", fresh.digest)
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        return InferenceReuseAuthorization(False, str(exc))
