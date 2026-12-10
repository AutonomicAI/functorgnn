"""Not a Contribution under Apache-2.0; proprietary to this session.

Experimental frame identity certificate. All numerical authorization remains
with the existing eight-forward verifier. A checked frame is NOT a guarantee
that unobserved native backend state is a deterministic function of its bytes.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import marshal
import os
import re
from pathlib import Path
import tempfile
import threading

import torch

from .canonical_execution import CANONICAL_PREPROCESSING_VERSION
from .chemical_derivation import DerivationRecord, verify_derivation, _verified_witness
from .commit_store import CommitStore, _hash_state
from .equivalence_registry import _numeric_modes, _stamps
from .model import FunctorGNN
from .reuse_validation import (
    ValidationArtifact, build_validation_artifact, authorize_inference_reuse,
    prepare_execution, execution_environment, _semantics_digest, REVIEWED_SEMANTICS,
)

FRAME_VERSION = "canonical-cpu-frame-identity-v1"
MAX_BYTES = 8_388_608
UNPROVEN = (
    "native-kernels-deterministic-for-every-identical-frame",
    "intermediate-allocation-and-address-independent-dispatch",
    "complete-transitive-BLAS-runtime-and-floating-point-state",
    "absence-of-uncoordinated-mutation-or-hardware-faults",
)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate certificate JSON fields.")
        result[key] = value
    return result


@dataclass(frozen=True)
class FrameCertificate:
    payload_json: str

    def __post_init__(self):
        if type(self.payload_json) is not str or len(self.payload_json.encode()) > MAX_BYTES:
            raise ValueError("Frame certificate size/type invalid.")
        try:
            value = json.loads(self.payload_json, object_pairs_hook=_unique)
            if type(value) is not dict:
                raise ValueError("Certificate object required.")
            normalized = _json(value)
        except (TypeError, RecursionError, json.JSONDecodeError) as exc:
            raise ValueError("Malformed frame certificate.") from exc
        if len(normalized.encode()) > MAX_BYTES:
            raise ValueError("Normalized frame certificate oversized.")
        object.__setattr__(self, "payload_json", normalized)

    @classmethod
    def from_dict(cls, value):
        return cls(_json(value))

    def to_dict(self):
        return json.loads(self.payload_json)

    @property
    def digest(self):
        return _sha(self.payload_json.encode())

    def save(self, path):
        path = Path(path)
        text = _json(dict(payload=self.to_dict(), sha256=self.digest))
        if len(text.encode()) > MAX_BYTES:
            raise ValueError("Persisted certificate oversized.")
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            try:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            except BaseException:
                temp.unlink(missing_ok=True)
                raise
        try:
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as handle:
            raw = handle.read(MAX_BYTES+1)
        if len(raw) > MAX_BYTES:
            raise ValueError("Frame certificate file oversized.")
        value = json.loads(raw, object_pairs_hook=_unique)
        if type(value) is not dict or set(value) != {"payload", "sha256"}:
            raise ValueError("Invalid certificate envelope.")
        certificate = cls.from_dict(value["payload"])
        if certificate.digest != value["sha256"]:
            raise ValueError("Certificate checksum mismatch (not authentication).")
        return certificate


def tensor_descriptor(tensor):
    """Logical bytes PLUS execution-relevant view/layout metadata; no tolerance."""
    if type(tensor) is not torch.Tensor or tensor.layout != torch.strided or tensor.device.type != "cpu":
        raise ValueError("Concrete dense CPU tensors only.")
    if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
        raise ValueError("Finite float32 tensors required.")
    if tensor.is_conj() or tensor.is_neg():
        raise ValueError("Lazy conjugate/negative views unsupported.")
    return dict(dtype=str(tensor.dtype), device=str(tensor.device), shape=list(tensor.shape),
                strides=list(tensor.stride()), layout=str(tensor.layout),
                contiguous=tensor.is_contiguous(), storage_offset=tensor.storage_offset(),
                storage_nbytes=tensor.untyped_storage().nbytes(),
                requires_grad=tensor.requires_grad, alignment_mod64=tensor.data_ptr() % 64,
                bytes_hex=tensor.detach().contiguous().numpy().tobytes().hex())


def frame_descriptor(frame):
    if type(frame) not in (tuple, list) or len(frame) != 3:
        raise ValueError("Three model inputs required.")
    return {name: tensor_descriptor(value) for name, value in zip(("x", "adj_norm", "edge_attr"), frame)}


def _owned_frame(state, projection):
    frame = prepare_execution(state, projection, "canonical")[:3]
    for value in frame:
        desc = tensor_descriptor(value)
        if (not desc["contiguous"] or desc["storage_offset"] != 0 or desc["requires_grad"]
                or desc["storage_nbytes"] != value.numel()*value.element_size() or value._base is not None):
            raise ValueError("Only owned, contiguous, zero-offset canonical inputs supported.")
    if len({t.untyped_storage().data_ptr() for t in frame}) != 3:
        raise ValueError("Aliased input storages unsupported.")
    return frame


def _no_global_hooks():
    module = torch.nn.modules.module
    if any(isinstance(value, dict) and value for name, value in vars(module).items()
           if name.startswith("_global_") and "hook" in name):
        raise ValueError("Global module hooks are not reviewed execution semantics.")


def _native_paths():
    paths = [Path(torch._C.__file__)]
    lib = Path(torch.__file__).parent / "lib"
    paths += [p for p in lib.glob("*") if p.is_file() and
              (p.name.startswith("libtorch_cpu.") or p.name.startswith("libc10."))]
    return tuple(sorted(set(paths)))


@lru_cache(maxsize=16)
def _native_sha(path, stamp):
    file = Path(path)
    if _stamps((file,))[0] != stamp:
        raise ValueError("Native library changed before hashing.")
    digest = hashlib.sha256()
    with file.open("rb") as handle:
        for block in iter(lambda: handle.read(1_048_576), b""):
            digest.update(block)
    if _stamps((file,))[0] != stamp:
        raise ValueError("Native library changed during hashing.")
    return digest.hexdigest()


def native_manifest():
    """Selected on-disk Torch binary hashes; NOT complete loaded-library attestation."""
    return [dict(path=str(path), size=path.stat().st_size,
                 sha256=_native_sha(str(path), _stamps((path,))[0]))
            for path in _native_paths()]


def operation_order(config, task):
    operations = []
    for i in range(config["num_layers"]):
        operations += [f"layer{i}:bond-strength-contraction", f"layer{i}:edge-scale-and-adj-product",
                       f"layer{i}:matrix-aggregate", f"layer{i}:shared-linear-bias", f"layer{i}:relu"]
    return operations + ["mean-over-node-axis", "linear-head",
                         "scalar-round-8" if task == "esol" else "softmax-argmax-round-8"]


def _model_snapshot(model):
    modules = []
    for name, module in model.named_modules():
        forward = getattr(module.forward, "__func__", module.forward)
        code = getattr(forward, "__code__", None)
        hooks = sum(len(getattr(module, kind, {})) for kind in (
            "_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"))
        if hooks or getattr(module, "_compiled_call_impl", None) is not None:
            raise ValueError("Owned module hooks/compiled dispatch are unsupported.")
        modules.append(dict(name=name, type=f"{type(module).__module__}.{type(module).__qualname__}",
                            training=module.training,
                            forward_code_sha256=None if code is None else _sha(marshal.dumps(code))))
    state = model.state_dict()
    # Relative storage alias groups matter; absolute addresses are not persisted.
    groups = {}
    for name, tensor in state.items():
        groups.setdefault(tensor.untyped_storage().data_ptr(), []).append(name)
    return dict(config=deepcopy(model.config), training=model.training, module_graph=modules,
                storage_alias_groups=sorted(sorted(names) for names in groups.values()),
                state={name: tensor_descriptor(t) for name, t in state.items()},
                parameter_flags=[(name, p.requires_grad, p.is_leaf, p.grad is None)
                                 for name, p in model.named_parameters()])


def _environment():
    _no_global_hooks()
    return dict(cpu=execution_environment(), numeric_mode_probe=_numeric_modes(),
                selected_native_binaries=native_manifest())


def _assemble(left_record, right_record, *, left, right, source, target, policy,
              projection, store, model_config):
    if type(store) is not CommitStore or _semantics_digest() != REVIEWED_SEMANTICS:
        raise ValueError("Unreviewed store/semantics.")
    if (type(source.context.model_commit) is not str
            or re.fullmatch(r"[0-9a-f]{16}", source.context.model_commit) is None
            or store.get_commit(source.context.model_commit) is None):
        raise ValueError("Unknown committed model.")
    if source.preprocessing_version != CANONICAL_PREPROCESSING_VERSION or target.preprocessing_version != CANONICAL_PREPROCESSING_VERSION:
        raise ValueError("Only separately versioned canonical execution is supported.")
    environment = _environment()
    proofs = [verify_derivation(r) for r in (left_record, right_record)]
    if _verified_witness(*proofs) is None:
        raise ValueError("This certificate requires verified reindexing of one literal construction state.")
    for proof, state in zip(proofs, (left, right)):
        if proof.state.atoms != state.atoms or proof.state.bonds != state.bonds:
            raise ValueError("Execution state does not match its derivation.")
    gate = policy.evaluate(left, right, source=source, target=target)
    if gate.outcome != "eligible_for_validation":
        raise ValueError("Existing policy eligibility failed: " + "; ".join(gate.reasons))
    # Existing verifier independently enforces the complete projection/config
    # contract. We never replace it; this adds an inspected frame/model binding.
    path = store.store_dir / f"{source.context.model_commit}.pt"
    paths = tuple(sorted(Path(__file__).parent.glob("*.py"))) + (path,) + _native_paths()
    before = _stamps(paths)
    weights = store.project(source.context.model_commit)
    if _hash_state(weights) != source.context.model_commit:
        raise ValueError("Commit contents differ from ID.")
    with torch.random.fork_rng(devices=[]):
        model = FunctorGNN(**model_config)
        model.load_state_dict(weights, strict=True)
        model.eval()
    frames = (_owned_frame(left, projection), _owned_frame(right, projection))
    descriptors = [frame_descriptor(frame) for frame in frames]
    if _json(descriptors[0]) != _json(descriptors[1]):
        raise ValueError("Canonical frame bytes/layouts differ.")
    payload = dict(
        schema_version="1", certificate_version=FRAME_VERSION,
        checker_digest=_sha(Path(__file__).read_bytes()),
        derivations=[r.digest for r in (left_record, right_record)],
        derivation_definitions=[json.loads(p.definitions_json) for p in proofs],
        scope=dict(left=left.to_dict(), right=right.to_dict(), source=asdict(source), target=asdict(target),
                   policy=asdict(policy), projection=asdict(projection), model_config=model_config),
        semantics_digest=REVIEWED_SEMANTICS, environment=environment,
        model=_model_snapshot(model), commit_file_sha256=_sha(path.read_bytes()),
        frames=descriptors, operation_order=operation_order(model_config, source.context.task),
        execution=dict(training=False, grad_mode="no_grad", input_ownership="private-unaliased-storage",
                       absolute_addresses_bound=False, intermediate_allocations_bound=False),
        established="bitwise-input-frame-and-model-identity",
        conditional_guarantee="same deterministic transition function + complete identical relevant machine state => identical result bits",
        unproven_obligations=list(UNPROVEN),
        numerical_replay_reduction_authorized=False, prediction_reuse_authorized=False,
    )
    if before != _stamps(paths) or _environment() != environment:
        raise ValueError("Execution binding changed during assembly.")
    return payload, model, frames, paths


def _baseline_inputs(inputs):
    return {key: inputs[key] for key in ("left", "right", "source", "target", "policy",
                                        "projection", "store", "model_config")} | {"execution_order": "canonical"}


def build_frame_certificate(left_record, right_record, **inputs):
    """Four existing baseline forwards; no new authorization policy."""
    payload, _, _, paths = _assemble(left_record, right_record, **inputs)
    stamps = _stamps(paths)
    artifact = build_validation_artifact(**_baseline_inputs(inputs))
    payload["baseline_artifact"] = artifact.to_dict()
    if stamps != _stamps(paths) or payload["environment"] != _environment():
        raise ValueError("Binding changed during baseline observations.")
    return FrameCertificate.from_dict(payload)


def check_frame_certificate(certificate, left_record, right_record, **inputs):
    """Independent regeneration (4 forwards) + existing verifier (4): still eight."""
    if type(certificate) is not FrameCertificate:
        raise ValueError("Untrusted frame certificate type.")
    paths = tuple(sorted(Path(__file__).parent.glob("*.py"))) + (
        inputs["store"].store_dir / f"{inputs['source'].context.model_commit}.pt",) + _native_paths()
    stamps = _stamps(paths)
    fresh = build_frame_certificate(left_record, right_record, **inputs)
    if certificate.payload_json != fresh.payload_json:
        raise ValueError("Frame certificate invalidated or forged.")
    body = fresh.to_dict()
    artifact = ValidationArtifact.from_dict(body["baseline_artifact"])
    prediction = artifact.to_dict()["payload"]["evidence"]["runs"][0]["prediction"]
    grant = authorize_inference_reuse(artifact, source_prediction=prediction, **_baseline_inputs(inputs))
    if not grant.prediction_reuse_authorized:
        raise ValueError("Original numerical verification failed: " + grant.reason)
    if body["environment"] != _environment() or stamps != _stamps(paths):
        raise ValueError("Environment changed during independent verification.")
    return dict(frame_identity_verified=True, observed_pair_replay_verified=True,
                certificate_digest=fresh.digest, unproven_obligations=list(UNPROVEN),
                numerical_replay_reduction_authorized=False, prediction_reuse_authorized=False)


class FrameInspectionSession:
    """Non-authorizing repeated inspection. All buffers remain private and checked.

    This cannot be passed as an old ValidationArtifact or registry approval.
    Native hidden-state purity is deliberately left unresolved.
    """

    def __init__(self, certificate, left_record, right_record, **inputs):
        check_frame_certificate(certificate, left_record, right_record, **inputs)
        body, self._model, self._frames, self._paths = _assemble(left_record, right_record, **inputs)
        expected = certificate.to_dict()
        if _json(body) != _json({k: v for k, v in expected.items() if k != "baseline_artifact"}):
            raise ValueError("Frame changed at session activation.")
        # Store is a live bound path, not a deep-copied mutable commit registry.
        self._state_scope = deepcopy({k: inputs[k] for k in (
            "left", "right", "source", "target", "policy", "projection", "model_config")})
        self._body = json.loads(_json(body))
        self._stamps = _stamps(self._paths)
        self._valid = True
        self._lock = threading.RLock()

    def inspect(self, **scope):
        with self._lock:
            if not self._valid:
                return self._result(False)
            if scope != self._state_scope:
                return self._result(False, "scope_mismatch")
            try:
                valid = (_stamps(self._paths) == self._stamps and _environment() == self._body["environment"]
                         and _json(_model_snapshot(self._model)) == _json(self._body["model"])
                         and _json([frame_descriptor(f) for f in self._frames]) == _json(self._body["frames"]))
                valid = valid and _stamps(self._paths) == self._stamps and _environment() == self._body["environment"]
            except (ValueError, RuntimeError, OSError):
                valid = False
            if not valid:
                self._valid = False
            return self._result(valid)

    @staticmethod
    def _result(valid, status=None):
        return dict(status=status or ("frame_identity_current" if valid else "invalidated"),
                    frame_identity_verified=valid, numerical_replay_reduction_authorized=False,
                    prediction_reuse_authorized=False, unproven_obligations=list(UNPROVEN))
