"""Not a Contribution under Apache-2.0; proprietary to this session.

Offline exact certification, replay-verified loading, and fail-closed runtime
membership lookup. Evidence contains replay outputs, but this is NOT a result
cache: runtime decisions expose only class/evidence references, never predictions.
Trust boundary is the local process/filesystem, as in reuse_validation.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading

import torch

from .canonical_execution import CANONICAL_PREPROCESSING_VERSION
from .equivalence_policy import ProjectionEquivalencePolicy, ReuseRequest
from .molecular_state import MolecularState
from .projection import Projection
from .reuse_validation import (
    ValidationArtifact, authorize_inference_reuse, build_validation_artifact,
    execution_environment, _semantics_digest, REVIEWED_SEMANTICS,
    VALIDATION_VERSION, PROOF_VERSION,
)

REGISTRY_VERSION = "1"
FINGERPRINT_VERSION = "wl-3-restricted-v1"


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def candidate_fingerprint(state: MolecularState) -> str:
    """Three WL-style refinements; O(N log N + rounds*(N + sum d log(d+1))).

    Full supported atom/bond labels are used, including explicit degrees.
    Deliberately incomplete invariant: C6 and two C3 cycles collide. A match
    selects candidates ONLY; neither this hash nor a mismatch is a certificate.
    """
    if type(state) is not MolecularState:
        raise ValueError("Fingerprint requires a validated MolecularState.")
    neighbors = [[] for _ in state.atoms]
    for bond in state.bonds:
        neighbors[bond.source].append((bond.target, bond.kind))
        neighbors[bond.target].append((bond.source, bond.kind))
    colors = [_digest((a.symbol, a.formal_charge, a.aromatic, len(neighbors[i])))
              for i, a in enumerate(state.atoms)]
    for _ in range(3):
        colors = [_digest((colors[i], sorted((kind, colors[j]) for j, kind in edges)))
                  for i, edges in enumerate(neighbors)]
    return _digest((FINGERPRINT_VERSION, len(state.atoms), len(state.bonds), sorted(colors)))


def _member_bucket(state):
    # Python hash is an index, NEVER proof. Full immutable state equality follows.
    return hash(state)


def _stamps(paths):
    """Cheap change detector under a trusted local filesystem; not attestation."""
    result = []
    for path in paths:
        stat = path.stat()
        result.append((stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return tuple(result)


def _numeric_modes():
    """Small deterministic float32 probes for FTZ/DAZ and common rounding modes.

    No prediction or stochastic behavior. This supplements recorded framework
    settings; it is not exhaustive hardware/remote attestation.
    """
    with torch.no_grad():
        values = torch.tensor([0x00800000, 0x00400000, 0x3f800000, -1082130432,
                               0x3f800000, -1082130432], dtype=torch.int32).view(torch.float32)
        factors = torch.tensor([.5, 2., 1., 1., 1., 1.])
        offsets = torch.tensor([0., 0., 2.**-24, -2.**-24, 3.*2.**-25, -3.*2.**-25])
        return ((values * factors) + offsets).view(torch.int32).tolist()


def _artifact_binding(artifact):
    payload = artifact.to_dict()["payload"]
    return {**{key: payload[key] for key in (
        "validation_version", "proof_version", "semantics_digest", "verifier_digest",
        "commit_file_digest", "execution_environment", "model_config",
    )}, "numeric_mode_probe": _numeric_modes()}


@dataclass(frozen=True)
class RegistryDecision:
    status: str
    reason: str
    binding_digest: str
    class_id: str | None = None
    representative_digest: str | None = None
    evidence_digest: str | None = None
    candidate_checks: int = 0

    @property
    def prediction_reuse_authorized(self):
        return self.status == "certified_member"

    def to_dict(self):
        return {**asdict(self), "prediction_reuse_authorized": self.prediction_reuse_authorized,
                "scope": "admitted-representation-canonical-computation-only-no-result-retrieval"}


class EquivalenceRegistry:
    """One policy/request/model/projection scope; no universal class authority.

    Registry files are untrusted: load_verified replays EVERY admission.
    Class IDs are registry-local representative/scope identities, not canonical
    chemical identifiers. Unsupported or numerically unverified members fail.
    """

    def __init__(self, *, policy: ProjectionEquivalencePolicy, request: ReuseRequest,
                 projection: Projection, store, model_config):
        if request.preprocessing_version != CANONICAL_PREPROCESSING_VERSION:
            raise ValueError("Registry requires canonical execution preprocessing.")
        self.policy, self.request, self.projection, self.store = policy, request, projection, store
        self.model_config = dict(model_config)
        self._scope = json.loads(_json(dict(policy=asdict(policy), request=asdict(request),
                                           projection=asdict(projection), model_config=model_config)))
        self._classes = []
        self._index = {}
        self._binding = None

    def _check_scope(self):
        actual = json.loads(_json(dict(policy=asdict(self.policy), request=asdict(self.request),
                                      projection=asdict(self.projection), model_config=self.model_config)))
        if actual != self._scope:
            raise ValueError("Registry configuration changed; create a new registry scope.")

    def _inputs(self, representative, state):
        return dict(left=representative, right=state, policy=self.policy, source=self.request,
                    target=self.request, projection=self.projection, store=self.store,
                    model_config=self.model_config, execution_order="canonical")

    def _admit(self, representative, state, artifact):
        prediction = artifact.to_dict()["payload"]["evidence"]["runs"][0]["prediction"]
        grant = authorize_inference_reuse(artifact, source_prediction=prediction,
                                         **self._inputs(representative, state))
        if not grant.prediction_reuse_authorized:
            raise ValueError("Independent admission verification failed: " + grant.reason)
        binding = _artifact_binding(artifact)
        if self._binding is not None and binding != self._binding:
            raise ValueError("Registry evidence scope/environment changed.")
        self._binding = binding
        return dict(state=state.to_dict(), artifact=artifact.to_dict())

    def _class_id(self, representative):
        return _digest(dict(registry_version=REGISTRY_VERSION, scope=self._scope,
                            representative=representative.to_dict()))

    def certify(self, state: MolecularState):
        """OFFLINE only: exact relation plus independent bitwise replay admission."""
        if type(state) is not MolecularState:
            raise ValueError("Certification requires a validated MolecularState.")
        self._check_scope()
        fingerprint = candidate_fingerprint(state)
        for index in self._index.get(fingerprint, []):
            record = self._classes[index]
            representative = MolecularState.from_dict(record["representative"])
            gate = self.policy.evaluate(representative, state, source=self.request, target=self.request)
            if gate.outcome == "undetermined":
                raise ValueError("Certification undetermined: " + "; ".join(gate.reasons))
            if gate.outcome != "eligible_for_validation":
                continue
            # Repeat certification intentionally rechecks evidence, not a trusted flag.
            artifact = build_validation_artifact(**self._inputs(representative, state))
            member = self._admit(representative, state, artifact)
            if all(member["state"] != old["state"] for old in record["members"]):
                record["members"].append(member)
            return self._class_id(representative)
        artifact = build_validation_artifact(**self._inputs(state, state))
        member = self._admit(state, state, artifact)
        self._index.setdefault(fingerprint, []).append(len(self._classes))
        self._classes.append(dict(representative=state.to_dict(), members=[member]))
        return self._class_id(state)

    def to_dict(self):
        return json.loads(_json(dict(schema_version=REGISTRY_VERSION,
                                     fingerprint_version=FINGERPRINT_VERSION,
                                     scope=self._scope, binding=self._binding, classes=self._classes)))

    def save(self, path):
        """Atomic local snapshot; does not write model results as cache entries."""
        path = Path(path)
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            try:
                handle.write(_json(self.to_dict()))
            except BaseException:
                temp.unlink(missing_ok=True)
                raise
        try:
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def load_verified(cls, path, **scope):
        """Expensive activation from untrusted disk; no persisted 'verified' flag."""
        value = json.loads(Path(path).read_text())
        registry = cls(**scope)
        if (set(value) != {"schema_version", "fingerprint_version", "scope", "binding", "classes"}
                or value["schema_version"] != REGISTRY_VERSION
                or value["fingerprint_version"] != FINGERPRINT_VERSION
                or value["scope"] != registry._scope):
            raise ValueError("Registry schema/fingerprint version or scope mismatch.")
        registry._binding = value["binding"]
        seen = set()
        for record in value["classes"]:
            if set(record) != {"representative", "members"} or not record["members"]:
                raise ValueError("Invalid class record.")
            representative = MolecularState.from_dict(record["representative"])
            class_id = registry._class_id(representative)
            if class_id in seen or record["members"][0]["state"] != record["representative"]:
                raise ValueError("Duplicate class or missing representative self-evidence.")
            seen.add(class_id)
            for old_index in registry._index.get(candidate_fingerprint(representative), []):
                old = MolecularState.from_dict(registry._classes[old_index]["representative"])
                gate = registry.policy.evaluate(old, representative, source=registry.request, target=registry.request)
                if gate.outcome in ("eligible_for_validation", "undetermined"):
                    raise ValueError("Duplicate or unresolved equivalence class.")
            members = []
            for member in record["members"]:
                if set(member) != {"state", "artifact"}:
                    raise ValueError("Invalid admission record.")
                state = MolecularState.from_dict(member["state"])
                artifact = ValidationArtifact.from_dict(member["artifact"])
                members.append(registry._admit(representative, state, artifact))
            index = len(registry._classes)
            registry._classes.append(dict(representative=representative.to_dict(), members=members))
            registry._index.setdefault(candidate_fingerprint(representative), []).append(index)
        registry._loaded_path = Path(path)
        return registry

    def open_runtime(self):
        return RegistrySession(self)


class RegistrySession:
    """Immutable admitted snapshot. Known hits do no canonicalization or forward.

    Each lookup checks the complete request/policy/projection, live execution
    environment, and file change stamps. Any observed file/environment change
    permanently expires the session. Reopen/reverify after invalidation.
    No guarantees against malicious in-process mutation or hostile filesystems.
    """

    def __init__(self, registry):
        registry._check_scope()
        if registry._binding is None or not registry._classes:
            raise ValueError("Cannot activate an empty registry.")
        self._binding = json.loads(_json(registry._binding))
        self._request, self._policy, self._projection = deepcopy(
            (registry.request, registry.policy, registry.projection))
        self.binding_digest = _digest(dict(
            registry_version=REGISTRY_VERSION, fingerprint_version=FINGERPRINT_VERSION,
            registry_source_digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            scope=registry._scope, evidence_binding=self._binding, membership=registry.to_dict()))
        package = Path(__file__).parent
        commit_path = registry.store.store_dir / f"{registry.request.context.model_commit}.pt"
        self._paths = tuple(sorted(package.glob("*.py"))) + (commit_path,)
        if hasattr(registry, "_loaded_path"):
            self._paths += (registry._loaded_path,)
        before = _stamps(self._paths)
        commit_digest = hashlib.sha256(commit_path.read_bytes()).hexdigest()
        if (self._binding["validation_version"] != VALIDATION_VERSION
                or self._binding["proof_version"] != PROOF_VERSION
                or _semantics_digest() != REVIEWED_SEMANTICS
                or self._binding["semantics_digest"] != REVIEWED_SEMANTICS
                or self._binding["verifier_digest"] != hashlib.sha256(
                    package.joinpath("reuse_validation.py").read_bytes()).hexdigest()
                or self._binding["commit_file_digest"] != commit_digest
                or self._binding["execution_environment"] != execution_environment()
                or self._binding["numeric_mode_probe"] != _numeric_modes()):
            raise ValueError("Registry evidence invalidated at activation.")
        self._stamps = _stamps(self._paths)
        if before != self._stamps:
            raise ValueError("Files changed during activation.")
        self._valid = True
        self._lock = threading.RLock()
        self._certified_results = {}
        self._result_context_json = _json(dict(scope=registry._scope, execution_binding=self._binding))
        self._members, self._candidates = {}, {}
        for record in registry.to_dict()["classes"]:
            representative = MolecularState.from_dict(record["representative"])
            class_id = registry._class_id(representative)
            source_artifact = ValidationArtifact.from_dict(record["members"][0]["artifact"])
            source_payload = source_artifact.to_dict()["payload"]["evidence"]["runs"][0]
            self._certified_results[class_id] = (
                _json(source_payload), source_artifact.digest, representative.digest)
            self._candidates.setdefault(candidate_fingerprint(representative), []).append(representative)
            for record_member in record["members"]:
                state = MolecularState.from_dict(record_member["state"])
                entry = (state, class_id, representative.digest,
                         ValidationArtifact.from_dict(record_member["artifact"]).digest)
                self._members.setdefault(_member_bucket(state), []).append(entry)

    def guard(self):
        """Live invalidation without repeating membership search or source hashing."""
        with self._lock:
            if not self._valid:
                return False
            try:
                valid = (_stamps(self._paths) == self._stamps
                         and execution_environment() == self._binding["execution_environment"]
                         and _numeric_modes() == self._binding["numeric_mode_probe"])
            except (ValueError, OSError):
                valid = False
            if not valid:
                self._valid = False
            return valid

    def invalidate(self):
        with self._lock:
            self._valid = False

    def lookup(self, state, *, request, policy, projection):
        with self._lock:
            return self._lookup_locked(state, request=request, policy=policy, projection=projection)

    def _lookup_locked(self, state, *, request, policy, projection):
        def decision(status, reason, **details):
            return RegistryDecision(status, reason, self.binding_digest, **details)
        if not self.guard():
            return decision("invalidated", "Session expired or execution binding changed.")
        if (request, policy, projection) != (self._request, self._policy, self._projection):
            return decision("scope_mismatch", "Request, model commit, projection or policy differs.")
        if type(state) is not MolecularState:
            return decision("unsupported", "Only validated schema-1 molecular states are supported.")
        for admitted, class_id, rep_digest, evidence_digest in self._members.get(_member_bucket(state), []):
            # FULL STATE equality, not fingerprint, hash, digest or class membership by assertion.
            if admitted == state:
                return decision("certified_member", "Exact admitted state and live execution binding verified.",
                                class_id=class_id, representative_digest=rep_digest,
                                evidence_digest=evidence_digest)
        candidates = self._candidates.get(candidate_fingerprint(state), [])
        if len(candidates) > 64:
            return decision("undetermined", "Candidate bucket exceeds runtime exact-check budget.")
        for checks, representative in enumerate(candidates, 1):
            gate = self._policy.evaluate(representative, state, source=request, target=request)
            if gate.outcome == "undetermined":
                return decision("undetermined", "; ".join(gate.reasons), candidate_checks=checks)
            if gate.outcome == "eligible_for_validation":
                return decision("needs_certification", "Exact isomorphism is not prior numerical admission.",
                                candidate_checks=checks)
        return decision("miss", "No exactly applicable certified representative.", candidate_checks=len(candidates))
