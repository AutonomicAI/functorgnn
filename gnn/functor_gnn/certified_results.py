"""Not a Contribution under Apache-2.0; proprietary to this session.

Experimental local result store ONLY for independently certified canonical GNN
outputs. Hashes detect corruption; optional external-key HMAC authenticates a
writer, not mathematical/chemical truth. The verified registry is the authority.
"""

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import hmac
import json
import os
from pathlib import Path
import tempfile
import threading

from .equivalence_registry import RegistrySession, _json, _digest

RESULT_VERSION = "1"
LEASE_VERSION = "guarded-canonical-result-lease-v1"
# Cooperative process-wide serialization; no lock can prevent arbitrary external
# filesystem/global-framework mutation. Pre/post guards still detect changes.
_EXECUTION_LOCK = threading.RLock()
MAX_RECORD_BYTES = 1_048_576


@dataclass(frozen=True)
class ExecutionLease:
    """Immutable binding identity; session revocation/guards remain live."""
    session: RegistrySession
    binding_digest: str = field(init=False)
    implementation_digest: str = field(init=False)
    version: str = field(default=LEASE_VERSION, init=False)

    def __post_init__(self):
        if type(self.session) is not RegistrySession or not self.session.guard():
            raise ValueError("A live independently verified registry session is required.")
        object.__setattr__(self, "binding_digest", self.session.binding_digest)
        object.__setattr__(self, "implementation_digest",
                           hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

    @classmethod
    def open(cls, session):
        return cls(session)

    def valid(self):
        return (self.version == LEASE_VERSION and self.binding_digest == self.session.binding_digest
                and self.session.guard())

    def revoke(self):
        with _EXECUTION_LOCK:
            self.session.invalidate()


@dataclass(frozen=True)
class ResultOutcome:
    status: str
    binding_digest: str
    payload_json: str | None = None
    class_id: str | None = None
    target_evidence_digest: str | None = None
    authenticated_writer: bool = False

    @property
    def payload(self):
        return None if self.payload_json is None else json.loads(self.payload_json)


class CertifiedResultStore:
    """No automatic evaluation/fill, fingerprint hits, tolerance, or cross-scope reuse.

    Atomic deterministic records permit concurrent readers/writers. Cooperating
    operations/revocation serialize in process. External file changes are checked
    before and after I/O; an invalidation never returns a payload. Result files
    are always read and verified, never replaced by a trusted in-memory result.
    """

    def __init__(self, directory, lease, *, authentication_key=None, exact_record_fast_path=True):
        if type(lease) is not ExecutionLease:
            raise ValueError("ExecutionLease required.")
        if authentication_key is not None and (type(authentication_key) is not bytes or len(authentication_key) < 32):
            raise ValueError("HMAC key must be externally supplied bytes of at least 32 bytes.")
        if type(exact_record_fast_path) is not bool:
            raise ValueError("exact_record_fast_path must be boolean.")
        self._fast = exact_record_fast_path
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lease = lease
        self._key = authentication_key
        self._integrity = dict(mode="sha256-only" if self._key is None else "hmac-sha256",
                               key_id=None if self._key is None else hashlib.sha256(self._key).hexdigest())
        self._anchors = {}

    def _anchor(self, decision):
        # Sealed replay outputs, not user-declared predictions. Cache only immutable
        # verification material, never a disk-read outcome or an unchecked record.
        if decision.class_id not in self._anchors:
            payload_json, source_evidence, representative = self.lease.session._certified_results[decision.class_id]
            provenance = dict(schema_version=RESULT_VERSION, lease_version=LEASE_VERSION,
                              binding_digest=self.lease.binding_digest, class_id=decision.class_id,
                              result_verifier_digest=self.lease.implementation_digest,
                              representative_digest=representative, source_evidence_digest=source_evidence,
                              computation=json.loads(self.lease.session._result_context_json))
            body = dict(provenance=provenance, payload=json.loads(payload_json),
                        payload_sha256=hashlib.sha256(payload_json.encode()).hexdigest())
            header = dict(schema_version=RESULT_VERSION, integrity=self._integrity,
                          body=body, body_sha256=_digest(body))
            record = {**header, "mac": None if self._key is None else hmac.new(
                self._key, _json(header).encode(), hashlib.sha256).hexdigest()}
            self._anchors[decision.class_id] = (_json(record).encode(), _json(provenance), payload_json)
        return self._anchors[decision.class_id]

    def _path(self, class_id):
        return self.directory / (_digest((RESULT_VERSION, self.lease.binding_digest, class_id)) + ".json")

    def _decision(self, state, scope):
        if (self.lease.version != LEASE_VERSION
                or self.lease.binding_digest != self.lease.session.binding_digest):
            return None
        return self.lease.session.lookup(state, **scope)

    def _outcome(self, status, decision=None, payload_json=None):
        return ResultOutcome(status, self.lease.binding_digest, payload_json,
                             None if decision is None else decision.class_id,
                             None if decision is None else decision.evidence_digest,
                             status == "hit" and self._key is not None)

    def _finish(self, status, decision=None, payload_json=None):
        if not self.lease.valid():
            return self._outcome("invalidated")
        return self._outcome(status, decision, payload_json)

    def put_certified(self, state, *, request, policy, projection):
        """Populate exclusively from previously replayed evidence; no new inference."""
        return self._put(state, dict(request=request, policy=policy, projection=projection), None)

    def put_result(self, state, payload, *, request, policy, projection):
        """Accept an evaluated result ONLY if exactly equal to replay evidence."""
        return self._put(state, dict(request=request, policy=policy, projection=projection),
                         _json(deepcopy(payload)))

    def _put(self, state, scope, evaluated_payload):
        scope = deepcopy(scope)
        with _EXECUTION_LOCK:
            decision = self._decision(state, scope)
            if decision is None:
                return self._outcome("invalidated")
            if not decision.prediction_reuse_authorized:
                return self._finish(decision.status, decision)
            record, _, expected_payload = self._anchor(decision)
            if evaluated_payload is not None and evaluated_payload != expected_payload:
                return self._finish("unverified_result", decision)
            path = self._path(decision.class_id)
            with tempfile.NamedTemporaryFile(mode="wb", dir=self.directory, delete=False) as handle:
                temp = Path(handle.name)
                try:
                    handle.write(record)
                    handle.flush()
                    os.fsync(handle.fileno())
                except BaseException:
                    temp.unlink(missing_ok=True)
                    raise
            try:
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
            # A stale write can leave only a stale, scope-keyed record; never a
            # valid response. Future sessions use a different namespace.
            return self._finish("stored", decision)

    @staticmethod
    def _unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate result JSON keys are ambiguous.")
            result[key] = value
        return result

    def _read(self, path):
        with path.open("rb") as handle:
            data = handle.read(MAX_RECORD_BYTES + 1)
        if len(data) > MAX_RECORD_BYTES:
            raise ValueError("Oversized result record.")
        return data, json.loads(data, object_pairs_hook=self._unique_object)

    def _verify_record(self, record, decision, raw=None):
        expected_bytes, provenance_json, payload_json = self._anchor(decision)
        # Exact full-record bytes, NOT a digest/fingerprint match. This proves
        # equality to the evidence-derived provenance, output, hashes and MAC.
        # Alternate valid JSON formatting still goes through full verification.
        if self._fast and raw is not None and hmac.compare_digest(raw, expected_bytes):
            return "hit", _json(record["body"]["payload"])
        if type(record) is not dict or set(record) != {"schema_version", "integrity", "body", "body_sha256", "mac"}:
            return "corrupt", None
        if record["schema_version"] != RESULT_VERSION:
            return "stale", None
        if record["integrity"] != self._integrity:
            return "authentication_failed", None
        body = record["body"]
        if not hmac.compare_digest(str(record["body_sha256"]), _digest(body)):
            return "corrupt", None
        header = {k: record[k] for k in ("schema_version", "integrity", "body", "body_sha256")}
        if self._key is not None:
            mac = hmac.new(self._key, _json(header).encode(), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(str(record["mac"]), mac):
                return "authentication_failed", None
        elif record["mac"] is not None:
            return "authentication_failed", None
        if type(body) is not dict or set(body) != {"provenance", "payload", "payload_sha256"}:
            return "corrupt", None
        if _json(body["provenance"]) != provenance_json:
            return "stale", None
        actual_payload = _json(body["payload"])
        if (not hmac.compare_digest(str(body["payload_sha256"]), hashlib.sha256(actual_payload.encode()).hexdigest())
                or actual_payload != payload_json):
            return "corrupt", None
        return "hit", actual_payload

    def get(self, state, *, request, policy, projection):
        # Defensive copy prevents aliases (e.g. a mutable Projection weights list)
        # changing the request while I/O runs. This is a sealed request snapshot.
        scope = deepcopy(dict(request=request, policy=policy, projection=projection))
        with _EXECUTION_LOCK:
            decision = self._decision(state, scope)
            if decision is None:
                return self._outcome("invalidated")
            if not decision.prediction_reuse_authorized:
                return self._finish(decision.status, decision)
            try:
                raw, record = self._read(self._path(decision.class_id))
                status, payload = self._verify_record(record, decision, raw)
            except FileNotFoundError:
                status, payload = "miss", None
            except (ValueError, TypeError, KeyError, OSError, UnicodeError):
                status, payload = "corrupt", None
            return self._finish(status, decision, payload)
