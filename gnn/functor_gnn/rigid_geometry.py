"""Not a Contribution under Apache-2.0; proprietary to this session.

Experimental geometric evidence ONLY. Never authorizes GNN/prediction reuse.
Exact rational SO(3) maps preserve squared distances in Q^3. Execution on
binary64 coordinates is a separate, explicitly replayed computation. Transfer
of an exact squared-distance observable is allowed only when the final stored
coordinates exactly realize the composed rational map. Floating distance
routines, chemical behavior and environmental interactions are out of scope.
"""

from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
import json
import operator
import os
from pathlib import Path
import tempfile

from .molecular_geometry import (MolecularState3D, LengthUnit, binary64, fields,
                                 canonical_json, content_digest)


CHAIN_VERSION = "rigid-chain-v1"
CHECKER_VERSION = "rational-so3-binary64-replay-v1"
OBSERVABLE_VERSION = "exact-pairwise-squared-distance-v1"
RELATION_VERSION = "active-rigid-identity-atom-map-v1"
MAX_STEPS = 32
MAX_BYTES = 8 * 1024 * 1024
_SEAL = object()
_LOADED_SOURCE_DIGEST = None


def definitions():
    """Code/content binding, NOT a signature or authentication mechanism."""
    digest = hashlib.sha256()
    for name in ("molecular_geometry.py", "rigid_geometry.py", "molecular_state.py", "chemistry.py"):
        digest.update(name.encode())
        digest.update(Path(__file__).with_name(name).read_bytes())
    source_digest = digest.hexdigest()
    if _LOADED_SOURCE_DIGEST is not None and source_digest != _LOADED_SOURCE_DIGEST:
        raise ValueError("Geometry sources changed since import; restart with trusted definitions.")
    return dict(chain=CHAIN_VERSION, checker=CHECKER_VERSION, observable=OBSERVABLE_VERSION,
                relation=RELATION_VERSION,
                source_digest=source_digest)


def rational(value):
    if type(value) not in (int, Fraction):
        raise ValueError("Rotation coefficients must be exact rational numbers, never floats.")
    result = Fraction(value)
    if max(result.numerator.bit_length(), result.denominator.bit_length()) > 128:
        raise ValueError("Rational coefficient exceeds the supported budget.")
    return result


def _dot(a, b):
    return sum((x*y for x, y in zip(a, b)), Fraction(0))


@dataclass(frozen=True)
class ProperRotation:
    """Active origin-centered rotation; exact orthogonality and determinant +1.

    Not an approximate/tolerance-based SO(3) assertion. Rational rotations are
    a restricted, dense subset of real SO(3); arbitrary trig matrices rejected.
    """

    matrix: tuple[tuple[Fraction, Fraction, Fraction], ...]

    def __post_init__(self):
        if (type(self.matrix) is not tuple or len(self.matrix) != 3
                or any(type(row) is not tuple or len(row) != 3 for row in self.matrix)):
            raise ValueError("A 3x3 immutable rational matrix is required.")
        m = tuple(tuple(rational(x) for x in row) for row in self.matrix)
        if any(_dot(m[i], m[j]) != int(i == j) for i in range(3) for j in range(3)):
            raise ValueError("Rotation must be exactly orthogonal.")
        a, b, c = m
        det = a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0])
        if det != 1:
            raise ValueError("Only proper rotations (determinant +1) are supported.")
        object.__setattr__(self, "matrix", m)

    @classmethod
    def from_quaternion(cls, q):
        """Unnormalized integer (w,x,y,z); no square roots or trig rounding."""
        if type(q) is not tuple or len(q) != 4 or any(type(x) is not int or abs(x) > 10**6 for x in q):
            raise ValueError("A bounded integer quaternion is required.")
        w, x, y, z = q
        n = sum(v*v for v in q)
        if not n:
            raise ValueError("Zero quaternion.")
        return cls(tuple(tuple(Fraction(v, n) for v in row) for row in (
            (w*w+x*x-y*y-z*z, 2*(x*y-w*z), 2*(x*z+w*y)),
            (2*(x*y+w*z), w*w-x*x+y*y-z*z, 2*(y*z-w*x)),
            (2*(x*z-w*y), 2*(y*z+w*x), w*w-x*x-y*y+z*z))))


@dataclass(frozen=True)
class Translation:
    offset: tuple[float, float, float]
    unit: LengthUnit

    def __post_init__(self):
        if type(self.offset) is not tuple or len(self.offset) != 3 or type(self.unit) is not LengthUnit:
            raise ValueError("Translation requires a Cartesian triple and explicit unit.")
        object.__setattr__(self, "offset", tuple(binary64(x) for x in self.offset))


def _encode_operation(op):
    if type(op) is Translation:
        return dict(kind="translation", offset=list(op.offset), unit=op.unit.value)
    if type(op) is ProperRotation:
        return dict(kind="proper-rotation", matrix=[[[v.numerator, v.denominator] for v in row] for row in op.matrix])
    raise ValueError("Unsupported rigid transformation.")


def _decode_operation(value):
    if type(value) is not dict:
        raise ValueError("Invalid transformation.")
    if value.get("kind") == "translation":
        fields(value, ("kind", "offset", "unit"))
        if type(value["offset"]) is not list:
            raise ValueError("Invalid offset array.")
        return Translation(tuple(value["offset"]), LengthUnit(value["unit"]))
    fields(value, ("kind", "matrix"))
    if value["kind"] != "proper-rotation":
        raise ValueError("Unsupported transformation kind.")
    m = value["matrix"]
    if type(m) is not list or len(m) != 3 or any(type(row) is not list or len(row) != 3 for row in m):
        raise ValueError("Invalid rotation dimensions.")
    for row in m:
        for pair in row:
            if (type(pair) is not list or len(pair) != 2 or any(type(x) is not int or x.bit_length() > 128 for x in pair)
                    or pair[1] <= 0):
                raise ValueError("Invalid rational encoding.")
    op = ProperRotation(tuple(tuple(Fraction(*p) for p in row) for row in m))
    if _encode_operation(op) != value:
        raise ValueError("Noncanonical rational encoding.")
    return op


def _output(state, coordinates):
    return replace(state, coordinates=coordinates,
                   provenance=replace(state.provenance, method="rigid-active-v1", parent_state_digest=state.digest))


def apply_transform(state, operation):
    """Producer: prescribed scalar binary64 order; never changes constitution."""
    if type(state) is not MolecularState3D:
        raise ValueError("Explicit 3D state required.")
    _encode_operation(operation)
    if type(operation) is Translation:
        if operation.unit is not state.unit:
            raise ValueError("Translation units must match; no implicit conversion.")
        points = tuple(tuple(p[j]+operation.offset[j] for j in range(3)) for p in state.coordinates)
    else:
        m = tuple(tuple(float(v) for v in row) for row in operation.matrix)
        points = tuple(tuple((row[0]*p[0]+row[1]*p[1])+row[2]*p[2] for row in m) for p in state.coordinates)
    return _output(state, points)  # Rejects nonfinite results, including overflow.


def _reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field.")
        result[key] = value
    return result


def _parse(encoded):
    if type(encoded) is not str or len(encoded.encode()) > MAX_BYTES:
        raise ValueError("Evidence exceeds byte budget.")
    try:
        return json.loads(encoded, object_pairs_hook=_reject_duplicates,
                          parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON.")))
    except (RecursionError, json.JSONDecodeError) as exc:
        raise ValueError("Malformed evidence JSON.") from exc


@dataclass(frozen=True)
class RigidChainRecord:
    """Untrusted immutable record. Its checksum is not verification/authentication."""

    payload_json: str

    def __post_init__(self):
        value = _parse(self.payload_json)
        fields(value, ("version", "definitions", "root", "steps"))
        if type(value["steps"]) is not list or not 1 <= len(value["steps"]) <= MAX_STEPS:
            raise ValueError("A chain requires 1..32 steps.")
        object.__setattr__(self, "payload_json", canonical_json(value))

    @classmethod
    def from_dict(cls, value):
        return cls(canonical_json(value))

    def to_dict(self):
        return _parse(self.payload_json)

    @property
    def digest(self):
        return hashlib.sha256(self.payload_json.encode()).hexdigest()

    def save(self, path):
        path = Path(path)
        encoded = canonical_json(dict(payload=self.to_dict(), sha256=self.digest))
        if len(encoded.encode()) > MAX_BYTES:
            raise ValueError("Evidence exceeds persistence budget.")
        # Atomic replace permits readers to see either complete record, never a partial write.
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".rigid-", dir=path.parent)
        try:
            with os.fdopen(fd, "w") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as handle:
            raw = handle.read(MAX_BYTES+1)
        if len(raw) > MAX_BYTES:
            raise ValueError("Evidence exceeds persistence budget.")
        try:
            value = _parse(raw.decode())
        except UnicodeError as exc:
            raise ValueError("Evidence requires UTF-8.") from exc
        fields(value, ("payload", "sha256"))
        record = cls.from_dict(value["payload"])
        if value["sha256"] != record.digest:
            raise ValueError("Evidence checksum mismatch.")
        return record


def create_chain(root, operations):
    if type(root) is not MolecularState3D or type(operations) is not tuple or not 1 <= len(operations) <= MAX_STEPS:
        raise ValueError("A 3D root and bounded immutable operation chain are required.")
    state = root
    steps = []
    for op in operations:
        result = apply_transform(state, op)
        steps.append(dict(input_digest=state.digest, operation=_encode_operation(op), output=result.to_dict()))
        state = result
    return RigidChainRecord.from_dict(dict(version=CHAIN_VERSION, definitions=definitions(), root=root.to_dict(), steps=steps))


@dataclass(frozen=True, init=False)
class VerifiedRigidChain:
    """Factory-only independent replay result, NOT chemical or GNN authority.

    final_coordinates_exact means equality in Q (ignoring signed zero), not
    bitwise identity to an unrelated floating distance computation.
    """

    source: MolecularState3D
    target: MolecularState3D
    source_digest: str
    target_digest: str
    record_digest: str
    definition_json: str
    step_coordinates_exact: tuple[bool, ...]
    _seal: object
    prediction_reuse_authorized = False
    behavioral_equivalence_established = False
    conformational_equivalence_established = False
    binding_equivalence_established = False
    ideal_distance_invariance_proved = True

    def __init__(self, *args, **kwargs):
        raise ValueError("Use independent verify_chain, not self-declared evidence.")

    @property
    def final_coordinates_exact(self):
        return self.step_coordinates_exact[-1]

    @property
    def stored_target_rigid_realization_verified(self):
        return self.final_coordinates_exact


def _sealed(cls, **values):
    obj = object.__new__(cls)
    for key, value in values.items():
        object.__setattr__(obj, key, value)
    object.__setattr__(obj, "_seal", _SEAL)
    return obj


def verify_chain(record):
    """Independent replay: no producer invocation and no trusted preserved flags.

    R^T R=I, det(R)=1 are checked exactly. For ideal rational points q, the
    checker propagates q'=Rq+t without binary64 rounding. It separately replays
    the specified binary64 operations and requires exact recorded output JSON,
    including signed zero and provenance. Only final q==Fraction(stored float)
    warrants transferring exact squared distances to the actual target.
    """
    if type(record) is not RigidChainRecord:
        raise ValueError("Explicit untrusted chain record required.")
    value = record.to_dict()
    current = definitions()
    if value["version"] != CHAIN_VERSION or canonical_json(value["definitions"]) != canonical_json(current):
        raise ValueError("Stale or unsupported transformation definitions.")
    root = MolecularState3D.from_dict(value["root"])
    state = root
    ideal = tuple(tuple(Fraction(x) for x in p) for p in root.coordinates)
    exact = []
    for step in value["steps"]:
        fields(step, ("input_digest", "operation", "output"))
        if step["input_digest"] != state.digest:
            raise ValueError("Broken transformation lineage.")
        op = _decode_operation(step["operation"])
        # Intentionally separate implementation from apply_transform/_output.
        if type(op) is Translation:
            if op.unit is not state.unit:
                raise ValueError("Translation unit mismatch.")
            numeric = tuple(tuple(operator.add(p[j], op.offset[j]) for j in range(3)) for p in state.coordinates)
            ideal = tuple(tuple(p[j]+Fraction(op.offset[j]) for j in range(3)) for p in ideal)
        else:
            numeric_rows = []
            for p in state.coordinates:
                row_result = []
                for row in op.matrix:
                    products = [operator.mul(float(row[j]), p[j]) for j in range(3)]
                    row_result.append(operator.add(operator.add(products[0], products[1]), products[2]))
                numeric_rows.append(tuple(row_result))
            numeric = tuple(numeric_rows)
            ideal = tuple(tuple(_dot(row, p) for row in op.matrix) for p in ideal)
        # Full output comparison binds constitution, context, conformer, units, ancestry.
        expected = state.to_dict()
        expected["coordinates"] = [list(p) for p in numeric]
        expected["provenance"]["method"] = "rigid-active-v1"
        expected["provenance"]["parent_state_digest"] = state.digest
        target = MolecularState3D.from_dict(step["output"])
        if canonical_json(expected) != canonical_json(target.to_dict()):
            raise ValueError("Independent replay does not match recorded output.")
        exact.append(all(Fraction(actual) == wanted for p, q in zip(target.coordinates, ideal)
                         for actual, wanted in zip(p, q)))
        state = target
    if definitions() != current:
        raise ValueError("Transformation definitions changed during verification.")
    return _sealed(VerifiedRigidChain, source=root, target=state, source_digest=root.digest,
                   target_digest=state.digest, record_digest=record.digest,
                   definition_json=canonical_json(current), step_coordinates_exact=tuple(exact))


def load_verified_chain(path):
    """Persistence checksum AND independent replay, never checksum-only authority."""
    return verify_chain(RigidChainRecord.load(path))


@dataclass(frozen=True)
class ExactSquaredDistances:
    source_digest: str
    unit_squared: str
    atom_count: int
    values: tuple[Fraction, ...]  # Lexicographic (i,j), i<j; not float sqrt distances.
    version: str = OBSERVABLE_VERSION


def exact_squared_distances(state):
    """Direct O(N^2) exact observable over the stored binary64 point values."""
    if type(state) is not MolecularState3D:
        raise ValueError("3D state required.")
    points = tuple(tuple(Fraction(x) for x in p) for p in state.coordinates)
    values = tuple(sum(((a-b)**2 for a, b in zip(points[i], points[j])), Fraction(0))
                   for i in range(len(points)) for j in range(i+1, len(points)))
    return ExactSquaredDistances(state.digest, state.unit.value+"^2", len(points), values)


@dataclass(frozen=True, init=False)
class VerifiedDistances:
    observable: ExactSquaredDistances
    definition_json: str
    _seal: object

    def __init__(self, *args, **kwargs):
        raise ValueError("Use verify_distances, not self-declared evidence.")


def verify_distances(source, observable):
    """Independent exact recomputation ONCE; no checksum is treated as evidence."""
    if type(source) is not MolecularState3D or type(observable) is not ExactSquaredDistances:
        raise ValueError("Explicit 3D source and supported observable required.")
    if (observable.version != OBSERVABLE_VERSION or observable.source_digest != source.digest
            or observable.unit_squared != source.unit.value+"^2" or type(observable.atom_count) is not int
            or observable.atom_count != len(source.coordinates) or type(observable.values) is not tuple
            or len(observable.values) != observable.atom_count*(observable.atom_count-1)//2
            or any(type(v) is not Fraction or v < 0 for v in observable.values)):
        raise ValueError("Malformed or stale exact-distance observable.")
    current = definitions()
    index = 0
    # Independent traversal/arithmetic, not the direct evaluator function.
    for i in range(len(source.coordinates)):
        for j in range(i+1, len(source.coordinates)):
            result = Fraction(0)
            for k in range(3):
                delta = Fraction(source.coordinates[i][k])-Fraction(source.coordinates[j][k])
                result += delta*delta
            if result != observable.values[index]:
                raise ValueError("Exact observable verification failed.")
            index += 1
    if definitions() != current:
        raise ValueError("Definitions changed during observable verification.")
    return _sealed(VerifiedDistances, observable=observable, definition_json=canonical_json(current))


@dataclass(frozen=True, init=False)
class GeometricTransfer:
    source_digest: str
    target_digest: str
    chain_digest: str
    observable: ExactSquaredDistances  # Original immutable payload, source binding retained.
    _seal: object
    prediction_reuse_authorized = False
    geometric_reuse_authorized = True
    observable_semantics = OBSERVABLE_VERSION

    def __init__(self, *args, **kwargs):
        raise ValueError("Use reuse_exact_distances with independently checked evidence.")


def reuse_exact_distances(chain, distances):
    """O(1) in pair count; checks code version, exact realization and source binding.

    Does not return a result-store authorization. Seals defend accidental use of
    unverified objects, not malicious Python code in this same process. Persisted
    records must always be independently replayed after loading.
    """
    if (type(chain) is not VerifiedRigidChain or type(distances) is not VerifiedDistances
            or getattr(chain, "_seal", None) is not _SEAL or getattr(distances, "_seal", None) is not _SEAL):
        raise ValueError("Independently checked, process-local evidence required.")
    current = canonical_json(definitions())
    if chain.definition_json != current or distances.definition_json != current:
        raise ValueError("Stale geometry evidence.")
    if not chain.final_coordinates_exact:
        raise ValueError("Rounded target does not exactly realize the rigid map.")
    if chain.source_digest != distances.observable.source_digest:
        raise ValueError("Observable belongs to a different ordered source state.")
    return _sealed(GeometricTransfer, source_digest=chain.source_digest, target_digest=chain.target_digest,
                   chain_digest=chain.record_digest, observable=distances.observable)


def binary64_squared_distances(state):
    """Diagnostic comparator ONLY; not an authorized transferable observable."""
    values = []
    for i, a in enumerate(state.coordinates):
        for b in state.coordinates[i+1:]:
            x, y, z = (a[k]-b[k] for k in range(3))
            values.append((x*x+y*y)+z*z)
    return tuple(values)


# Do not label computations from already imported code with newly edited source
# bytes. Changes require a fresh trusted Python process and new independent replay.
_LOADED_SOURCE_DIGEST = definitions()["source_digest"]
