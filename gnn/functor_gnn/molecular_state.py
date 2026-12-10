"""Not a Contribution under Apache-2.0; proprietary to this session.

Version 1 describes restricted explicit chemical structure plus opaque state
references. References identify externally described states; they neither
generate nor validate conformations, environments, or molecular behavior.
"""

from dataclasses import asdict, dataclass
import hashlib
import json

from .chemistry import build_molecule_graph
from .equivalence import _restricted_snapshot


def _nonempty(value: str) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class AtomState:
    symbol: str
    formal_charge: int = 0
    aromatic: bool = False


@dataclass(frozen=True)
class BondState:
    source: int
    target: int
    kind: str


@dataclass(frozen=True)
class MolecularState:
    """Immutable restricted state, NOT a complete physical molecular model.

    Protonation is represented only through explicit atoms/charges/bonds.
    None means UNKNOWN, never identity, absence, or a wildcard. For physically
    inapplicable dimensions callers can use a documented, namespaced reference.
    'not_applicable' stereo is a caller assertion, not a stereochemical proof.
    Unknown stereo cannot establish behavioral identity. Specified stereo and
    isotopes require a future schema, not extra fields dropped during loading.
    """

    atoms: tuple[AtomState, ...]
    bonds: tuple[BondState, ...]
    stereochemistry: str = "unknown"
    conformational_state_ref: str | None = None
    environment_ref: str | None = None
    interaction_state_ref: str | None = None
    temporal_state_ref: str | None = None
    schema_version: str = "1"

    def __post_init__(self):
        if self.schema_version != "1":
            raise ValueError("Unsupported molecular-state schema version.")
        if self.stereochemistry not in ("unknown", "not_applicable"):
            raise ValueError("Specified stereochemistry is unsupported in schema 1.")
        if (type(self.atoms) is not tuple or type(self.bonds) is not tuple
                or any(type(a) is not AtomState for a in self.atoms)
                or any(type(b) is not BondState for b in self.bonds)):
            raise ValueError("atoms/bonds must be immutable tuples of AtomState/BondState.")
        for ref in (self.conformational_state_ref, self.environment_ref,
                    self.interaction_state_ref, self.temporal_state_ref):
            if ref is not None and not _nonempty(ref):
                raise ValueError("State references must be nonempty strings or None (unknown).")
        self.to_graph()  # Validate the restricted vocabulary and graph constraints.

    def to_graph(self) -> dict:
        """Fresh model-compatible tensors; no model/replay behavior is changed."""
        return build_molecule_graph(
            "molecular-state", [asdict(a) for a in self.atoms],
            [(b.source, b.target, b.kind) for b in self.bonds], label=0,
        )

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self), allow_nan=False))

    @classmethod
    def from_dict(cls, payload: dict) -> "MolecularState":
        """Strict schema loading; unknown fields/versions are never ignored."""
        expected = set(cls.__dataclass_fields__)
        if type(payload) is not dict or set(payload) != expected:
            raise ValueError("Molecular-state payload must contain exactly the schema fields.")
        values = dict(payload)
        values["atoms"] = tuple(AtomState(**a) for a in values["atoms"])
        values["bonds"] = tuple(BondState(**b) for b in values["bonds"])
        return cls(**values)

    @classmethod
    def from_graph(cls, graph: dict, **state_context) -> "MolecularState":
        """Accept only losslessly encoded restricted chemistry, never benchmarks."""
        _restricted_snapshot(graph)
        if set(state_context) - {
            "stereochemistry", "conformational_state_ref", "environment_ref",
            "interaction_state_ref", "temporal_state_ref",
        }:
            raise ValueError("Unsupported state context fields.")
        return cls(
            tuple(AtomState(**a) for a in graph["atoms"]),
            tuple(BondState(i, j, kind) for i, j, kind in graph["bonds"]),
            **state_context,
        )

    @property
    def digest(self) -> str:
        """Content binding for this representation, NOT an isomorphism-class key."""
        encoded = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(encoded.encode()).hexdigest()
