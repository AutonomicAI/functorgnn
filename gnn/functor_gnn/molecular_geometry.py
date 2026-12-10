"""Not a Contribution under Apache-2.0; proprietary to this session.

Version 2 is an explicit Cartesian wrapper, not a replacement for schema 1.
Coordinates and provenance are assertions, not physical/conformer validation.
No implicit conversion to a GNN graph or registry-authorized state is provided.
"""

from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json
import math

from .molecular_state import MolecularState


MAX_ATOMS = 512


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def content_digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def fields(value, expected):
    if type(value) is not dict or set(value) != set(expected):
        raise ValueError("Unsupported or missing schema fields.")


def text(value):
    if type(value) is not str or not value.strip() or len(value) > 4096:
        raise ValueError("A bounded, nonempty string is required.")
    return value


def sha(value):
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Expected a SHA-256 hex digest.")
    return value


def binary64(value):
    if type(value) not in (int, float):
        raise ValueError("Coordinates require finite binary64 numbers, not booleans.")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("Coordinate overflow.") from exc
    if not math.isfinite(result):
        raise ValueError("Coordinates must be finite.")
    return result


class LengthUnit(str, Enum):
    ANGSTROM = "angstrom"
    NANOMETER = "nanometer"


@dataclass(frozen=True)
class CoordinateProvenance:
    source_id: str
    method: str
    frame_id: str
    source_content_sha256: str | None = None
    parent_state_digest: str | None = None

    def __post_init__(self):
        for item in (self.source_id, self.method, self.frame_id):
            text(item)
        for item in (self.source_content_sha256, self.parent_state_digest):
            if item is not None:
                sha(item)

    @classmethod
    def from_dict(cls, value):
        fields(value, cls.__dataclass_fields__)
        return cls(**value)


@dataclass(frozen=True)
class MolecularState3D:
    """Atom-index-aligned coordinates; identity is the ordered constitution index.

    The conformer identifier is an external label carried as lineage only. A
    rigid motion does not establish conformational, binding or behavioral
    equivalence, especially relative to an unchanged external environment.
    Supported constitution remains schema 1 (no specified stereo/isotopes).
    """

    constitution: MolecularState
    coordinates: tuple[tuple[float, float, float], ...]
    unit: LengthUnit
    conformer_id: str
    provenance: CoordinateProvenance
    schema_version: str = "2"
    coordinate_format: str = "binary64-cartesian-v1"

    def __post_init__(self):
        if self.schema_version != "2" or self.coordinate_format != "binary64-cartesian-v1":
            raise ValueError("Unsupported 3D state version/format.")
        if type(self.constitution) is not MolecularState or type(self.provenance) is not CoordinateProvenance:
            raise ValueError("Explicit supported constitution and provenance required.")
        if type(self.unit) is not LengthUnit:
            raise ValueError("An explicit supported length unit is required.")
        text(self.conformer_id)
        ref = self.constitution.conformational_state_ref
        if ref is not None and ref != self.conformer_id:
            raise ValueError("Conflicting conformer identifiers.")
        if (type(self.coordinates) is not tuple or not 1 <= len(self.coordinates) <= MAX_ATOMS
                or len(self.coordinates) != len(self.constitution.atoms)
                or any(type(row) is not tuple or len(row) != 3 for row in self.coordinates)):
            raise ValueError("One immutable Cartesian triple per atom is required (1..512 atoms).")
        object.__setattr__(self, "coordinates", tuple(tuple(binary64(x) for x in row) for row in self.coordinates))

    def to_dict(self):
        return dict(schema_version=self.schema_version, coordinate_format=self.coordinate_format,
                    constitution=self.constitution.to_dict(), coordinates=[list(row) for row in self.coordinates],
                    unit=self.unit.value, conformer_id=self.conformer_id, provenance=asdict(self.provenance))

    @classmethod
    def from_dict(cls, value):
        fields(value, cls.__dataclass_fields__)
        if (type(value["coordinates"]) is not list or len(value["coordinates"]) > MAX_ATOMS
                or any(type(row) is not list or len(row) != 3 for row in value["coordinates"])):
            raise ValueError("Invalid Cartesian coordinate array.")
        return cls(constitution=MolecularState.from_dict(value["constitution"]),
                   coordinates=tuple(tuple(row) for row in value["coordinates"]),
                   unit=LengthUnit(value["unit"]), conformer_id=value["conformer_id"],
                   provenance=CoordinateProvenance.from_dict(value["provenance"]),
                   schema_version=value["schema_version"], coordinate_format=value["coordinate_format"])

    @property
    def digest(self):
        return content_digest(self.to_dict())
