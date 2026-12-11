"""Not a Contribution under Apache-2.0; proprietary to this session.

Schema 3: explicit local tetrahedral stereo plus a replayable geometry witness.
Only the neutral five-atom C(H)(F)(Cl)Br profile is ASSIGNABLE in this version.
No general CIP/E-Z/conformer perception or biological equivalence is implied.
Legacy schema 1 and 2 sources remain unchanged and cannot silently accept this.
"""

from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from itertools import permutations
import hashlib
from pathlib import Path

from .molecular_state import MolecularState
from .molecular_geometry import (MolecularState3D, canonical_json,
                                 content_digest, fields, text, sha)
from .chemical_grammar import ReindexMap
from . import rigid_geometry as rigid

STEREO_SCHEMA = "3"
STEREO_PROFILE = "single-carbon-explicit-H-F-Cl-Br-v1"
ORIENTATION_CONVENTION = "right-handed-ligand-simplex-determinant-v1"
GEOMETRY_POLICY = "interior-tetrahedron-relative-volume-and-interval-sign-v1"
MIN_RELATIVE_VOLUME = Fraction(1, 8)  # Rejection domain, never an equality tolerance.
_SEMANTICS_AT_IMPORT = None
PRIORITY = {"Br": 35, "Cl": 17, "F": 9, "H": 1}  # Only directly attached, distinct atoms.


class StereoAbstention(ValueError):
    """The requested stereo assignment/preservation is absent or outside scope."""


def definitions():
    h = hashlib.sha256()
    for name in ("stereo_state.py", "molecular_state.py", "molecular_geometry.py", "chemical_grammar.py"):
        h.update(name.encode())
        h.update(Path(__file__).with_name(name).read_bytes())
    result = h.hexdigest()
    if _SEMANTICS_AT_IMPORT is not None and result != _SEMANTICS_AT_IMPORT:
        raise StereoAbstention("Stereo definitions changed since import; restart and independently revalidate.")
    return dict(schema=STEREO_SCHEMA, profile=STEREO_PROFILE, convention=ORIENTATION_CONVENTION,
                geometry_policy=GEOMETRY_POLICY, source_sha256=result, rigid=rigid.definitions())


def _parity(order):
    return -1 if sum(order[i] > order[j] for i in range(len(order)) for j in range(i+1, len(order))) % 2 else 1


def _interval_mul(a, b):
    products = [x*y for x in a for y in b]
    return min(products), max(products)


def _determinant_interval(points, bound):
    """Outward-exact rational interval; each coordinate may vary by +/-bound."""
    rows = []
    for point in points[1:]:
        rows.append([(Fraction(point[j])-Fraction(points[0][j])-2*bound,
                      Fraction(point[j])-Fraction(points[0][j])+2*bound) for j in range(3)])
    low = high = Fraction(0)
    for p in permutations(range(3)):
        term = _interval_mul(_interval_mul(rows[0][p[0]], rows[1][p[1]]), rows[2][p[2]])
        if _parity(p) == 1:
            low, high = low+term[0], high+term[1]
        else:
            low, high = low-term[1], high-term[0]
    return low, high


def _profile_center(constitution):
    if type(constitution) is not MolecularState:
        raise StereoAbstention("Supported complete schema-1 constitution required.")
    if (len(constitution.atoms) != 5 or len(constitution.bonds) != 4
            or any(a.formal_charge != 0 or a.aromatic for a in constitution.atoms)
            or any(b.kind != "single" for b in constitution.bonds)):
        raise StereoAbstention("Assigned stereo is limited to neutral explicit C(H)(F)(Cl)Br.")
    symbols = [a.symbol for a in constitution.atoms]
    if sorted(symbols) != sorted(("C", "H", "F", "Cl", "Br")):
        raise StereoAbstention("Ligands must be the four distinct directly attached H,F,Cl,Br atoms; symmetric/general ligands unsupported.")
    center = symbols.index("C")
    edges = {frozenset((b.source, b.target)) for b in constitution.bonds}
    if edges != {frozenset((center, i)) for i in range(5) if i != center}:
        raise StereoAbstention("Only one carbon-centered single-bonded star is supported.")
    if constitution.stereochemistry != "unknown":
        raise StereoAbstention("Conflicting legacy stereo assertion; explicit schema-3 assignment is separate.")
    return center


def _orientation(geometry, center, neighbors, bound):
    if type(bound) is not Fraction or bound < 0 or max(bound.numerator.bit_length(), bound.denominator.bit_length()) > 4096:
        raise StereoAbstention("An explicit bounded nonnegative rational coordinate uncertainty is required.")
    points = tuple(tuple(Fraction(x) for x in geometry.coordinates[i]) for i in neighbors)
    lo, hi = _determinant_interval(points, Fraction(0))
    if lo != hi:
        raise AssertionError("Zero-width determinant reference must be exact.")
    determinant = lo
    origin = tuple(Fraction(x) for x in geometry.coordinates[center])
    scale = max(abs(x-y) for p in points for x, y in zip(p, origin))
    if scale == 0 or abs(determinant) <= MIN_RELATIVE_VOLUME*scale**3:
        raise StereoAbstention("Degenerate or poorly separated tetrahedral geometry is outside the validated domain.")
    low, high = _determinant_interval(points, bound)
    sign = 1 if determinant > 0 else -1
    if low <= 0 <= high:
        raise StereoAbstention("Coordinate uncertainty permits both handedness assignments.")
    # The central atom must be robustly inside the four-ligand tetrahedron.
    # Replacing vertex i by the center gives D_i = barycentric_weight_i * D.
    for i in range(4):
        replaced = list(points)
        replaced[i] = origin
        a, b = _determinant_interval(replaced, bound)
        if (sign > 0 and a <= 0) or (sign < 0 and b >= 0):
            raise StereoAbstention("Central atom is outside/ambiguous within the local tetrahedral geometry.")
    return sign


@dataclass(frozen=True)
class StereoProvenance:
    source_ref: str
    geometry_digest: str
    coordinate_error_bound: Fraction
    parent_stereo_digest: str | None = None
    method: str = "checked-geometry-orientation-v1"
    geometry_policy: str = GEOMETRY_POLICY

    def __post_init__(self):
        text(self.source_ref)
        sha(self.geometry_digest)
        if self.parent_stereo_digest is not None:
            sha(self.parent_stereo_digest)
        if self.method != "checked-geometry-orientation-v1" or self.geometry_policy != GEOMETRY_POLICY:
            raise StereoAbstention("Unsupported stereo evidence method/policy.")
        if type(self.coordinate_error_bound) is not Fraction or self.coordinate_error_bound < 0:
            raise StereoAbstention("Explicit rational coordinate-error bound required.")

    def to_dict(self):
        value = asdict(self)
        value["coordinate_error_bound"] = [self.coordinate_error_bound.numerator, self.coordinate_error_bound.denominator]
        return value

    @classmethod
    def from_dict(cls, value):
        fields(value, cls.__dataclass_fields__)
        pair = value["coordinate_error_bound"]
        if (type(pair) is not list or len(pair) != 2 or any(type(n) is not int or n.bit_length() > 4096 for n in pair)
                or pair[0] < 0 or pair[1] <= 0):
            raise StereoAbstention("Malformed uncertainty encoding.")
        result = cls(**dict(value, coordinate_error_bound=Fraction(*pair)))
        if result.to_dict() != value:
            raise StereoAbstention("Noncanonical uncertainty encoding.")
        return result


@dataclass(frozen=True)
class TetrahedralStereo:
    center_id: str
    neighbor_ids: tuple[str, str, str, str]
    orientation: int
    provenance: StereoProvenance
    convention: str = ORIENTATION_CONVENTION

    def __post_init__(self):
        text(self.center_id)
        if (type(self.neighbor_ids) is not tuple or len(self.neighbor_ids) != 4
                or any(type(s) is not str or not s or len(s) > 4096 for s in self.neighbor_ids)
                or len(set(self.neighbor_ids)) != 4 or self.center_id in self.neighbor_ids
                or type(self.orientation) is not int or self.orientation not in (-1, 1)
                or type(self.provenance) is not StereoProvenance or self.convention != ORIENTATION_CONVENTION):
            raise StereoAbstention("Complete distinct identities and explicit +/-1 tetrahedral orientation required.")

    def to_dict(self):
        return dict(center_id=self.center_id, neighbor_ids=list(self.neighbor_ids), orientation=self.orientation,
                    provenance=self.provenance.to_dict(), convention=self.convention)

    @classmethod
    def from_dict(cls, value):
        fields(value, cls.__dataclass_fields__)
        if type(value["neighbor_ids"]) is not list:
            raise StereoAbstention("Explicit neighbor identity list required.")
        return cls(value["center_id"], tuple(value["neighbor_ids"]), value["orientation"],
                   StereoProvenance.from_dict(value["provenance"]), value["convention"])


@dataclass(frozen=True)
class StereoMolecularState:
    constitution: MolecularState
    atom_ids: tuple[str, ...]
    tetrahedra: tuple[TetrahedralStereo, ...] = ()
    geometry: MolecularState3D | None = None
    stereo_status: str = "unspecified"
    schema_version: str = STEREO_SCHEMA
    stereo_profile: str = STEREO_PROFILE

    def __post_init__(self):
        if (self.schema_version != STEREO_SCHEMA or self.stereo_profile != STEREO_PROFILE
                or type(self.constitution) is not MolecularState):
            raise StereoAbstention("Unsupported stereo state schema/profile/constitution.")
        if (type(self.atom_ids) is not tuple or len(self.atom_ids) != len(self.constitution.atoms)
                or not 1 <= len(self.atom_ids) <= 64
                or any(type(i) is not str or not i.strip() or len(i) > 4096 for i in self.atom_ids)
                or len(set(self.atom_ids)) != len(self.atom_ids)):
            raise StereoAbstention("One distinct stable atom identity per atom (1..64) required.")
        if type(self.tetrahedra) is not tuple or any(type(t) is not TetrahedralStereo for t in self.tetrahedra):
            raise StereoAbstention("Immutable typed tetrahedral assignments required.")
        if self.geometry is not None and (type(self.geometry) is not MolecularState3D or self.geometry.constitution != self.constitution):
            raise StereoAbstention("Geometry must refer to the exact ordered constitution.")
        if self.stereo_status == "unspecified":
            if self.tetrahedra:
                raise StereoAbstention("Unspecified stereo cannot hide explicit assignments.")
        elif self.stereo_status == "assigned":
            center = _profile_center(self.constitution)
            if len(self.tetrahedra) != 1 or self.geometry is None:
                raise StereoAbstention("This profile requires one assigned center and a full geometry witness.")
            t = self.tetrahedra[0]
            if t.center_id != self.atom_ids[center] or set(t.neighbor_ids) != set(self.atom_ids)-{t.center_id}:
                raise StereoAbstention("Stereo identities do not match the molecular neighbors.")
            if t.provenance.geometry_digest != self.geometry.digest:
                raise StereoAbstention("Stereo assignment is bound to a different geometry.")
            indices = tuple(self.atom_ids.index(i) for i in t.neighbor_ids)
            if _orientation(self.geometry, center, indices, t.provenance.coordinate_error_bound) != t.orientation:
                raise StereoAbstention("Explicit handedness disagrees with its independently replayed geometry convention.")
        else:
            raise StereoAbstention("Stereo status must distinguish unspecified from assigned.")

    @classmethod
    def from_geometry(cls, geometry, atom_ids, *, source_ref, coordinate_error_bound, neighbor_ids=None):
        if type(geometry) is not MolecularState3D or type(atom_ids) is not tuple:
            raise StereoAbstention("Explicit geometry and stable ordered atom identities required.")
        # Validate identities before using them as references.
        cls(geometry.constitution, atom_ids, geometry=geometry)
        center = _profile_center(geometry.constitution)
        canonical = tuple(atom_ids[i] for i in sorted((i for i in range(5) if i != center),
                          key=lambda i: PRIORITY[geometry.constitution.atoms[i].symbol], reverse=True))
        neighbors = canonical if neighbor_ids is None else neighbor_ids
        if (type(neighbors) is not tuple or len(neighbors) != 4 or any(type(i) is not str for i in neighbors)
                or set(neighbors) != set(canonical)):
            raise StereoAbstention("Neighbor convention must contain exactly the four ligand identities.")
        sign = _orientation(geometry, center, tuple(atom_ids.index(i) for i in neighbors), coordinate_error_bound)
        t = TetrahedralStereo(atom_ids[center], neighbors, sign,
                              StereoProvenance(source_ref, geometry.digest, coordinate_error_bound))
        return cls(geometry.constitution, atom_ids, (t,), geometry, "assigned")

    @property
    def canonical_orientation(self):
        """ID-independent sign in descending direct atomic-number order Br,Cl,F,H.

        This restricted ordering is NOT a recursive/general CIP implementation.
        In this validated single-atom-ligand case positive D corresponds to R,
        negative D to S; the model feature remains the convention sign, not CIP.
        """
        if self.stereo_status != "assigned":
            raise StereoAbstention("Assigned supported stereo is absent.")
        center = _profile_center(self.constitution)
        order = sorted((i for i in range(5) if i != center), key=lambda i: PRIORITY[self.constitution.atoms[i].symbol], reverse=True)
        t = self.tetrahedra[0]
        reordering = [t.neighbor_ids.index(self.atom_ids[i]) for i in order]
        return t.orientation*_parity(reordering)

    def reindex(self, index_map):
        """new_index -> old_index; reuse map TYPE, not neutral-CHON-only apply()."""
        if type(index_map) is not ReindexMap or len(index_map.permutation) != len(self.atom_ids):
            raise StereoAbstention("A complete typed reindexing bijection is required.")
        p = index_map.permutation
        if p == tuple(range(len(p))):
            return self
        inverse = {old: new for new, old in enumerate(p)}
        base = replace(self.constitution, atoms=tuple(self.constitution.atoms[i] for i in p),
                       bonds=tuple(replace(b, source=inverse[b.source], target=inverse[b.target]) for b in self.constitution.bonds))
        geometry = None if self.geometry is None else replace(self.geometry, constitution=base,
                    coordinates=tuple(self.geometry.coordinates[i] for i in p),
                    provenance=replace(self.geometry.provenance, method="stereo-reindex-v1", parent_state_digest=self.geometry.digest))
        tetrahedra = tuple(replace(t, provenance=replace(t.provenance, geometry_digest=geometry.digest,
                           parent_stereo_digest=self.digest)) for t in self.tetrahedra)
        return replace(self, constitution=base, atom_ids=tuple(self.atom_ids[i] for i in p), geometry=geometry, tetrahedra=tetrahedra)

    def to_dict(self):
        return dict(schema_version=self.schema_version, stereo_profile=self.stereo_profile,
                    constitution=self.constitution.to_dict(), atom_ids=list(self.atom_ids),
                    tetrahedra=[t.to_dict() for t in self.tetrahedra],
                    geometry=None if self.geometry is None else self.geometry.to_dict(), stereo_status=self.stereo_status)

    @classmethod
    def from_dict(cls, value):
        try:
            fields(value, cls.__dataclass_fields__)
            if type(value["atom_ids"]) is not list or type(value["tetrahedra"]) is not list or len(value["tetrahedra"]) > 1:
                raise StereoAbstention("Unsupported identity/assignment arrays.")
            return cls(MolecularState.from_dict(value["constitution"]), tuple(value["atom_ids"]),
                       tuple(TetrahedralStereo.from_dict(t) for t in value["tetrahedra"]),
                       None if value["geometry"] is None else MolecularState3D.from_dict(value["geometry"]),
                       value["stereo_status"], value["schema_version"], value["stereo_profile"])
        except (TypeError, KeyError, IndexError, AttributeError) as exc:
            raise StereoAbstention("Malformed/unsupported stereo state.") from exc

    @property
    def digest(self):
        """Full content/provenance binding; NOT an equivalence-class key."""
        return content_digest(self.to_dict())


def transport_stereo_rigid(state, record):
    definitions()
    if type(state) is not StereoMolecularState or state.stereo_status != "assigned":
        raise StereoAbstention("Explicit assigned source stereo required.")
    proof = rigid.verify_chain(record)  # Rejects reflections; no new numerical shortcut.
    if canonical_json(proof.source.to_dict()) != canonical_json(state.geometry.to_dict()) or not proof.final_coordinates_exact:
        raise StereoAbstention("Exact source-bound canonical rigid realization required; rounded/foreign evidence is insufficient.")
    t = state.tetrahedra[0]
    # An axis-aligned coordinate-error cube need not remain the same size
    # under rotation. Propagate a conservative infinity-norm bound exactly;
    # never silently reuse the source bound in a rotated coordinate frame.
    bound = t.provenance.coordinate_error_bound
    for step in record.to_dict()["steps"]:
        op = step["operation"]
        if op["kind"] == "proper-rotation":
            bound *= max(sum(abs(Fraction(*v)) for v in row) for row in op["matrix"])
    result = StereoMolecularState.from_geometry(proof.target, state.atom_ids,
                source_ref=t.provenance.source_ref, coordinate_error_bound=bound,
                neighbor_ids=t.neighbor_ids)
    if result.canonical_orientation != state.canonical_orientation:
        raise StereoAbstention("Proper rigid transport violated the supported stereo convention.")
    return replace(result, tetrahedra=(replace(result.tetrahedra[0], provenance=replace(result.tetrahedra[0].provenance,
                   parent_stereo_digest=state.digest)),))


_SEMANTICS_AT_IMPORT = definitions()["source_sha256"]
