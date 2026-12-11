"""Not a Contribution under Apache-2.0; proprietary to this session.

Accuracy research only: exact observable relations, NOT prediction permissions.
Structural graph equality, ideal tetrahedral orientation, Cartesian geometry,
and biological response are separate scopes. Equal scalar observations never
prove equality of structures, stereoisomers or molecular behavior.
"""

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from pathlib import Path
import hashlib

from .finite_group import FiniteGroup, Permutation
from .chemical_symmetry import SiteConfiguration
from .compositional_symmetry import TransportCertificate, verify_transport_certificate, induced_atom_mapping
from .chemical_derivation import check_labeled_witness
from .equivalence import find_labeled_graph_isomorphism, SearchLimitExceeded
from .molecular_state import MolecularState
from .molecular_geometry import MolecularState3D, LengthUnit, canonical_json, content_digest
from . import rigid_geometry as rigid

OBSERVABLE_VERSION = "exact-context-obligations-v1"
_SEAL = object()
_LOADED_SHA = None


class EquivalenceScope(str, Enum):
    STRUCTURAL = "labeled-constitution"
    STEREOCHEMICAL = "ideal-tetrahedral-orientation-not-CIP"
    GEOMETRIC = "specified-geometric-observable"
    BEHAVIORAL = "endpoint-and-context-dependent-behavior"
    OBSERVABLE = "specified-site-observable-only"


@dataclass(frozen=True)
class Assessment:
    scope: EquivalenceScope
    status: str  # equivalent / not_equivalent / unsupported
    reason: str
    mathematical_preservation: bool | None = None
    numerical_agreement: bool | None = None
    version: str = OBSERVABLE_VERSION
    prediction_reuse_authorized = False
    biological_equivalence_established = False


def structural_assessment(left, right, *, max_states=100_000):
    if type(max_states) is not int or not 1 <= max_states <= 1_000_000:
        raise ValueError("A bounded positive exact-search budget is required.")
    if type(left) is not MolecularState or type(right) is not MolecularState:
        return Assessment(EquivalenceScope.STRUCTURAL, "unsupported", "Only complete supported schema-1 constitutions; no implicit downgrade.")
    try:
        mapping = find_labeled_graph_isomorphism(left.to_graph(), right.to_graph(), max_states=max_states)
    except SearchLimitExceeded:
        return Assessment(EquivalenceScope.STRUCTURAL, "unsupported", "Exact search exhausted its budget; unknown is not structural inequality.")
    if mapping is None:
        return Assessment(EquivalenceScope.STRUCTURAL, "not_equivalent", "Different exact labeled constitutions.")
    if not check_labeled_witness(left, right, mapping):
        raise ValueError("Structural search returned an invalid full witness.")
    return Assessment(EquivalenceScope.STRUCTURAL, "equivalent", "Full atom/bond bijection only; no stereo, geometry or behavior conclusion.")


def unspecified_stereo_assessment(left, right):
    # A reference label 'not_applicable' is not independently verified stereo.
    return Assessment(EquivalenceScope.STEREOCHEMICAL, "unsupported", "Schema-1 graphs do not establish specified stereochemistry; use the explicit ideal site contract only.")


def behavioral_assessment(*, endpoint, context_ref):
    if type(endpoint) is not str or not endpoint.strip() or type(context_ref) is not str or not context_ref.strip():
        raise ValueError("Endpoint and applicable context must be explicit.")
    return Assessment(EquivalenceScope.BEHAVIORAL, "unsupported", "No independently validated endpoint/context response evidence or calibrated error bounds are implemented.")


def _fraction_points(points):
    if not 1 <= len(points) <= 64 or any(len(p) != 3 for p in points):
        raise ValueError("Research observables require 1..64 Cartesian triples.")
    if any(type(v) not in (int, float, Fraction) for point in points for v in point):
        raise ValueError("Exact supported coordinate numbers required; no booleans/coercion.")
    return tuple(tuple(Fraction(v) for v in point) for point in points)


def squared_distances(points):
    """Exact over stored numbers; lexicographic labeled pairs, NOT congruence fitting."""
    p = _fraction_points(points)
    return tuple(sum(((p[i][k]-p[j][k])**2 for k in range(3)), Fraction(0))
                 for i in range(len(p)) for j in range(i+1, len(p)))


def oriented_volume6(points):
    """Signed determinant of three edges; unit^3, no division by six or CIP naming."""
    if len(points) != 4:
        raise ValueError("Four explicitly ordered points required.")
    p = _fraction_points(points)
    a, b, c = (tuple(p[j][k]-p[0][k] for k in range(3)) for j in (1, 2, 3))
    return a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0])


@dataclass(frozen=True)
class SiteObservableContext:
    observable: str  # inventory / fixed-site-occupancy / ideal-tetrahedral-handedness
    context_ref: str
    site: int | None = None
    color: str | None = None
    version: str = OBSERVABLE_VERSION

    def __post_init__(self):
        if self.version != OBSERVABLE_VERSION or self.observable not in (
                "inventory", "fixed-site-occupancy", "ideal-tetrahedral-handedness"):
            raise ValueError("Unsupported context/observable version.")
        if type(self.context_ref) is not str or not self.context_ref.strip():
            raise ValueError("Explicit mathematical context reference required.")
        if self.observable == "fixed-site-occupancy":
            if type(self.site) is not int or self.site < 0 or type(self.color) is not str or not self.color:
                raise ValueError("An explicit anchored site and color are required.")
        elif self.site is not None or self.color is not None:
            raise ValueError("Extraneous observable context parameters.")

    @property
    def digest(self):
        return content_digest(dict(observable=self.observable, context_ref=self.context_ref,
                                   site=self.site, color=self.color, version=self.version))


def _site_value(problem, context, configuration):
    problem.validate(configuration)
    labels = configuration.labels
    if context.observable == "inventory":
        return tuple(labels.count(c) for c in problem.action.palette)
    if context.observable == "fixed-site-occupancy":
        if context.site >= len(labels) or context.color not in problem.action.palette:
            raise ValueError("Anchor/color outside the declared molecular domain.")
        return int(labels[context.site] == context.color)
    if (problem.production != "tetrahedral-halides-v1" or len(set(labels)) != 4
            or problem.counts != (1, 1, 1, 1)):
        raise ValueError("Handedness contract requires four distinct ligands on the ideal tetrahedron.")
    vertices = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
    # Alphabetically ordered ligand identities, not site order. No R/S label inferred.
    ligand_points = tuple(vertices[labels.index(c)] for c in sorted(problem.action.palette))
    volume = oriented_volume6(ligand_points)
    return 1 if volume > 0 else -1


def _image(configuration, permutation):
    labels = [None]*len(configuration.labels)
    for i, j in enumerate(permutation.images):
        labels[j] = configuration.labels[i]
    return SiteConfiguration(tuple(labels))


def definitions():
    from .compositional_symmetry import definitions as transport_definitions
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if _LOADED_SHA is not None and sha != _LOADED_SHA:
        raise ValueError("Observable checker source changed since import.")
    return dict(version=OBSERVABLE_VERSION, checker_sha256=sha,
                transport=transport_definitions(), rigid=rigid.definitions())


@dataclass(frozen=True, init=False)
class ContextGroupEvidence:
    context: SiteObservableContext
    certificate_digest: str
    certificate_json: str
    definitions_json: str
    group: FiniteGroup
    # Counterexample for EACH excluded permutation: source coloring, target coloring.
    exclusions: tuple[tuple[Permutation, SiteConfiguration, SiteConfiguration], ...]
    domain_size: int
    _seal: object
    prediction_reuse_authorized = False
    biological_equivalence_established = False

    def __init__(self, *args, **kwargs):
        raise ValueError("Use independently checked context_group.")


def context_group(certificate, context):
    if (type(certificate) is not TransportCertificate or type(context) is not SiteObservableContext
            or context.version != OBSERVABLE_VERSION):
        raise ValueError("Verified construction input and typed observable context required.")
    current = definitions()
    transport = verify_transport_certificate(certificate)
    problem = transport.problem
    domain = tuple(c for c, _ in transport.assignments)
    values = {c: _site_value(problem, context, c) for c in domain}
    allowed, exclusions = [], []
    for permutation in problem.action.group.elements:
        counterexample = None
        for c in domain:
            target = _image(c, permutation)
            if values[c] != values[target]:
                counterexample = (permutation, c, target)
                break
        if counterexample is None:
            allowed.append(permutation)
        else:
            exclusions.append(counterexample)
    # The universal observable stabilizer is a subgroup; check closure independently.
    group = FiniteGroup(problem.action.group.degree, tuple(allowed))
    if definitions() != current:
        raise ValueError("Definitions changed while checking context symmetry.")
    result = object.__new__(ContextGroupEvidence)
    for key, value in dict(context=context, certificate_digest=certificate.digest, certificate_json=certificate.payload_json,
                           definitions_json=canonical_json(current),
                           group=group, exclusions=tuple(exclusions), domain_size=len(domain), _seal=_SEAL).items():
        object.__setattr__(result, key, value)
    return result


def site_preservation(certificate, evidence, source, target, permutation, *, target_context=None):
    if (type(evidence) is not ContextGroupEvidence or getattr(evidence, "_seal", None) is not _SEAL
            or evidence.definitions_json != canonical_json(definitions()) or type(certificate) is not TransportCertificate
            or certificate.payload_json != evidence.certificate_json):
        raise ValueError("Current, independently checked, bound context evidence required.")
    scope = (EquivalenceScope.STEREOCHEMICAL if evidence.context.observable == "ideal-tetrahedral-handedness"
             else EquivalenceScope.OBSERVABLE)
    if target_context is not None and target_context != evidence.context:
        return Assessment(scope, "unsupported", "Context changed; equality in one context is not a transferable guarantee.")
    transport = verify_transport_certificate(certificate)
    # Complete algebraic graph/constraint preservation from the existing certificate.
    induced_atom_mapping(transport, source, target, permutation)
    left, right = (_site_value(transport.problem, evidence.context, c) for c in (source, target))
    equal = left == right
    if permutation in evidence.group.elements:
        if not equal:
            raise ValueError("Verified observable subgroup invariant violated.")
        return Assessment(scope, "equivalent", "Exact selected-observable preservation for the full admitted domain, not molecular behavior.", True, True)
    return Assessment(scope, "not_equivalent" if not equal else "unsupported",
                      "Symmetry is broken by this context." if not equal else "Accidental equality for one input is not a universal preservation proof.", False, equal)


@dataclass(frozen=True)
class GeometryObservableContext:
    observable: str  # squared-distances / oriented-volume / fixed-probe-distance
    unit: LengthUnit
    frame_ref: str
    environment_ref: str
    atoms: tuple[int, ...] = ()
    probe: tuple[Fraction, Fraction, Fraction] | None = None
    version: str = OBSERVABLE_VERSION

    def __post_init__(self):
        if (self.version != OBSERVABLE_VERSION or self.observable not in (
                "squared-distances", "oriented-volume", "fixed-probe-distance") or type(self.unit) is not LengthUnit):
            raise ValueError("Unsupported exact geometric observable/unit/version.")
        if any(type(s) is not str or not s.strip() for s in (self.frame_ref, self.environment_ref)):
            raise ValueError("Explicit coordinate frame and mathematical environment required.")
        if (type(self.atoms) is not tuple or any(type(i) is not int or i < 0 for i in self.atoms)
                or len(set(self.atoms)) != len(self.atoms)):
            raise ValueError("Distinct nonnegative labeled atom indices required.")
        if self.observable == "squared-distances":
            if self.atoms or self.probe is not None:
                raise ValueError("Pair table uses all atom labels and no external probe.")
        elif self.observable == "oriented-volume":
            if len(self.atoms) != 4 or self.probe is not None:
                raise ValueError("Four ordered atom identities required for oriented volume.")
        elif len(self.atoms) != 1 or type(self.probe) is not tuple or len(self.probe) != 3 or any(type(v) is not Fraction for v in self.probe):
            raise ValueError("One atom and a three-coordinate exact rational fixed probe required.")


def affine_chain(record):
    """Exact intended affine map; call only AFTER independent rigid replay."""
    matrix = tuple(tuple(Fraction(int(i == j)) for j in range(3)) for i in range(3))
    offset = (Fraction(0),)*3
    for step in record.to_dict()["steps"]:
        op = step["operation"]
        if op["kind"] == "translation":
            offset = tuple(offset[i]+Fraction(op["offset"][i]) for i in range(3))
        else:
            r = tuple(tuple(Fraction(*x) for x in row) for row in op["matrix"])
            matrix = tuple(tuple(sum(r[i][k]*matrix[k][j] for k in range(3)) for j in range(3)) for i in range(3))
            offset = tuple(sum(r[i][k]*offset[k] for k in range(3)) for i in range(3))
    return matrix, offset


def _geometry_value(state, context):
    if context.atoms and max(context.atoms) >= len(state.coordinates):
        raise ValueError("Observable atom index outside this state.")
    if context.observable == "squared-distances":
        return squared_distances(state.coordinates)
    if context.observable == "oriented-volume":
        return oriented_volume6(tuple(state.coordinates[i] for i in context.atoms))
    p = state.coordinates[context.atoms[0]]
    return sum(((Fraction(p[i])-context.probe[i])**2 for i in range(3)), Fraction(0))


def rigid_observable_assessment(record, source_context, target_context=None):
    definitions()
    if type(source_context) is not GeometryObservableContext or source_context.version != OBSERVABLE_VERSION:
        raise ValueError("A typed, exact observable context is required.")
    target_context = source_context if target_context is None else target_context
    if target_context != source_context:
        return Assessment(EquivalenceScope.GEOMETRIC, "unsupported", "Observable/frame/environment context changed.")
    proof = rigid.verify_chain(record)
    if (source_context.unit is not proof.source.unit or source_context.frame_ref != proof.source.provenance.frame_id
            or source_context.frame_ref != proof.target.provenance.frame_id):
        return Assessment(EquivalenceScope.GEOMETRIC, "unsupported", "Coordinate units/frame do not match the explicitly bound context.")
    known_environment = proof.source.constitution.environment_ref
    if known_environment is not None and known_environment != source_context.environment_ref:
        return Assessment(EquivalenceScope.GEOMETRIC, "unsupported", "Known molecular-state context does not match the requested mathematical environment.")
    left, right = (_geometry_value(state, source_context) for state in (proof.source, proof.target))
    equal = left == right
    contract = True
    if source_context.observable == "fixed-probe-distance":
        matrix, offset = affine_chain(record)
        moved_probe = tuple(sum(matrix[i][j]*source_context.probe[j] for j in range(3))+offset[i] for i in range(3))
        contract = moved_probe == source_context.probe
    if not contract:
        return Assessment(EquivalenceScope.GEOMETRIC, "not_equivalent" if not equal else "unsupported",
                          "An active rigid motion need not preserve distances to a fixed external probe.", False, equal)
    if not equal:
        return Assessment(EquivalenceScope.GEOMETRIC, "not_equivalent", "Ideal invariant holds, but binary64 execution violates exact observable equality.", True, False)
    if not proof.final_coordinates_exact:
        return Assessment(EquivalenceScope.GEOMETRIC, "unsupported", "Measured equality alone does not meet the current exact-realization preservation obligation.", True, True)
    return Assessment(EquivalenceScope.GEOMETRIC, "equivalent", "Exact actual-coordinate realization and observable equality; no floating routine/behavioral guarantee.", True, True)


def classification_counts(cases):
    """False rejection is an answered negative on a positive reference, NOT abstention."""
    counts = dict(true_equivalence=0, true_distinction=0, false_equivalence=0, false_rejection=0,
                  reference_positive=0, reference_negative=0, unsupported_positive=0, unsupported_negative=0,
                  unknown_reference=0, unsupported_unknown=0, unscored_claims=0)
    seen = set()
    for case in cases:
        if (type(case) is not dict or set(case) != {"id", "reference_equal", "decision"}
                or type(case["id"]) is not str or not case["id"] or case["id"] in seen
                or case["decision"] not in ("equivalent", "not_equivalent", "unsupported")
                or case["reference_equal"] is not None and type(case["reference_equal"]) is not bool):
            raise ValueError("Unique cases, explicit reference truth/unknown, and supported decisions required.")
        seen.add(case["id"])
        expected, decision = case["reference_equal"], case["decision"]
        if expected is None:
            counts["unknown_reference"] += 1
            counts["unsupported_unknown"] += decision == "unsupported"
            counts["unscored_claims"] += decision != "unsupported"
            continue
        counts["reference_positive" if expected else "reference_negative"] += 1
        if decision == "unsupported":
            counts["unsupported_positive" if expected else "unsupported_negative"] += 1
        elif decision == "equivalent":
            counts["true_equivalence" if expected else "false_equivalence"] += 1
        else:
            counts["false_rejection" if expected else "true_distinction"] += 1
    known = counts["reference_positive"]+counts["reference_negative"]
    answered = known-counts["unsupported_positive"]-counts["unsupported_negative"]
    return dict(**counts, answered_known=answered, known_cases=known,
                known_reference_coverage=answered/known if known else None)


_LOADED_SHA = definitions()["checker_sha256"]
