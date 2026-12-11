"""Not a Contribution under Apache-2.0; proprietary to this session.

Persisted bounded orbit-pruning evidence, independently replayed and checked.
Verification deliberately reconstructs every member and checks full atom maps;
this offline audit cost is NOT hidden in reported representative-generation cost.
SHA-256 is corruption/content binding, not authentication or prediction authority.
"""

from dataclasses import dataclass
import hashlib
from pathlib import Path

from .finite_group import (GROUP_VERSION, FiniteGroup, Permutation, burnside, polya_inventory)
from .chemical_symmetry import (
    ACTION_VERSION, PRODUCTION_VERSION, SiteAction, SiteConfiguration, ConstructionProblem,
    plan_orbits, construct_configuration, grammar_term, lift_witness, deduplicate, construction_mapping,
)
from .molecular_state import MolecularState, AtomState, BondState
from .chemical_grammar import OpenFragment, Operation, verify_variant
from .chemical_derivation import (DerivationRecord, create_derivation, verify_derivation,
                                 _trusted_definitions, _ontology, _parse, _keys)
from .molecular_geometry import canonical_json

EVIDENCE_VERSION = "independent-orbit-construction-evidence-v1"
_SEAL = object()
_LOADED_SHA = None


def definitions():
    digest = hashlib.sha256()
    for name in ("finite_group.py", "chemical_symmetry.py", "symmetry_evidence.py", "chemical_grammar.py",
                 "chemical_taxonomy.py", "chemical_derivation.py", "molecular_state.py", "chemistry.py",
                 "equivalence.py", "equivalence_registry.py", "molecular_geometry.py", "rigid_geometry.py"):
        digest.update(name.encode())
        digest.update(Path(__file__).with_name(name).read_bytes())
    sha = digest.hexdigest()
    if _LOADED_SHA is not None and sha != _LOADED_SHA:
        raise ValueError("Symmetry definitions changed since import; restart and independently recertify.")
    return dict(group=GROUP_VERSION, action=ACTION_VERSION, production=PRODUCTION_VERSION,
                evidence=EVIDENCE_VERSION, source_sha256=sha, derivation=_trusted_definitions())


def load_problem(value):
    _keys(value, ("version", "production", "counts", "action"))
    a = value["action"]
    _keys(a, ("version", "scaffold", "sites", "palette", "elements", "group_version", "mode", "ontology", "membership_seeds"))
    for key in ("sites", "palette", "elements", "membership_seeds"):
        if type(a[key]) is not list:
            raise ValueError("Action arrays must be JSON lists.")
    if len(a["elements"]) > 256 or len(a["sites"]) > 12 or len(a["scaffold"].get("atoms", [])) > 16:
        raise ValueError("Molecular action budget exceeded.")
    if any(type(row) is not list for row in a["elements"]+a["membership_seeds"]):
        raise ValueError("Invalid immutable action arrays.")
    if type(value["counts"]) is not list:
        raise ValueError("Counts array required.")
    group = FiniteGroup(len(a["sites"]), tuple(Permutation(tuple(p)) for p in a["elements"]), a["group_version"])
    action = SiteAction(MolecularState.from_dict(a["scaffold"]), tuple(a["sites"]), tuple(a["palette"]), group,
                        a["mode"], None if a["ontology"] is None else _ontology(a["ontology"]),
                        tuple(tuple(s) for s in a["membership_seeds"]), a["version"])
    return ConstructionProblem(action, tuple(value["counts"]), value["production"], value["version"])


def _configuration(value):
    _keys(value, ("version", "labels"))
    if type(value["labels"]) is not list:
        raise ValueError("Configuration labels array required.")
    return SiteConfiguration(tuple(value["labels"]), value["version"])


def _encoded(c):
    return dict(version=c.version, labels=list(c.labels))


@dataclass(frozen=True)
class SymmetryRecord:
    payload_json: str

    def __post_init__(self):
        value = _parse(self.payload_json)  # Existing bounded, duplicate-rejecting JSON primitive.
        _keys(value, ("version", "definitions", "problem", "representatives", "coverage", "counts"))
        if (type(value["representatives"]) is not list or not 1 <= len(value["representatives"]) <= 4096
                or type(value["coverage"]) is not list or not 1 <= len(value["coverage"]) <= 4096):
            raise ValueError("Bounded representative and coverage arrays required.")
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
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        DerivationRecord(self.payload_json).save(path)

    @classmethod
    def load(cls, path):
        return cls(DerivationRecord.load(path).payload_json)


def create_symmetry_record(problem):
    current = definitions()
    plan = plan_orbits(problem)
    representatives, states = [], []
    indices = {c: i for i, c in enumerate(plan.representatives)}
    for c in plan.representatives:
        state = construct_configuration(problem, c)
        derivation = create_derivation(grammar_term(problem, c)) if problem.production == "chon-path-hydroxyl-v1" else None
        states.append(state)
        representatives.append(dict(configuration=_encoded(c), state=state.to_dict(),
                                    derivation=None if derivation is None else derivation.to_dict()))
    fallback = deduplicate(problem, plan.representatives, tuple(states), indexed=True)
    value = dict(version=EVIDENCE_VERSION, definitions=current, problem=problem.to_dict(),
                 representatives=representatives,
                 coverage=[dict(configuration=_encoded(c), representative=indices[r], witness=list(p.images),
                                atom_mapping=list(construction_mapping(problem, c, r, p)))
                           for c, r, p in plan.witnesses],
                 counts=dict(configurations=len(plan.witnesses), group_orbits=plan.predicted_orbits,
                             structural_contract_classes=fallback["classes"]))
    if definitions() != current:
        raise ValueError("Definitions changed during evidence construction.")
    return SymmetryRecord.from_dict(value)


def _independent_construction(problem, configuration):
    """Small separate checker kernel: no producer or PureVariant.apply calls.

    CHON: path C skeleton, one terminal O at each OH site, independently
    saturate valence; existing independent cap obligations are also checked.
    Other fixtures: literal uniformly aromatic C6 ring or central C star.
    """
    problem.validate(configuration)
    labels, rule = configuration.labels, problem.production
    n = len(labels)
    if rule == "tetrahedral-halides-v1":
        return MolecularState((AtomState("C"),)+tuple(AtomState(c) for c in labels),
                              tuple(BondState(0, i, "single") for i in range(1, 5)))
    if rule == "benzene-halogen-v1":
        atoms = (AtomState("C", aromatic=True),)*6+tuple(AtomState(c) for c in labels)
        bonds = tuple(BondState(i, (i+1) % 6, "aromatic") for i in range(6))
        return MolecularState(atoms, bonds+tuple(BondState(i, i+6, "single") for i in range(6)))
    selected = [i for i, color in enumerate(labels) if color == "OH"]
    heavy = (AtomState("C"),)*n+(AtomState("O"),)*len(selected)
    edges = tuple(BondState(i, i+1, "single") for i in range(n-1))
    edges += tuple(BondState(site, n+j, "single") for j, site in enumerate(selected))
    fragment = OpenFragment(heavy, edges)
    degrees = [0]*len(heavy)
    for b in edges:
        degrees[b.source] += 1
        degrees[b.target] += 1
    atoms, bonds = list(heavy), list(edges)
    for i, atom in enumerate(heavy):
        for _ in range((4 if atom.symbol == "C" else 2)-degrees[i]):
            bonds.append(BondState(i, len(atoms), "single"))
            atoms.append(AtomState("H"))
    result = MolecularState(tuple(atoms), tuple(bonds))
    verify_variant(Operation.CAP, (fragment,), None, result)
    return result


@dataclass(frozen=True, init=False)
class VerifiedSymmetry:
    record_digest: str
    definitions_json: str
    configurations: int
    group_orbits: int
    structural_contract_classes: int
    explicit_graph_witness_checks: int
    fallback_exact_searches: int
    mode: str
    _seal: object
    prediction_reuse_authorized = False
    numerical_replay_reduction_authorized = False
    behavioral_equivalence_established = False

    def __init__(self, *args, **kwargs):
        raise ValueError("Use independent verify_symmetry_record, not self-declared evidence.")


def _verify(record):
    if type(record) is not SymmetryRecord:
        raise ValueError("Untrusted typed symmetry record required.")
    value, current = record.to_dict(), definitions()
    if value["version"] != EVIDENCE_VERSION or canonical_json(value["definitions"]) != canonical_json(current):
        raise ValueError("Stale or forged mathematical definitions.")
    problem = load_problem(value["problem"])
    domain = problem.configurations()
    domain_set = set(domain)
    configs, states = [], []
    for entry in value["representatives"]:
        _keys(entry, ("configuration", "state", "derivation"))
        c = _configuration(entry["configuration"])
        state = MolecularState.from_dict(entry["state"])
        expected = _independent_construction(problem, c)
        if state != expected:
            raise ValueError("Representative differs from independent production replay.")
        if problem.production == "chon-path-hydroxyl-v1":
            derivation = DerivationRecord.from_dict(entry["derivation"])
            if verify_derivation(derivation).state != state:
                raise ValueError("Representative grammar derivation does not match the construction.")
        elif entry["derivation"] is not None:
            raise ValueError("Fixture production cannot claim an unsupported CHON grammar derivation.")
        configs.append(c)
        states.append(state)
    if len(set(configs)) != len(configs):
        raise ValueError("Duplicate orbit representatives.")
    seen, referenced = set(), set()
    for entry in value["coverage"]:
        _keys(entry, ("configuration", "representative", "witness", "atom_mapping"))
        c = _configuration(entry["configuration"])
        index = entry["representative"]
        if c not in domain_set or c in seen or type(index) is not int or not 0 <= index < len(states):
            raise ValueError("Incomplete, duplicated or invalid orbit coverage.")
        if type(entry["witness"]) is not list:
            raise ValueError("Explicit permutation witness array required.")
        p = Permutation(tuple(entry["witness"]))
        # Independent canonicality calculation; does not invoke act/plan/producer.
        images = []
        for member in problem.action.group.elements:
            moved = [None]*len(c.labels)
            for old, new in enumerate(member.images):
                moved[new] = c.labels[old]
            images.append(tuple(moved))
        if configs[index].labels != min(images):
            raise ValueError("Representative is not canonical for the declared action.")
        source = _independent_construction(problem, c)
        mapping = lift_witness(problem, c, configs[index], p, source, states[index])
        if (type(entry["atom_mapping"]) is not list or any(type(i) is not int for i in entry["atom_mapping"])
                or tuple(entry["atom_mapping"]) != mapping):
            raise ValueError("Explicit atom witness differs from the checked construction lift.")
        seen.add(c)
        referenced.add(index)
    predicted = polya_inventory(problem.action.group, problem.counts)
    fixed_count = burnside(problem.action.group, tuple(c.labels for c in domain))
    if seen != domain_set or len(referenced) != len(states) or len(states) != predicted or predicted != fixed_count:
        raise ValueError("Coverage, explicit witnesses, Burnside and Pólya do not agree.")
    fallback = deduplicate(problem, tuple(configs), tuple(states), indexed=True)
    counts = dict(configurations=len(domain), group_orbits=predicted, structural_contract_classes=fallback["classes"])
    if canonical_json(value["counts"]) != canonical_json(counts):
        raise ValueError("Declared enumeration counts failed independent checking.")
    if definitions() != current:
        raise ValueError("Definitions changed during independent verification.")
    result = object.__new__(VerifiedSymmetry)
    for key, item in dict(record_digest=record.digest, definitions_json=canonical_json(current),
                          **counts, explicit_graph_witness_checks=len(domain),
                          fallback_exact_searches=fallback["exact_searches"], mode=problem.action.mode, _seal=_SEAL).items():
        object.__setattr__(result, key, item)
    return result


def verify_symmetry_record(record):
    try:
        return _verify(record)
    except (TypeError, KeyError, IndexError, AttributeError, RecursionError, OSError) as exc:
        raise ValueError("Malformed or unavailable symmetry evidence.") from exc


def load_verified_symmetry(path):
    return verify_symmetry_record(SymmetryRecord.load(path))


_LOADED_SHA = definitions()["source_sha256"]
