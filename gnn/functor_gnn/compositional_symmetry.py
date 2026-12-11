"""Not a Contribution under Apache-2.0; proprietary to this session.

Experimental compositional STRUCTURAL audit, not numerical/chemical authority.
Restricted terminal local gadgets and deterministic H caps have the role lift
(kind,site,local) -> (kind,g(site),local). The local tables checked below make
that lift label/edge preserving for ALL admitted colorings. Pointwise role
composition makes every site relation hold on constructed graphs as well.

Existing representative replay and exact fallback remain mandatory. Only the
per-member graph reconstruction of symmetry_evidence.verify_symmetry_record is
replaced, opt-in, by the explicitly checked transport contract. No callers in
inference, result stores or eight-forward certification are modified.
"""

from collections import deque
from dataclasses import dataclass
import hashlib
from math import factorial, prod
from pathlib import Path

from .finite_group import FiniteGroup, Permutation, colorings, burnside, polya_inventory
from .chemical_symmetry import (ConstructionProblem, SiteConfiguration, ORIENTED,
                               ideal_tetrahedral_rotation, plan_orbits, deduplicate)
from .chemical_derivation import DerivationRecord, verify_derivation, check_labeled_witness, _parse, _keys
from .molecular_state import MolecularState
from .molecular_geometry import canonical_json
from . import symmetry_evidence as legacy

CERTIFICATE_VERSION = "local-gadget-generator-transport-v1"
SCHEME_VERSION = "free-terminal-gadgets-deterministic-cap-v1"
GROUP_PROOF_VERSION = "finite-generator-transition-proof-v1"
AUDIT_VERSION = "bound-compositional-symmetry-audit-v1"
_SEAL = object()
_LOADED_SHA = None


def definitions():
    source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if _LOADED_SHA is not None and source != _LOADED_SHA:
        raise ValueError("Compositional checker changed since import; restart and recertify.")
    return dict(certificate=CERTIFICATE_VERSION, scheme=SCHEME_VERSION, group_proof=GROUP_PROOF_VERSION,
                audit=AUDIT_VERSION, checker_sha256=source, legacy=legacy.definitions())


def _compose(left, right):
    """Apply left then right, independently of Permutation.then."""
    return tuple(right[i] for i in left)


def _closure(n, generators):
    words, queue = {tuple(range(n)): ()}, deque([tuple(range(n))])
    while queue:
        current = queue.popleft()
        for j, p in enumerate(generators):
            new = _compose(current, p)
            if new not in words:
                if len(words) >= 256:
                    raise ValueError("Generated group exceeds the explicit budget.")
                words[new] = words[current]+(j,)
                queue.append(new)
    return words


def make_group_proof(group):
    """Producer: concrete Cayley transition relations, NOT an abstract presentation."""
    if type(group) is not FiniteGroup:
        raise ValueError("Checked bounded permutation group required.")
    elements = [p.images for p in group.elements]
    gens = []
    reached = _closure(group.degree, gens)
    for p in elements:
        if p not in reached:
            gens.append(p)
            reached = _closure(group.degree, gens)
    index = {p: i for i, p in enumerate(elements)}
    return dict(version=GROUP_PROOF_VERSION, generators=[list(p) for p in gens],
                words=[list(reached[p]) for p in elements],
                transitions=[[index[_compose(p, g)] for g in gens] for p in elements],
                inverses=[index[Permutation(g).inverse().images] for g in gens])


def check_group_proof(group, proof):
    """Independently check reachability, transitions, inverses and all relations.

    For each g,s, transition h checks g*s=h, i.e. w_g s w_h^-1=e.
    Every listed element has a checked generator word from identity. Closure
    under generators therefore implies closure under every listed element;
    distinct concrete bijections prevent an unfaithful/quotient order claim.
    Legacy FiniteGroup validation is retained as an ADDITIONAL safety check.
    """
    if type(group) is not FiniteGroup:
        raise ValueError("Checked finite group required.")
    _keys(proof, ("version", "generators", "words", "transitions", "inverses"))
    if proof["version"] != GROUP_PROOF_VERSION:
        raise ValueError("Unsupported generator proof version.")
    members = tuple(p.images for p in group.elements)
    for field in ("generators", "words", "transitions", "inverses"):
        if type(proof[field]) is not list:
            raise ValueError("Generator proof requires explicit bounded arrays.")
    if len(proof["generators"]) > 8 or any(type(g) is not list for g in proof["generators"]):
        raise ValueError("At most eight concrete generators are supported.")
    gens = tuple(Permutation(tuple(g)).images for g in proof["generators"])
    if len(set(gens)) != len(gens) or any(g not in members for g in gens):
        raise ValueError("Generators are duplicated or outside the declared group.")
    if (len(proof["words"]) != len(members) or len(proof["transitions"]) != len(members)
            or len(proof["inverses"]) != len(gens)):
        raise ValueError("Incomplete generator transition proof.")
    identity = tuple(range(group.degree))
    identity_index = members.index(identity)
    for i, (member, word, row) in enumerate(zip(members, proof["words"], proof["transitions"])):
        if (type(word) is not list or len(word) > 256 or any(type(j) is not int or not 0 <= j < len(gens) for j in word)
                or type(row) is not list or len(row) != len(gens)
                or any(type(j) is not int or not 0 <= j < len(members) for j in row)):
            raise ValueError("Malformed generator words or relations.")
        evaluated, endpoint = identity, identity_index
        for j in word:
            evaluated = tuple(gens[j][evaluated[k]] for k in range(group.degree))
            endpoint = proof["transitions"][endpoint][j]
            if type(endpoint) is not int or not 0 <= endpoint < len(members):
                raise ValueError("Malformed generator transition endpoint.")
        if evaluated != member or endpoint != i:
            raise ValueError("Normal-form word does not establish generated-group reachability.")
        for j, generator in enumerate(gens):
            wanted = tuple(generator[member[k]] for k in range(group.degree))
            if members[row[j]] != wanted:
                raise ValueError("Generator transition relation is false.")
    for g, index in zip(gens, proof["inverses"]):
        if type(index) is not int or not 0 <= index < len(members):
            raise ValueError("Invalid generator inverse index.")
        if any(members[index][g[i]] != i for i in range(group.degree)):
            raise ValueError("Generator inverse relation failed.")
    return tuple(Permutation(g) for g in gens)


def _producer_cases(problem):
    result = []
    n = len(problem.action.sites)
    for i in range(n):
        cases = []
        for color in problem.action.palette:
            if problem.production == "chon-path-hydroxyl-v1":
                degree = 1 if i in (0, n-1) else 2
                cases.append(dict(core=["C", 0, False], core_h=4-degree-int(color == "OH"),
                                  decoration=["O", 0, False] if color == "OH" else None,
                                  decoration_h=int(color == "OH"), bond="single"))
            elif problem.production == "benzene-halogen-v1":
                cases.append(dict(core=["C", 0, True], core_h=0, decoration=[color, 0, False], decoration_h=0, bond="single"))
            else:
                cases.append(dict(core=[color, 0, False], core_h=0, decoration=None, decoration_h=0, bond="single"))
        result.append(cases)
    return dict(version=SCHEME_VERSION, lift="kind-site-local-index", independent_sites=True, cases=result)


def check_local_transport(problem, scheme, generators):
    """Finite local proof obligations imply transport for the entire family.

    No whole coloring or constructed member is instantiated here. Every
    site/color case is checked; generator images must have identical cases.
    Inter-site edges are ONLY the independently validated scaffold edges.
    In CHON the degree/valence equation checks the cap multiplicity, disjoint
    terminal O gadgets and their single H. No shared gadgets, cross-edges,
    nonuniform valences, stereochemical input, or general joins are admitted.
    """
    _keys(scheme, ("version", "lift", "independent_sites", "cases"))
    if (scheme["version"] != SCHEME_VERSION or scheme["lift"] != "kind-site-local-index"
            or scheme["independent_sites"] is not True):
        raise ValueError("Unsupported composition/role transport rule.")
    n = len(problem.action.sites)
    table = scheme["cases"]
    if type(table) is not list or len(table) != n:
        raise ValueError("Incomplete local production proof.")
    incidence = [0]*len(problem.action.scaffold.atoms)
    for bond in problem.action.scaffold.bonds:
        incidence[bond.source] += 1
        incidence[bond.target] += 1
    for i, cases in enumerate(table):
        if type(cases) is not list or len(cases) != len(problem.action.palette):
            raise ValueError("Incomplete site/color case coverage.")
        for color, case in zip(problem.action.palette, cases):
            _keys(case, ("core", "core_h", "decoration", "decoration_h", "bond"))
            # Intentionally separate derivation from the producer helper above.
            if problem.production == "chon-path-hydroxyl-v1":
                capacity = 4-incidence[problem.action.sites[i]]
                oxygen = color == "OH"
                expected = dict(core=["C", 0, False], core_h=capacity-(1 if oxygen else 0),
                                decoration=(["O", 0, False] if oxygen else None), decoration_h=(1 if oxygen else 0), bond="single")
                if capacity < 1 or expected["core_h"] < 0:
                    raise ValueError("Local neutral valence constraint failed.")
            elif problem.production == "benzene-halogen-v1":
                expected = dict(core=["C", 0, True], core_h=0, decoration=[color, 0, False], decoration_h=0, bond="single")
            elif problem.production == "tetrahedral-halides-v1":
                expected = dict(core=[color, 0, False], core_h=0, decoration=None, decoration_h=0, bond="single")
            else:
                raise ValueError("No reviewed transport theorem for this production.")
            if canonical_json(case) != canonical_json(expected):
                raise ValueError("Local atom/bond labels, valence or capping obligations failed.")
    memberships = problem.action.memberships
    for generator in generators:
        if type(generator) is not Permutation or generator not in problem.action.group.elements:
            raise ValueError("Local transport requires generators from the certified group.")
        mapping = list(range(len(problem.action.scaffold.atoms)))
        for i, j in enumerate(generator.images):
            mapping[problem.action.sites[i]] = problem.action.sites[j]
        if not check_labeled_witness(problem.action.scaffold, problem.action.scaffold, tuple(mapping)):
            raise ValueError("Generator does not preserve scaffold atom/bond labels.")
        for i, j in enumerate(generator.images):
            if canonical_json(table[i]) != canonical_json(table[j]) or memberships[i] != memberships[j]:
                raise ValueError("Generator violates local construction or taxonomy transport.")
        if problem.action.mode == ORIENTED:
            ideal_tetrahedral_rotation(generator)  # Proper only, on the declared ideal geometry.
    return True


def _partition(problem, generators):
    """Independent generator BFS, not producer orbit/canonicalization functions."""
    domain = tuple(SiteConfiguration(c) for c in colorings(problem.action.palette, problem.counts))
    for configuration in domain:
        problem.validate(configuration)
    size = factorial(len(problem.action.sites))//prod(factorial(k) for k in problem.counts)
    if len(domain) != size or len(set(domain)) != size:
        raise ValueError("Configuration domain is not the complete distinct fixed-inventory set.")
    unseen, assignment, reps = set(domain), {}, []
    while unseen:
        root = min(unseen, key=lambda c: c.labels)
        reached, todo = {root}, [root]
        while todo:
            current = todo.pop()
            for p in generators:
                moved = [None]*len(current.labels)
                for i, j in enumerate(p.images):
                    moved[j] = current.labels[i]
                image = SiteConfiguration(tuple(moved))
                if image not in reached:
                    if image not in unseen:
                        raise ValueError("Generator action escaped its configuration component.")
                    reached.add(image)
                    todo.append(image)
        unseen.difference_update(reached)
        reps.append(root)
        assignment.update((c, root) for c in reached)
    return domain, tuple(reps), tuple((c, assignment[c]) for c in domain)


@dataclass(frozen=True)
class TransportCertificate:
    payload_json: str

    def __post_init__(self):
        value = _parse(self.payload_json)
        _keys(value, ("version", "definitions", "problem", "group_proof", "scheme", "representatives", "counts"))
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


def build_transport_certificate(problem):
    if type(problem) is not ConstructionProblem:
        raise ValueError("Supported typed construction problem required.")
    current = definitions()
    plan = plan_orbits(problem)
    result = TransportCertificate.from_dict(dict(version=CERTIFICATE_VERSION, definitions=current,
        problem=problem.to_dict(), group_proof=make_group_proof(problem.action.group), scheme=_producer_cases(problem),
        representatives=[list(c.labels) for c in plan.representatives],
        counts=dict(configurations=len(plan.witnesses), orbits=plan.predicted_orbits)))
    if definitions() != current:
        raise ValueError("Definitions changed during certificate construction.")
    return result


@dataclass(frozen=True, init=False)
class VerifiedTransport:
    certificate_digest: str
    definitions_json: str
    problem_json: str
    problem: ConstructionProblem
    representatives: tuple[SiteConfiguration, ...]
    assignments: tuple[tuple[SiteConfiguration, SiteConfiguration], ...]
    local_table_json: str
    generator_count: int
    relation_count: int
    _seal: object
    prediction_reuse_authorized = False
    numerical_replay_reduction_authorized = False
    # This is specifically a theorem about the whitelisted construction family.
    member_reconstruction_shortcut_authorized = True

    def __init__(self, *args, **kwargs):
        raise ValueError("Use independent verify_transport_certificate.")


def _sealed(cls, **values):
    result = object.__new__(cls)
    for key, value in dict(values, _seal=_SEAL).items():
        object.__setattr__(result, key, value)
    return result


def _verify_transport(certificate):
    if type(certificate) is not TransportCertificate:
        raise ValueError("Untrusted transport certificate required.")
    current, value = definitions(), certificate.to_dict()
    if value["version"] != CERTIFICATE_VERSION or canonical_json(value["definitions"]) != canonical_json(current):
        raise ValueError("Stale or forged transport definitions.")
    # Retain the old bounded group/scaffold/ontology validators as extra guards.
    problem = legacy.load_problem(value["problem"])
    generators = check_group_proof(problem.action.group, value["group_proof"])
    check_local_transport(problem, value["scheme"], generators)
    domain, reps, assignments = _partition(problem, generators)
    if (type(value["representatives"]) is not list or any(type(c) is not list for c in value["representatives"])
            or canonical_json(value["representatives"]) != canonical_json([list(c.labels) for c in reps])):
        raise ValueError("Canonical representatives are incorrect, duplicated or incomplete.")
    predicted = polya_inventory(problem.action.group, problem.counts)
    explicit = burnside(problem.action.group, tuple(c.labels for c in domain))
    counts = dict(configurations=len(domain), orbits=len(reps))
    if predicted != explicit or predicted != len(reps) or canonical_json(value["counts"]) != canonical_json(counts):
        raise ValueError("Generator partition, Burnside and Pólya counts disagree.")
    if definitions() != current:
        raise ValueError("Definitions changed during certificate verification.")
    return _sealed(VerifiedTransport, certificate_digest=certificate.digest, definitions_json=canonical_json(current),
                   problem_json=canonical_json(problem.to_dict()), problem=problem, representatives=reps,
                   assignments=assignments, local_table_json=canonical_json(value["scheme"]["cases"]),
                   generator_count=len(generators), relation_count=len(problem.action.group.elements)*len(generators))


def verify_transport_certificate(certificate):
    try:
        return _verify_transport(certificate)
    except (TypeError, KeyError, IndexError, AttributeError, RecursionError, OSError) as exc:
        raise ValueError("Malformed/unavailable transport evidence.") from exc


def inspect_transport(proof, problem):
    """Live immutable proof use, not a fresh independent audit or cache policy."""
    _current_transport(proof)
    if type(problem) is not ConstructionProblem or canonical_json(problem.to_dict()) != proof.problem_json:
        raise ValueError("Transport certificate belongs to a different problem/context.")
    return proof.representatives


def _current_transport(proof):
    if type(proof) is not VerifiedTransport or getattr(proof, "_seal", None) is not _SEAL:
        raise ValueError("Genuine independently verified process-local transport evidence required.")
    if proof.definitions_json != canonical_json(definitions()):
        raise ValueError("Transport evidence invalidated.")


def _roles(proof, configuration):
    """Role numbering independently derived from the checked local-case table."""
    problem = proof.problem
    table = _parse(proof.local_table_json)
    labels = configuration.labels
    if problem.production == "tetrahedral-halides-v1":
        return (("center", -1, 0),)+tuple(("core", i, 0) for i in range(len(labels)))
    roles = [("core", i, 0) for i in range(len(labels))]
    selected = [(i, table[i][problem.action.palette.index(c)]) for i, c in enumerate(labels)]
    roles += [("decoration", i, 0) for i, case in selected if case["decoration"] is not None]
    roles += [("cap-core", i, h) for i, case in selected for h in range(case["core_h"])]
    roles += [("cap-decoration", i, h) for i, case in selected for h in range(case["decoration_h"])]
    return tuple(roles)


def induced_atom_mapping(proof, source, target, permutation):
    """Algebraic role map AFTER verification; no member molecular graph needed."""
    _current_transport(proof)
    return _induced(proof, source, target, permutation)


def _induced(proof, source, target, permutation):
    problem = proof.problem
    problem.validate(source)
    problem.validate(target)
    if (type(permutation) is not Permutation or permutation not in problem.action.group.elements
            or any(source.labels[i] != target.labels[permutation.images[i]] for i in range(len(source.labels)))):
        raise ValueError("Invalid site-action witness.")
    target_index = {r: i for i, r in enumerate(_roles(proof, target))}
    try:
        result = tuple(target_index[(kind, permutation.images[i] if i >= 0 else i, h)] for kind, i, h in _roles(proof, source))
    except KeyError as exc:
        raise ValueError("Role map does not preserve local atom multiplicities.") from exc
    if sorted(result) != list(range(len(target_index))):
        raise ValueError("Role map is not a complete atom bijection.")
    return result


@dataclass(frozen=True, init=False)
class CompositionalAudit:
    record_digest: str
    record_json: str
    transport_digest: str
    definitions_json: str
    configurations: int
    group_orbits: int
    structural_contract_classes: int
    representative_reconstructions: int
    member_reconstructions: int
    algebraic_member_map_checks: int
    fallback_exact_searches: int
    _seal: object
    member_reconstruction_shortcut_authorized = True
    prediction_reuse_authorized = False
    numerical_replay_reduction_authorized = False
    behavioral_equivalence_established = False

    def __init__(self, *args, **kwargs):
        raise ValueError("Use audit_with_transport with independently verified evidence.")


def _audit(record, transport):
    _current_transport(transport)
    if type(record) is not legacy.SymmetryRecord:
        raise ValueError("Explicit immutable legacy symmetry record required.")
    current, value = definitions(), record.to_dict()
    if (value["version"] != legacy.EVIDENCE_VERSION or canonical_json(value["definitions"]) != canonical_json(current["legacy"])
            or canonical_json(value["problem"]) != transport.problem_json):
        raise ValueError("Legacy record is stale or outside the certified transport context.")
    problem = transport.problem
    configs, states = [], []
    for entry in value["representatives"]:
        _keys(entry, ("configuration", "state", "derivation"))
        configuration = legacy._configuration(entry["configuration"])
        state = MolecularState.from_dict(entry["state"])
        # SAME independent representative/derivation checks as the full audit.
        if state != legacy._independent_construction(problem, configuration):
            raise ValueError("Representative fails independent construction replay.")
        if problem.production == "chon-path-hydroxyl-v1":
            if verify_derivation(DerivationRecord.from_dict(entry["derivation"])).state != state:
                raise ValueError("Representative derivation does not match.")
        elif entry["derivation"] is not None:
            raise ValueError("Fixture cannot claim CHON derivation provenance.")
        configs.append(configuration)
        states.append(state)
    if len(set(configs)) != len(configs) or set(configs) != set(transport.representatives):
        raise ValueError("Representative set differs from the certified complete partition.")
    assignment = dict(transport.assignments)
    seen = set()
    for entry in value["coverage"]:
        _keys(entry, ("configuration", "representative", "witness", "atom_mapping"))
        c, index = legacy._configuration(entry["configuration"]), entry["representative"]
        if (c not in assignment or c in seen or type(index) is not int or not 0 <= index < len(states)
                or configs[index] != assignment[c]):
            raise ValueError("Invalid, incomplete or noncanonical orbit coverage.")
        if type(entry["witness"]) is not list:
            raise ValueError("Explicit permutation array required.")
        p = Permutation(tuple(entry["witness"]))
        mapping = _induced(transport, c, configs[index], p)
        if (type(entry["atom_mapping"]) is not list or any(type(i) is not int for i in entry["atom_mapping"])
                or tuple(entry["atom_mapping"]) != mapping):
            raise ValueError("Explicit atom map differs from the certified coherent lift.")
        seen.add(c)
    if seen != set(assignment):
        raise ValueError("Orbit coverage is incomplete.")
    # Incomplete symmetry groups still need exact verification among reps.
    fallback = deduplicate(problem, tuple(configs), tuple(states), indexed=True)
    counts = dict(configurations=len(assignment), group_orbits=len(configs), structural_contract_classes=fallback["classes"])
    if canonical_json(value["counts"]) != canonical_json(counts):
        raise ValueError("Declared counts failed compositional audit.")
    if definitions() != current:
        raise ValueError("Definitions changed during compositional audit.")
    return _sealed(CompositionalAudit, record_digest=record.digest, record_json=record.payload_json,
                   transport_digest=transport.certificate_digest,
                   definitions_json=canonical_json(current), **counts, representative_reconstructions=len(configs),
                   member_reconstructions=0, algebraic_member_map_checks=len(seen), fallback_exact_searches=fallback["exact_searches"])


def audit_with_transport(record, transport):
    try:
        return _audit(record, transport)
    except (TypeError, KeyError, IndexError, AttributeError, RecursionError, OSError) as exc:
        raise ValueError("Malformed/unavailable compositional audit evidence.") from exc


def inspect_audit(proof, record):
    """Reuse a checked immutable audit receipt for IDENTICAL bytes and definitions.

    A process-local seal is not authentication against malicious Python. No
    new/changed evidence is independently verified by this repeated-use check.
    """
    if (type(proof) is not CompositionalAudit or getattr(proof, "_seal", None) is not _SEAL
            or type(record) is not legacy.SymmetryRecord):
        raise ValueError("A genuine audit receipt and immutable record are required.")
    # Full immutable bytes are the authority, not even a matching SHA-256 alone.
    # Identical in-memory strings take the common O(1) identity fast path.
    if proof.definitions_json != canonical_json(definitions()) or proof.record_json != record.payload_json:
        raise ValueError("Audit receipt invalidated or bound to different record bytes.")
    return proof


_LOADED_SHA = definitions()["checker_sha256"]
