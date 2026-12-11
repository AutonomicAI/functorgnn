"""Not a Contribution under Apache-2.0; proprietary to this session.

Typed, bounded site actions and experimental pre-construction orbit pruning.
Abstract permutations != graph automorphisms != physical rotations. No action
here authorizes predictions or infers behavioral/stereochemical chemistry.
The oriented tetrahedron is a separate ideal local contract, NOT schema-1 CIP.
"""

from dataclasses import asdict, dataclass
from fractions import Fraction

import torch

from .finite_group import (Permutation, FiniteGroup, colorings, representative_witness,
                           check_witness, polya_inventory)
from .molecular_state import AtomState, BondState, MolecularState
from .chemical_grammar import AtomTerm, JoinTerm, JoinPorts, MoleculeTerm, construct
from .chemical_taxonomy import ChemicalOntology
from .chemical_derivation import check_labeled_witness
from .equivalence import find_labeled_graph_isomorphism
from .equivalence_registry import candidate_fingerprint
from .molecular_geometry import canonical_json, content_digest
from .rigid_geometry import ProperRotation

ACTION_VERSION = "typed-molecular-site-actions-v1"
PRODUCTION_VERSION = "restricted-symmetry-constructions-v1"
ORIENTED = "ideal-oriented-tetrahedron-v1"
CONSTITUTION = "constitution-only-v1"


def _context(state):
    return {k: v for k, v in state.to_dict().items() if k not in ("atoms", "bonds")}


def _full_map(scaffold, sites, p):
    mapping = list(range(len(scaffold.atoms)))
    for old, new in enumerate(p.images):
        mapping[sites[old]] = sites[new]
    return tuple(mapping)


@dataclass(frozen=True)
class SiteConfiguration:
    labels: tuple[str, ...]
    version: str = "molecular-site-coloring-v1"

    def __post_init__(self):
        if (self.version != "molecular-site-coloring-v1" or type(self.labels) is not tuple
                or not 1 <= len(self.labels) <= 12
                or any(type(s) is not str or not s or len(s) > 128 for s in self.labels)):
            raise ValueError("Unsupported typed site coloring.")


@dataclass(frozen=True)
class SiteAction:
    scaffold: MolecularState
    sites: tuple[int, ...]
    palette: tuple[str, ...]
    group: FiniteGroup
    mode: str = CONSTITUTION
    ontology: ChemicalOntology | None = None
    membership_seeds: tuple[tuple[str, ...], ...] = ()
    version: str = ACTION_VERSION

    def __post_init__(self):
        if (self.version != ACTION_VERSION or type(self.scaffold) is not MolecularState
                or type(self.group) is not FiniteGroup or self.mode not in (CONSTITUTION, ORIENTED)):
            raise ValueError("Supported version, schema-1 scaffold and checked abstract group required.")
        if (type(self.sites) is not tuple or len(self.sites) != self.group.degree
                or any(type(i) is not int or not 0 <= i < len(self.scaffold.atoms) for i in self.sites)
                or len(set(self.sites)) != len(self.sites)):
            raise ValueError("Distinct atom-index sites aligned with the action degree required.")
        if (type(self.palette) is not tuple or not 1 <= len(self.palette) <= 8
                or any(type(s) is not str or not s or len(s) > 128 for s in self.palette)
                or len(set(self.palette)) != len(self.palette)):
            raise ValueError("An explicit finite decoration palette is required.")
        if self.ontology is None:
            if self.membership_seeds != ():
                raise ValueError("Membership assertions require an explicit ontology.")
        elif (type(self.ontology) is not ChemicalOntology or type(self.membership_seeds) is not tuple
              or len(self.membership_seeds) != len(self.sites)):
            raise ValueError("Validated ontology and one immutable membership seed tuple per site required.")
        memberships = self.memberships
        if self.mode == ORIENTED and (self.scaffold != _tetra_scaffold() or self.sites != (1, 2, 3, 4)):
            raise ValueError("Oriented contract is limited to the declared central tetrahedral scaffold.")
        for p in self.group.elements:
            # This checks all supported atom and bond attributes, not just topology.
            if not check_labeled_witness(self.scaffold, self.scaffold, _full_map(self.scaffold, self.sites, p)):
                raise ValueError("Abstract permutation is not an attribute-preserving scaffold automorphism.")
            if any(memberships[i] != memberships[p.images[i]] for i in range(len(self.sites))):
                raise ValueError("Action violates declared taxonomy memberships.")
            if self.mode == ORIENTED:
                if self.group.degree != 4 or p.parity:
                    raise ValueError("Oriented tetrahedral contract permits only even four-site permutations.")
                ideal_tetrahedral_rotation(p)  # Separate exact ideal spatial realization.

    @property
    def memberships(self):
        if self.ontology is None:
            return ((),)*len(self.sites)
        return tuple(tuple(sorted(self.ontology.memberships(seeds))) for seeds in self.membership_seeds)

    def validate(self, configuration):
        if (type(configuration) is not SiteConfiguration or len(configuration.labels) != len(self.sites)
                or any(c not in self.palette for c in configuration.labels)):
            raise ValueError("Configuration is outside the typed molecular action domain.")

    def act(self, configuration, permutation):
        self.validate(configuration)
        if type(permutation) is not Permutation or permutation not in self.group.elements:
            raise ValueError("Permutation not in this molecular action.")
        return SiteConfiguration(permutation.act(configuration.labels))

    def to_dict(self):
        return dict(version=self.version, scaffold=self.scaffold.to_dict(), sites=list(self.sites),
                    palette=list(self.palette), elements=[list(p.images) for p in self.group.elements],
                    group_version=self.group.version, mode=self.mode,
                    ontology=None if self.ontology is None else asdict(self.ontology),
                    membership_seeds=[list(s) for s in self.membership_seeds])

    @property
    def digest(self):
        return content_digest(self.to_dict())


def check_site_witness(action, source, target, witness):
    if type(action) is not SiteAction:
        raise ValueError("Typed molecular action required.")
    action.validate(source)
    action.validate(target)
    check_witness(action.group, source.labels, target.labels, witness)
    if not check_labeled_witness(action.scaffold, action.scaffold, _full_map(action.scaffold, action.sites, witness)):
        raise ValueError("Witness fails the full scaffold graph contract.")
    return True


def restrict_taxonomy(action, ontology, membership_seeds):
    """Intersect symmetry with independently validated, overlapping DAG labels."""
    if type(action) is not SiteAction or type(ontology) is not ChemicalOntology:
        raise ValueError("Typed action and validated ontology required.")
    if type(membership_seeds) is not tuple or len(membership_seeds) != len(action.sites):
        raise ValueError("One immutable membership tuple per site required.")
    closures = tuple(ontology.memberships(s) for s in membership_seeds)
    members = tuple(p for p in action.group.elements if all(closures[i] == closures[p.images[i]] for i in range(len(closures))))
    return SiteAction(action.scaffold, action.sites, action.palette, FiniteGroup(len(action.sites), members),
                      action.mode, ontology, membership_seeds)


def ideal_tetrahedral_rotation(p):
    """Even vertex permutations of THIS ideal regular tetrahedron give SO(3).

    v_i dot v_j = 4 delta_ij - 1, sum_i v_i=0; R=1/4 sum_i v_p(i) v_i^T.
    Independently checks R v_i=v_p(i), orthogonality and det=+1. No statement
    about actual conformations, ligand motion or physically accessible paths.
    """
    if type(p) is not Permutation or len(p.images) != 4 or p.parity:
        raise ValueError("Only even tetrahedral vertex permutations have a proper ideal rotation.")
    vertices = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
    matrix = tuple(tuple(Fraction(sum(vertices[p.images[i]][a]*vertices[i][b] for i in range(4)), 4)
                         for b in range(3)) for a in range(3))
    rotation = ProperRotation(matrix)
    for i, vertex in enumerate(vertices):
        if tuple(sum(row[j]*vertex[j] for j in range(3)) for row in matrix) != vertices[p.images[i]]:
            raise ValueError("Ideal spatial realization failed.")
    return rotation


@dataclass(frozen=True)
class ConstructionProblem:
    action: SiteAction
    counts: tuple[int, ...]
    production: str
    version: str = PRODUCTION_VERSION

    def __post_init__(self):
        if type(self.action) is not SiteAction or self.version != PRODUCTION_VERSION:
            raise ValueError("A typed current construction action is required.")
        polya_inventory(self.action.group, self.counts)  # Validate inventory without explicit enumeration.
        if len(self.counts) != len(self.action.palette):
            raise ValueError("Palette and inventory lengths differ.")
        n = len(self.action.sites)
        if self.production == "benzene-halogen-v1":
            expected = _benzene_scaffold()
            valid = n == 6 and self.action.sites == tuple(range(6)) and self.action.palette == ("H", "Cl") and self.action.mode == CONSTITUTION
        elif self.production == "tetrahedral-halides-v1":
            expected = _tetra_scaffold()
            valid = self.action.sites == (1, 2, 3, 4) and self.action.palette == ("H", "F", "Cl", "Br")
        elif self.production == "chon-path-hydroxyl-v1":
            expected = _path_scaffold(n)
            valid = 2 <= n <= 8 and self.action.sites == tuple(range(n)) and self.action.palette == ("H", "OH") and self.action.mode == CONSTITUTION
        else:
            raise ValueError("Unsupported chemical production rule.")
        if not valid or self.action.scaffold != expected:
            raise ValueError("Production does not match the exact supported scaffold, attributes or mode.")

    def configurations(self):
        return tuple(SiteConfiguration(c) for c in colorings(self.action.palette, self.counts))

    def validate(self, c):
        self.action.validate(c)
        if tuple(c.labels.count(color) for color in self.action.palette) != self.counts:
            raise ValueError("Configuration violates production inventory.")

    def to_dict(self):
        return dict(version=self.version, production=self.production, counts=list(self.counts), action=self.action.to_dict())


def _benzene_scaffold():
    return MolecularState((AtomState("C", aromatic=True),)*6, tuple(BondState(i, (i+1) % 6, "aromatic") for i in range(6)))


def _tetra_scaffold():
    return MolecularState((AtomState("C"),)+(AtomState("H"),)*4, tuple(BondState(0, i, "single") for i in range(1, 5)))


def _path_scaffold(n):
    return MolecularState((AtomState("C"),)*n, tuple(BondState(i, i+1, "single") for i in range(n-1)))


def benzene_problem(substitutions=2):
    if type(substitutions) is not int or not 0 <= substitutions <= 6:
        raise ValueError("Benzene substitution count must be an integer in 0..6.")
    group = FiniteGroup.generated(6, (Permutation((1, 2, 3, 4, 5, 0)), Permutation((0, 5, 4, 3, 2, 1))))
    return ConstructionProblem(SiteAction(_benzene_scaffold(), tuple(range(6)), ("H", "Cl"), group),
                               (6-substitutions, substitutions), "benzene-halogen-v1")


def tetrahedral_problem(oriented=True, counts=(1, 1, 1, 1)):
    if type(oriented) is not bool:
        raise ValueError("Explicit orientation mode required.")
    generators = ((Permutation((1, 2, 0, 3)), Permutation((1, 0, 3, 2))) if oriented else
                  (Permutation((1, 2, 3, 0)), Permutation((1, 0, 2, 3))))
    group = FiniteGroup.generated(4, generators)
    action = SiteAction(_tetra_scaffold(), (1, 2, 3, 4), ("H", "F", "Cl", "Br"), group, ORIENTED if oriented else CONSTITUTION)
    return ConstructionProblem(action, counts, "tetrahedral-halides-v1")


def chon_problem(carbons=4, hydroxyls=2):
    if type(carbons) is not int or not 2 <= carbons <= 8 or type(hydroxyls) is not int:
        raise ValueError("Restricted CHON path requires 2..8 carbons and integer substitution count.")
    group = FiniteGroup.generated(carbons, (Permutation(tuple(reversed(range(carbons)))),))
    return ConstructionProblem(SiteAction(_path_scaffold(carbons), tuple(range(carbons)), ("H", "OH"), group),
                               (carbons-hydroxyls, hydroxyls), "chon-path-hydroxyl-v1")


def grammar_term(problem, configuration):
    problem.validate(configuration)
    if problem.production != "chon-path-hydroxyl-v1":
        raise ValueError("Cyclic and halogen examples are not supported CHON-tree grammar terms.")
    n = len(configuration.labels)
    term = AtomTerm("C")
    for i in range(1, n):
        term = JoinTerm(term, AtomTerm("C"), JoinPorts(i-1, 0))
    for site, color in enumerate(configuration.labels):
        if color == "OH":
            term = JoinTerm(term, AtomTerm("O"), JoinPorts(site, 0))
    return MoleculeTerm(term)


def construct_configuration(problem, configuration):
    """Only orbit representatives need pass through this producer in pruning."""
    problem.validate(configuration)
    if problem.production == "chon-path-hydroxyl-v1":
        return construct(grammar_term(problem, configuration)).state
    if problem.production == "benzene-halogen-v1":
        scaffold = problem.action.scaffold
        return MolecularState(scaffold.atoms+tuple(AtomState(c) for c in configuration.labels),
                              scaffold.bonds+tuple(BondState(i, 6+i, "single") for i in range(6)))
    return MolecularState((AtomState("C"),)+tuple(AtomState(c) for c in configuration.labels), problem.action.scaffold.bonds)


def atom_roles(problem, configuration):
    """Symbolic construction roles; these are checked against actual graph labels.

    ('core', site, 0), ('decoration', site, 0), ('cap-core'/'cap-decoration',
    site, local-H-index). Identical H indices are only a chosen bijection.
    """
    problem.validate(configuration)
    n = len(configuration.labels)
    if problem.production == "tetrahedral-halides-v1":
        return (("center", -1, 0),)+tuple(("core", i, 0) for i in range(4))
    roles = [("core", i, 0) for i in range(n)]
    if problem.production == "benzene-halogen-v1":
        return tuple(roles+[("decoration", i, 0) for i in range(n)])
    selected = [i for i, c in enumerate(configuration.labels) if c == "OH"]
    roles += [("decoration", i, 0) for i in selected]
    for i in range(n):
        degree = 1 if i in (0, n-1) else 2
        roles += [("cap-core", i, j) for j in range(4-degree-int(i in selected))]
    roles += [("cap-decoration", i, 0) for i in selected]
    return tuple(roles)


def construction_mapping(problem, source, target, permutation):
    """Symbolic candidate map; no molecular equivalence authority until checked."""
    check_site_witness(problem.action, source, target, permutation)
    left_roles, right_roles = atom_roles(problem, source), atom_roles(problem, target)
    index = {role: i for i, role in enumerate(right_roles)}
    try:
        mapping = tuple(index[(kind, permutation.images[site] if site >= 0 else site, local)] for kind, site, local in left_roles)
    except KeyError as exc:
        raise ValueError("Construction roles do not lift this permutation.") from exc
    return mapping


def lift_witness(problem, source, target, permutation, source_state, target_state):
    """Check an explicit full atom bijection, not a fingerprint or a search."""
    mapping = construction_mapping(problem, source, target, permutation)
    if (not check_labeled_witness(source_state, target_state, mapping)
            or _context(source_state) != _context(target_state)):
        raise ValueError("Lifted atom/bond/context witness failed exact verification.")
    return mapping


def orientation_sector(problem, configuration):
    """Local A4 parity sector for four distinct labels; NOT R/S or CIP.

    Repeated labels have an odd stabilizer, hence no two-sector split.
    """
    if problem.action.mode != ORIENTED or len(set(configuration.labels)) < 4:
        return 0
    ordered = sorted(configuration.labels)
    return Permutation(tuple(ordered.index(c) for c in configuration.labels)).parity


def search_graph(problem, configuration, state):
    """Discovery-only taxonomy colors; never supplied to the GNN."""
    graph = state.to_graph()
    memberships = problem.action.memberships
    if any(m for m in memberships):
        colors = sorted(set(memberships))
        extra = torch.zeros((len(state.atoms), len(colors)), dtype=graph["x"].dtype)
        roles = atom_roles(problem, configuration)
        for i, (kind, site, _) in enumerate(roles):
            if kind == "core":
                extra[i, colors.index(memberships[site])] = 1
        graph["x"] = torch.cat((graph["x"], extra), dim=1)
    return graph


def deduplicate(problem, configurations, states, *, indexed):
    """Existing exact search is fallback authority; WL only indexes candidates.

    The oriented-tetrahedron sector is an additional exact local constraint;
    schema-1 graph isomorphism ALONE would merge its two distinct sectors.
    """
    if len(configurations) != len(states):
        raise ValueError("Configuration/state lengths differ.")
    graphs = [search_graph(problem, c, s) for c, s in zip(configurations, states)]
    representatives, buckets, assignments = [], {}, []
    searches = checks = 0
    for i, (configuration, state) in enumerate(zip(configurations, states)):
        problem.validate(configuration)
        sector = orientation_sector(problem, configuration)
        key = (sector, candidate_fingerprint(state)) if indexed else None
        candidates = buckets.get(key, []) if indexed else representatives
        match = None
        for j in candidates:
            if sector != orientation_sector(problem, configurations[j]):
                continue
            searches += 1
            mapping = find_labeled_graph_isomorphism(graphs[j], graphs[i])
            if mapping is not None:
                checks += 1
                if not check_labeled_witness(states[j], state, mapping) or _context(states[j]) != _context(state):
                    raise ValueError("Search produced an invalid graph/context witness.")
                match = j
                break
        if match is None:
            match = i
            representatives.append(i)
            if indexed:
                buckets.setdefault(key, []).append(i)
        assignments.append(match)
    return dict(classes=len(representatives), assignments=assignments, representatives=representatives,
                exact_searches=searches, explicit_graph_checks=checks,
                fingerprint_calls=len(states) if indexed else 0,
                live_discovery_graph_tensor_bytes=sum(graph[key].numel()*graph[key].element_size()
                                                      for graph in graphs for key in ("x", "adj", "edge_attr")))


@dataclass(frozen=True)
class OrbitPlan:
    representatives: tuple[SiteConfiguration, ...]
    # Each record maps a source configuration to a canonical orbit representative.
    witnesses: tuple[tuple[SiteConfiguration, SiteConfiguration, Permutation], ...]
    predicted_orbits: int
    prediction_reuse_authorized = False


def plan_orbits(problem):
    """Enumerate cheap site strings, NOT all molecular graphs.

    This is lexicographic orbit filtering, not a Pólya generation algorithm or
    canonical augmentation. Counting alone does not produce representatives.
    """
    configurations = problem.configurations()
    witnesses, representatives = [], set()
    for configuration in configurations:
        labels, witness = representative_witness(problem.action.group, configuration.labels)
        representative = SiteConfiguration(labels)
        check_site_witness(problem.action, configuration, representative, witness)
        witnesses.append((configuration, representative, witness))
        representatives.add(labels)
    predicted = polya_inventory(problem.action.group, problem.counts)
    if len(representatives) != predicted:
        raise ValueError("Constructive orbit plan disagrees with the independent cycle-index count.")
    return OrbitPlan(tuple(SiteConfiguration(c) for c in sorted(representatives)), tuple(witnesses), predicted)


def construct_representatives(problem):
    plan = plan_orbits(problem)
    states = tuple(construct_configuration(problem, c) for c in plan.representatives)
    # A verified subgroup may be incomplete. Never assume orbit inequality
    # establishes graph non-isomorphism: exact WL-indexed fallback remains.
    fallback = deduplicate(problem, plan.representatives, states, indexed=True)
    return plan, states, fallback


def ethane_graph_action():
    """One explicit post-Join/Cap composition probe: (S3 x S3) semidirect C2.

    Two carbon atoms can exchange, and each carbon's three explicit H can
    permute independently: 2*(3!)^2=72 graph automorphisms. Construct ethane
    through the existing grammar, then check every resulting atom map. This
    does NOT infer a 72-element physical spatial group, transport arbitrary
    fragment groups automatically, or invert either construction operation.
    """
    term = MoleculeTerm(JoinTerm(AtomTerm("C"), AtomTerm("C"), JoinPorts(0, 0)))
    state = construct(term).state
    # Grammar atom order C,C,H,H,H,H,H,H; first three H attach to C0.
    generators = (Permutation((0, 1, 3, 4, 2, 5, 6, 7)),
                  Permutation((0, 1, 3, 2, 4, 5, 6, 7)),
                  Permutation((1, 0, 5, 6, 7, 2, 3, 4)))
    group = FiniteGroup.generated(8, generators)
    return SiteAction(state, tuple(range(8)), ("unchanged",), group)
