"""Not a Contribution under Apache-2.0; proprietary to this session.

Overlapping, namespaced DAG taxonomies with explicit dependencies/exclusions.
Membership is curated logical metadata, not a chemistry or prediction oracle.
"""

from dataclasses import dataclass


def _identifier(value):
    return type(value) is str and bool(value.strip())


@dataclass(frozen=True)
class Taxon:
    node_id: str
    definition: str
    requires: tuple[str, ...] = ()
    excludes: tuple[str, ...] = ()

    def __post_init__(self):
        if not _identifier(self.node_id) or not _identifier(self.definition):
            raise ValueError("Explicit taxon ID and definition required.")
        for field in ("requires", "excludes"):
            values = getattr(self, field)
            if (type(values) is not tuple or any(not _identifier(v) for v in values)
                    or len(set(values)) != len(values) or self.node_id in values):
                raise ValueError("Invalid taxon dependencies/exclusions.")
            object.__setattr__(self, field, tuple(sorted(values)))


def _acyclic(nodes, edges):
    outgoing, degree = {n: set() for n in nodes}, dict.fromkeys(nodes, 0)
    for parent, child in edges:
        if parent not in nodes or child not in nodes:
            raise ValueError("Edge references an unknown taxon.")
        if child not in outgoing[parent]:
            outgoing[parent].add(child)
            degree[child] += 1
    ready = sorted(n for n in nodes if degree[n] == 0)
    visited = 0
    while ready:
        node = ready.pop()
        visited += 1
        for child in outgoing[node]:
            degree[child] -= 1
            if degree[child] == 0:
                ready.append(child)
    if visited != len(nodes):
        raise ValueError("Taxonomy/dependency cycle detected.")


@dataclass(frozen=True)
class Taxonomy:
    taxonomy_id: str
    nodes: tuple[Taxon, ...]
    edges: tuple[tuple[str, str], ...] = ()  # parent -> child

    def __post_init__(self):
        if not _identifier(self.taxonomy_id) or type(self.nodes) is not tuple or not self.nodes or any(type(n) is not Taxon for n in self.nodes):
            raise ValueError("Named nonempty immutable taxonomy required.")
        names = {n.node_id for n in self.nodes}
        if len(names) != len(self.nodes):
            raise ValueError("Duplicate taxon ID.")
        if (type(self.edges) is not tuple or any(type(e) is not tuple or len(e) != 2
                or any(not _identifier(v) for v in e) for e in self.edges)
                or len(set(self.edges)) != len(self.edges)):
            raise ValueError("Invalid hierarchy edges.")
        _acyclic(names, self.edges)


@dataclass(frozen=True)
class ChemicalOntology:
    taxonomies: tuple[Taxonomy, ...]
    version: str = "1"

    def __post_init__(self):
        if (self.version != "1" or type(self.taxonomies) is not tuple or not self.taxonomies
                or any(type(t) is not Taxonomy for t in self.taxonomies)
                or len({t.taxonomy_id for t in self.taxonomies}) != len(self.taxonomies)):
            raise ValueError("Unsupported ontology version or duplicate/invalid taxonomies.")
        nodes, edges = self._union()
        for node in nodes.values():
            if any(n not in nodes for n in node.requires + node.excludes):
                raise ValueError("Unknown dependency or exclusion.")
            edges.update((required, node.node_id) for required in node.requires)
        # This minimal profile requires the UNION (including dependencies) to be
        # acyclic too; individually acyclic taxonomies alone are not enough.
        _acyclic(nodes, edges)
        for name in nodes:
            self.memberships((name,))

    def _union(self):
        nodes, edges = {}, set()
        for taxonomy in self.taxonomies:
            edges.update(taxonomy.edges)
            for node in taxonomy.nodes:
                if node.node_id in nodes and nodes[node.node_id] != node:
                    raise ValueError("Conflicting shared taxon declarations.")
                nodes[node.node_id] = node
        return nodes, edges

    def memberships(self, seeds):
        """Transitive parent/requirement closure; no closed-world assumptions."""
        if type(seeds) is not tuple or any(not _identifier(s) for s in seeds):
            raise ValueError("Immutable explicit membership seeds required.")
        nodes, edges = self._union()
        if any(s not in nodes for s in seeds):
            raise ValueError("Unknown membership seed.")
        parents = {n: set(nodes[n].requires) for n in nodes}
        for parent, child in edges:
            parents[child].add(parent)
        closure, todo = set(), list(seeds)
        while todo:
            node = todo.pop()
            if node not in closure:
                closure.add(node)
                todo.extend(parents[node])
        if any(set(nodes[n].excludes) & closure for n in closure):
            raise ValueError("Conflicting dependencies or membership exclusions.")
        return frozenset(closure)


def example_ontology():
    molecule = Taxon("chem:molecule", "Restricted constitution-level molecular structure.")
    carbon = Taxon("chem:carbon", "Contains carbon.")
    oxygen = Taxon("chem:oxygen", "Contains oxygen.", excludes=("chem:oxygen-free",))
    no_oxygen = Taxon("chem:oxygen-free", "Contains no oxygen.", excludes=("chem:oxygen",))
    oh = Taxon("group:OH", "Contains an explicit oxygen-hydrogen motif.", requires=("chem:oxygen",))
    alcohol = Taxon("group:alcohol", "Contains O-H bonded to saturated carbon (restricted alcohol motif).", requires=("chem:carbon", "group:OH"))
    ether = Taxon("group:ether", "Contains O bonded to two saturated carbons (restricted dialkyl ether motif).", requires=("chem:carbon", "chem:oxygen"))
    return ChemicalOntology((
        Taxonomy("composition", (molecule, carbon, oxygen, no_oxygen),
                 (("chem:molecule", "chem:carbon"), ("chem:molecule", "chem:oxygen"),
                  ("chem:molecule", "chem:oxygen-free"))),
        Taxonomy("functional-groups", (molecule, carbon, oxygen, oh, alcohol, ether),
                 (("chem:oxygen", "group:OH"), ("group:OH", "group:alcohol"),
                  ("chem:molecule", "group:ether"))),
    ))


def motif_memberships(state):
    """Constitution-only example classifier, not physical assay behavior.

    IDs/definitions are fixed to example_ontology; arbitrary ontologies require
    their own independently checked classifiers. Carbonyl-adjacent acid/ester motifs are not mislabeled as these restricted
    alcohol/dialkyl-ether motifs. H-bond/solvation predictions are NOT inferred from the presence of an O-H motif.
    """
    from .chemical_grammar import validate_closed

    validate_closed(state)
    seeds = {"chem:molecule"}
    symbols = [a.symbol for a in state.atoms]
    if "C" in symbols:
        seeds.add("chem:carbon")
    seeds.add("chem:oxygen" if "O" in symbols else "chem:oxygen-free")
    neighbors = [set() for _ in symbols]
    saturated_carbon = {i for i, symbol in enumerate(symbols) if symbol == "C"}
    for bond in state.bonds:
        if bond.kind != "single":
            saturated_carbon.discard(bond.source)
            saturated_carbon.discard(bond.target)
        if bond.kind == "single":
            neighbors[bond.source].add(bond.target)
            neighbors[bond.target].add(bond.source)
    for i, symbol in enumerate(symbols):
        if symbol != "O":
            continue
        carbon_neighbors = {j for j in neighbors[i] if symbols[j] == "C"}
        if any(symbols[j] == "H" for j in neighbors[i]):
            seeds.add("group:OH")
            if carbon_neighbors & saturated_carbon:
                seeds.add("group:alcohol")
        if len(carbon_neighbors) == 2 and carbon_neighbors <= saturated_carbon:
            seeds.add("group:ether")
    return example_ontology().memberships(tuple(sorted(seeds)))
