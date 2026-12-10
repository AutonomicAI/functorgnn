"""Not a Contribution under Apache-2.0; proprietary to this session.

Constitution-only neutral CHON tree grammar. Open ports are construction slots,
not physical radicals/reagents. No synthesis, stereochemical, behavioral, or
prediction-reuse authority is supplied by grammar identities or formulae.
"""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from enum import Enum
import hashlib
import json
from types import MappingProxyType

from .molecular_state import AtomState, BondState, MolecularState

GRAMMAR_VERSION = "neutral-chon-trees-v1"
VALENCE = MappingProxyType({"C": 4, "H": 1, "N": 3, "O": 2})
ORDER = MappingProxyType({"single": 1, "double": 2, "triple": 3})


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def inventory(value):
    """Independently count explicit elemental nuclei and net formal charge."""
    return tuple(sorted(Counter(a.symbol for a in value.atoms).items())), sum(a.formal_charge for a in value.atoms)


def _profile(atoms, bonds):
    if type(atoms) is not tuple or not atoms or any(type(a) is not AtomState for a in atoms):
        raise ValueError("Nonempty immutable AtomState tuple required.")
    if type(bonds) is not tuple or any(type(b) is not BondState for b in bonds):
        raise ValueError("Immutable BondState tuple required.")
    for a in atoms:
        if type(a.symbol) is not str or a.symbol not in VALENCE or type(a.formal_charge) is not int or a.formal_charge != 0 or a.aromatic is not False:
            raise ValueError("Grammar supports neutral nonaromatic C,H,N,O only.")
    used, parents, pairs = [0] * len(atoms), list(range(len(atoms))), set()

    def root(i):
        while parents[i] != i:
            i = parents[i]
        return i

    for b in bonds:
        if (type(b.source) is not int or type(b.target) is not int
                or not 0 <= b.source < len(atoms) or not 0 <= b.target < len(atoms)
                or b.source == b.target or type(b.kind) is not str or b.kind not in ORDER):
            raise ValueError("Unsupported bond or endpoint.")
        pair = tuple(sorted((b.source, b.target)))
        if pair in pairs:
            raise ValueError("Duplicate bond.")
        pairs.add(pair)
        left, right = root(b.source), root(b.target)
        if left == right:
            raise ValueError("Cyclic structures are outside this grammar.")
        parents[left] = right
        used[b.source] += ORDER[b.kind]
        used[b.target] += ORDER[b.kind]
    if len({root(i) for i in range(len(atoms))}) != 1:
        raise ValueError("Disconnected structures are outside this grammar.")
    capacities = tuple(VALENCE[a.symbol] - used[i] for i, a in enumerate(atoms))
    if min(capacities) < 0:
        raise ValueError("Bond order exceeds fixed neutral valence.")
    return capacities


@dataclass(frozen=True)
class OpenFragment:
    atoms: tuple[AtomState, ...]
    bonds: tuple[BondState, ...] = ()

    def __post_init__(self):
        _profile(self.atoms, self.bonds)

    @property
    def ports(self):
        """(atom index, remaining bond-order capacity), computed, never asserted."""
        return tuple((i, c) for i, c in enumerate(_profile(self.atoms, self.bonds)) if c)


def validate_closed(state):
    if type(state) is not MolecularState or any(_profile(state.atoms, state.bonds)):
        raise ValueError("Closed state must have exact explicit neutral CHON valences.")


def valence_invariant(state):
    """A separate incidence counter checks local valence and the handshake law.

    This is necessary consistency under this profile, NOT chemical stability.
    Hydrogen count for a heavy-only skeleton is 4C+3N+2O-2*sum(bond orders).
    """
    counts = Counter()
    try:
        for bond in state.bonds:
            counts.update({bond.source: ORDER[bond.kind], bond.target: ORDER[bond.kind]})
        local = all(counts[i] == VALENCE[a.symbol] for i, a in enumerate(state.atoms))
        neutral = all(a.formal_charge == 0 and not a.aromatic for a in state.atoms)
        handshake = sum(VALENCE[a.symbol] for a in state.atoms) == 2 * sum(ORDER[b.kind] for b in state.bonds)
        return local and neutral and handshake
    except KeyError:
        return False


class Operation(str, Enum):
    JOIN = "join_ports"
    CAP = "cap_hydrogens"
    REINDEX = "reindex"


@dataclass(frozen=True)
class JoinPorts:
    left: int
    right: int
    bond: str = "single"

    def __post_init__(self):
        if type(self.left) is not int or type(self.right) is not int or min(self.left, self.right) < 0 or type(self.bond) is not str or self.bond not in ORDER:
            raise ValueError("Explicit nonnegative port indices and supported bond required.")


@dataclass(frozen=True)
class ReindexMap:
    """permutation[new_index] = old_index. No external coordinate data is mapped."""
    permutation: tuple[int, ...]

    def __post_init__(self):
        if (type(self.permutation) is not tuple or not self.permutation
                or any(type(i) is not int for i in self.permutation)
                or sorted(self.permutation) != list(range(len(self.permutation)))):
            raise ValueError("A nonempty immutable bijection is required.")

    def then(self, after):
        if type(after) is not ReindexMap or len(after.permutation) != len(self.permutation):
            raise ValueError("Transformation domains differ.")
        return ReindexMap(tuple(self.permutation[i] for i in after.permutation))

    def same_operator(self, other):
        """Exact permutation-operator equality, not equal output on one molecule."""
        return type(other) is ReindexMap and self.permutation == other.permutation


@dataclass(frozen=True)
class VariantContract:
    inputs: tuple[str, ...]
    output: str
    constraints: tuple[str, ...]
    preservation_obligations: tuple[str, ...]


CONTRACTS = MappingProxyType({
    Operation.JOIN: VariantContract(("OpenFragment", "OpenFragment"), "OpenFragment",
        ("disjoint copies", "available valence ports", "tree"),
        ("element inventory", "formal charge", "all internal atoms/bonds")),
    Operation.CAP: VariantContract(("OpenFragment",), "MolecularState",
        ("fixed neutral valences", "explicit H only", "unknown physical context"),
        ("heavy atoms", "formal charge", "internal bonds", "specified H delta")),
    Operation.REINDEX: VariantContract(("MolecularState",), "MolecularState",
        ("closed CHON tree", "bijective index map"),
        ("element inventory", "formal charge", "all labeled edges", "opaque context values")),
})


def verify_variant(operation, inputs, parameter, output):
    """Independently check an application relation, not a claimed evidence flag."""
    if type(operation) is not Operation:
        raise ValueError("Unsupported variant operation.")
    if operation == Operation.JOIN:
        if len(inputs) != 2 or any(type(f) is not OpenFragment for f in inputs) or type(parameter) is not JoinPorts:
            raise ValueError("Join requires two fragments and JoinPorts.")
        left, right = inputs
        if parameter.left >= len(left.atoms) or parameter.right >= len(right.atoms):
            raise ValueError("Port index outside fragment.")
        offset = len(left.atoms)
        expected_bonds = left.bonds + tuple(BondState(b.source+offset, b.target+offset, b.kind) for b in right.bonds)
        expected_bonds += (BondState(parameter.left, parameter.right+offset, parameter.bond),)
        valid = (type(output) is OpenFragment and output.atoms == left.atoms + right.atoms
                 and output.bonds == expected_bonds)
    elif operation == Operation.CAP:
        if len(inputs) != 1 or type(inputs[0]) is not OpenFragment or parameter is not None:
            raise ValueError("Cap requires one fragment and no parameter.")
        fragment = inputs[0]
        n = len(fragment.atoms)
        valid = type(output) is MolecularState
        if valid:
            # Independent relation: unchanged original atoms/internal edges;
            # only terminal single-bonded new H, attached to an original atom.
            internal = tuple(b for b in output.bonds if b.source < n and b.target < n)
            added = [b for b in output.bonds if b.source >= n or b.target >= n]
            new_endpoints = [b.target if b.target >= n else b.source for b in added]
            valid = (output.atoms[:n] == fragment.atoms and internal == fragment.bonds
                     and all(a == AtomState("H") for a in output.atoms[n:])
                     and all(b.kind == "single" and ((b.source < n) != (b.target < n)) for b in added)
                     and sorted(new_endpoints) == list(range(n, len(output.atoms)))
                     and valence_invariant(output)
                     and output == MolecularState(output.atoms, output.bonds))
    else:
        if len(inputs) != 1 or type(parameter) is not ReindexMap:
            raise ValueError("Reindex requires one state and a ReindexMap.")
        state = inputs[0]
        validate_closed(state)
        p = parameter.permutation
        if len(p) != len(state.atoms):
            raise ValueError("Transformation domain differs from molecular state.")
        inverse = {old: new for new, old in enumerate(p)}
        expected = replace(state, atoms=tuple(state.atoms[i] for i in p),
                           bonds=tuple(BondState(inverse[b.source], inverse[b.target], b.kind) for b in state.bonds))
        valid = type(output) is MolecularState and output == expected and inventory(state) == inventory(output)
    if not valid:
        raise ValueError("Variant preservation obligations failed.")
    return True


@dataclass(frozen=True)
class VariantApplication:
    output: OpenFragment | MolecularState
    evidence_json: str  # audit only; never a reuse authorization


@dataclass(frozen=True)
class PureVariant:
    operation: Operation
    version: str = "1"

    def __post_init__(self):
        if type(self.operation) is not Operation or self.version != "1":
            raise ValueError("Unsupported Pure Variant operation/version.")

    @property
    def contract(self):
        return CONTRACTS[self.operation]

    def apply(self, *inputs, parameter=None):
        if self.operation == Operation.JOIN:
            if len(inputs) != 2 or any(type(f) is not OpenFragment for f in inputs) or type(parameter) is not JoinPorts:
                raise ValueError("Join input contract failed.")
            left, right = inputs
            if parameter.left >= len(left.atoms) or parameter.right >= len(right.atoms):
                raise ValueError("Port index outside fragment.")
            if (dict(left.ports).get(parameter.left, 0) < ORDER[parameter.bond]
                    or dict(right.ports).get(parameter.right, 0) < ORDER[parameter.bond]):
                raise ValueError("Insufficient port capacity.")
            offset = len(left.atoms)
            output = OpenFragment(left.atoms + right.atoms,
                left.bonds + tuple(BondState(b.source+offset, b.target+offset, b.kind) for b in right.bonds)
                + (BondState(parameter.left, parameter.right+offset, parameter.bond),))
        elif self.operation == Operation.CAP:
            if len(inputs) != 1 or type(inputs[0]) is not OpenFragment or parameter is not None:
                raise ValueError("Cap input contract failed.")
            atoms, bonds = list(inputs[0].atoms), list(inputs[0].bonds)
            for index, capacity in inputs[0].ports:
                for _ in range(capacity):
                    bonds.append(BondState(index, len(atoms), "single"))
                    atoms.append(AtomState("H"))
            output = MolecularState(tuple(atoms), tuple(bonds))
        else:
            if len(inputs) != 1 or type(parameter) is not ReindexMap:
                raise ValueError("Reindex input contract failed.")
            state = inputs[0]
            validate_closed(state)
            p = parameter.permutation
            if len(p) != len(state.atoms):
                raise ValueError("Transformation domain differs.")
            inv = {old: new for new, old in enumerate(p)}
            output = replace(state, atoms=tuple(state.atoms[i] for i in p),
                             bonds=tuple(BondState(inv[b.source], inv[b.target], b.kind) for b in state.bonds))
        verify_variant(self.operation, inputs, parameter, output)
        evidence = dict(grammar_version=GRAMMAR_VERSION, variant=self.operation.value, version=self.version,
                        input_digests=[_digest(asdict(i)) for i in inputs], output_digest=_digest(asdict(output)),
                        obligations=self.contract.preservation_obligations,
                        input_inventories=[inventory(i) for i in inputs], output_inventory=inventory(output),
                        parameter=None if parameter is None else asdict(parameter),
                        prediction_reuse_authorized=False)
        return VariantApplication(output, json.dumps(evidence, sort_keys=True))


@dataclass(frozen=True)
class AtomTerm:
    symbol: str

    def __post_init__(self):
        OpenFragment((AtomState(self.symbol),))


@dataclass(frozen=True)
class JoinTerm:
    left: "AtomTerm | JoinTerm"
    right: "AtomTerm | JoinTerm"
    ports: JoinPorts

    def __post_init__(self):
        if type(self.left) not in (AtomTerm, JoinTerm) or type(self.right) not in (AtomTerm, JoinTerm) or type(self.ports) is not JoinPorts:
            raise ValueError("JoinTerm requires two open terms and typed ports.")


@dataclass(frozen=True)
class MoleculeTerm:
    fragment: AtomTerm | JoinTerm

    def __post_init__(self):
        if type(self.fragment) not in (AtomTerm, JoinTerm):
            raise ValueError("MoleculeTerm closes one open term.")


@dataclass(frozen=True)
class DerivedMolecule:
    state: MolecularState
    construction_identity: str  # candidate hint only; can be forged/collide
    evidence: tuple[str, ...]

    def reindex(self, index_map):
        result = PureVariant(Operation.REINDEX).apply(self.state, parameter=index_map)
        return DerivedMolecule(result.output, self.construction_identity, self.evidence + (result.evidence_json,))


def construct(term, *, max_nodes=128, max_depth=32):
    """Typed grammar: F ::= Atom | Join(F,F,ports); M ::= Cap(F).

    Reusing an F term creates disjoint copies, not shared chemical atom identity.
    Recipe IDs differ across some isomorphic derivations; no inverse parser.
    """
    if type(term) is not MoleculeTerm or any(type(v) is not int or v < 1 for v in (max_nodes, max_depth)):
        raise ValueError("Typed root and positive construction budgets required.")
    evidence, visited = [], 0

    def visit(node, depth):
        nonlocal visited
        visited += 1
        if visited > max_nodes or depth > max_depth:
            raise ValueError("Construction budget exhausted.")
        if type(node) is AtomTerm:
            return OpenFragment((AtomState(node.symbol),))
        left, right = visit(node.left, depth+1), visit(node.right, depth+1)
        result = PureVariant(Operation.JOIN).apply(left, right, parameter=node.ports)
        evidence.append(result.evidence_json)
        return result.output

    fragment = visit(term.fragment, 1)
    closed = PureVariant(Operation.CAP).apply(fragment)
    identity = _digest(dict(grammar_version=GRAMMAR_VERSION, term=asdict(term)))
    return DerivedMolecule(closed.output, identity, tuple(evidence) + (closed.evidence_json,))


@dataclass(frozen=True)
class RelationFinding:
    domain: str
    status: str
    reason: str
    witness: tuple[int, ...] | None = None
    @property
    def prediction_reuse_authorized(self):
        return False


def structural_relation(left, right):
    from .equivalence import find_labeled_graph_isomorphism

    if type(left) is not MolecularState or type(right) is not MolecularState:
        raise ValueError("Structural comparison requires molecular states.")
    witness = find_labeled_graph_isomorphism(left.to_graph(), right.to_graph())
    return RelationFinding("encoded-labeled-structure", "equivalent" if witness is not None else "not_equivalent",
                           "Exact encoded graph comparison; no behavioral conclusion.", witness)


def chemical_relation(left, right):
    return RelationFinding("chemical-equivalence", "unsupported",
                           "No tautomer, resonance, stereochemical or behavioral relation is implemented.")


def transformation_relation(left, right):
    if type(left) is not ReindexMap or type(right) is not ReindexMap:
        return RelationFinding("computational-transformation", "unsupported", "Only bijective reindex operators are supported.")
    return RelationFinding("computational-transformation",
                           "equivalent" if left.same_operator(right) else "not_equivalent",
                           "Exact index-operator equality on the declared domain, not equal probe outputs.")
