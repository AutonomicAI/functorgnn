"""Not a Contribution under Apache-2.0; proprietary to this session.

Persisted constitution derivations. Replay uses a separate small-step kernel,
not construct()/PureVariant.apply() or a persisted verified flag. No chemical
behavior, numerical-inference equivalence, or prediction reuse is authorized.
"""

from collections import Counter
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import os
from pathlib import Path
import tempfile

from . import chemical_grammar as grammar
from .chemical_grammar import (
    AtomTerm, JoinTerm, MoleculeTerm, JoinPorts, ReindexMap, OpenFragment,
    Operation, PureVariant, CONTRACTS, VALENCE, ORDER, verify_variant,
)
from .chemical_taxonomy import ChemicalOntology, Taxonomy, Taxon, example_ontology, motif_memberships
from .molecular_state import AtomState, BondState, MolecularState

SCHEMA_VERSION = "1"
SUPPORTED_GRAMMAR_VERSION = "neutral-chon-trees-v1"
VERIFICATION_VERSION = "chemical-derivation-replay-v1"
MAX_BYTES, MAX_STEPS, MAX_ATOMS = 4_194_304, 256, 256
# Updated only after reviewing the restricted definitions and proof obligations.
TRUSTED_DEFINITION_DIGEST = '5218c1cde7232e7a8f1ee48a0b05eba9ea9db8338098b96b9047ee67daae9d40'
_SEAL = object()


def _limits():
    return dict(max_steps=MAX_STEPS, max_atoms=MAX_ATOMS, max_expanded_term_nodes=128,
                max_term_depth=32, max_bytes=MAX_BYTES)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def definition_digest():
    h = hashlib.sha256()
    for name in ("chemical_grammar.py", "chemical_taxonomy.py", "molecular_state.py", "chemistry.py"):
        h.update(name.encode())
        h.update(Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()


def _trusted_definitions():
    if grammar.GRAMMAR_VERSION != SUPPORTED_GRAMMAR_VERSION or definition_digest() != TRUSTED_DEFINITION_DIGEST:
        raise ValueError("Unreviewed grammar definitions; explicit version review required.")
    return dict(grammar_version=grammar.GRAMMAR_VERSION, definition_digest=TRUSTED_DEFINITION_DIGEST,
                verification_version=VERIFICATION_VERSION,
                checker_digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def _keys(value, expected):
    if type(value) is not dict or set(value) != set(expected):
        raise ValueError("Unexpected/missing derivation fields.")


def _unique(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate JSON keys.")
        value[key] = item
    return value


def _parse(text):
    if type(text) is not str or len(text.encode()) > MAX_BYTES:
        raise ValueError("Derivation byte budget exceeded.")
    try:
        return json.loads(text, object_pairs_hook=_unique,
                          parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON.")))
    except (RecursionError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid/deep derivation JSON.") from exc


@dataclass(frozen=True)
class DerivationRecord:
    payload_json: str

    def __post_init__(self):
        value = _parse(self.payload_json)
        if type(value) is not dict:
            raise ValueError("Derivation object required.")
        normalized = _json(value)
        if len(normalized.encode()) > MAX_BYTES:
            raise ValueError("Normalized derivation byte budget exceeded.")
        object.__setattr__(self, "payload_json", normalized)

    @classmethod
    def from_dict(cls, value):
        return cls(_json(value))

    def to_dict(self):
        return json.loads(self.payload_json)

    @property
    def digest(self):
        return hashlib.sha256(self.payload_json.encode()).hexdigest()

    def save(self, path):
        """Atomic checksum envelope. SHA-256 is NOT authentication or authority."""
        path = Path(path)
        envelope = _json(dict(payload=self.to_dict(), sha256=self.digest))
        if len(envelope.encode()) > MAX_BYTES:
            raise ValueError("Persisted envelope exceeds byte budget.")
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
            temp = Path(file.name)
            try:
                file.write(envelope)
                file.flush()
                os.fsync(file.fileno())
            except BaseException:
                temp.unlink(missing_ok=True)
                raise
        try:
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as file:
            raw = file.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("Derivation file exceeds byte budget.")
        value = _parse(raw.decode("utf-8"))
        _keys(value, ("payload", "sha256"))
        record = cls.from_dict(value["payload"])
        if record.digest != value["sha256"]:
            raise ValueError("Derivation checksum mismatch.")
        return record


def _value(value):
    return dict(kind="fragment" if type(value) is OpenFragment else "state", value=asdict(value))


def _load_value(value):
    _keys(value, ("kind", "value"))
    data = value["value"]
    if type(data) is not dict or not {"atoms", "bonds"} <= set(data):
        raise ValueError("Typed molecular value required.")
    if (type(data["atoms"]) is not list or not 0 < len(data["atoms"]) <= MAX_ATOMS
            or type(data["bonds"]) is not list or len(data["bonds"]) >= MAX_ATOMS):
        raise ValueError("Atom/bond resource budget exceeded.")
    if value["kind"] == "fragment":
        _keys(data, ("atoms", "bonds"))
        return OpenFragment(tuple(AtomState(**a) for a in data["atoms"]),
                            tuple(BondState(**b) for b in data["bonds"]))
    if value["kind"] == "state":
        return MolecularState.from_dict(data)
    raise ValueError("Unsupported molecular value kind.")


def _graph(state):
    graph = state.to_graph()
    return {key: graph[key].tolist() for key in ("x", "adj", "edge_attr")}


def _contract(rule):
    if rule == "atom":
        return dict(inputs=[], output="OpenFragment", constraints=["neutral CHON atom", "open valence ports"],
                    preservation_obligations=["declared element and zero charge"])
    return json.loads(_json(asdict(CONTRACTS[Operation(rule)])))


def _ontology(value):
    _keys(value, ("version", "taxonomies"))
    if type(value["taxonomies"]) is not list or len(value["taxonomies"]) > 16:
        raise ValueError("Taxonomy budget exceeded.")
    taxonomies = []
    total_nodes = total_edges = 0
    for taxonomy in value["taxonomies"]:
        _keys(taxonomy, ("taxonomy_id", "nodes", "edges"))
        if type(taxonomy["nodes"]) is not list or type(taxonomy["edges"]) is not list:
            raise ValueError("Invalid taxonomy lists.")
        total_nodes += len(taxonomy["nodes"])
        total_edges += len(taxonomy["edges"])
        if total_nodes > 128 or total_edges > 256:
            raise ValueError("Ontology resource budget exceeded.")
        nodes = []
        for node in taxonomy["nodes"]:
            _keys(node, ("node_id", "definition", "requires", "excludes"))
            if type(node["requires"]) is not list or type(node["excludes"]) is not list:
                raise ValueError("Invalid dependency lists.")
            nodes.append(Taxon(node["node_id"], node["definition"], tuple(node["requires"]), tuple(node["excludes"])))
        taxonomies.append(Taxonomy(taxonomy["taxonomy_id"], tuple(nodes), tuple(tuple(e) for e in taxonomy["edges"])))
    return ChemicalOntology(tuple(taxonomies), value["version"])


def _taxonomy_report(state, ontology, seeds):
    if ontology is None:
        ontology, mode = example_ontology(), "trusted-demo-motifs"
        seeds = tuple(sorted(motif_memberships(state)))
    else:
        if type(ontology) is not ChemicalOntology:
            raise ValueError("Validated ontology required.")
        mode = "curated-closure-only"
    return dict(mode=mode, declarations=asdict(ontology), seeds=seeds,
                closure=sorted(ontology.memberships(seeds)))


def create_derivation(term, *, transformations=(), ontology=None, membership_seeds=()):
    """Producer: records all source fragments and applications in topological order."""
    if type(term) is not MoleculeTerm or type(transformations) is not tuple:
        raise ValueError("Typed grammar root and immutable transformation sequence required.")
    definitions = _trusted_definitions()
    steps, values, visited = [], [], 0

    def append(rule, inputs, parameters, output):
        if len(steps) >= MAX_STEPS or len(output.atoms) > MAX_ATOMS:
            raise ValueError("Derivation resource budget exceeded.")
        step = dict(step_id=len(steps), rule=rule, rule_version="1", inputs=list(inputs), parameters=parameters,
                    effect="constitution-preserving" if rule == "reindex" else "construction",
                    contract=_contract(rule), input_digests=[_digest(_value(values[i])) for i in inputs],
                    output=_value(output))
        steps.append(step)
        values.append(output)
        return len(steps)-1

    def visit(node, depth):
        nonlocal visited
        visited += 1
        if depth > 32 or visited > 128:
            raise ValueError("Grammar expansion budget exceeded.")
        if type(node) is AtomTerm:
            return append("atom", (), dict(symbol=node.symbol), OpenFragment((AtomState(node.symbol),)))
        if type(node) is not JoinTerm:
            raise ValueError("Unsupported grammar term.")
        left, right = visit(node.left, depth+1), visit(node.right, depth+1)
        out = PureVariant(Operation.JOIN).apply(values[left], values[right], parameter=node.ports).output
        return append(Operation.JOIN.value, (left, right), asdict(node.ports), out)

    root = visit(term.fragment, 1)
    root = append(Operation.CAP.value, (root,), None, PureVariant(Operation.CAP).apply(values[root]).output)
    for transformation in transformations:
        if type(transformation) is not ReindexMap:
            raise ValueError("Only constitution-preserving reindex transformations are supported.")
        out = PureVariant(Operation.REINDEX).apply(values[root], parameter=transformation).output
        root = append(Operation.REINDEX.value, (root,), asdict(transformation), out)
    state = values[root]
    return DerivationRecord.from_dict(dict(
        schema_version=SCHEMA_VERSION, definitions=definitions, limits=_limits(), steps=steps, root=root,
        construction_identity=grammar._digest(dict(grammar_version=grammar.GRAMMAR_VERSION, term=asdict(term))),
        taxonomy=_taxonomy_report(state, ontology, membership_seeds),
        result=dict(state=state.to_dict(), encoded_graph=_graph(state)),
        scope="constitution-derivation-only-no-prediction-reuse",
    ))


@dataclass(frozen=True, init=False)
class VerifiedDerivation:
    record_digest: str
    definitions_json: str
    state: MolecularState
    construction_state: MolecularState
    final_to_construction: tuple[int, ...]
    construction_identity: str
    taxonomy_mode: str
    _seal: object = field(repr=False)

    @property
    def prediction_reuse_authorized(self):
        return False


def _replay(rule, inputs, parameter):
    """Independent kernel; does not invoke producer construct/apply methods."""
    if rule == "atom":
        if inputs:
            raise ValueError("Atom production has no inputs.")
        _keys(parameter, ("symbol",))
        value = OpenFragment((AtomState(parameter["symbol"]),))
        return value, AtomTerm(parameter["symbol"])
    operation = Operation(rule)
    if operation == Operation.JOIN:
        if len(inputs) != 2 or any(type(v) is not OpenFragment for v in inputs):
            raise ValueError("Invalid join inputs.")
        _keys(parameter, ("left", "right", "bond"))
        ports = JoinPorts(**parameter)
        left, right = inputs
        offset = len(left.atoms)
        if offset + len(right.atoms) > MAX_ATOMS:
            raise ValueError("Replayed atom budget exceeded.")
        value = OpenFragment(left.atoms + right.atoms,
                             left.bonds + tuple(BondState(b.source+offset, b.target+offset, b.kind) for b in right.bonds)
                             + (BondState(ports.left, offset+ports.right, ports.bond),))
    elif operation == Operation.CAP:
        if len(inputs) != 1 or type(inputs[0]) is not OpenFragment or parameter is not None:
            raise ValueError("Invalid capping inputs.")
        fragment = inputs[0]
        # Independently recount incidence rather than trusting recorded ports.
        incidence = Counter()
        for bond in fragment.bonds:
            incidence[bond.source] += ORDER[bond.kind]
            incidence[bond.target] += ORDER[bond.kind]
        atoms, bonds = list(fragment.atoms), list(fragment.bonds)
        if len(atoms) + sum(VALENCE[a.symbol]-incidence[i] for i, a in enumerate(atoms)) > MAX_ATOMS:
            raise ValueError("Replayed capping budget exceeded.")
        for i, atom in enumerate(fragment.atoms):
            for _ in range(VALENCE[atom.symbol] - incidence[i]):
                bonds.append(BondState(i, len(atoms), "single"))
                atoms.append(AtomState("H"))
        value = MolecularState(tuple(atoms), tuple(bonds))
        ports = None
    else:
        if len(inputs) != 1 or type(inputs[0]) is not MolecularState:
            raise ValueError("Invalid reindex input.")
        _keys(parameter, ("permutation",))
        if type(parameter["permutation"]) is not list or len(parameter["permutation"]) > MAX_ATOMS:
            raise ValueError("Invalid permutation array.")
        ports = ReindexMap(tuple(parameter["permutation"]))
        state, p = inputs[0], ports.permutation
        if len(p) != len(state.atoms):
            raise ValueError("Reindex domain differs.")
        inverse = {old: new for new, old in enumerate(p)}
        value = replace(state, atoms=tuple(state.atoms[i] for i in p),
                        bonds=tuple(BondState(inverse[b.source], inverse[b.target], b.kind) for b in state.bonds))
    verify_variant(operation, inputs, ports, value)
    return value, ports


def _verify_derivation(record):
    """Untrusted input -> replayed, immutable in-memory proof. Hashes alone fail."""
    if type(record) is not DerivationRecord:
        raise ValueError("A persisted derivation record, not a verified flag, is required.")
    definitions = _trusted_definitions()
    data = record.to_dict()
    _keys(data, ("schema_version", "definitions", "limits", "steps", "root", "construction_identity", "taxonomy", "result", "scope"))
    if (data["schema_version"] != SCHEMA_VERSION or data["definitions"] != definitions or data["limits"] != _limits()
            or data["scope"] != "constitution-derivation-only-no-prediction-reuse"):
        raise ValueError("Derivation schema, grammar or verifier invalidated.")
    steps = data["steps"]
    if type(steps) is not list or not 0 < len(steps) <= MAX_STEPS or type(data["root"]) is not int or data["root"] != len(steps)-1:
        raise ValueError("Invalid derivation steps/root.")
    values, terms, maps, bases, sizes, depths = [], {}, {}, {}, {}, {}
    for index, step in enumerate(steps):
        _keys(step, ("step_id", "rule", "rule_version", "inputs", "parameters", "effect", "contract", "input_digests", "output"))
        refs = step["inputs"]
        if (type(step["step_id"]) is not int or step["step_id"] != index or step["rule_version"] != "1"
                or type(refs) is not list or any(type(i) is not int or not 0 <= i < index for i in refs)):
            raise ValueError("Invalid references, dependency cycle or production version.")
        rule = step["rule"]
        if rule not in ("atom", "join_ports", "cap_hydrogens", "reindex"):
            raise ValueError("Unsupported production.")
        if (step["contract"] != _contract(rule) or step["effect"] != (
                "constitution-preserving" if rule == "reindex" else "construction")):
            raise ValueError("Production constraints/preservation classification changed.")
        inputs = tuple(values[i] for i in refs)
        if step["input_digests"] != [_digest(_value(i)) for i in inputs]:
            raise ValueError("Source fragment digest mismatch.")
        value, parameter = _replay(rule, inputs, step["parameters"])
        claimed = _load_value(step["output"])
        if _json(_value(value)) != _json(_value(claimed)):
            raise ValueError("Recorded output does not match independently replayed production.")
        values.append(value)
        if rule == "atom":
            terms[index] = parameter
            sizes[index], depths[index] = 1, 1
        elif rule == "join_ports":
            sizes[index] = sizes[refs[0]] + sizes[refs[1]] + 1
            depths[index] = max(depths[refs[0]], depths[refs[1]]) + 1
            if sizes[index] > 128 or depths[index] > 32:
                raise ValueError("Expanded grammar term budget exceeded.")
            terms[index] = JoinTerm(terms[refs[0]], terms[refs[1]], parameter)
        elif rule == "cap_hydrogens":
            terms[index] = MoleculeTerm(terms[refs[0]])
            bases[index], maps[index] = value, tuple(range(len(value.atoms)))
        else:
            source = refs[0]
            terms[index] = terms[source]
            bases[index], maps[index] = bases[source], tuple(maps[source][i] for i in parameter.permutation)
    used, todo = set(), [data["root"]]
    while todo:
        index = todo.pop()
        if index not in used:
            used.add(index)
            todo.extend(steps[index]["inputs"])
    if used != set(range(len(steps))) or type(values[-1]) is not MolecularState:
        raise ValueError("Orphaned steps or incomplete molecular result.")
    state = values[-1]
    identity = grammar._digest(dict(grammar_version=grammar.GRAMMAR_VERSION, term=asdict(terms[data["root"]])))
    _keys(data["result"], ("state", "encoded_graph"))
    if (data["construction_identity"] != identity or _json(data["result"]["state"]) != _json(state.to_dict())
            or _json(data["result"]["encoded_graph"]) != _json(_graph(state))):
        raise ValueError("Final molecular graph or recipe identity mismatch.")
    taxonomy = data["taxonomy"]
    _keys(taxonomy, ("mode", "declarations", "seeds", "closure"))
    ontology = _ontology(taxonomy["declarations"])  # all overlap/dependency/cycle checks
    seeds = taxonomy["seeds"]
    if type(seeds) is not list or any(type(s) is not str for s in seeds) or len(seeds) != len(set(seeds)):
        raise ValueError("Invalid taxonomy seed list.")
    if taxonomy["mode"] == "trusted-demo-motifs":
        if _json(asdict(ontology)) != _json(asdict(example_ontology())) or seeds != sorted(motif_memberships(state)):
            raise ValueError("Trusted motif declarations/assignments differ.")
    elif taxonomy["mode"] != "curated-closure-only":
        raise ValueError("Unsupported taxonomy interpretation.")
    if taxonomy["closure"] != sorted(ontology.memberships(tuple(seeds))):
        raise ValueError("Taxonomy closure mismatch.")
    if _trusted_definitions() != definitions:
        raise ValueError("Definitions changed during verification.")
    result = object.__new__(VerifiedDerivation)
    for name, value in dict(record_digest=record.digest, definitions_json=_json(definitions),
                            state=state, construction_state=bases[data["root"]],
                            final_to_construction=maps[data["root"]], construction_identity=identity,
                            taxonomy_mode=taxonomy["mode"], _seal=_SEAL).items():
        object.__setattr__(result, name, value)
    return result


def verify_derivation(record):
    """Strict public verifier: malformed/unsupported evidence fails closed."""
    try:
        return _verify_derivation(record)
    except (TypeError, KeyError, IndexError, RecursionError, OSError) as exc:
        raise ValueError("Malformed or unavailable derivation evidence.") from exc


def check_labeled_witness(left, right, mapping):
    """Exact bijection checking, not similarity, formula equality or hash equality."""
    if (type(left) is not MolecularState or type(right) is not MolecularState
            or type(mapping) is not tuple or len(mapping) != len(left.atoms)
            or any(type(i) is not int for i in mapping)
            or sorted(mapping) != list(range(len(right.atoms)))):
        return False
    if any(a != right.atoms[mapping[i]] for i, a in enumerate(left.atoms)):
        return False
    def edges(state, p):
        return Counter((min(p[b.source], p[b.target]), max(p[b.source], p[b.target]), b.kind) for b in state.bonds)
    return edges(left, mapping) == edges(right, tuple(range(len(right.atoms))))


def _verified_witness(left, right):
    if any(type(p) is not VerifiedDerivation or getattr(p, "_seal", None) is not _SEAL for p in (left, right)):
        raise ValueError("Only live replay proofs are accepted.")
    # FULL literal construction-state equality, never shared hash or ancestry.
    if left.construction_state != right.construction_state:
        return None
    inverse = {old: new for new, old in enumerate(right.final_to_construction)}
    mapping = tuple(inverse[i] for i in left.final_to_construction)
    if not check_labeled_witness(left.state, right.state, mapping):
        raise ValueError("Replayed derivation witness failed exact labeled verification.")
    return mapping


def compare_derivations(left_record, right_record):
    """Public entry always verifies both untrusted records; no persisted proof flag."""
    from .equivalence import find_labeled_graph_isomorphism

    left, right = verify_derivation(left_record), verify_derivation(right_record)
    mapping = _verified_witness(left, right)
    method = "checked-derivation-witness"
    if mapping is None:
        method = "exact-isomorphism-search"
        mapping = find_labeled_graph_isomorphism(left.state.to_graph(), right.state.to_graph())
        if mapping is not None and not check_labeled_witness(left.state, right.state, mapping):
            raise ValueError("Exact-search witness failed independent label checking.")
    if left.definitions_json != _json(_trusted_definitions()) or right.definitions_json != left.definitions_json:
        raise ValueError("Derivation proofs invalidated by definition changes.")
    return dict(structurally_equivalent=mapping is not None, witness=mapping, method=method,
                left_record_digest=left.record_digest, right_record_digest=right.record_digest,
                prediction_reuse_authorized=False)


def load_verified_derivation(path):
    """Read bounded checksum envelope and independently replay; no cached flag."""
    return verify_derivation(DerivationRecord.load(path))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Independently replay a persisted constitution derivation.")
    parser.add_argument("--verify", required=True, help="Path to a version-1 checksum-envelope JSON record.")
    arguments = parser.parse_args()
    proof = load_verified_derivation(arguments.verify)
    print(json.dumps(dict(record_digest=proof.record_digest, constitution_verified=True,
                          construction_identity=proof.construction_identity, atoms=len(proof.state.atoms),
                          taxonomy_mode=proof.taxonomy_mode, prediction_reuse_authorized=False), indent=2))
