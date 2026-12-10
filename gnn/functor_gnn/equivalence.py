"""Session work: Not a Contribution under Apache-2.0; proprietary to this session.

Exact labeled-graph evidence, deliberately separate from inference and its
legacy ordering. No rule here establishes molecular behavioral equivalence or
authorizes reuse of predictions. Tensor labels must already encode every
distinction relevant to the caller; lost stereochemistry cannot be recovered.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Literal, Protocol

import torch

from .chemistry import build_molecule_graph


class SearchLimitExceeded(RuntimeError):
    """Exact search exhausted its budget; this is NOT non-equivalence."""


def _snapshot(graph: dict) -> dict:
    """Validate/snapshot finite simple undirected attributed tensors on CPU."""
    x, adj = graph["x"], graph["adj"]
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError("x must be a nonempty N x F tensor.")
    n = x.shape[0]
    edge = graph.get("edge_attr")
    if adj.shape != (n, n):
        raise ValueError("adj must be N x N.")
    if edge is not None and (edge.ndim != 3 or edge.shape[:2] != (n, n) or edge.shape[2] == 0):
        raise ValueError("edge_attr must be N x N x E.")
    for tensor in (x, adj, edge):
        if tensor is not None and (tensor.is_complex() or not torch.isfinite(tensor).all()):
            raise ValueError("Graph labels must be finite real values.")
    if not torch.equal(adj, adj.T) or torch.any(adj.diag() != 0):
        raise ValueError("Only undirected loop-free graphs are supported.")
    if not torch.all((adj == 0) | (adj == 1)):
        raise ValueError("adj must be binary, not normalized or weighted.")
    if edge is not None:
        if not torch.equal(edge, edge.transpose(0, 1)):
            raise ValueError("Edge labels must be symmetric.")
        if torch.any(edge[adj == 0] != 0):
            raise ValueError("Non-edges must have zero edge attributes.")
    return {key: value.detach().cpu().tolist() if value is not None else None
            for key, value in (("x", x), ("adj", adj), ("edge_attr", edge))}


def _match(left: dict, right: dict, max_states: int) -> tuple[int, ...] | None:
    """Exhaustive bijection search, pruned only by necessary invariants."""
    if max_states < 1:
        raise ValueError("max_states must be positive.")
    n = len(left["x"])
    if n != len(right["x"]) or (left["edge_attr"] is None) != (right["edge_attr"] is None):
        return None
    if left["edge_attr"] is not None and len(left["edge_attr"][0][0]) != len(right["edge_attr"][0][0]):
        return None

    def edge(g, i, j):
        attrs = () if g["edge_attr"] is None else tuple(g["edge_attr"][i][j])
        return (g["adj"][i][j], attrs)

    def signatures(g):
        return [(tuple(g["x"][i]), tuple(sorted(
            (tuple(g["x"][j]), edge(g, i, j))
            for j in range(n) if g["adj"][i][j]
        ))) for i in range(n)]

    ls, rs = signatures(left), signatures(right)
    if Counter(ls) != Counter(rs):
        return None
    candidates = [[j for j in range(n) if ls[i] == rs[j]] for i in range(n)]
    order = sorted(range(n), key=lambda i: (len(candidates[i]), -sum(left["adj"][i]), i))
    mapping, used = {}, set()
    states = 0

    # Explicit stack avoids recursion-depth failures for large supported inputs.
    stack = [iter(candidates[order[0]])]
    while stack:
        depth = len(stack) - 1
        i = order[depth]
        j = next(stack[-1], None)
        if j is None:
            stack.pop()
            if stack:
                used.remove(mapping.pop(order[depth - 1]))
            continue
        states += 1
        if states > max_states:
            raise SearchLimitExceeded(f"Exceeded {max_states} candidate assignments.")
        if j in used or any(edge(left, i, k) != edge(right, j, v) for k, v in mapping.items()):
            continue
        mapping[i] = j
        used.add(j)
        if len(mapping) == n:
            return tuple(mapping[i] for i in range(n))
        stack.append(iter(candidates[order[depth + 1]]))
    return None


def find_labeled_graph_isomorphism(
    left: dict, right: dict, *, max_states: int = 100_000,
) -> tuple[int, ...] | None:
    """Return a witness left-index -> right-index, or None after exact rejection.

    Compares ALL node/edge tensor channels exactly (no floating tolerance).
    Metadata is outside this low-level relation. Missing edge attributes are
    not equivalent to present attributes. Worst-case search is exponential;
    SearchLimitExceeded means unknown, not false. No canonical key is produced.
    """
    return _match(_snapshot(left), _snapshot(right), max_states)


@dataclass(frozen=True)
class EquivalenceContext:
    """Caller-supplied provenance, not a declaration of behavioral validity.

    Projection identity alone is insufficient: record its definition digest.
    Conditions can hold assay, solvent, temperature, time, or future state IDs.
    A future reuse policy must additionally validate model/preprocessing versions,
    endpoint, commit, randomness, and the scope of the evidence.
    """

    task: str | None = None
    projection_id: str | None = None
    projection_digest: str | None = None
    model_commit: str | None = None
    seed: int | None = None
    conditions: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class EquivalenceEvidence:
    rule_id: str
    rule_version: str
    scope: str
    status: Literal["equivalent", "not_equivalent", "unsupported", "undetermined"]
    context: EquivalenceContext
    reason: str
    left_digest: str | None = None
    right_digest: str | None = None
    atom_mapping: tuple[int, ...] | None = None
    schema_version: str = "1"

    @property
    def prediction_reuse_authorized(self) -> bool:
        """Structural evidence is never a prediction-reuse authorization."""
        return False

    def to_dict(self) -> dict:
        """JSON-ready audit record. Digests identify ordered inputs, not classes."""
        result = asdict(self)
        result["prediction_reuse_authorized"] = False
        return json.loads(json.dumps(result))


class EquivalenceRule(Protocol):
    """Extension point: implementations must state relation scope and version.

    Context-dependent rules must supply their own validation/evidence. Equal
    probe scores, predictions, or projection IDs are not structural proofs;
    tolerance-based pairwise similarity is not necessarily transitive.
    """

    rule_id: str
    rule_version: str

    def evaluate(self, left: dict, right: dict, *, context: EquivalenceContext) -> EquivalenceEvidence: ...


def _restricted_snapshot(graph: dict) -> dict:
    """Rebuild explicit chemistry to reject missing/lost/inconsistent attributes."""
    allowed = {"graph_id", "x", "adj", "edge_attr", "label", "type", "n", "task",
               "atoms", "bonds", "feature_dim", "edge_feature_dim"}
    if set(graph) - allowed:
        raise ValueError("Unsupported molecular metadata; no attributes may be silently discarded.")
    rebuilt = build_molecule_graph("validation", graph["atoms"], graph["bonds"], label=0)
    snapshot = _snapshot(graph)
    if snapshot != _snapshot(rebuilt):
        raise ValueError("Chemistry metadata and encoded tensors disagree.")
    return snapshot


def _digest(snapshot: dict) -> str:
    payload = {"encoding": "restricted-explicit-chemistry-v1", **snapshot}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class RestrictedStructuralEquivalence:
    """Exact explicit-atom/charge/aromaticity/bond relation, NOT chemical behavior.

    Only graphs with the restricted builder's explicit atoms/bonds are accepted.
    Tensor-only benchmark graphs are unsupported here because their encoder may
    have discarded stereochemistry or rare bond distinctions. No stereochemical
    identity, resonance/tautomer equivalence, or implicit-H equivalence is claimed.
    """

    max_states: int = 100_000
    rule_id: str = "restricted-molecular-graph-isomorphism"
    rule_version: str = "1"

    def evaluate(self, left: dict, right: dict, *, context: EquivalenceContext) -> EquivalenceEvidence:
        base = dict(rule_id=self.rule_id, rule_version=self.rule_version,
                    scope="restricted-labeled-structure-only", context=context)
        try:
            ls, rs = _restricted_snapshot(left), _restricted_snapshot(right)
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            return EquivalenceEvidence(**base, status="unsupported", reason=str(exc))
        base.update(left_digest=_digest(ls), right_digest=_digest(rs))
        try:
            mapping = _match(ls, rs, self.max_states)
        except SearchLimitExceeded as exc:
            return EquivalenceEvidence(**base, status="undetermined", reason=str(exc))
        return EquivalenceEvidence(
            **base, status="equivalent" if mapping is not None else "not_equivalent",
            reason="Exact labeled-graph bijection found." if mapping is not None
            else "No label-preserving graph bijection exists.", atom_mapping=mapping,
        )
