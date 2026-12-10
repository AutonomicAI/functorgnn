"""Not a Contribution under Apache-2.0; proprietary to this session.

Opt-in exact labeled canonical execution order for small supported graphs.
This is separate from legacy ordering and never changes the network equations.
"""

from collections import defaultdict
from itertools import permutations, product
from math import factorial, copysign

import torch

from .equivalence import _snapshot, SearchLimitExceeded


CANONICAL_PREPROCESSING_VERSION = "canonical-labeled-order-v1"


def canonical_execution_graph(x, adj, edge_attr, *, max_orders=100_000):
    """Return (ordered x, adj, edge attributes, permutation).

    Sort FULL feature labels, then exhaustively minimize the full labeled
    adjacency over permutations within equal-label blocks. Isomorphic inputs
    yield identical tensors; automorphisms need not yield a unique witness.
    Budget is checked BEFORE enumerating; no heuristic fallback is permitted.
    Factorial worst-case cost deliberately restricts this first implementation.
    """
    if type(max_orders) is not int or max_orders < 1:
        raise ValueError("max_orders must be a positive integer.")
    snapshot = _snapshot(dict(x=x, adj=adj, edge_attr=edge_attr))
    # Preserve signed zeros too: Python numeric equality alone merges -0/+0.
    def token(value):
        return (value, copysign(1., value))

    labels = defaultdict(list)
    for i, row in enumerate(snapshot["x"]):
        labels[tuple(token(v) for v in row)].append(i)
    blocks = [labels[label] for label in sorted(labels)]
    count = 1
    for block in blocks:
        count *= factorial(len(block))
        if count > max_orders:
            raise SearchLimitExceeded(f"Canonical ordering exceeds {max_orders} label-preserving orders.")
    a, e = snapshot["adj"], snapshot["edge_attr"]
    if e is None:
        raise ValueError("Canonical molecular execution requires explicit bond attributes.")
    pair_labels = [[(token(a[i][j]), tuple(token(v) for v in e[i][j])) for j in range(len(a))] for i in range(len(a))]
    best_key = best_order = None
    for choices in product(*(permutations(block) for block in blocks)):
        order = tuple(i for block in choices for i in block)
        key = tuple(pair_labels[i][j] for i in order for j in order)
        if best_key is None or key < best_key:
            best_key, best_order = key, order
    perm = torch.tensor(best_order, dtype=torch.long, device=x.device)
    return x[perm], adj[perm][:, perm], edge_attr[perm][:, perm], perm
