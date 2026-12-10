"""Not a Contribution under Apache-2.0; proprietary to this session.

Structural discovery from replayed derivations. Exact witness checks remain
mandatory. No chemical behavior, numerical replay reduction or cache authority.
"""

from .chemical_derivation import (
    VerifiedDerivation, verify_derivation, check_labeled_witness,
    _verified_witness, _trusted_definitions, _json, _SEAL,
)
from .equivalence import find_labeled_graph_isomorphism
from .equivalence_registry import candidate_fingerprint


def _discover_verified(proofs, graphs):
    """Private live-proof batch; trust/version checked at both operation bounds.

    Literal state equality indexes roots. Each accepted shortcut STILL checks a
    complete label-preserving bijection. Different roots use exact search.
    """
    proofs = tuple(proofs)
    definitions = _json(_trusted_definitions())
    if any(type(p) is not VerifiedDerivation or getattr(p, "_seal", None) is not _SEAL
           or p.definitions_json != definitions for p in proofs):
        raise ValueError("Only current live replay proofs accepted.")
    roots, representatives, wl, assignments, witnesses = {}, [], {}, [], []
    searches = checks = fingerprints = 0
    for index, proof in enumerate(proofs):
        match = None
        if proof.construction_state in roots:
            anchor = roots[proof.construction_state]
            mapping = _verified_witness(proofs[anchor], proof)
            if mapping is None:
                raise ValueError("Root index did not provide exact equality.")
            checks += 1
            match = assignments[anchor]
            witnesses.append(dict(source=anchor, target=index, mapping=mapping))
        else:
            fp = candidate_fingerprint(proof.state)
            fingerprints += 1
            for representative in wl.get(fp, []):
                searches += 1
                mapping = find_labeled_graph_isomorphism(graphs[representative], graphs[index])
                if mapping is not None:
                    if not check_labeled_witness(proofs[representative].state, proof.state, mapping):
                        raise ValueError("Search returned an invalid structural witness.")
                    match = representative
                    witnesses.append(dict(source=representative, target=index, mapping=mapping))
                    break
            if match is None:
                match = index
                representatives.append(index)
                wl.setdefault(fp, []).append(index)
            roots[proof.construction_state] = index
        assignments.append(match)
    if _json(_trusted_definitions()) != definitions:
        raise ValueError("Definitions changed during discovery.")
    return dict(classes=len(representatives), exact_searches=searches, witness_checks=checks,
                fingerprints=fingerprints, assignments=assignments, witness_edges=witnesses,
                prediction_reuse_authorized=False)


def discover_verified_derivations(proofs):
    """Reuse ONLY genuine immutable in-memory replay proofs, never disk flags.

    Definitions/checker versions are rechecked for every batch. Graph encoding
    is included here; the benchmark reports encoding and search separately.
    """
    proofs = tuple(proofs)
    definitions = _json(_trusted_definitions())
    if any(type(p) is not VerifiedDerivation or getattr(p, "_seal", None) is not _SEAL
           or p.definitions_json != definitions for p in proofs):
        raise ValueError("Current immutable replay proofs required.")
    return _discover_verified(proofs, [p.state.to_graph() for p in proofs])


def discover_derivations(records):
    """Public boundary: persisted hashes/verified flags never bypass replay."""
    return discover_verified_derivations([verify_derivation(r) for r in records])


