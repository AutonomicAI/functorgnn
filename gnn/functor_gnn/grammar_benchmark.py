"""Not a Contribution. Grammar hints vs exact/WL structural discovery only.

Run: PYTHONPATH=gnn python3 -m functor_gnn.grammar_benchmark
No grammar identity, invariant, taxonomy, or discovery result authorizes caching.
"""

from dataclasses import replace
import json
import statistics
from time import perf_counter_ns

import torch

from .chemical_grammar import (
    AtomTerm, JoinTerm, JoinPorts, MoleculeTerm, ReindexMap, construct,
    inventory, valence_invariant,
)
from .chemical_taxonomy import example_ontology, motif_memberships
from .equivalence import find_labeled_graph_isomorphism
from .equivalence_registry import candidate_fingerprint


def example_terms():
    c, o, n = AtomTerm("C"), AtomTerm("O"), AtomTerm("N")
    cc = JoinTerm(c, c, JoinPorts(0, 0))
    co = JoinTerm(c, o, JoinPorts(0, 0))
    return dict(
        methane=MoleculeTerm(c), water=MoleculeTerm(o), ammonia=MoleculeTerm(n),
        ethane=MoleculeTerm(cc),
        ethene=MoleculeTerm(JoinTerm(c, c, JoinPorts(0, 0, "double"))),
        ethyne=MoleculeTerm(JoinTerm(c, c, JoinPorts(0, 0, "triple"))),
        methanol=MoleculeTerm(co),
        ethanol=MoleculeTerm(JoinTerm(cc, o, JoinPorts(1, 0))),
        dimethyl_ether=MoleculeTerm(JoinTerm(co, c, JoinPorts(1, 0))),
        methanal=MoleculeTerm(JoinTerm(c, o, JoinPorts(0, 0, "double"))),
        ethanol_other_recipe=MoleculeTerm(JoinTerm(c, co, JoinPorts(0, 0))),
    )


def discover(candidates, graphs, strategy):
    """Recipe hints order candidates; WL fallback avoids derivation false negatives.

    Every accepted representative has an independently tested exact isomorphism
    witness. This function never calls a registry admission or result-store API.
    """
    if strategy not in ("linear", "wl", "grammar_then_wl"):
        raise ValueError("Unknown discovery strategy.")
    representatives, wl_index, hint_index, assignments = [], {}, {}, []
    exact_checks = fingerprint_calls = hint_matches = fallbacks = 0
    for index, candidate in enumerate(candidates):
        tried, match, fp = set(), None, None

        def check(indices):
            nonlocal exact_checks
            for representative in indices:
                if representative in tried:
                    continue
                tried.add(representative)
                exact_checks += 1
                if find_labeled_graph_isomorphism(graphs[representative], graphs[index]) is not None:
                    return representative
            return None

        if strategy == "linear":
            match = check(representatives)
        elif strategy == "grammar_then_wl":
            match = check(hint_index.get(candidate.construction_identity, []))
            if match is not None:
                hint_matches += 1
        if match is None and strategy != "linear":
            fallbacks += strategy == "grammar_then_wl"
            fp = candidate_fingerprint(candidate.state)
            fingerprint_calls += 1
            match = check(wl_index.get(fp, []))
        if match is None:
            match = index
            representatives.append(index)
            if strategy != "linear":
                wl_index.setdefault(fp, []).append(index)
        bucket = hint_index.setdefault(candidate.construction_identity, [])
        if match not in bucket:
            bucket.append(match)
        assignments.append(match)
    return dict(classes=len(representatives), exact_checks=exact_checks,
                fingerprint_calls=fingerprint_calls, hint_matches=hint_matches,
                fallbacks=fallbacks, assignments=assignments)


def measure_grammar(*, samples=5):
    if type(samples) is not int or samples < 1:
        raise ValueError("Positive integer samples required.")
    terms = example_terms()
    start = perf_counter_ns()
    originals = [construct(t) for t in terms.values()]
    construction_ns = perf_counter_ns() - start
    generator = torch.Generator().manual_seed(2026)
    candidates = []
    start = perf_counter_ns()
    for original in originals:
        candidates.append(original)
        for _ in range(3):
            p = tuple(torch.randperm(len(original.state.atoms), generator=generator).tolist())
            candidates.append(original.reindex(ReindexMap(p)))
    variant_ns = perf_counter_ns() - start
    start = perf_counter_ns()
    graphs = [candidate.state.to_graph() for candidate in candidates]
    encoding_ns = perf_counter_ns() - start
    results = {}
    for strategy in ("linear", "wl", "grammar_then_wl"):
        discover(candidates, graphs, strategy)  # warmup
        timings = []
        for _ in range(samples):
            start = perf_counter_ns()
            result = discover(candidates, graphs, strategy)
            timings.append(perf_counter_ns() - start)
        results[strategy] = dict(**result, median_ns=statistics.median(timings))
    if any(r["assignments"] != results["linear"]["assignments"] for r in results.values()):
        raise ValueError("Index strategy changed the exact partition.")
    # A forged shared identity between constitutional isomers must not merge them.
    ethanol, ether = originals[7], originals[8]
    forged = [ethanol, replace(ether, construction_identity=ethanol.construction_identity)]
    collision = discover(forged, [f.state.to_graph() for f in forged], "grammar_then_wl")
    ontology = example_ontology()
    start = perf_counter_ns()
    for _ in range(100):
        ontology.memberships(("group:alcohol",))
    taxonomy_ns = (perf_counter_ns() - start) / 100
    start = perf_counter_ns()
    for _ in range(100):
        motif_memberships(ethanol.state)
    motif_ns = (perf_counter_ns() - start) / 100
    return dict(
        benchmark_version="typed-grammar-discovery-v1", permutation_seed=2026,
        recipes=len(originals), candidates=len(candidates), structural_classes=results["linear"]["classes"],
        construction_ns=construction_ns, reindex_variants_ns=variant_ns,
        graph_encoding_ns=encoding_ns, ontology_membership_ns=taxonomy_ns,
        motif_classification_with_ontology_validation_ns=motif_ns,
        methods=results, forged_identity_classes=collision["classes"],
        invariant_all_closed_valences=all(valence_invariant(c.state) for c in candidates),
        ethanol_inventory=inventory(ethanol.state), ether_inventory=inventory(ether.state),
        unequal_recipe_ids_for_isomorphic_ethanol=originals[7].construction_identity != originals[10].construction_identity,
        scope="Pre-encoded graph structural discovery; no GNN, offline numerical certification, or cache authorization.",
        limitations="Candidate identity creation/construction and graph encoding are reported separately. "
                    "Timed discovery includes key computation, exact tests and fallback. Workload deliberately "
                    "repeats known recipes. Recipe hints are untrusted and incomplete. WL/exact search remains "
                    "necessary for independent derivations; no real-world prevalence/speedup claim. "
                    "Generic taxonomy membership is curated; the example classifier checks explicit "
                    "C-O-H/C-O-C patterns only, not molecular behavior.",
    )


if __name__ == "__main__":
    print(json.dumps(measure_grammar(), indent=2))
