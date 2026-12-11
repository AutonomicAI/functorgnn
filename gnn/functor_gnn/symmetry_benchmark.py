"""Not a Contribution under Apache-2.0; proprietary to this session.

Run: PYTHONPATH=gnn python3 -m functor_gnn.symmetry_benchmark
Same chemical configurations for linear exact, WL-indexed and orbit-pruned
construction. Counting, generation, memory probing and independent offline
certification are separately timed. No prediction evaluation/caching occurs.
"""

from dataclasses import replace
import gc
import json
import platform
import statistics
import sys
from time import perf_counter_ns
import tracemalloc

import torch

from .finite_group import FiniteGroup, burnside, polya_inventory, cycle_index
from .chemical_symmetry import (benzene_problem, tetrahedral_problem, chon_problem,
                               construct_configuration, plan_orbits, construct_representatives,
                               deduplicate, check_site_witness, lift_witness, CONSTITUTION)
from .symmetry_evidence import create_symmetry_record, verify_symmetry_record, definitions, load_problem

BENCHMARK_VERSION = "chemical-orbit-pruning-comparison-v1"


def _timed(function, samples):
    function()  # Explicit warm-up; not a cold-cache result.
    timings = []
    for _ in range(samples):
        start = perf_counter_ns()
        result = function()
        timings.append(perf_counter_ns()-start)
    return result, statistics.median(timings)


def _peak(function):
    gc.collect()
    tracemalloc.start()
    try:
        function()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def run_strategy(problem, strategy):
    if strategy not in ("linear_exact", "wl_indexed", "symmetry_pruned"):
        raise ValueError("Unknown enumeration strategy.")
    if strategy == "symmetry_pruned":
        plan, states, found = construct_representatives(problem)
        configs = plan.representatives
        witness_checks = len(plan.witnesses)
    else:
        configs = problem.configurations()
        states = tuple(construct_configuration(problem, c) for c in configs)
        found = deduplicate(problem, configs, states, indexed=strategy == "wl_indexed")
        witness_checks = 0
    # Partition is expressed on the full cheap configuration domain for exact
    # cross-strategy correctness, not merely equality of total class counts.
    canonical = {configs[i].labels: found["assignments"][i] for i in range(len(configs))}
    if strategy == "symmetry_pruned":
        assignment = {c.labels: canonical[r.labels] for c, r, _ in plan.witnesses}
    else:
        assignment = canonical
    classes = {}
    for config, group in assignment.items():
        classes.setdefault(group, []).append(config)
    partition = tuple(sorted(tuple(sorted(members)) for members in classes.values()))
    return dict(structures_generated=len(states), unique_contract_classes=found["classes"],
                exact_isomorphism_searches=found["exact_searches"],
                exact_graph_witness_checks=found["explicit_graph_checks"],
                site_witness_checks=witness_checks, fingerprint_calls=found["fingerprint_calls"],
                live_discovery_graph_tensor_bytes=found["live_discovery_graph_tensor_bytes"], partition=partition)


def measure_symmetry(*, samples=3, include_large=True):
    if type(samples) is not int or not 1 <= samples <= 20 or type(include_large) is not bool:
        raise ValueError("Bounded positive samples and explicit workload selection required.")
    cases = [("benzene_dichloro", benzene_problem, 3, 3),
             ("tetrahedral_S4_constitution", lambda: tetrahedral_problem(False), 1, 1),
             ("tetrahedral_A4_oriented", lambda: tetrahedral_problem(True), 2, 1),
             ("CHON_C4_OH2", chon_problem, 4, 4)]
    if include_large:
        cases.append(("CHON_C8_OH4", lambda: chon_problem(8, 4), 38, 38))
    reports = []
    for name, factory, expected, expected_constitutional in cases:
        problem, recognition_ns = _timed(factory, samples)
        domain = problem.configurations()
        group = problem.action.group
        _, group_check_ns = _timed(lambda: FiniteGroup(group.degree, group.elements), samples)
        _, action_check_ns = _timed(lambda: load_problem(problem.to_dict()), samples)
        predicted, polya_ns = _timed(lambda: polya_inventory(group, problem.counts), samples)
        fixed, burnside_ns = _timed(lambda: burnside(group, tuple(c.labels for c in domain)), samples)
        plan, plan_ns = _timed(lambda: plan_orbits(problem), samples)
        _, witness_ns = _timed(lambda: [check_site_witness(problem.action, c, r, p) for c, r, p in plan.witnesses], samples)
        representative_states, representative_construction_ns = _timed(
            lambda: tuple(construct_configuration(problem, c) for c in plan.representatives), samples)
        # No construction inside this witness-check timing: all states pre-built.
        source_states = {c: construct_configuration(problem, c) for c in domain}
        target_states = dict(zip(plan.representatives, representative_states))
        _, lifted_ns = _timed(lambda: [lift_witness(problem, c, r, p, source_states[c], target_states[r])
                                      for c, r, p in plan.witnesses], samples)
        record, record_ns = _timed(lambda: create_symmetry_record(problem), samples)
        proof, check_ns = _timed(lambda: verify_symmetry_record(record), samples)
        strategies, partitions = {}, []
        for strategy in ("linear_exact", "wl_indexed", "symmetry_pruned"):
            result, elapsed = _timed(lambda: run_strategy(problem, strategy), samples)
            peak = _peak(lambda: run_strategy(problem, strategy))
            partitions.append(result.pop("partition"))
            strategies[strategy] = dict(**result, warm_median_ns=elapsed, peak_python_traced_bytes=peak)
        # Independently establish graph-only count, intentionally separated from
        # oriented site semantics: A4's two classes collapse in schema-1 graphs.
        unoriented = replace(problem, action=replace(problem.action, mode=CONSTITUTION))
        graph_only = deduplicate(unoriented, domain, tuple(source_states[c] for c in domain), indexed=True)["classes"]
        if (not all(part == partitions[0] for part in partitions) or predicted != fixed or predicted != expected
                or proof.group_orbits != expected or proof.structural_contract_classes != expected
                or graph_only != expected_constitutional):
            raise ValueError("Strategies/counting/independent verification disagree with established classes.")
        signatures = [dict(cycles=list(signature), coefficient=[coefficient.numerator, coefficient.denominator])
                      for signature, coefficient in cycle_index(group)]
        reports.append(dict(
            workload=name, production=problem.production, mode=problem.action.mode,
            configurations=len(domain), group_order=len(group.elements),
            independently_established_orbit_count=expected, polya_orbits=predicted, burnside_orbits=fixed,
            constitutional_graph_classes=graph_only,
            ideal_oriented_classes=expected if problem.action.mode != CONSTITUTION else None,
            chemical_stereoisomers_enumerated=False, cycle_index=signatures,
            partition_agreement=True, strategies=strategies,
            ns=dict(template_recognition_including_group_setup=recognition_ns, explicit_group_check=group_check_ns,
                    full_action_and_problem_check=action_check_ns, polya_inventory_count_only=polya_ns,
                    burnside_explicit_count_only=burnside_ns, orbit_plan_no_molecules=plan_ns,
                    site_witness_checks_only=witness_ns, representative_construction_only=representative_construction_ns,
                    lifted_graph_witness_checks_only=lifted_ns, persisted_record_construction=record_ns,
                    independent_offline_record_check=check_ns),
            independent_offline_check_counts=dict(explicit_graph_witness_checks=proof.explicit_graph_witness_checks,
                                                  fallback_exact_searches=proof.fallback_exact_searches),
            evidence_payload_bytes=len(record.payload_json.encode()),
            symmetry_vs_linear_generation_speedup=strategies["linear_exact"]["warm_median_ns"]/strategies["symmetry_pruned"]["warm_median_ns"],
            symmetry_vs_wl_generation_speedup=strategies["wl_indexed"]["warm_median_ns"]/strategies["symmetry_pruned"]["warm_median_ns"],
        ))
    return dict(benchmark_version=BENCHMARK_VERSION, definitions=definitions(),
                environment=dict(python=sys.version, platform=platform.platform(), machine=platform.machine(),
                                 torch=str(torch.__version__), threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads()),
                protocol=dict(samples=samples, warm_median=True, memory_measured_in_separate_untimed_runs=True,
                              memory_scope="tracemalloc Python peak; additional live graph tensor bytes reported separately, not process RSS or total native peak",
                              workloads="Same complete fixed-inventory domain in all three strategies; only CHON uses existing Pure Variant tree grammar",
                              counting_is_not_generation=True,
                              symmetry_generation="Enumerates all cheap site strings, constructs only canonical orbit representatives, exact WL fallback among them",
                              offline_verification="Separate; reconstructs ALL members, checks explicit atom maps and replays representative CHON derivations",
                              numerical_certification="Not invoked or reduced; no predictions or expensive evaluations simulated"),
                prediction_reuse_authorized=False, numerical_replay_reduction_authorized=False, cases=reports)


if __name__ == "__main__":
    print(json.dumps(measure_symmetry(), indent=2))
