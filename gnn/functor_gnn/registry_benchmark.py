"""Not a Contribution. Separate offline evidence costs from guarded runtime lookup.

Run: PYTHONPATH=gnn python3 -m functor_gnn.registry_benchmark
The one-second expensive evaluation is an ECONOMIC SIMULATION, not chemistry
or an authorization for a different evaluator. No sleep or prediction cache.
"""

from dataclasses import replace
import json
import math
from pathlib import Path
import tempfile
from time import perf_counter_ns

import torch

from .canonical_execution import CANONICAL_PREPROCESSING_VERSION
from .commit_store import CommitStore
from .equivalence import EquivalenceContext
from .equivalence_policy import ProjectionEquivalencePolicy, ReuseRequest, projection_definition_digest
from .equivalence_registry import EquivalenceRegistry, candidate_fingerprint
from .model import FunctorGNN
from .molecular_state import AtomState
from .projection import get_projection
from .reuse_analysis import _median_ns
from .reuse_benchmark import controlled_states
from .reuse_validation import deterministic_validation_environment, execution_environment, prepare_execution


def break_even(setup_ns, evaluation_ns, hit_ns):
    """Strict positive savings: N*(evaluation-hit) > setup. No savings if F<=H."""
    if any(not math.isfinite(v) or v < 0 for v in (setup_ns, evaluation_ns, hit_ns)):
        raise ValueError("Economic cost assumptions must be finite and nonnegative.")
    saved = evaluation_ns - hit_ns
    return dict(evaluation_ns=evaluation_ns, guarded_lookup_ns=hit_ns,
                per_hit_savings_ns=saved, setup_ns=setup_ns,
                minimum_hits_for_positive_savings=math.floor(setup_ns / saved) + 1 if saved > 0 else None)


def measure_registry_costs(*, samples=7, lookup_iterations=100):
    if type(samples) is not int or samples < 1 or type(lookup_iterations) is not int or lookup_iterations < 1:
        raise ValueError("Positive integer measurement parameters required.")
    states = controlled_states()
    with deterministic_validation_environment(), torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as temp:
        torch.manual_seed(123)
        model = FunctorGNN(in_dim=13).eval()
        store = CommitStore(Path(temp) / "commits")
        commit = store.commit(model)
        projection = get_projection("assay_charge")
        digest = projection_definition_digest(projection)
        policy = ProjectionEquivalencePolicy("registry-benchmark", "1", projection.projection_id,
                                             digest, "contains_hetero_atom")
        request = ReuseRequest(EquivalenceContext(
            task=policy.task, projection_id=projection.projection_id, projection_digest=digest,
            model_commit=commit, seed=42), CANONICAL_PREPROCESSING_VERSION, "single-thread-cpu-v1")
        scope = dict(policy=policy, request=request, projection=projection, store=store, model_config=model.config)
        registry = EquivalenceRegistry(**scope)
        class_ids, certification_times = [], []
        for state in states:
            start = perf_counter_ns()
            class_ids.append(registry.certify(state))
            certification_times.append(perf_counter_ns() - start)
        path = Path(temp) / "registry.json"
        start = perf_counter_ns()
        registry.save(path)
        save_ns = perf_counter_ns() - start
        start = perf_counter_ns()
        loaded = EquivalenceRegistry.load_verified(path, **scope)
        load_ns = perf_counter_ns() - start
        start = perf_counter_ns()
        session = loaded.open_runtime()
        activation_ns = perf_counter_ns() - start

        def lookup(state):
            return session.lookup(state, request=request, policy=policy, projection=projection)

        decisions = [lookup(s) for s in states]
        known = states[25]  # nine-atom ethanol member; same case as previous study
        unknown = replace(known, bonds=tuple(reversed(known.bonds)))
        if unknown in states:
            raise ValueError("Unknown-member probe unexpectedly belongs to the certified set.")
        miss = replace(known, atoms=(AtomState("F"),) + known.atoms[1:])
        if lookup(unknown).status != "needs_certification":
            raise ValueError("Unknown isomorphic probe must not be authorized.")
        lookup_ns = _median_ns(lambda: lookup(known), samples=samples, iterations=lookup_iterations)
        unknown_ns = _median_ns(lambda: lookup(unknown), samples=samples, iterations=5)
        miss_ns = _median_ns(lambda: lookup(miss), samples=samples, iterations=5)
        fingerprint_ns = _median_ns(lambda: candidate_fingerprint(known), samples=samples, iterations=20)
        with torch.no_grad():
            canonical = prepare_execution(known, projection, "canonical")[:3]
            forward_ns = _median_ns(lambda: model(*canonical), samples=samples, iterations=100)
            legacy_ns = _median_ns(lambda: model(*prepare_execution(known, projection, "legacy")[:3]),
                                   samples=samples, iterations=50)
            canonical_full_ns = _median_ns(
                lambda: model(*prepare_execution(known, projection, "canonical")[:3]), samples=samples)
        certificate_count = sum(len(record["members"]) for record in registry.to_dict()["classes"])
        total_setup = sum(certification_times) + save_ns + load_ns + activation_ns
        incremental_setup = certification_times[25] + activation_ns
        offline_forward_executions = 8 * len(states) + 4 * certificate_count
        expensive_evaluation_ns = 1_000_000_000
        # Charge the expensive evaluator for EVERY replay as well as every hit
        # avoided. Retaining measured GNN overhead slightly double-counts its
        # cheap forwards: an explicit conservative overhead estimate, not a fit.
        expensive_setup = total_setup + offline_forward_executions * expensive_evaluation_ns
        expensive_incremental_setup = incremental_setup + 8 * expensive_evaluation_ns
        return dict(
            benchmark_version="offline-registry-costs-v1",
            scope="toy-permutation-enriched-no-prediction-cache",
            environment=execution_environment(), model_config=model.config,
            initialization_seed=123, permutation_seed=2026,
            representations=44, classes=len(set(class_ids)), unique_admitted_states=certificate_count,
            known_members_authorized=sum(d.prediction_reuse_authorized for d in decisions),
            duplicate_representation_opportunities=len(class_ids) - len(set(class_ids)),
            unknown_isomorphic_status=lookup(unknown).status,
            offline=dict(
                attempted_admissions=44, certification_total_ns=sum(certification_times),
                per_attempt_ns=certification_times, save_ns=save_ns, load_reverification_ns=load_ns,
                activation_ns=activation_ns, serialized_registry_bytes=path.stat().st_size,
                whole_registry_setup_ns=total_setup,
                protocol_forward_executions_certify_and_reload=offline_forward_executions,
                incremental_ethanol_admission_plus_activation_ns=incremental_setup),
            runtime_ns=dict(
                known_guarded_lookup=lookup_ns, unknown_isomorphic_candidate_check=unknown_ns,
                non_equivalent_miss=miss_ns, candidate_fingerprint_only=fingerprint_ns,
                prepared_gnn_forward=forward_ns, legacy_preparation_plus_forward=legacy_ns,
                canonical_preparation_plus_forward=canonical_full_ns),
            measurement_method=f"Offline one observed run; runtime warm median of {samples} batches; "
                               f"known lookup batches={lookup_iterations}, unknown/miss=5, fingerprint=20, forward=100.",
            economics=dict(
                current_prepared_gnn=break_even(total_setup, forward_ns, lookup_ns),
                current_unprepared_canonical_gnn=break_even(total_setup, canonical_full_ns, lookup_ns),
                legacy_unprepared_cost_reference_only=break_even(total_setup, legacy_ns, lookup_ns),
                simulated_one_second_evaluation=break_even(expensive_setup, expensive_evaluation_ns, lookup_ns),
                incremental_prepared_gnn=break_even(incremental_setup, forward_ns, lookup_ns),
                incremental_simulated_one_second=break_even(expensive_incremental_setup, expensive_evaluation_ns, lookup_ns)),
            assumptions="Known admitted schema-1 state objects; input parsing/chemistry encoding excluded. "
                        "Lookup includes live environment, file stamps, exact full-state equality and scope guards, "
                        "but no result retrieval/integrity check, invalidation-triggered reload, or miss certification. "
                        "No canonicalization/forward at runtime; exact isomorphism for unseen candidates only. "
                        "Prepared forward excludes all preparation; raw baselines include graph construction. "
                        "Canonical raw baseline is numerically matched; legacy is a cost reference only, "
                        "not bitwise interchangeable with canonical outputs. "
                        "Economic simulation charges one second to each of the 8 certification and 4 reload replays "
                        "per relevant entry, plus all measured GNN setup as a conservative overhead estimate. "
                        "The one-second evaluator is a hypothetical cost only, NOT a verified molecular evaluation. "
                        "An actual different evaluator needs its own independently checked evidence.",
        )


if __name__ == "__main__":
    print(json.dumps(measure_registry_costs(), indent=2))
