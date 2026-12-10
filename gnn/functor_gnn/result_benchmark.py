"""Not a Contribution. Actual experimental cache I/O, no scientific simulation.

Run: PYTHONPATH=gnn python3 -m functor_gnn.result_benchmark
The expensive evaluator is only time.sleep + the SAME certified GNN; no new
molecular endpoint is evaluated or authorized. A separately reported cost model
charges the original offline protocol for hypothetical expensive replays too.
"""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import time
from time import perf_counter_ns

import torch

from .canonical_execution import CANONICAL_PREPROCESSING_VERSION
from .certified_results import CertifiedResultStore, ExecutionLease
from .commit_store import CommitStore
from .equivalence import EquivalenceContext
from .equivalence_policy import ProjectionEquivalencePolicy, ReuseRequest, projection_definition_digest
from .equivalence_registry import EquivalenceRegistry, _json, _digest
from .model import FunctorGNN
from .projection import get_projection
from .registry_benchmark import break_even
from .reuse_analysis import _median_ns
from .reuse_benchmark import controlled_states
from .reuse_validation import deterministic_validation_environment, prepare_execution, execution_environment


def evaluate_prepared(model, prepared, delay_s=0.):
    """Latency-only emulator: never changes the model's deterministic output."""
    if delay_s:
        time.sleep(delay_s)
    with torch.no_grad():
        logits = model(*prepared)
        probs = torch.softmax(logits, dim=-1)
    return dict(raw_logits_hex=logits.numpy().tobytes().hex(), raw_shape=list(logits.shape),
                prediction=dict(predicted_class=int(probs.argmax()),
                                logits=[round(float(v), 8) for v in logits.tolist()],
                                probs=[round(float(v), 8) for v in probs.tolist()]))


def measure_result_store(*, samples=7, iterations=50, simulated_delay_s=.01):
    if (type(samples) is not int or samples < 1 or type(iterations) is not int or iterations < 1
            or not 0 <= simulated_delay_s <= 1):
        raise ValueError("Invalid benchmark parameters.")
    states = controlled_states()
    with deterministic_validation_environment(), torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as temp:
        torch.manual_seed(123)
        model = FunctorGNN(in_dim=13).eval()
        commits = CommitStore(Path(temp) / "commits")
        commit = commits.commit(model)
        projection = get_projection("assay_charge")
        request = ReuseRequest(EquivalenceContext(
            task="contains_hetero_atom", projection_id=projection.projection_id,
            projection_digest=projection_definition_digest(projection), model_commit=commit, seed=42),
            CANONICAL_PREPROCESSING_VERSION, "single-thread-cpu-v1")
        policy = ProjectionEquivalencePolicy("actual-result-study", "1", projection.projection_id,
                                             request.context.projection_digest, request.context.task)
        registry = EquivalenceRegistry(policy=policy, request=request, projection=projection,
                                       store=commits, model_config=model.config)
        start = perf_counter_ns()
        for state in states:
            registry.certify(state)
        certification_ns = perf_counter_ns() - start
        registry_path = Path(temp) / "registry.json"
        start = perf_counter_ns()
        registry.save(registry_path)
        loaded = EquivalenceRegistry.load_verified(
            registry_path, policy=policy, request=request, projection=projection,
            store=commits, model_config=model.config)
        lease = ExecutionLease.open(loaded.open_runtime())
        reload_activation_ns = perf_counter_ns() - start
        scope = dict(request=request, policy=policy, projection=projection)
        prepared = [prepare_execution(state, projection, "canonical")[:3] for state in states]
        cache = CertifiedResultStore(Path(temp) / "results", lease)
        authenticated = CertifiedResultStore(Path(temp) / "authenticated", lease, authentication_key=b"benchmark-fixture-only-key-000000")
        full = CertifiedResultStore(cache.directory, lease, exact_record_fast_path=False)
        start = perf_counter_ns()
        seen = set()
        for state in states:
            decision = lease.session.lookup(state, **scope)
            if decision.class_id not in seen:
                assert cache.put_certified(state, **scope).status == "stored"
                assert authenticated.put_certified(state, **scope).status == "stored"
                seen.add(decision.class_id)
        population_ns = perf_counter_ns() - start
        known = states[25]
        decision = lease.session.lookup(known, **scope)
        path = cache._path(decision.class_id)
        record_bytes, record = cache._read(path)
        # Populate both independent verification anchors before timing warm paths.
        assert cache.get(known, **scope).status == full.get(known, **scope).status == "hit"
        assert authenticated.get(known, **scope).authenticated_writer
        empty = CertifiedResultStore(Path(temp) / "empty", lease)
        timer = lambda function, count=iterations: _median_ns(function, samples=samples, iterations=count)
        costs = dict(
            actual_disk_hit=timer(lambda: cache.get(known, **scope)),
            full_verification_hit=timer(lambda: full.get(known, **scope)),
            hmac_disk_hit=timer(lambda: authenticated.get(known, **scope)),
            certified_storage_miss=timer(lambda: empty.get(known, **scope)),
            read_and_json_parse_only=timer(lambda: cache._read(path)),
            exact_record_verification_only=timer(lambda: cache._verify_record(record, decision, record_bytes)),
            full_hash_provenance_verification_only=timer(lambda: full._verify_record(record, decision, record_bytes)),
            pre_or_post_invalidation_guard=timer(lease.valid),
            atomic_populate_with_fsync=timer(lambda: cache.put_certified(known, **scope), 3),
            prepared_gnn_evaluation=timer(lambda: evaluate_prepared(model, prepared[25])),
            delayed_same_gnn_evaluation=timer(
                lambda: evaluate_prepared(model, prepared[25], simulated_delay_s), 1),
        )

        def run_stream(directory, delay_s):
            target = CertifiedResultStore(Path(temp) / directory, lease)
            outcomes = dict(hit=0, miss=0, evaluations=0, fills=0)
            start = perf_counter_ns()
            for state, frame in zip(states, prepared):
                outcome = target.get(state, **scope)
                if outcome.status == "miss":
                    outcomes["miss"] += 1
                    payload = evaluate_prepared(model, frame, delay_s)
                    outcomes["evaluations"] += 1
                    assert target.put_result(state, payload, **scope).status == "stored"
                    outcomes["fills"] += 1
                elif outcome.status == "hit":
                    outcomes["hit"] += 1
                    assert outcome.payload == evaluate_reference[state]
                else:
                    raise ValueError("Unexpected cache stream outcome: " + outcome.status)
            outcomes["elapsed_ns"] = perf_counter_ns() - start
            return outcomes

        evaluate_reference = {s: evaluate_prepared(model, p) for s, p in zip(states, prepared)}
        start = perf_counter_ns()
        for frame in prepared:
            evaluate_prepared(model, frame)
        prepared_uncached_ns = perf_counter_ns() - start
        start = perf_counter_ns()
        for frame in prepared:
            evaluate_prepared(model, frame, simulated_delay_s)
        delayed_uncached_ns = perf_counter_ns() - start
        prepared_stream = run_stream("prepared-stream", 0.)
        delayed_stream = run_stream("delayed-stream", simulated_delay_s)
        # Warm real hits read all 44 disk records again; no replay/model evaluation.
        start = perf_counter_ns()
        warm_hits = [cache.get(s, **scope) for s in states]
        warm_stream_ns = perf_counter_ns() - start
        assert all(o.status == "hit" for o in warm_hits)
        corrupt = json.loads(path.read_text())
        corrupt["body"]["payload"]["raw_logits_hex"] = "wrong"
        path.write_text(_json(corrupt))
        assert cache.get(known, **scope).status == "corrupt"
        costs["corrupted_record_rejection"] = timer(lambda: cache.get(known, **scope), 5)
        cache.put_certified(known, **scope)
        stale = json.loads(path.read_text())
        stale["body"]["provenance"]["source_evidence_digest"] = "stale"
        stale["body_sha256"] = _digest(stale["body"])
        path.write_text(_json(stale))
        assert cache.get(known, **scope).status == "stale"
        costs["stale_evidence_rejection"] = timer(lambda: cache.get(known, **scope), 5)
        cache.put_certified(known, **scope)
        wrong_scope = dict(scope, request=replace(request, execution_version="stale"))
        costs["context_rejection"] = timer(lambda: cache.get(known, **wrong_scope))
        environment = execution_environment()
        weights_path = commits.store_dir / f"{commit}.pt"
        weights_path.touch()
        start = perf_counter_ns()
        assert cache.get(known, **scope).status == "invalidated"
        costs["first_file_invalidation_detection"] = perf_counter_ns() - start
        costs["expired_lease_rejection"] = timer(lambda: cache.get(known, **scope))
        unique = len(set(states))
        # Full execution input bytes and layout, not a fingerprint. These keys
        # are compared exactly; this is an investigation, not a new admission rule.
        exact_frames = {
            tuple((str(t.dtype), str(t.device), tuple(t.shape), tuple(t.stride()),
                   t.contiguous().numpy().tobytes()) for t in frame)
            for frame in prepared
        }
        replay_count = 8 * len(states) + 4 * unique
        setup = certification_ns + reload_activation_ns + population_ns
        # The latency wrapper itself adds no scientific semantics. Also show a
        # conservative extrapolation charging EVERY offline replay for the delay.
        measured_delay_ns = max(0., costs["delayed_same_gnn_evaluation"] - costs["prepared_gnn_evaluation"])
        expensive_setup = setup + replay_count * measured_delay_ns
        return dict(
            benchmark_version="certified-result-store-v1", environment=environment,
            initialization_seed=123, permutation_seed=2026,
            representations=44, classes=11, admitted_unique_states=unique,
            records_sha256=11, records_hmac=11, warm_hits=len(warm_hits),
            offline_ns=dict(certification=certification_ns, save_reload_activation=reload_activation_ns,
                            population_both_modes=population_ns, total=setup),
            warm_cost_ns=costs,
            streams=dict(prepared_uncached_ns=prepared_uncached_ns, prepared_cold_cache=prepared_stream,
                         delayed_uncached_ns=delayed_uncached_ns, delayed_cold_cache=delayed_stream,
                         populated_warm_cache_ns=warm_stream_ns),
            economics=dict(
                prepared=break_even(setup, costs["prepared_gnn_evaluation"], costs["actual_disk_hit"]),
                latency_only_simulation=break_even(
                    setup, costs["delayed_same_gnn_evaluation"], costs["actual_disk_hit"]),
                charging_offline_delays=break_even(
                    expensive_setup, costs["delayed_same_gnn_evaluation"], costs["actual_disk_hit"])),
            offline_reduction_investigation=dict(
                current_replay_evaluations=replay_count,
                duplicate_attempts=len(states)-unique,
                exact_dedup_replay_evaluations=8*unique+4*unique,
                potential_replays_saved_by_exact_dedup=8*(len(states)-unique),
                exact_unique_execution_frames=len(exact_frames),
                representative_frame_protocol_potential_replays=12*len(exact_frames),
                current_canonicalizations_per_new_pair=8,
                independent_phase_preparation_lower_bound_per_pair=4,
                status="Neither replay nor preprocessing checks were removed. Exact dedup needs live binding checks; "
                       "phase-local immutable prepared frames need a separately reviewed verifier version. "
                       "A future representative-frame certificate could replay only unique frames while "
                       "independently re-deriving and comparing every member input byte/layout/context; "
                       "this is NOT an implemented substitute for current per-member replay. "
                       "Authenticating a file is not a substitute for independent numerical replay."),
            simulated_delay_seconds=simulated_delay_s,
            measured_incremental_delay_ns=measured_delay_ns,
            method=f"Offline single run; warm median of {samples} batches (default {iterations} operations). "
                   "Cold streams measured once; no timing assertions in tests.",
            limitations="No chemical simulation: delay + unchanged certified GNN outputs only. "
                        "Prepared frames/state construction excluded from steady-state costs for both baselines. "
                        "Warm filesystem, local atomic files, process-serialized operations, no evictions. "
                        "Full exact state and pre/post live guards precede/follow result I/O. "
                        "Offline delay extrapolation charges the measured incremental wrapper latency, "
                        "not merely the requested sleep (OS scheduling can overshoot). "
                        "SHA-only is not writer authentication; HMAC key here is a public benchmark fixture. "
                        "Do not transfer these certificates or measured costs to an actual molecular evaluator.",
        )


if __name__ == "__main__":
    print(json.dumps(measure_result_store(), indent=2))
