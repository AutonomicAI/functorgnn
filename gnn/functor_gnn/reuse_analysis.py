"""Not a Contribution. Operation-level numerical diagnosis and cost estimates.

Run: PYTHONPATH=gnn python3 -m functor_gnn.reuse_analysis
Timing is local, illustrative, and does NOT implement a cache or reusable grant.
"""

import json
import math
from pathlib import Path
import statistics
import tempfile
from time import perf_counter_ns

import torch

from .canonical_execution import CANONICAL_PREPROCESSING_VERSION
from .chemistry import toy_molecule_dataset
from .commit_store import CommitStore
from .equivalence import EquivalenceContext, find_labeled_graph_isomorphism
from .equivalence_policy import ProjectionEquivalencePolicy, ReuseRequest, projection_definition_digest
from .model import FunctorGNN
from .projection import get_projection
from .reuse_benchmark import controlled_states, measure_reuse_opportunities
from .reuse_validation import (
    authorize_inference_reuse, build_validation_artifact, deterministic_validation_environment,
    prepare_execution, execution_environment,
)


def _bits(tensor):
    return tensor.detach().contiguous().view(torch.int32)


def _difference(left, right):
    return dict(differing_float32_words=int((_bits(left) != _bits(right)).sum()),
                max_absolute_difference=float((left - right).abs().max()))


def trace_execution(model, state, projection, execution_order="legacy"):
    """Mirror individual model operations and check against the real forward."""
    x, adj, edge, perm = prepare_execution(state, projection, execution_order)
    scale = 1.0 + edge @ torch.tensor([0., 1., 2., .5])
    matrix = adj * scale
    stages = dict(features=x, normalized_adj=adj, edge_attr=edge, message_matrix=matrix)
    h = x
    with torch.no_grad():
        for i, layer in enumerate(model.layers):
            aggregate = matrix @ h
            affine = layer.linear(aggregate)
            h = torch.relu(affine)
            stages.update({f"layer{i}.aggregate": aggregate, f"layer{i}.affine": affine,
                           f"layer{i}.activation": h})
        stages["pool"] = h.mean(0)
        stages["logits"] = model.head(stages["pool"])
        if not torch.equal(_bits(stages["logits"]), _bits(model(x, adj, edge))):
            raise ValueError("Diagnostic trace no longer matches actual forward.")
    return stages, perm


def diagnose_pair(model, left, right, projection):
    if len(model.layers) != 2:
        raise ValueError("This diagnostic counterfactual study requires the two-layer fixture.")
    l, lp = trace_execution(model, left, projection)
    r, rp = trace_execution(model, right, projection)
    witness = find_labeled_graph_isomorphism(left.to_graph(), right.to_graph())
    if witness is None:
        raise ValueError("Diagnosis requires isomorphic graphs.")
    inverse = {old: new for new, old in enumerate(rp.tolist())}
    alignment = [inverse[witness[old]] for old in lp.tolist()]
    inverse_alignment = torch.argsort(torch.tensor(alignment))
    differences = {}
    for key, lv in l.items():
        rv = r[key]
        if key in ("normalized_adj", "message_matrix", "edge_attr"):
            rv = rv[alignment][:, alignment]
        elif key not in ("pool", "logits"):
            rv = rv[alignment]
        differences[key] = _difference(lv, rv)

    with torch.no_grad():
        restored_affine = model.layers[0].linear(r["layer0.aggregate"][alignment].contiguous())
        repeated = l["layer0.aggregate"][min(5, len(lp)-1):min(5, len(lp)-1)+1].repeat(len(lp), 1)
        repeated_affine = model.layers[0].linear(repeated)
        # Hold hidden values fixed to isolate permutation-sensitive reductions,
        # rather than attributing inherited affine error to graph aggregation.
        fixed_h = l["layer0.activation"][inverse_alignment]
        reordered_aggregate = (r["message_matrix"] @ fixed_h)[alignment]
        final_key = f"layer{len(model.layers)-1}.activation"
        reordered_pool = l[final_key][inverse_alignment].mean(0)
        restored_pool = r[final_key][alignment].mean(0)
    cl, _ = trace_execution(model, left, projection, "canonical")
    cr, _ = trace_execution(model, right, projection, "canonical")
    return dict(
        left_legacy_permutation=lp.tolist(), right_legacy_permutation=rp.tolist(),
        right_to_left_row_alignment=alignment,
        unaligned_prepared_tensors_equal=all(torch.equal(_bits(l[k]), _bits(r[k]))
                                            for k in ("features", "normalized_adj", "edge_attr")),
        aligned_stages=differences,
        first_aligned_difference=next((k for k, v in differences.items()
                                      if v["differing_float32_words"]), None),
        affine_after_restoring_row_order=_difference(l["layer0.affine"], restored_affine),
        identical_affine_input_rows_position_effect=_difference(repeated_affine[0], repeated_affine[-1]),
        fixed_hidden_layer1_aggregate_order_effect=_difference(l["layer1.aggregate"], reordered_aggregate),
        fixed_hidden_pool_order_effect=_difference(l["pool"], reordered_pool),
        pool_after_restoring_right_hidden_order=_difference(l["pool"], restored_pool),
        left_logits=l["logits"].tolist(), right_logits=r["logits"].tolist(),
        left_logits_hex=l["logits"].numpy().tobytes().hex(),
        right_logits_hex=r["logits"].numpy().tobytes().hex(),
        canonical_all_trace_stages_bitwise_equal=all(torch.equal(_bits(cl[k]), _bits(cr[k])) for k in cl),
    )


def _median_ns(function, *, samples=7, iterations=1):
    for _ in range(2):
        function()
    times = []
    for _ in range(samples):
        start = perf_counter_ns()
        for _ in range(iterations):
            function()
        times.append((perf_counter_ns() - start) / iterations)
    return statistics.median(times)


def estimate_runtime_costs(model, left, right, projection, store, *, samples=7):
    """One nine-atom ethanol case, warm medians, single-thread float32 CPU.

    Synthetic dictionary retrieval is only a lower bound on a FUTURE hit.
    It excludes key construction, applicability/invalidation checks, locking,
    persistence, and serialization. Current authorization always replays.
    """
    digest = projection_definition_digest(projection)
    policy = ProjectionEquivalencePolicy("cost-study", "1", projection.projection_id,
                                         digest, "contains_hetero_atom")
    commit = store.commit(model)
    request = ReuseRequest(EquivalenceContext(
        task=policy.task, projection_id=projection.projection_id, projection_digest=digest,
        model_commit=commit, seed=42), CANONICAL_PREPROCESSING_VERSION, "single-thread-cpu-v1")
    inputs = dict(left=left, right=right, policy=policy, source=request, target=request,
                  projection=projection, store=store, model_config=model.config, execution_order="canonical")
    artifact = build_validation_artifact(**inputs)
    prediction = artifact.to_dict()["payload"]["evidence"]["runs"][0]["prediction"]
    prepared = prepare_execution(right, projection, "canonical")[:3]
    legacy_prepared = prepare_execution(right, projection, "legacy")[:3]
    # No molecular keys/results are stored: only a synthetic lookup microprobe.
    probe = {"already-verified-key": b"synthetic-result"}
    with torch.no_grad():
        forward = _median_ns(lambda: model(*prepared), samples=samples, iterations=100)
        legacy_forward = _median_ns(lambda: model(*legacy_prepared), samples=samples, iterations=100)
        legacy_full = _median_ns(lambda: model(*prepare_execution(right, projection, "legacy")[:3]),
                                 samples=samples, iterations=50)
        canonical_prepare = _median_ns(lambda: prepare_execution(right, projection, "canonical"), samples=samples)
        build = _median_ns(lambda: build_validation_artifact(**inputs), samples=samples)
        verify = _median_ns(lambda: authorize_inference_reuse(
            artifact, source_prediction=prediction, **inputs), samples=samples)
        lookup = _median_ns(lambda: probe["already-verified-key"], samples=samples, iterations=20_000)
    setup = build + verify
    saved = forward - lookup
    return dict(
        case="ethanol 24->25, untrained seed-123 model",
        timing_method=f"median of {samples} warm samples; forward batches=100, legacy-full=50, lookup=20000",
        ns=dict(prepared_canonical_forward=forward, prepared_legacy_forward=legacy_forward,
                legacy_preprocess_plus_forward=legacy_full, canonical_preprocess=canonical_prepare,
                artifact_build=build, independent_authorization=verify,
                build_plus_authorization=setup, synthetic_precomputed_key_lookup=lookup),
        prepared_hit_savings_upper_bound_fraction=max(0., 1. - lookup / forward),
        unprepared_vs_legacy_savings_upper_bound_fraction=1. - (canonical_prepare + lookup) / legacy_full,
        hypothetical_prevalidated_prepared_hits_to_amortize_setup=math.ceil(setup / saved) if saved > 0 else None,
        assumptions="Future prevalidated prepared hits only; no deployable fast-hit authorization exists. "
                    "Lookup excludes key construction and all evidence invalidation/applicability costs. "
                    "Current authorization replays four forwards per call; build+authorization uses eight. "
                    "Canonicalization can dominate inference. No observed cache speedup is claimed.",
    )


def investigate():
    legacy = measure_reuse_opportunities()
    canonical = measure_reuse_opportunities(execution_order="canonical")
    with deterministic_validation_environment(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        model = FunctorGNN(in_dim=13).eval()
        states = controlled_states()
        # Retain the historical three even if another backend has no mismatch,
        # and include any additional failures on the current local backend.
        pairs = {(8, 9), (24, 25), (24, 27)}
        pairs.update((p["source_index"], p["target_index"]) for p in legacy["pairs"] if not p["authorized"])
        details = [dict(source_index=a, target_index=b,
                        molecule=toy_molecule_dataset()[a // 4]["graph_id"],
                        **diagnose_pair(model, states[a], states[b], get_projection("assay_charge")))
                   for a, b in sorted(pairs)]
        ethyne, _ = trace_execution(model, states[8], get_projection("assay_charge"))
        symmetry = dict(
            scope="diagnostic-only-within-ethyne-not-a-change-of-inference",
            first_aggregate_symmetric_carbon_rows=_difference(
                ethyne["layer0.aggregate"][0], ethyne["layer0.aggregate"][1]),
            first_aggregate_carbon_feature_values=[
                ethyne["layer0.aggregate"][i, [0, 12]].tolist() for i in (0, 1)],
            final_symmetric_hydrogen_rows=_difference(
                ethyne["layer1.activation"][2], ethyne["layer1.activation"][3]),
        )
        with tempfile.TemporaryDirectory() as directory:
            costs = estimate_runtime_costs(model, states[24], states[25], get_projection("assay_charge"),
                                           CommitStore(Path(directory) / "commits"))
        return dict(analysis_version="canonical-execution-study-v1",
                    execution_environment=execution_environment(),
                    legacy_benchmark=legacy, canonical_benchmark=canonical,
                    historical_and_current_failures=details, ethyne_internal_symmetry=symmetry, runtime_estimate=costs)


if __name__ == "__main__":
    print(json.dumps(investigate(), indent=2))
