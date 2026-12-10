"""Not a Contribution. Controlled, deliberately enriched representation benchmark.

Run: PYTHONPATH=gnn python3 -m functor_gnn.reuse_benchmark
No real cache, model training, dataset download, or chemical validation.
"""

from dataclasses import replace
import json
from pathlib import Path
import tempfile

import torch

from .chemistry import toy_molecule_dataset
from .canonical_execution import CANONICAL_PREPROCESSING_VERSION
from .commit_store import CommitStore
from .equivalence import EquivalenceContext, find_labeled_graph_isomorphism
from .equivalence_policy import ProjectionEquivalencePolicy, ReuseRequest, projection_definition_digest
from .model import FunctorGNN
from .molecular_state import MolecularState, BondState
from .projection import get_projection
from .reuse_validation import (
    authorize_inference_reuse, build_validation_artifact, deterministic_validation_environment,
    execution_environment,
)


def controlled_states(permutations=3):
    if type(permutations) is not int or permutations < 0:
        raise ValueError("permutations must be a nonnegative integer.")
    generator = torch.Generator().manual_seed(2026)
    states = []
    for graph in toy_molecule_dataset():
        original = MolecularState.from_graph(
            graph, stereochemistry="not_applicable", conformational_state_ref="fixture:static",
            environment_ref="fixture:vacuum", interaction_state_ref="fixture:no-target",
            temporal_state_ref="fixture:static",
        )
        states.append(original)
        for _ in range(permutations):
            order = torch.randperm(len(original.atoms), generator=generator).tolist()
            inverse = {old: new for new, old in enumerate(order)}
            states.append(replace(original, atoms=tuple(original.atoms[i] for i in order),
                                  bonds=tuple(BondState(inverse[b.source], inverse[b.target], b.kind)
                                              for b in original.bonds)))
    return states


def measure_reuse_opportunities(permutations=3, *, execution_order="legacy"):
    """Sequential first-representative comparison; no timing/speedup claim."""
    if execution_order not in ("legacy", "canonical"):
        raise ValueError("Unsupported execution order.")
    states = controlled_states(permutations)
    with deterministic_validation_environment(), tempfile.TemporaryDirectory() as directory:
        store = CommitStore(Path(directory) / "commits")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            model = FunctorGNN(in_dim=13)
        commit = store.commit(model)
        projection = get_projection("assay_charge")
        policy = ProjectionEquivalencePolicy(
            "controlled-computational", "1", projection.projection_id,
            projection_definition_digest(projection), "contains_hetero_atom")
        request = ReuseRequest(EquivalenceContext(
            task=policy.task, projection_id=projection.projection_id,
            projection_digest=policy.projection_digest, model_commit=commit, seed=42),
            CANONICAL_PREPROCESSING_VERSION if execution_order == "canonical" else "legacy-order-v1",
            "single-thread-cpu-v1")
        representatives = []
        structural = authorized = identical = numerically_different = 0
        pairs = []
        for index, state in enumerate(states):
            match = next(((i, old) for i, old in representatives
                          if find_labeled_graph_isomorphism(old.to_graph(), state.to_graph()) is not None), None)
            if match is None:
                representatives.append((index, state))
                continue
            old_index, old = match
            structural += 1
            identical += old.digest == state.digest
            inputs = dict(left=old, right=state, policy=policy, source=request, target=request,
                          projection=projection, store=store, model_config=model.config, execution_order=execution_order)
            artifact = build_validation_artifact(**inputs)
            numerical = artifact.to_dict()["payload"]["evidence"]
            prediction = numerical["runs"][0]["prediction"]
            grant = authorize_inference_reuse(artifact, source_prediction=prediction, **inputs)
            authorized += grant.prediction_reuse_authorized
            numerically_different += not numerical["pair_bitwise_equal"]
            pairs.append(dict(source_index=old_index, target_index=index,
                              authorized=grant.prediction_reuse_authorized,
                              pair_bitwise_equal=numerical["pair_bitwise_equal"]))
        return dict(
            benchmark_version="controlled-toy-permutations-v2", execution_order=execution_order,
            scope="deliberately-permutation-enriched-not-real-world-prevalence",
            dataset="11 restricted toy molecular graphs", model="untrained FunctorGNN",
            initialization_seed=123, permutation_seed=2026,
            execution_environment=execution_environment(), model_config=model.config,
            projection_id=projection.projection_id, projection_digest=policy.projection_digest,
            permutations_per_original=permutations, representations=len(states),
            structural_classes=len(representatives), structural_opportunities=structural,
            identical_state_repeats=identical,
            reordered_state_opportunities=structural - identical,
            authorized_opportunities=authorized, numerical_mismatches=numerically_different,
            structural_opportunity_fraction=structural / len(states),
            authorized_opportunity_fraction=authorized / len(states), pairs=pairs,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-order", choices=("legacy", "canonical"), default="legacy")
    args = parser.parse_args()
    print(json.dumps(measure_reuse_opportunities(execution_order=args.execution_order), indent=2))
