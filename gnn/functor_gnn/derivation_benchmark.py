"""Not a Contribution. Derivation proof checking vs discovery vs numerical replay.

Run: PYTHONPATH=gnn python3 -m functor_gnn.derivation_benchmark
No numerical certification reduction or prediction reuse is enabled.
"""

from dataclasses import replace
import json
from pathlib import Path
import platform
import statistics
import tempfile
from time import perf_counter_ns

import torch

from .chemical_derivation import DerivationRecord, create_derivation, verify_derivation
from .derivation_discovery import _discover_verified, discover_derivations, discover_verified_derivations
from .chemical_grammar import ReindexMap, DerivedMolecule
from .equivalence_registry import EquivalenceRegistry
from .grammar_benchmark import example_terms, discover
from .canonical_execution import CANONICAL_PREPROCESSING_VERSION
from .commit_store import CommitStore
from .equivalence import EquivalenceContext
from .equivalence_policy import ProjectionEquivalencePolicy, ReuseRequest, projection_definition_digest
from .model import FunctorGNN
from .projection import get_projection
from .reuse_validation import deterministic_validation_environment


def _timed(function, samples):
    timings = []
    for _ in range(samples):
        start = perf_counter_ns()
        result = function()
        timings.append(perf_counter_ns()-start)
    return result, statistics.median(timings)


def measure_derivations(*, samples=3):
    if type(samples) is not int or samples < 1:
        raise ValueError("Positive sample count required.")
    terms = list(example_terms().values())
    generator = torch.Generator().manual_seed(2026)
    start = perf_counter_ns()
    records = []
    for term in terms:
        base = create_derivation(term)
        records.append(base)
        size = len(base.to_dict()["result"]["state"]["atoms"])
        for _ in range(3):
            p = ReindexMap(tuple(torch.randperm(size, generator=generator).tolist()))
            records.append(create_derivation(term, transformations=(p,)))
    generation_ns = perf_counter_ns()-start
    with tempfile.TemporaryDirectory() as directory:
        paths = [Path(directory) / f"derivation-{i}.json" for i in range(len(records))]
        start = perf_counter_ns()
        for path, record in zip(paths, records):
            record.save(path)
        save_ns = perf_counter_ns()-start
        loaded, parse_ns = _timed(lambda: [DerivationRecord.load(p) for p in paths], samples)
        proofs, replay_ns = _timed(lambda: [verify_derivation(r) for r in loaded], samples)
        start = perf_counter_ns()
        graphs = [proof.state.to_graph() for proof in proofs]
        graph_ns = perf_counter_ns()-start
        candidates = [DerivedMolecule(p.state, p.construction_identity, ()) for p in proofs]
        wl, wl_ns = _timed(lambda: discover(candidates, graphs, "wl"), samples)
        hinted, hinted_ns = _timed(lambda: discover(candidates, graphs, "grammar_then_wl"), samples)
        checked, checked_ns = _timed(lambda: _discover_verified(proofs, graphs), samples)
        if checked["assignments"] != wl["assignments"] or wl["assignments"] != hinted["assignments"]:
            raise ValueError("Derivation proof indexing changed the structural partition.")
        # Same real GNN certification protocol, with explicit synthetic known
        # context only for this independent cost probe; NEVER edit proof records.
        with deterministic_validation_environment(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            model = FunctorGNN(in_dim=13)
            store = CommitStore(Path(directory) / "commits")
            commit = store.commit(model)
            projection = get_projection("assay_charge")
            request = ReuseRequest(EquivalenceContext(
                task="contains_hetero_atom", projection_id=projection.projection_id,
                projection_digest=projection_definition_digest(projection), model_commit=commit, seed=42),
                CANONICAL_PREPROCESSING_VERSION, "single-thread-cpu-v1")
            policy = ProjectionEquivalencePolicy("derivation-cost-probe", "1", projection.projection_id,
                                                 request.context.projection_digest, request.context.task)
            states = [replace(proofs[i].state, stereochemistry="not_applicable",
                              conformational_state_ref="fixture:static", environment_ref="fixture:vacuum",
                              interaction_state_ref="fixture:no-target", temporal_state_ref="fixture:static")
                      for i in (28, 29)]
            admission_times = []
            for _ in range(samples):
                registry = EquivalenceRegistry(policy=policy, request=request, projection=projection,
                                               store=store, model_config=model.config)
                registry.certify(states[0])  # representative self-certification excluded
                start = perf_counter_ns()
                registry.certify(states[1])  # STILL 4 generation + 4 independent replay forwards
                admission_times.append(perf_counter_ns()-start)
        return dict(
            benchmark_version="persisted-chemical-derivation-v1", records=len(records),
            structural_classes=checked["classes"], permutation_seed=2026,
            environment=dict(python=platform.python_version(), platform=platform.platform(),
                             torch=torch.__version__),
            definitions=json.loads(proofs[0].definitions_json),
            cost_ns=dict(production=generation_ns, atomic_save=save_ns, checksum_load_parse=parse_ns,
                         independent_derivation_replay=replay_ns, graph_encoding=graph_ns,
                         wl_discovery=wl_ns, recipe_hint_discovery=hinted_ns,
                         verified_witness_discovery=checked_ns,
                         cold_verify_encode_and_witness_discovery=replay_ns+graph_ns+checked_ns,
                         existing_numerical_member_certification=statistics.median(admission_times)),
            exact_work=dict(wl_searches=wl["exact_checks"], recipe_searches=hinted["exact_checks"],
                            verified_searches=checked["exact_searches"], verified_witness_checks=checked["witness_checks"]),
            numerical_certification=dict(case="one ethanol member, representative already admitted",
                                         forwards_per_member=8, reduced=False,
                                         context="external synthetic fixture only; persisted derivations remain unknown-context"),
            persisted_bytes=sum(p.stat().st_size for p in paths),
            proof_result=checked,
            methodology=f"44 recipe-enriched records, {samples} batch samples; medians. "
                        "Production/save/graph encoding observed once. Discovery uses pre-encoded graphs. "
                        "Live replay proofs exist only after independent verification. "
                        "Numerical probe is separately timed and unchanged; no proof shortcut is applied.",
            limitations="No real-world prevalence claim. Fresh reload needs full derivation replay; "
                        "cold verification may cost more than saved search. Root identity is full state equality, "
                        "not recipe hash, composition, or ancestry. Different roots still need exact search. "
                        "No behavior, reaction feasibility, numerical certification, or cache authorization follows.",
        )


if __name__ == "__main__":
    print(json.dumps(measure_derivations(), indent=2))
