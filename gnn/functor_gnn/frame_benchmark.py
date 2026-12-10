"""Not a Contribution. Conditional frame identity is NOT numerical authorization.

Run: PYTHONPATH=gnn python3 -m functor_gnn.frame_benchmark
Existing numerical verification always remains eight forwards; a faster
non-authorizing inspection is not reported as an interchangeable verifier.
"""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
from time import perf_counter_ns

import torch

from .canonical_execution import CANONICAL_PREPROCESSING_VERSION
from .chemical_derivation import create_derivation, verify_derivation
from .chemical_grammar import ReindexMap
from .commit_store import CommitStore
from .equivalence import EquivalenceContext
from .equivalence_policy import ProjectionEquivalencePolicy, ReuseRequest, projection_definition_digest
from .execution_frame import (
    build_frame_certificate, check_frame_certificate, FrameInspectionSession, FrameCertificate,
    _native_sha, _environment,
)
from .grammar_benchmark import example_terms
from .model import FunctorGNN
from .projection import get_projection
from .reuse_analysis import _median_ns
from .reuse_validation import (
    build_validation_artifact, authorize_inference_reuse, deterministic_validation_environment,
    prepare_execution,
)


def measure_frames(*, samples=5, inspections=20):
    if any(type(v) is not int or v < 1 for v in (samples, inspections)):
        raise ValueError("Positive integer benchmark parameters required.")
    with deterministic_validation_environment(), torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as temp:
        term = example_terms()["ethanol"]
        records = (create_derivation(term),
                   create_derivation(term, transformations=(ReindexMap(tuple(reversed(range(9)))),)))
        states = [replace(verify_derivation(r).state, stereochemistry="not_applicable",
                          conformational_state_ref="fixture:static", environment_ref="fixture:vacuum",
                          interaction_state_ref="fixture:no-target", temporal_state_ref="fixture:static") for r in records]
        torch.manual_seed(123)
        model = FunctorGNN(in_dim=13).eval()
        store = CommitStore(Path(temp) / "commits")
        commit = store.commit(model)
        projection = get_projection("assay_charge")
        request = ReuseRequest(EquivalenceContext(
            task="contains_hetero_atom", projection_id=projection.projection_id,
            projection_digest=projection_definition_digest(projection), model_commit=commit, seed=42),
            CANONICAL_PREPROCESSING_VERSION, "single-thread-cpu-v1")
        policy = ProjectionEquivalencePolicy("frame-benchmark", "1", projection.projection_id,
                                             request.context.projection_digest, request.context.task)
        inputs = dict(left=states[0], right=states[1], source=request, target=request, projection=projection,
                      policy=policy, store=store, model_config=model.config)
        scope = {k: inputs[k] for k in ("left", "right", "source", "target", "projection", "policy", "model_config")}

        def old_eight():
            artifact = build_validation_artifact(**inputs, execution_order="canonical")
            pred = artifact.to_dict()["payload"]["evidence"]["runs"][0]["prediction"]
            assert authorize_inference_reuse(artifact, source_prediction=pred, **inputs,
                                             execution_order="canonical").prediction_reuse_authorized

        _native_sha.cache_clear()  # Empty digest cache, NOT a cold filesystem.
        start = perf_counter_ns()
        certificate = build_frame_certificate(*records, **inputs)
        cold_build_ns = perf_counter_ns()-start
        construction_ns = _median_ns(lambda: build_frame_certificate(*records, **inputs), samples=samples)
        independent_check_ns = _median_ns(lambda: check_frame_certificate(certificate, *records, **inputs), samples=samples)
        old_ns = _median_ns(old_eight, samples=samples)
        start = perf_counter_ns()
        session = FrameInspectionSession(certificate, *records, **inputs)
        activation_ns = perf_counter_ns()-start
        result = session.inspect(**scope)
        assert result["frame_identity_verified"] and not result["numerical_replay_reduction_authorized"]
        inspection_ns = _median_ns(lambda: session.inspect(**scope), samples=samples, iterations=inspections)
        prepared = prepare_execution(states[0], projection, "canonical")[:3]
        with torch.no_grad():
            forward_ns = _median_ns(lambda: model(*prepared), samples=samples, iterations=100)
        path = Path(temp) / "certificate.json"
        start = perf_counter_ns()
        certificate.save(path)
        save_ns = perf_counter_ns()-start
        load_ns = _median_ns(lambda: FrameCertificate.load(path), samples=samples)
        assert FrameCertificate.load(path) == certificate
        environment = _environment()
        weights_path = store.store_dir / f"{commit}.pt"
        weights_path.touch()
        start = perf_counter_ns()
        rejection = session.inspect(**scope)
        invalidation_ns = perf_counter_ns()-start
        assert rejection["status"] == "invalidated"
        return dict(
            benchmark_version="conditional-execution-frame-study-v1", case="ethanol reversed atom order, seed123",
            certificate_version=certificate.to_dict()["certificate_version"], environment=environment,
            certificate_bytes=path.stat().st_size,
            ns=dict(empty_native_digest_cache_construction=cold_build_ns, warm_construction=construction_ns,
                    independent_full_check=independent_check_ns, original_eight_forward_check=old_ns,
                    session_activation_including_eight_forwards=activation_ns, repeated_frame_inspection=inspection_ns,
                    prepared_forward=forward_ns, atomic_save=save_ns, checksum_load=load_ns,
                    first_file_invalidation=invalidation_ns),
            forward_counts=dict(construction=4, independent_full_check=8, session_activation=8,
                                original_check=8, repeated_inspection=0),
            accepted_scope="frame/model identity inspection plus finite baseline replay observations",
            numerical_replay_reduction_authorized=False, prediction_reuse_authorized=False,
            remaining_proof_obligations=result["unproven_obligations"],
            methodology=f"Warm medians of {samples} samples, inspection batches={inspections}, prepared forward batches=100. "
                        "Initial construction measured once after clearing process-local selected-native-file "
                        "SHA cache; no OS cache flush. Hashes are reused only under unchanged file stamps. "
                        "Input records/known context fixtures prepared outside timed regions.",
            limitations="Repeated inspection is NON-AUTHORIZING and cannot replace old verification. "
                        "This is not a measured certification speedup or evidence for another molecule/evaluator. "
                        "Selected on-disk native hashes do not attest all loaded BLAS dependencies or native state. "
                        "Absolute/intermediate addresses and kernel dispatch choices remain unbound.",
        )


if __name__ == "__main__":
    print(json.dumps(measure_frames(), indent=2))
