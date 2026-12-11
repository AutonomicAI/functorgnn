"""Not a Contribution under Apache-2.0; proprietary to this session.

Run: PYTHONPATH=gnn python3 -m functor_gnn.compositional_benchmark
Compare SAME persisted graph/derivation record, not an abstract template proof
against a full record audit. Retain representative derivation replay in both.
"""

import gc
import json
import platform
import statistics
import sys
from time import perf_counter_ns
import tracemalloc

import torch

from .chemical_symmetry import benzene_problem, tetrahedral_problem, chon_problem
from .symmetry_evidence import create_symmetry_record, verify_symmetry_record, SymmetryRecord
from .compositional_symmetry import (build_transport_certificate, verify_transport_certificate,
                                    audit_with_transport, inspect_transport, inspect_audit, definitions)


def _timed(function, samples, repeats=1):
    function()
    times = []
    for _ in range(samples):
        start = perf_counter_ns()
        for _ in range(repeats):
            result = function()
        times.append((perf_counter_ns()-start)/repeats)
    return result, statistics.median(times)


def _peak(function):
    if tracemalloc.is_tracing():
        raise ValueError("Run memory probes without an existing global tracemalloc session.")
    gc.collect()
    tracemalloc.start()
    try:
        function()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def measure_composition(*, samples=3, inspections=20, include_large=True):
    if (any(type(v) is not int or not 1 <= v <= 100 for v in (samples, inspections))
            or type(include_large) is not bool):
        raise ValueError("Bounded positive integer measurements and explicit workload selection required.")
    cases = [("benzene_dichloro", benzene_problem(), 3),
             ("tetrahedral_S4", tetrahedral_problem(False), 1),
             ("tetrahedral_A4", tetrahedral_problem(True), 2),
             ("CHON_C4_OH2", chon_problem(), 4)]
    if include_large:
        cases.append(("CHON_C8_OH4", chon_problem(8, 4), 38))
    reports = []
    for name, problem, expected in cases:
        record, record_build = _timed(lambda: create_symmetry_record(problem), samples)
        certificate, certificate_build = _timed(lambda: build_transport_certificate(problem), samples)
        transport, template_check = _timed(lambda: verify_transport_certificate(certificate), samples)
        full, full_check = _timed(lambda: verify_symmetry_record(record), samples)
        composed, composed_check = _timed(lambda: audit_with_transport(record, transport), samples)
        _, fresh_check = _timed(lambda: audit_with_transport(record, verify_transport_certificate(certificate)), samples)
        _, plan_use = _timed(lambda: inspect_transport(transport, problem), samples, inspections)
        _, receipt_use = _timed(lambda: inspect_audit(composed, record), samples, inspections)
        equal_copy = SymmetryRecord(record.payload_json)
        assert equal_copy.payload_json == record.payload_json and equal_copy.payload_json is not record.payload_json
        _, copied_receipt_use = _timed(lambda: inspect_audit(composed, equal_copy), samples, inspections)
        if (full.record_digest != composed.record_digest or full.group_orbits != expected
                or composed.group_orbits != expected or composed.structural_contract_classes != full.structural_contract_classes
                or full.configurations != composed.configurations or not composed.member_reconstruction_shortcut_authorized
                or composed.prediction_reuse_authorized):
            raise ValueError("Full and compositional audit claims disagree.")
        bad = record.to_dict()
        bad["counts"]["configurations"] += 1
        invalid = SymmetryRecord.from_dict(bad)

        def reject():
            try:
                inspect_audit(composed, invalid)
            except ValueError:
                return True
            raise ValueError("Changed immutable record incorrectly reused.")

        _, invalidation = _timed(reject, samples, inspections)
        memory = dict(
            common_record_construction_python_peak=_peak(lambda: create_symmetry_record(problem)),
            extra_certificate_construction_python_peak=_peak(lambda: build_transport_certificate(problem)),
            template_check_python_peak=_peak(lambda: verify_transport_certificate(certificate)),
            full_audit_python_peak=_peak(lambda: verify_symmetry_record(record)),
            fresh_compositional_audit_python_peak=_peak(lambda: audit_with_transport(record, verify_transport_certificate(certificate))),
            repeated_receipt_check_python_peak=_peak(lambda: inspect_audit(composed, record)),
        )
        reports.append(dict(
            workload=name, configurations=full.configurations, orbits=expected,
            structural_contract_classes=composed.structural_contract_classes,
            generators=transport.generator_count, checked_transition_relations=transport.relation_count,
            checked_site_color_cases=len(problem.action.sites)*len(problem.action.palette),
            same_record_sha256=record.digest, certificate_sha256=certificate.digest,
            record_payload_bytes=len(record.payload_json.encode()), certificate_payload_bytes=len(certificate.payload_json.encode()),
            root_reconstruction_counts=dict(full_representatives=expected, full_covered_members=full.configurations,
                                            compositional_representatives=composed.representative_reconstructions,
                                            compositional_covered_members=composed.member_reconstructions),
            representative_derivations_retained=expected if problem.production == "chon-path-hydroxyl-v1" else 0,
            algebraic_member_map_checks=composed.algebraic_member_map_checks,
            exact_fallback_searches=composed.fallback_exact_searches,
            ns=dict(common_record_construction=record_build, extra_transport_certificate_construction=certificate_build,
                    template_certificate_check=template_check, full_existing_audit=full_check,
                    compositional_audit_prechecked_template=composed_check,
                    fresh_compositional_audit_including_template_check=fresh_check,
                    repeated_template_plan_inspection=plan_use, repeated_same_record_receipt_inspection=receipt_use,
                    repeated_equal_copied_record_receipt_inspection=copied_receipt_use,
                    changed_record_invalidation=invalidation),
            memory_bytes=memory, fresh_audit_speedup=full_check/fresh_check,
            prechecked_template_audit_speedup=full_check/composed_check,
            first_use_total_speedup=(record_build+full_check)/(record_build+certificate_build+fresh_check),
        ))
    return dict(
        benchmark_version="same-record-compositional-audit-v1", definitions=definitions(),
        environment=dict(python=sys.version, platform=platform.platform(), machine=platform.machine(),
                         torch=str(torch.__version__), threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads()),
        protocol=dict(samples=samples, inspections_per_sample=inspections, statistic="warm median wall-clock nanoseconds",
                      timing_and_memory_separate=True,
                      memory_scope="tracemalloc Python incremental peak, excludes total native allocations/RSS and preexisting immutable record/proof storage",
                      common_scope="Same actual legacy record, all representative graph/derivation checks and exact fallback retained",
                      root_counts_scope="Independent expected root constructions only; input loading and all derivation-step graph allocations are additional and unchanged",
                      repeated_use="Process-local immutable checked proof, full record-byte equality plus live definition checks; NOT a fresh audit or prediction-cache hit",
                      group_scope="Concrete generators and complete generator-transition proof; legacy full finite-group/scaffold checks retained as additional safeguards",
                      unsupported_scope="General joins, overlapping chemical gadgets, reactions, CIP stereo, behavioral and numerical equivalence"),
        prediction_reuse_authorized=False, numerical_replay_reduction_authorized=False, cases=reports)


if __name__ == "__main__":
    print(json.dumps(measure_composition(), indent=2))
