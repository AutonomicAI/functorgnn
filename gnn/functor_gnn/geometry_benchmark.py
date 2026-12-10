"""Not a Contribution under Apache-2.0; proprietary to this session.

Run: PYTHONPATH=gnn python3 -m functor_gnn.geometry_benchmark
Exact-rational observable reuse, NOT GNN caching or physical conformers.
Timings include full table construction, not just observable hash comparisons.
"""

import json
import math
from pathlib import Path
import platform
import statistics
import sys
import tempfile
from time import perf_counter_ns

import torch

from .chemical_grammar import OpenFragment, PureVariant, Operation
from .molecular_state import AtomState, BondState
from .molecular_geometry import MolecularState3D, CoordinateProvenance, LengthUnit
from .rigid_geometry import (Translation, ProperRotation, create_chain, apply_transform,
                             verify_chain, RigidChainRecord, exact_squared_distances,
                             verify_distances, reuse_exact_distances, binary64_squared_distances,
                             definitions)


def _median(function, samples, iterations=1):
    function()  # Warm imports, allocation paths and filesystem; NOT cold timings.
    measurements = []
    for _ in range(samples):
        start = perf_counter_ns()
        for _ in range(iterations):
            function()
        measurements.append((perf_counter_ns()-start)/iterations)
    return statistics.median(measurements)


def synthetic_state(heavy_atoms):
    if type(heavy_atoms) is not int or not 1 <= heavy_atoms <= 170:
        raise ValueError("Benchmark supports 1..170 carbon atoms, including explicit H <=512.")
    fragment = OpenFragment((AtomState("C"),)*heavy_atoms,
                            tuple(BondState(i, i+1, "single") for i in range(heavy_atoms-1)))
    state = PureVariant(Operation.CAP).apply(fragment).output
    return MolecularState3D(state, tuple((float(i % 7), float((i//7) % 5), float(i//35))
                                         for i in range(len(state.atoms))),
                            LengthUnit.ANGSTROM, f"synthetic:alkane-{heavy_atoms}:grid",
                            CoordinateProvenance("benchmark:integer-grid", "synthetic-not-physical", "benchmark:cartesian"))


def measure_geometry(*, sizes=(20, 40, 80), samples=5, lookups=100):
    if (type(sizes) is not tuple or not sizes or len(sizes) > 8
            or any(type(n) is not int or not 1 <= n <= 170 for n in sizes)
            or any(type(v) is not int or not 1 <= v <= 10000 for v in (samples, lookups))):
        raise ValueError("Bounded positive benchmark parameters required.")
    ops = (Translation((8., -4., 2.), LengthUnit.ANGSTROM), ProperRotation.from_quaternion((1, 0, 0, 1)),
           Translation((-3., 5., 7.), LengthUnit.ANGSTROM))
    cases = []
    with tempfile.TemporaryDirectory() as directory:
        for size in sizes:
            source = synthetic_state(size)
            record = create_chain(source, ops)
            checked = verify_chain(record)
            table = exact_squared_distances(source)
            verified_table = verify_distances(source, table)
            transfer = reuse_exact_distances(checked, verified_table)
            assert transfer.observable.values == exact_squared_distances(checked.target).values
            assert transfer.observable is table
            path = Path(directory) / "chain.json"
            record.save(path)

            def transform():
                result = source
                for op in ops:
                    result = apply_transform(result, op)
                return result

            times = dict(
                three_transforms=_median(transform, samples),
                record_construction_including_transforms=_median(lambda: create_chain(source, ops), samples),
                independent_chain_verification=_median(lambda: verify_chain(record), samples),
                atomic_record_save=_median(lambda: record.save(path), samples),
                checksum_checked_load_only=_median(lambda: RigidChainRecord.load(path), samples),
                source_exact_observable_build=_median(lambda: exact_squared_distances(source), samples),
                independent_source_observable_verification=_median(lambda: verify_distances(source, table), samples),
                direct_target_exact_recomputation=_median(lambda: exact_squared_distances(checked.target), samples),
                verified_transfer_no_pair_loop=_median(lambda: reuse_exact_distances(checked, verified_table), samples, lookups),
                diagnostic_float64_target_recomputation=_median(lambda: binary64_squared_distances(checked.target), samples),
            )
            direct = times["direct_target_exact_recomputation"]
            lookup = times["verified_transfer_no_pair_loop"]
            setup = (times["record_construction_including_transforms"]+times["independent_chain_verification"]
                     +times["independent_source_observable_verification"])
            # Source observable already exists in both arms. Formula conservatively
            # charges all record construction, not subtracting common transforms.
            rounded = verify_chain(create_chain(source, (ProperRotation.from_quaternion((1, 2, 3, 4)),)))
            collapsed = verify_chain(create_chain(source, (Translation((1e20, 1e20, 1e20), LengthUnit.ANGSTROM),)))
            rejected = 0
            for invalid in (rounded, collapsed):
                try:
                    reuse_exact_distances(invalid, verified_table)
                except ValueError:
                    rejected += 1
            assert rejected == 2
            cases.append(dict(
                carbon_atoms=size, atoms=len(source.coordinates), pairs=len(table.values), chain_steps=len(ops),
                evidence_bytes=path.stat().st_size, ns=times,
                step_coordinates_exact=list(checked.step_coordinates_exact), rejected_rounded_cases=rejected,
                steady_state_exact_observable_speedup=direct/lookup,
                float64_recompute_to_exact_transfer_cost_ratio=times["diagnostic_float64_target_recomputation"]/lookup,
                conservative_setup_ns=setup,
                repeated_same_certificate_break_even_uses=(math.ceil(setup/(direct-lookup)) if direct > lookup else None),
                newly_certified_target_speedup_excluding_shared_source_setup=direct/(
                    times["record_construction_including_transforms"]+times["independent_chain_verification"]+lookup),
                # End-to-end single target includes independent source check,
                # but excludes shared original observable calculation in both arms.
                first_target_speedup_excluding_shared_source_evaluation=direct/(setup+lookup),
            ))
    return dict(
        benchmark_version="exact-rigid-geometry-costs-v1", definitions=definitions(),
        environment=dict(python=sys.version, platform=platform.platform(), machine=platform.machine(),
                         processor=platform.processor(), arithmetic="CPython binary64 + fractions.Fraction",
                         torch=str(torch.__version__), torch_threads=torch.get_num_threads(),
                         torch_interop_threads=torch.get_num_interop_threads()),
        protocol=dict(samples=samples, lookups_per_sample=lookups, statistic="warm median wall-clock nanoseconds",
                      timing_scope="No GNN forwards; explicit-H constitution, synthetic nonphysical coordinates",
                      break_even="ceil((record creation + replay + source table verification)/(direct target exact table - transfer)); original source table already available",
                      certificate_scope="Repeated use is the same immutable source/target certificate; a new target needs new replay",
                      float64_comparator="Different numerical observable, NOT authorized for transfer"),
        prediction_reuse_authorized=False, numerical_replay_reduction_authorized=False,
        cases=cases,
    )


if __name__ == "__main__":
    print(json.dumps(measure_geometry(), indent=2))
