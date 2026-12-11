"""Not a Contribution under Apache-2.0; proprietary to this session.

Exact numerical error ledger over independently replayed rigid chains.
Reference starts from the STORED binary64 coordinates, not unknown true
experimental coordinates. No model/biological error estimate is inferred.
"""

from dataclasses import dataclass
from fractions import Fraction
import hashlib
from pathlib import Path

from . import rigid_geometry as rigid
from .molecular_geometry import canonical_json
from .observable_equivalence import squared_distances

ERROR_VERSION = "rational-rigid-error-propagation-v1"
_LOADED_SHA = None


def definitions():
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if _LOADED_SHA is not None and sha != _LOADED_SHA:
        raise ValueError("Error checker source changed since import.")
    from .observable_equivalence import definitions as observable_definitions
    return dict(version=ERROR_VERSION, checker_sha256=sha, observable=observable_definitions())


def fraction_json(value):
    if value is None:
        return None
    return dict(numerator=str(value.numerator), denominator=str(value.denominator))


def _points(points):
    return tuple(tuple(Fraction(x) for x in p) for p in points)


def _apply(points, op):
    if op["kind"] == "translation":
        t = tuple(Fraction(v) for v in op["offset"])
        return tuple(tuple(p[i]+t[i] for i in range(3)) for p in points), Fraction(1)
    matrix = tuple(tuple(Fraction(*v) for v in row) for row in op["matrix"])
    result = tuple(tuple(sum((row[j]*p[j] for j in range(3)), Fraction(0)) for row in matrix) for p in points)
    return result, max(sum(abs(v) for v in row) for row in matrix)


def _error_inf(a, b):
    return max(abs(x-y) for p, q in zip(a, b) for x, y in zip(p, q))


@dataclass(frozen=True)
class NumericalStep:
    index: int
    local_roundoff_inf: Fraction
    operator_norm_inf: Fraction
    actual_reference_error_inf: Fraction
    propagated_bound_inf: Fraction
    max_squared_distance_error: Fraction
    squared_distance_error_bound: Fraction
    bound_violations: int
    # Ideal proper rigid maps are non-amplifying in Euclidean norm. The infinity
    # norm can have a larger induced bound; do not confuse the two norms.
    mathematical_euclidean_lipschitz = Fraction(1)


@dataclass(frozen=True)
class ErrorLedger:
    record_digest: str
    definitions_json: str
    steps: tuple[NumericalStep, ...]
    version: str = ERROR_VERSION
    model_error_bound = None
    biological_variability_bound = None
    initial_measurement_uncertainty = None
    total_scientific_error_bound = None
    prediction_reuse_authorized = False

    def to_dict(self):
        rows = []
        for row in self.steps:
            rows.append(dict(index=row.index, bound_violations=row.bound_violations,
                             **{name: fraction_json(getattr(row, name)) for name in (
                                 "local_roundoff_inf", "operator_norm_inf", "actual_reference_error_inf", "propagated_bound_inf",
                                 "max_squared_distance_error", "squared_distance_error_bound")}))
        first = next((r.actual_reference_error_inf for r in self.steps if r.actual_reference_error_inf), None)
        peak = max(row.actual_reference_error_inf for row in self.steps)
        return dict(version=self.version, record_digest=self.record_digest, steps=rows,
                    reference="exact intended composition starting at stored binary64 inputs",
                    coordinate_error_amplification_from_first_nonzero=(fraction_json(peak/first) if first else None),
                    numerical_bound_final=fraction_json(self.steps[-1].propagated_bound_inf),
                    model_error_bound=None, biological_variability_bound=None, initial_measurement_uncertainty=None,
                    total_scientific_error_bound=None, prediction_reuse_authorized=False)


def _analyze_rigid_errors(record):
    if type(record) is not rigid.RigidChainRecord:
        raise ValueError("Independent replayable rigid evidence required.")
    data = record.to_dict()
    if len(data["root"]["coordinates"]) > 64 or len(data["steps"]) > 16:
        raise ValueError("Exact research ledger is restricted to 64 atoms and 16 transformations.")
    current = definitions()
    rigid.verify_chain(record)  # Never consume claimed output coordinates without independent replay.
    ideal = actual = _points(data["root"]["coordinates"])
    bound, rows = Fraction(0), []
    for index, step in enumerate(data["steps"]):
        ideal, lipschitz_inf = _apply(ideal, step["operation"])
        local_ideal, _ = _apply(actual, step["operation"])
        actual = _points(step["output"]["coordinates"])
        introduced = _error_inf(actual, local_ideal)
        error = _error_inf(actual, ideal)
        bound = lipschitz_inf*bound+introduced
        exact_distances, actual_distances = squared_distances(ideal), squared_distances(actual)
        squared_error = max((abs(a-b) for a, b in zip(actual_distances, exact_distances)), default=Fraction(0))
        # If ||e_i||_inf <= E, each pair displacement changes by <=2E per
        # component: |delta d^2| <= 4E sum_k |d_k| + 12E^2.
        max_l1_pair = max((sum(abs(ideal[i][k]-ideal[j][k]) for k in range(3))
                           for i in range(len(ideal)) for j in range(i+1, len(ideal))), default=Fraction(0))
        squared_bound = 4*bound*max_l1_pair+12*bound*bound
        violations = int(error > bound)+int(squared_error > squared_bound)
        if violations:
            raise ValueError("Exact computed propagation invariant failed; no approximate acceptance.")
        rows.append(NumericalStep(index, introduced, lipschitz_inf, error, bound, squared_error, squared_bound, violations))
    if definitions() != current:
        raise ValueError("Error-analysis definitions changed during replay.")
    return ErrorLedger(record.digest, canonical_json(current), tuple(rows))


def analyze_rigid_errors(record):
    try:
        return _analyze_rigid_errors(record)
    except (TypeError, KeyError, IndexError, AttributeError, RecursionError, OSError) as exc:
        raise ValueError("Malformed or unsupported rigid error-analysis evidence.") from exc


@dataclass(frozen=True)
class NumericalBoundStage:
    lipschitz: Fraction
    injected_bound: Fraction
    label: str

    def __post_init__(self):
        if (type(self.lipschitz) is not Fraction or type(self.injected_bound) is not Fraction
                or self.lipschitz < 0 or self.injected_bound < 0 or type(self.label) is not str or not self.label):
            raise ValueError("Explicit nonnegative exact conditional numerical bounds required.")


def compose_numerical_bounds(initial_bound, stages):
    """Conditional deterministic lemma, NOT an empirical model error estimate.

    E_(k+1) <= L_k E_k + delta_k. None remains UNKNOWN, never zero. Supplied
    constants must be independently justified for the particular maps before
    interpreting the result; no independence/statistical quadrature assumed.
    """
    if (initial_bound is not None and (type(initial_bound) is not Fraction or initial_bound < 0)
            or type(stages) is not tuple or len(stages) > 64
            or any(type(s) is not NumericalBoundStage for s in stages)):
        raise ValueError("Bounded typed numerical composition required.")
    if initial_bound is None:
        return None
    result = initial_bound
    for stage in stages:
        result = stage.lipschitz*result+stage.injected_bound
    return result


_LOADED_SHA = definitions()["checker_sha256"]
