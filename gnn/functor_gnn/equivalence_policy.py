"""Not a Contribution under Apache-2.0; proprietary to this session.

Fail-closed projection policy planning. This layer never grants reuse.
The separate reuse_validation module can verify pair-specific computational
prediction reuse through fresh deterministic replay, not chemical validation.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import math

from .equivalence import EquivalenceContext, EquivalenceEvidence, RestrictedStructuralEquivalence
from .molecular_state import MolecularState, _nonempty
from .projection import Projection


def projection_definition_digest(projection: Projection) -> str:
    """Bind ALL current descriptor fields, not just ID/feature weights.

    Execution/preprocessing version is separately bound by the reuse request;
    descriptor hashing alone does not describe executable semantics.
    """
    payload = asdict(projection)
    for weights in (projection.feature_weights, projection.probe_weights):
        if weights is not None and any(not math.isfinite(v) for v in weights):
            raise ValueError("Projection weights must be finite.")
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class ReuseRequest:
    """One computation's provenance. Compare source and target explicitly."""

    context: EquivalenceContext
    preprocessing_version: str
    execution_version: str

    def __post_init__(self):
        c = self.context
        if not all(_nonempty(v) for v in (
            c.task, c.projection_id, c.projection_digest, c.model_commit,
            self.preprocessing_version, self.execution_version,
        )):
            raise ValueError("Reuse requests require complete computation provenance.")
        if type(c.seed) is not int:
            raise ValueError("Reuse requests require an integer seed.")
        if (type(c.conditions) is not tuple or any(
            type(pair) is not tuple or len(pair) != 2
            or not all(_nonempty(v) for v in pair) for pair in c.conditions
        )):
            raise ValueError("Conditions must be immutable nonempty key/value pairs.")
        if len(dict(c.conditions)) != len(c.conditions):
            raise ValueError("Duplicate condition keys are ambiguous.")


# These are requirements, not user-settable flags that grant authorization.
REQUIRED_REUSE_EVIDENCE = (
    "validated_endpoint_equivalence_with_applicability_domain_and_error_bounds",
    "trusted_validation_artifact_binding_policy_states_and_computation_contexts",
    "verified_source_result_integrity_and_provenance",
)


@dataclass(frozen=True)
class PolicyDecision:
    policy_id: str
    policy_version: str
    policy_digest: str
    left_state_digest: str
    right_state_digest: str
    source_request: ReuseRequest
    target_request: ReuseRequest
    outcome: str
    reasons: tuple[str, ...]
    structural_evidence: EquivalenceEvidence | None = None
    schema_version: str = "1"

    @property
    def prediction_reuse_authorized(self) -> bool:
        return False

    def to_dict(self) -> dict:
        value = asdict(self)
        value["prediction_reuse_authorized"] = False
        value["required_reuse_evidence"] = list(REQUIRED_REUSE_EVIDENCE)
        if self.structural_evidence is not None:
            value["structural_evidence"] = self.structural_evidence.to_dict()
        return json.loads(json.dumps(value, allow_nan=False))


@dataclass(frozen=True)
class ProjectionEquivalencePolicy:
    """Schema-1 policy: exact restricted structure plus identical declared state.

    A policy binds exactly one projection definition and endpoint. The sole
    implemented relation is restricted structural isomorphism, never empirical
    response similarity, tautomer equivalence, or a chemical transformation.
    All state dimensions must be known and equal for validation eligibility.
    No projection may silently discard a dimension in this initial policy.
    """

    policy_id: str
    policy_version: str
    projection_id: str
    projection_digest: str
    task: str
    required_conditions: tuple[str, ...] = ()
    relation_id: str = "restricted-molecular-graph-isomorphism"
    relation_version: str = "1"
    schema_version: str = "1"

    def __post_init__(self):
        if not all(_nonempty(v) for v in (
            self.policy_id, self.policy_version, self.projection_id, self.projection_digest, self.task,
        )):
            raise ValueError("Policy identity, projection definition, and task must be explicit.")
        if (self.schema_version != "1" or self.relation_version != "1"
                or self.relation_id != "restricted-molecular-graph-isomorphism"):
            raise ValueError("Unsupported policy schema or equivalence relation.")
        if (type(self.required_conditions) is not tuple
                or any(not _nonempty(v) for v in self.required_conditions)
                or len(set(self.required_conditions)) != len(self.required_conditions)):
            raise ValueError("Required condition names must be unique immutable strings.")

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True,
                                         separators=(",", ":")).encode()).hexdigest()

    def evaluate(self, left: MolecularState, right: MolecularState, *,
                 source: ReuseRequest, target: ReuseRequest,
                 max_states: int = 100_000) -> PolicyDecision:
        """Evaluate necessary gates only. 'eligible_for_validation' is NOT reuse."""
        base = dict(policy_id=self.policy_id, policy_version=self.policy_version,
                    policy_digest=self.digest, left_state_digest=left.digest,
                    right_state_digest=right.digest, source_request=source, target_request=target)

        def decision(outcome, *reasons, evidence=None):
            return PolicyDecision(**base, outcome=outcome, reasons=tuple(reasons),
                                  structural_evidence=evidence)

        for request in (source, target):
            c = request.context
            if (c.task, c.projection_id, c.projection_digest) != (
                self.task, self.projection_id, self.projection_digest,
            ):
                return decision("denied", "Policy does not apply to the requested endpoint/projection definition.")
            if any(key not in dict(c.conditions) for key in self.required_conditions):
                return decision("undetermined", "Required assay/context conditions are missing.")
        # Condition order is not semantically relevant; all values are exact, no
        # fuzzy tolerances or unit conversion are inferred.
        sc, tc = asdict(source), asdict(target)
        sc["context"]["conditions"] = sorted(source.context.conditions)
        tc["context"]["conditions"] = sorted(target.context.conditions)
        if sc != tc:
            return decision("denied", "Computation provenance or assay conditions differ.")
        evidence = RestrictedStructuralEquivalence(max_states=max_states).evaluate(
            left.to_graph(), right.to_graph(), context=target.context)
        if evidence.status != "equivalent":
            outcome = "denied" if evidence.status == "not_equivalent" else "undetermined"
            return decision(outcome, evidence.reason, evidence=evidence)
        for field in ("stereochemistry", "conformational_state_ref", "environment_ref",
                      "interaction_state_ref", "temporal_state_ref"):
            lv, rv = getattr(left, field), getattr(right, field)
            if lv in (None, "unknown") or rv in (None, "unknown"):
                return decision("undetermined", f"Unknown state dimension: {field}.", evidence=evidence)
            if lv != rv:
                return decision("denied", f"State dimension differs: {field}.", evidence=evidence)
        return decision(
            "eligible_for_validation",
            "Necessary structural/context gates passed; endpoint validation and result evidence still required.",
            evidence=evidence,
        )
