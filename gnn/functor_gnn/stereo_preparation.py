"""Not a Contribution under Apache-2.0; proprietary to this session.

Explicit 15D opt-in stereo path, not a migration of old 13D weights or caches.
Canonicalize using COMPLETE unprojected labels plus assignment/sign channels;
project ONLY the legacy 13 channels afterward. Full state/provenance and context
bind the immutable prepared record. No graph-only cache authorization accepted.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

import torch

from .stereo_state import StereoMolecularState, StereoAbstention
from .chemical_grammar import ReindexMap
from . import stereo_state
from .molecular_geometry import canonical_json, content_digest, fields, text
from .canonical_execution import canonical_execution_graph
from .canonicalize import normalize_adj
from .projection import Projection, apply_projection_features
from .equivalence_policy import projection_definition_digest
from .equivalence import find_labeled_graph_isomorphism
from .chemical_derivation import check_labeled_witness

INPUT_VERSION = "explicit-stereo-15d-canonical-v1"
FEATURE_SCHEMA = "legacy13-assigned-mask-canonical-local-orientation-v1"
FEATURE_DIM = 15
_SEAL = object()
_LOADED_SHA = None


def definitions():
    h = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if _LOADED_SHA is not None and h != _LOADED_SHA:
        raise StereoAbstention("Stereo preprocessing source changed since import.")
    from .reuse_validation import _semantics_digest, REVIEWED_SEMANTICS
    if _semantics_digest() != REVIEWED_SEMANTICS:
        raise StereoAbstention("Legacy inference semantics changed; independent review required.")
    return dict(input_version=INPUT_VERSION, feature_schema=FEATURE_SCHEMA, source_sha256=h,
                stereo=stereo_state.definitions(), legacy_inference_semantics=_semantics_digest())


@dataclass(frozen=True)
class StereoInputRequirements:
    endpoint_ref: str
    requires_tetrahedral: bool = True
    additional_dimensions: tuple[str, ...] = ()
    version: str = INPUT_VERSION

    def __post_init__(self):
        text(self.endpoint_ref)
        if type(self.requires_tetrahedral) is not bool or self.version != INPUT_VERSION:
            raise StereoAbstention("Explicit supported endpoint input requirements required.")
        if type(self.additional_dimensions) is not tuple or self.additional_dimensions:
            raise StereoAbstention("This input path does not supply E/Z, conformers or other additional dimensions.")


def _checked_state(state, requirements):
    if type(state) is not StereoMolecularState or type(requirements) is not StereoInputRequirements:
        raise StereoAbstention("Explicit schema-3 state and endpoint requirements required; no legacy downgrade/upgrade.")
    # Revalidate the full immutable witness, including version/assignment metadata.
    StereoMolecularState.from_dict(state.to_dict())
    if requirements.version != INPUT_VERSION:
        raise StereoAbstention("Stale input requirements.")
    if requirements.requires_tetrahedral and state.stereo_status != "assigned":
        raise StereoAbstention("Endpoint requires explicit supported stereo; unspecified is not assigned or achiral.")


def _raw_stereo_graph(state):
    graph = state.constitution.to_graph()
    stereo = torch.zeros((len(state.atom_ids), 2), dtype=graph["x"].dtype)
    if state.stereo_status == "assigned":
        center = state.atom_ids.index(state.tetrahedra[0].center_id)
        stereo[center, 0] = 1
        stereo[center, 1] = state.canonical_orientation
    return torch.cat((graph["x"], stereo), dim=1), graph["adj"], graph["edge_attr"]


def _canonical(state):
    x, adj, edge = _raw_stereo_graph(state)
    return canonical_execution_graph(x, adj, edge)


def canonical_stereo_key(state):
    """Stereo-labeled constitutional key, NOT a result-cache permission/key.

    Independent of arbitrary atom-ID spellings, input ordering, neighbor-order
    convention and witness provenance. Full input bindings below retain those
    provenance/geometry fields separately. Unspecified is a distinct encoding.
    """
    definitions()
    if type(state) is not StereoMolecularState:
        raise StereoAbstention("No structure-only input in stereo-key construction.")
    StereoMolecularState.from_dict(state.to_dict())
    x, adj, edge, _ = _canonical(state)
    context = {k: v for k, v in state.constitution.to_dict().items() if k not in ("atoms", "bonds")}
    return content_digest(dict(version=INPUT_VERSION, profile=state.stereo_profile, status=state.stereo_status,
                               context=context, x=x.tolist(), adjacency=adj.tolist(), bonds=edge.tolist()))


def canonicalize_stereo_state(state):
    """Canonical full-label ordering while retaining identities/witness/assignment."""
    definitions()
    if type(state) is not StereoMolecularState:
        raise StereoAbstention("Explicit schema-3 state required for stereo canonicalization.")
    StereoMolecularState.from_dict(state.to_dict())
    _, _, _, p = _canonical(state)
    result = state.reindex(ReindexMap(tuple(p.tolist())))
    if state.stereo_status == "assigned" and result.canonical_orientation != state.canonical_orientation:
        raise StereoAbstention("Canonicalization altered the stereo assignment.")
    return result


def _projection(projection):
    if projection is None:
        return None
    if (type(projection) is not Projection or type(projection.feature_weights) is not tuple
            or len(projection.feature_weights) != 13
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in projection.feature_weights)):
        raise StereoAbstention("Projection must define exactly 13 finite legacy weights; stereo channels cannot be weighted, padded or truncated.")
    if projection.probe_weights is not None and (type(projection.probe_weights) is not tuple
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in projection.probe_weights)):
        raise StereoAbstention("Malformed projection probe metadata.")
    for name in ("projection_id", "task", "assay_context", "reference_frame"):
        text(getattr(projection, name))
    projection_definition_digest(projection)  # Validate and bind ALL descriptor fields.
    return projection


def _freeze(value):
    if type(value) is list:
        return tuple(_freeze(x) for x in value)
    return value


@dataclass(frozen=True, init=False)
class StereoPreparedInput:
    source: StereoMolecularState
    projection: Projection | None
    requirements: StereoInputRequirements
    features: tuple
    normalized_adjacency: tuple
    edge_attributes: tuple
    canonical_atom_ids: tuple[str, ...]
    canonical_to_source: tuple[int, ...]
    semantic_stereo_key: str
    binding_digest: str
    definitions_json: str
    _seal: object
    prediction_reuse_authorized = False
    numerical_replay_reduction_authorized = False
    biological_accuracy_validated = False

    def __init__(self, *args, **kwargs):
        raise StereoAbstention("Use prepare_stereo_input; do not trust self-declared prepared tensors.")

    def tensors(self):
        validate_prepared(self)
        # Fresh owned tensors every time; mutable caller tensors cannot erase
        # the next consumer's assignment/sign metadata or corrupt the key.
        return (torch.tensor(self.features, dtype=torch.float32),
                torch.tensor(self.normalized_adjacency, dtype=torch.float32),
                torch.tensor(self.edge_attributes, dtype=torch.float32))

    def to_dict(self):
        validate_prepared(self)
        return json.loads(canonical_json(dict(
            input_version=INPUT_VERSION, feature_schema=FEATURE_SCHEMA, definitions=json.loads(self.definitions_json),
            source=self.source.to_dict(), projection=None if self.projection is None else asdict(self.projection),
            requirements=asdict(self.requirements), features=self.features, normalized_adjacency=self.normalized_adjacency,
            edge_attributes=self.edge_attributes, canonical_atom_ids=self.canonical_atom_ids,
            canonical_to_source=self.canonical_to_source, semantic_stereo_key=self.semantic_stereo_key, binding_digest=self.binding_digest)))

    @classmethod
    def from_dict(cls, value):
        fields(value, ("input_version", "feature_schema", "definitions", "source", "projection", "requirements", "features",
                       "normalized_adjacency", "edge_attributes", "canonical_atom_ids", "canonical_to_source",
                       "semantic_stereo_key", "binding_digest"))
        if value["input_version"] != INPUT_VERSION or value["feature_schema"] != FEATURE_SCHEMA:
            raise StereoAbstention("Unsupported stereo prepared-input version.")
        p = value["projection"]
        if p is not None:
            fields(p, Projection.__dataclass_fields__)
            if type(p["feature_weights"]) is not list or p["probe_weights"] is not None and type(p["probe_weights"]) is not list:
                raise StereoAbstention("Projection weight arrays required.")
            p = Projection(**dict(p, feature_weights=tuple(p["feature_weights"]),
                                  probe_weights=None if p["probe_weights"] is None else tuple(p["probe_weights"])))
        requirements = value["requirements"]
        fields(requirements, StereoInputRequirements.__dataclass_fields__)
        if type(requirements["additional_dimensions"]) is not list:
            raise StereoAbstention("Typed requirement dimensions array required.")
        requirements = StereoInputRequirements(**dict(requirements, additional_dimensions=tuple(requirements["additional_dimensions"])))
        result = prepare_stereo_input(StereoMolecularState.from_dict(value["source"]), p, requirements=requirements)
        if canonical_json(result.to_dict()) != canonical_json(value):
            raise StereoAbstention("Prepared input does not match full independent stereo/source/projection reconstruction.")
        return result


def prepare_stereo_input(state, projection=None, *, requirements):
    current = definitions()
    if (torch.get_default_dtype() != torch.float32 or str(torch.get_default_device()) != "cpu"
            or torch.is_autocast_enabled("cpu")):
        raise StereoAbstention("This version requires explicit CPU float32, non-autocast preparation.")
    _checked_state(state, requirements)
    projection = _projection(projection)
    x, adj, edge, permutation = _canonical(state)
    # Assignment and orientation are NEVER fed through legacy weight padding.
    projected = torch.cat((apply_projection_features(x[:, :13], projection), x[:, 13:]), dim=1)
    if not torch.isfinite(projected).all():
        raise StereoAbstention("Projection overflows the validated finite float32 input domain.")
    key = canonical_stereo_key(state)
    context = dict(input_version=INPUT_VERSION, feature_schema=FEATURE_SCHEMA, state_digest=state.digest,
                   stereo_key=key, projection_digest=None if projection is None else projection_definition_digest(projection),
                   requirements=asdict(requirements), definitions=current)
    result = object.__new__(StereoPreparedInput)
    order = tuple(permutation.tolist())
    values = dict(source=state, projection=projection, requirements=requirements,
                  features=_freeze(projected.tolist()), normalized_adjacency=_freeze(normalize_adj(adj).tolist()),
                  edge_attributes=_freeze(edge.tolist()), canonical_atom_ids=tuple(state.atom_ids[i] for i in order),
                  canonical_to_source=order, semantic_stereo_key=key, binding_digest=content_digest(context),
                  definitions_json=canonical_json(current), _seal=_SEAL)
    if definitions() != current:
        raise StereoAbstention("Definitions changed during stereo preparation.")
    for name, value in values.items():
        object.__setattr__(result, name, value)
    return result


def validate_prepared(prepared):
    if type(prepared) is not StereoPreparedInput or getattr(prepared, "_seal", None) is not _SEAL:
        raise StereoAbstention("Genuine independently prepared stereo input required.")
    if prepared.definitions_json != canonical_json(definitions()):
        raise StereoAbstention("Prepared stereo input invalidated by definition changes.")
    return True


def stereo_forward(model, prepared):
    """Same existing model equations, separately configured 15D input ONLY.

    No padding, resizing, loading/mutating legacy weights or result-cache access.
    Distinct inputs are not guaranteed to have distinct outputs.
    """
    validate_prepared(prepared)
    from .model import FunctorGNN
    if (type(model) is not FunctorGNN or model.config.get("in_dim") != FEATURE_DIM
            or not model.layers or model.layers[0].linear.in_features != FEATURE_DIM):
        raise StereoAbstention("An explicitly configured separate 15D FunctorGNN is required; legacy weights are not migrated.")
    if any(p.dtype != torch.float32 or p.device.type != "cpu" for p in model.parameters()) or torch.is_autocast_enabled("cpu"):
        raise StereoAbstention("This stereo forward path is scoped to CPU float32 without autocast.")
    return model(*prepared.tensors())


@dataclass(frozen=True)
class StereoComparison:
    status: str
    reason: str
    atom_mapping: tuple[int, ...] | None = None
    scope: str = "supported-stereo-labeled-constitution-only"
    prediction_reuse_authorized = False
    numerical_replay_reduction_authorized = False
    biological_equivalence_established = False


def compare_stereo_states(left, right):
    definitions()
    if type(left) is not StereoMolecularState or type(right) is not StereoMolecularState:
        return StereoComparison("unsupported", "Explicit schema-3 states required; no unspecified legacy upgrade.")
    if left.stereo_status != "assigned" or right.stereo_status != "assigned":
        return StereoComparison("unsupported", "Unspecified stereo is not evidence of equality or achirality.")
    # Every assignment/geometry is revalidated, not accepted from a flag/key alone.
    StereoMolecularState.from_dict(left.to_dict())
    StereoMolecularState.from_dict(right.to_dict())
    if left.canonical_orientation != right.canonical_orientation:
        return StereoComparison("not_equivalent", "Opposite supported tetrahedral handedness.")
    graph_l = dict(zip(("x", "adj", "edge_attr"), _raw_stereo_graph(left)))
    graph_r = dict(zip(("x", "adj", "edge_attr"), _raw_stereo_graph(right)))
    mapping = find_labeled_graph_isomorphism(graph_l, graph_r)
    if mapping is None or not check_labeled_witness(left.constitution, right.constitution, mapping):
        return StereoComparison("not_equivalent", "No complete stereo/atom/bond-label bijection.")
    return StereoComparison("equivalent", "Exact supported stereo-labeled constitution; no geometry/behavior/cache prediction claim.", mapping)


_LOADED_SHA = definitions()["source_sha256"]
