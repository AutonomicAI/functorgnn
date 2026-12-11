"""Not a Contribution under Apache-2.0; proprietary to this session.

Run: PYTHONPATH=gnn python3 -m functor_gnn.stereo_validation --require-rdkit
Accuracy/correctness release-review report. No trained weights are changed,
no prediction-cache authorization is added and no release is performed.
"""

from dataclasses import asdict, replace
from fractions import Fraction
from itertools import combinations, permutations
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import torch

from .accuracy_study import geometry_fixture, _inversion_parity
from .chemical_symmetry import tetrahedral_problem
from .chemical_grammar import ReindexMap
from .compositional_symmetry import build_transport_certificate
from .observable_equivalence import SiteObservableContext, context_group, classification_counts
from .molecular_state import MolecularState, AtomState
from .molecular_geometry import MolecularState3D
from .stereo_state import StereoMolecularState, StereoAbstention, _profile_center
from .stereo_preparation import (prepare_stereo_input, canonicalize_stereo_state, canonical_stereo_key,
                                 StereoPreparedInput, StereoInputRequirements, stereo_forward, compare_stereo_states)
from . import stereo_preparation, stereo_rdkit
from .projection import PROJECTIONS
from .model import FunctorGNN
from .commit_store import CommitStore
from .reuse_validation import prepare_execution, deterministic_validation_environment, execution_environment

VALIDATION_VERSION = "stereo-input-information-preservation-v1"
_LOADED_SHA = None


def definitions():
    digest = hashlib.sha256()
    for name in ("stereo_validation.py", "stereo_rdkit.py", "accuracy_study.py"):
        digest.update(name.encode())
        digest.update(Path(__file__).with_name(name).read_bytes())
    sha = digest.hexdigest()
    if _LOADED_SHA is not None and sha != _LOADED_SHA:
        raise StereoAbstention("Stereo validation/reference helpers changed since import.")
    return dict(validation=VALIDATION_VERSION, source_sha256=sha, preprocessing=stereo_preparation.definitions(),
                rdkit_reference=stereo_rdkit.REFERENCE_VERSION)


def assigned_fixture(mirror=False):
    if type(mirror) is not bool:
        raise ValueError("Explicit mirror selection required.")
    geometry = geometry_fixture()
    if mirror:
        geometry = replace(geometry, coordinates=tuple((-p[0], p[1], p[2]) for p in geometry.coordinates))
    return StereoMolecularState.from_geometry(geometry, tuple(f"atom:{i}" for i in range(5)),
                  source_ref="accuracy-study:synthetic-tetrahedral-regression", coordinate_error_bound=Fraction(0))


def _tensor_equal(left, right):
    return all(torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)) for a, b in zip(left, right))


def _case(name, truth, equal):
    return dict(id=name, reference_equal=truth, decision="equivalent" if equal else "not_equivalent")


def abstention_fixtures():
    base = geometry_fixture()
    symmetric_atoms = list(base.constitution.atoms)
    symmetric_atoms[2] = AtomState("H")  # Two H ligands, no assignable local stereocenter.
    symmetric = replace(base, constitution=replace(base.constitution, atoms=tuple(symmetric_atoms)))
    planar = replace(base, coordinates=((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (-1., 0., 0.), (0., -1., 0.)))
    thin = replace(base, coordinates=((0., 0., 0.), (1., 0., 2.**-52), (0., 1., -2.**-52),
                                     (-1., 0., 2.**-52), (0., -1., -2.**-52)))
    outside = replace(base, coordinates=((8., 0., 0.),)+base.coordinates[1:])
    collapsed = replace(base, coordinates=((0., 0., 0.),)*5)
    return dict(symmetric_ligands=(symmetric, Fraction(0)), planar=(planar, Fraction(0)),
                poorly_separated=(thin, Fraction(0)), center_outside=(outside, Fraction(0)),
                coincident=(collapsed, Fraction(0)), uncertain_orientation=(base, Fraction(1)))


def run_stereo_validation(*, require_rdkit=False):
    if type(require_rdkit) is not bool:
        raise ValueError("Explicit optional-reference requirement required.")
    current = definitions()
    requirements = StereoInputRequirements("synthetic:handedness-input-requirement-not-an-assay")
    base, mirror = assigned_fixture(), assigned_fixture(True)
    contexts = [("identity", None)]+[(name, PROJECTIONS[name]) for name in sorted(PROJECTIONS)]
    problem = tetrahedral_problem(False)
    states, labels = [], []
    for c in problem.configurations():
        geometry = replace(base.geometry, constitution=replace(
            base.constitution, atoms=(AtomState("C"),)+tuple(AtomState(s) for s in c.labels)))
        states.append(StereoMolecularState.from_geometry(geometry, base.atom_ids,
                      source_ref="accuracy-study:24-local-assignments", coordinate_error_bound=Fraction(0)))
        labels.append(c.labels)
    rows = []
    for name, projection in contexts:
        prepared = [prepare_stereo_input(s, projection, requirements=requirements) for s in states]
        legacy = [prepare_execution(s.constitution, projection, "canonical")[:3] for s in states]
        old_cases, new_cases, explicit_comparisons = [], [], []
        for i, j in combinations(range(24), 2):
            truth = _inversion_parity(labels[i]) == _inversion_parity(labels[j])
            old_cases.append(_case(f"{i}:{j}", truth, _tensor_equal(legacy[i], legacy[j])))
            new_cases.append(_case(f"{i}:{j}", truth, prepared[i].features == prepared[j].features
                                   and prepared[i].normalized_adjacency == prepared[j].normalized_adjacency
                                   and prepared[i].edge_attributes == prepared[j].edge_attributes))
            result = compare_stereo_states(states[i], states[j])
            explicit_comparisons.append(dict(id=f"{i}:{j}", reference_equal=truth, decision=result.status))
        rows.append(dict(projection_id=name, before=classification_counts(old_cases), after=classification_counts(new_cases),
                         stereo_relation=classification_counts(explicit_comparisons),
                         mirror_prepared_inputs_distinct=not _tensor_equal(
                             prepare_stereo_input(base, projection, requirements=requirements).tensors(),
                             prepare_stereo_input(mirror, projection, requirements=requirements).tensors())))
    # Complete atom-order and neighbor-convention controls, independent of RDKit availability.
    reference_inputs = {name: prepare_stereo_input(base, projection, requirements=requirements)
                        for name, projection in contexts}
    semantic = canonical_stereo_key(base)
    reorder_passes = 0
    for p in permutations(range(5)):
        state = base.reindex(ReindexMap(p))
        serialized = StereoMolecularState.from_dict(json.loads(canonical_json(state.to_dict())))
        canonical = canonicalize_stereo_state(serialized)
        for name, projection in contexts:
            result = StereoPreparedInput.from_dict(prepare_stereo_input(canonical, projection, requirements=requirements).to_dict())
            if not _tensor_equal(reference_inputs[name].tensors(), result.tensors()) or canonical_stereo_key(canonical) != semantic:
                raise ValueError("Stereo distinction did not survive complete reindex/serialization/canonical/projection pipeline.")
        reorder_passes += 1
    neighbor_passes = 0
    for order in permutations(base.tetrahedra[0].neighbor_ids):
        alternate = StereoMolecularState.from_geometry(base.geometry, base.atom_ids, source_ref="neighbor-order-control",
                    coordinate_error_bound=Fraction(0), neighbor_ids=order)
        if alternate.canonical_orientation != base.canonical_orientation or canonical_stereo_key(alternate) != semantic:
            raise ValueError("Equivalent neighbor convention changed physical handedness.")
        neighbor_passes += 1
    abstentions = []
    for name, (geometry, bound) in abstention_fixtures().items():
        try:
            StereoMolecularState.from_geometry(geometry, base.atom_ids, source_ref="adversarial-geometry", coordinate_error_bound=bound)
        except StereoAbstention as exc:
            abstentions.append(dict(case=name, status="abstained", reason=str(exc)))
        else:
            raise ValueError("Ambiguous/unsupported local geometry was incorrectly assigned.")
    unspecified = StereoMolecularState(base.constitution, base.atom_ids, geometry=base.geometry)
    try:
        prepare_stereo_input(unspecified, requirements=requirements)
    except StereoAbstention as exc:
        abstentions.append(dict(case="unspecified_endpoint_stereo", status="abstained", reason=str(exc)))
    else:
        raise ValueError("Unspecified stereochemistry reached an endpoint requiring an assignment.")
    reference = dict(status="not_run_optional_dependency_missing", geometry_comparisons=0, agreements=0, disagreements=[],
                     reference_checks_complete=False, version_requires_review=None)
    try:
        smiles = stereo_rdkit.smiles_references()
        reference.update(status="completed", rdkit_version=smiles["rdkit_version"], smiles_controls=smiles,
                         version_requires_review=not smiles["validated_version"])
        if {entry["centers"][0]["assignment"] for entry in smiles["molecules"]} != {"R", "S"}:
            raise ValueError("Independent isomeric-SMILES controls failed.")
        # No copying of local signs into RDKit. Every reference is rebuilt from
        # raw graph coordinates; RDKit perceives stereo itself.
        def check(state, label, bond_order=None):
            actual = stereo_rdkit.geometry_reference(state.geometry, bond_order=bond_order)
            center = _profile_center(state.constitution)
            labels_found = [c["assignment"] for c in actual["centers"] if c["atom"] == center]
            observed = labels_found[0] if len(labels_found) == 1 else None
            expected = "R" if state.canonical_orientation > 0 else "S"  # Restricted direct-atom priority only.
            reference["geometry_comparisons"] += 1
            if observed == expected:
                reference["agreements"] += 1
            else:
                reference["disagreements"].append(dict(case=label, expected=expected, observed=observed))
        for p in permutations(range(5)):
            for s, name in ((base, "source"), (mirror, "mirror")):
                check(s.reindex(ReindexMap(p)), f"atom-order:{name}:{p}")
        for order in permutations(range(4)):
            check(base, f"bond-order:source:{order}", order)
            check(mirror, f"bond-order:mirror:{order}", order)
        for i, s in enumerate(states):
            check(s, f"site-assignment:{i}")
        # Reuse the old exact proper-rotation/group evidence, not odd S4 elements.
        from .chemical_symmetry import ideal_tetrahedral_rotation
        from .rigid_geometry import create_chain
        from .stereo_state import transport_stereo_rigid
        oriented_group = context_group(build_transport_certificate(problem), SiteObservableContext("ideal-tetrahedral-handedness", "stereo-validation:ideal-proper"))
        for p in oriented_group.group.elements:
            for s, name in ((base, "source"), (mirror, "mirror")):
                check(transport_stereo_rigid(s, create_chain(s.geometry, (ideal_tetrahedral_rotation(p),))), f"proper-rotation:{name}:{p.images}")
        # Outcomes for rejected inputs are reported, NOT treated as evidence
        # that geometry heuristics assign a meaningful stereo center there.
        reference["abstained_geometry_observations"] = {
            name: stereo_rdkit.geometry_reference(geometry)["centers"]
            for name, (geometry, _) in abstention_fixtures().items()}
        reference["reference_checks_complete"] = not reference["disagreements"] and not reference["version_requires_review"]
    except stereo_rdkit.RDKitUnavailable:
        if require_rdkit:
            raise
    # New untrained 15D weights only. A second zero-weight control demonstrates
    # that distinguishable inputs do NOT imply distinguishable predictions.
    with deterministic_validation_environment(), torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as directory:
        torch.manual_seed(123)
        model = FunctorGNN(in_dim=15).eval()
        store = CommitStore(Path(directory) / "new-stereo-model")
        commit = store.commit(model, message="untrained-stereo-input-validation-only")
        left = prepare_stereo_input(base, requirements=requirements)
        right = prepare_stereo_input(mirror, requirements=requirements)
        with torch.no_grad():
            logits_l, logits_r = stereo_forward(model, left), stereo_forward(model, right)
            zero = FunctorGNN(in_dim=15).eval()
            for parameter in zero.parameters():
                parameter.zero_()
            zero_equal = torch.equal(stereo_forward(zero, left), stereo_forward(zero, right))
        inference = dict(new_untrained_model_commit=commit, config=model.config, seed=123, trained=False,
                         source_logits=logits_l.tolist(), mirror_logits=logits_r.tolist(),
                         distinct_inputs_do_not_guarantee_distinct_predictions=True,
                         zero_weight_negative_control_outputs_equal=zero_equal, environment=execution_environment())
    if definitions() != current:
        raise ValueError("Stereo validation definitions changed during the run.")
    result = dict(validation_version=VALIDATION_VERSION, definitions=current,
                  validated_profile=base.stereo_profile, schema_version=base.schema_version,
                  input_dimensions=dict(legacy=13, opt_in_stereo=15),
                  pipeline=dict(atom_reindex_serialization_canonicalization_projection_passes=reorder_passes,
                                projections_per_reindexing=len(contexts), prepared_input_roundtrips=reorder_passes*len(contexts),
                                neighbor_order_convention_passes=neighbor_passes,
                                input_serialization_reconstruction_checked=True,
                                unknown_stereo_distinct_from_assigned=True),
                  projection_results=rows, abstentions=abstentions, rdkit=reference, inference=inference,
                  manual_review_required=True, prediction_reuse_authorized=False, numerical_replay_reduction_authorized=False,
                  legacy_weights_migrated=False, biological_or_toxicological_accuracy_validated=False,
                  limitations=["Only neutral five-atom C(H)(F)(Cl)Br with explicit H and geometry witness",
                               "No general recursive CIP, E/Z, isotope, multi-center, conformer or receptor model",
                               "Coordinate uncertainty bound is an explicit upstream assertion, not a measured calibration",
                               "Legacy 13D path remains intentionally unchanged and stereo-blind",
                               "New 15D inputs are not admitted to existing prediction-cache certification"])
    if require_rdkit and not reference["reference_checks_complete"]:
        raise ValueError("Required independent reference validation failed or uses an unreviewed RDKit version.")
    return result


# JSON helper avoids depending on private existing evidence encoders.
def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


_LOADED_SHA = definitions()["source_sha256"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-rdkit", action="store_true", help="Fail instead of skipping missing/unreviewed/disagreeing RDKit reference checks")
    args = parser.parse_args()
    print(json.dumps(run_stereo_validation(require_rdkit=args.require_rdkit), indent=2))
