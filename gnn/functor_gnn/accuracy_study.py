"""Not a Contribution under Apache-2.0; proprietary to this session.

Run: PYTHONPATH=gnn python3 -m functor_gnn.accuracy_study
Controlled semantic/numerical challenge study, NOT empirical QSAR accuracy.
No latency/caching metrics, new GNN equations, training or biological inference.
"""

from collections import Counter
from dataclasses import asdict, replace
from fractions import Fraction
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import tempfile

import torch

from .chemical_grammar import PureVariant, Operation, ReindexMap
from .chemical_derivation import create_derivation, verify_derivation
from .chemical_taxonomy import Taxon, Taxonomy, ChemicalOntology, motif_memberships
from .grammar_benchmark import example_terms
from .chemical_symmetry import (benzene_problem, tetrahedral_problem, construct_configuration,
                               plan_orbits, restrict_taxonomy, SiteConfiguration)
from .compositional_symmetry import build_transport_certificate
from .finite_group import Permutation
from .molecular_state import MolecularState, AtomState, BondState
from .molecular_geometry import MolecularState3D, CoordinateProvenance, LengthUnit, canonical_json
from .observable_equivalence import (structural_assessment, unspecified_stereo_assessment, behavioral_assessment,
    SiteObservableContext, context_group, site_preservation, GeometryObservableContext,
    rigid_observable_assessment, squared_distances, oriented_volume6, classification_counts)
from .transformation_errors import (analyze_rigid_errors, fraction_json, NumericalBoundStage, compose_numerical_bounds)
from .rigid_geometry import Translation, ProperRotation, create_chain, binary64_squared_distances
from .projection import PROJECTIONS, projection_response, get_projection
from .equivalence_policy import projection_definition_digest
from .reuse_validation import prepare_execution, deterministic_validation_environment, execution_environment
from .reuse_benchmark import controlled_states
from .reuse_analysis import diagnose_pair
from .model import FunctorGNN
from .commit_store import CommitStore

STUDY_VERSION = "projection-accuracy-challenge-v1"
REFERENCE_SHA256 = "4ec72e4786325e1e8262efd796de08cacacd111545810f478a9aa7adc1f5359b"
_LOADED_SHA = None
_LOADED_HELPERS = None


def references():
    path = Path(__file__).resolve().parents[1] / "validation" / "accuracy_references.v1.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != REFERENCE_SHA256:
        raise ValueError("Unreviewed scientific reference fixture; review and explicitly update its binding.")
    return json.loads(raw)


def definitions():
    from .transformation_errors import definitions as error_definitions
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if _LOADED_SHA is not None and sha != _LOADED_SHA:
        raise ValueError("Accuracy study source changed since import.")
    helpers = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
               for name in ("reuse_analysis.py", "reuse_benchmark.py", "grammar_benchmark.py")}
    if _LOADED_HELPERS is not None and helpers != _LOADED_HELPERS:
        raise ValueError("Diagnostic helpers changed since import.")
    from .reuse_validation import _semantics_digest, REVIEWED_SEMANTICS
    if _semantics_digest() != REVIEWED_SEMANTICS:
        raise ValueError("Unreviewed GNN/preprocessing semantics; this study does not authorize a change.")
    references()
    return dict(study=STUDY_VERSION, study_sha256=sha, reference_sha256=REFERENCE_SHA256,
                diagnostic_helpers=helpers, numerical_and_observable_checks=error_definitions(), inference_semantics=_semantics_digest())


def _check_isomer_reference(state, *, ether):
    """Independent line-formula bridge, not trust in a fixture's name/recipe ID."""
    if (Counter(a.symbol for a in state.atoms) != Counter(C=2, H=6, O=1)
            or any(a.formal_charge != 0 or a.aromatic for a in state.atoms)
            or any(b.kind != "single" for b in state.bonds)):
        raise ValueError("Named reference fixture does not match neutral C2H6O.")
    neighbors = [[] for _ in state.atoms]
    for b in state.bonds:
        neighbors[b.source].append(b.target)
        neighbors[b.target].append(b.source)
    reached, todo = set(), [0]
    while todo:
        i = todo.pop()
        if i not in reached:
            reached.add(i)
            todo.extend(neighbors[i])
    if len(reached) != len(state.atoms) or len(state.bonds) != len(state.atoms)-1:
        raise ValueError("Reference line formula requires one connected acyclic molecule.")
    valence = {"C": 4, "O": 2, "H": 1}
    if any(len(neighbors[i]) != valence[a.symbol] for i, a in enumerate(state.atoms)):
        raise ValueError("Reference fixture valence differs from the independent line formula.")
    oxygen = next(i for i, a in enumerate(state.atoms) if a.symbol == "O")
    expected = Counter(C=2) if ether else Counter(C=1, H=1)
    if Counter(state.atoms[j].symbol for j in neighbors[oxygen]) != expected:
        raise ValueError("Named alcohol/ether fixture contradicts the reference connectivity.")


def _case(name, reference, decision):
    return dict(id=name, reference_equal=reference, decision=decision)


def _decision(equal):
    return "equivalent" if equal else "not_equivalent"


def constitutional_challenges():
    terms = example_terms()
    derivations = {name: create_derivation(terms[name]) for name in ("ethanol", "dimethyl_ether", "ethanol_other_recipe")}
    states = {name: verify_derivation(record).state for name, record in derivations.items()}
    for name, state in states.items():
        _check_isomer_reference(state, ether=name == "dimethyl_ether")
    states["ethanol_reindexed"] = PureVariant(Operation.REINDEX).apply(
        states["ethanol"], parameter=ReindexMap(tuple(reversed(range(9))))).output
    pairs = [(r["id"], states[r["left"]], states[r["right"]], r["equal"], "independent-chemical-or-representation-reference")
             for r in references()["constitutional_cases"]]
    problem = benzene_problem()
    positional = {}
    for c in plan_orbits(problem).representatives:
        a, b = [i for i, color in enumerate(c.labels) if color == "Cl"]
        gap = min(b-a, 6-(b-a))
        positional[gap] = construct_configuration(problem, c)
    for a, b in combinations((1, 2, 3), 2):
        pairs.append((f"benzene_separation_{a}_vs_{b}", positional[a], positional[b], False, "independent-position-reference"))
    chemical_count = len(pairs)
    ethanol = states["ethanol"]
    # Deliberately rare metadata changes; these are graph-contract adversaries,
    # NOT a claim of chemically validated protonation or valence states.
    changed_bond = replace(ethanol, bonds=(replace(ethanol.bonds[0], kind="double"),)+ethanol.bonds[1:])
    oxygen = next(i for i, a in enumerate(ethanol.atoms) if a.symbol == "O")
    atoms = list(ethanol.atoms)
    atoms[oxygen] = replace(atoms[oxygen], formal_charge=1)
    changed_charge = replace(ethanol, atoms=tuple(atoms))
    pairs += [("synthetic_single_bond_label_change", ethanol, changed_bond, False, "synthetic-attribute-not-chemical-validity"),
              ("synthetic_single_charge_label_change", ethanol, changed_charge, False, "synthetic-attribute-not-chemical-validity")]
    actual, formula_only, literal_only, details = [], [], [], []
    for name, left, right, truth, reference_kind in pairs:
        assessed = structural_assessment(left, right)
        actual.append(_case(name, truth, assessed.status))
        formula_only.append(_case(name, truth, _decision(Counter(a.symbol for a in left.atoms) == Counter(a.symbol for a in right.atoms))))
        literal_only.append(_case(name, truth, _decision(left.digest == right.digest)))
        details.append(dict(id=name, reference_kind=reference_kind, reference_equal=truth, assessment=asdict(assessed),
                            left_digest=left.digest, right_digest=right.digest))
    unknown = [_case("unspecified_stereo", None, unspecified_stereo_assessment(ethanol, ethanol).status),
               _case("toxicity_without_experiment", None, behavioral_assessment(endpoint="toxicity", context_ref="no-validated-experiment").status)]
    return dict(chemical_cases=details[:chemical_count], graph_attribute_adversaries=details[chemical_count:],
                chemical_metrics=classification_counts(actual[:chemical_count]),
                attribute_metrics=classification_counts(actual[chemical_count:]),
                unsupported_scientific_claims=classification_counts(unknown),
                deliberately_unsafe_baselines=dict(formula_only=classification_counts(formula_only),
                                                  literal_order_only=classification_counts(literal_only)),
                ontology_memberships={name: sorted(motif_memberships(states[name])) for name in ("ethanol", "dimethyl_ether")},
                derivation_digests={name: record.digest for name, record in derivations.items()}), states


def _inversion_parity(labels):
    # Independent orientation reference: inversion count, not determinant or the
    # existing Permutation.parity/chemical_symmetry.orientation_sector code.
    rank = {c: i for i, c in enumerate(sorted(labels))}
    return sum(rank[labels[i]] > rank[labels[j]] for i in range(len(labels)) for j in range(i+1, len(labels))) % 2


def _mapped(c, p):
    result = [None]*len(c.labels)
    for i, j in enumerate(p.images):
        result[j] = c.labels[i]
    return SiteConfiguration(tuple(result))


def context_challenges():
    tetra = tetrahedral_problem(False)
    certificate = build_transport_certificate(tetra)
    inventory_context = SiteObservableContext("inventory", "synthetic:inventory-only")
    handed_context = SiteObservableContext("ideal-tetrahedral-handedness", "synthetic:handed-probe-not-a-biological-assay")
    inventory_group = context_group(certificate, inventory_context)
    handed_group = context_group(certificate, handed_context)
    correct, unsafe = [], []
    domain = tetra.configurations()
    for index, (left, right) in enumerate(combinations(domain, 2)):
        p = Permutation(tuple(right.labels.index(c) for c in left.labels))
        truth = _inversion_parity(left.labels) == _inversion_parity(right.labels)
        assessment = site_preservation(certificate, handed_group, left, right, p)
        correct.append(_case(str(index), truth, assessment.status))
        # All have the same labeled star constitution. Graph-only equality is
        # deliberately misapplied here as an UNSAFE stereo equivalence rule.
        graph_equal = structural_assessment(construct_configuration(tetra, left), construct_configuration(tetra, right)).status
        unsafe.append(_case(str(index), truth, graph_equal))
    source = domain[0]
    odd = Permutation((1, 0, 2, 3))
    target = _mapped(source, odd)
    benzene = benzene_problem()
    benzene_cert = build_transport_certificate(benzene)
    anchor = SiteObservableContext("fixed-site-occupancy", "synthetic:external-fixed-site", site=0, color="Cl")
    anchored = context_group(benzene_cert, anchor)
    anchored_cases, naive_cases = [], []
    for index, (p, c) in enumerate((p, c) for p in benzene.action.group.elements for c in benzene.configurations()):
        target_config = _mapped(c, p)
        truth = (c.labels[0] == "Cl") == (target_config.labels[0] == "Cl")  # Independent direct anchored reference.
        assessment = site_preservation(benzene_cert, anchored, c, target_config, p)
        anchored_cases.append(_case(str(index), truth, assessment.status))
        naive_cases.append(_case(str(index), truth, "equivalent"))
    common = Taxon("site:ring-carbon", "Declared ring site")
    fixed = Taxon("site:anchor", "Externally distinguished site", requires=("site:ring-carbon",))
    ontology = ChemicalOntology((Taxonomy("chemical", (common, fixed)), Taxonomy("projection", (common, fixed))))
    constrained = restrict_taxonomy(benzene.action, ontology, (("site:anchor",),)+(("site:ring-carbon",),)*5)
    if constrained.group.elements != anchored.group.elements:
        raise ValueError("Independent ontology stabilizer and exact observable subgroup disagree.")
    return dict(
        tetrahedral_inventory_group_order=len(inventory_group.group.elements),
        tetrahedral_handed_group_order=len(handed_group.group.elements),
        handed_pairs=classification_counts(correct), unsafe_graph_only_stereo=classification_counts(unsafe),
        context_switch_example=dict(
            inventory=site_preservation(certificate, inventory_group, source, target, odd).status,
            handed=site_preservation(certificate, handed_group, source, target, odd).status,
            mismatched_context=site_preservation(certificate, inventory_group, source, target, odd, target_context=handed_context).status),
        benzene_base_group_order=len(benzene.action.group.elements), anchored_group_order=len(anchored.group.elements),
        anchored_pairs=classification_counts(anchored_cases), unsafe_unchanged_group=classification_counts(naive_cases),
        overlapping_ontology_group_agreement=True,
        exclusion_witnesses=[dict(permutation=list(p.images), source=list(c.labels), target=list(t.labels)) for p, c, t in anchored.exclusions],
        source_certificate_digests=dict(tetrahedral=certificate.digest, benzene=benzene_cert.digest),
        contexts_are_analytic_not_empirical_assays=True)


def geometry_fixture(*, tetrahedral=True, points=None):
    if tetrahedral:
        problem = tetrahedral_problem(False)
        state = construct_configuration(problem, problem.configurations()[0])
        coordinates = ((0., 0., 0.), (1., 1., 1.), (1., -1., -1.), (-1., 1., -1.), (-1., -1., 1.))
    else:
        state = MolecularState((AtomState("H"), AtomState("H")), (BondState(0, 1, "single"),))
        coordinates = ((0., 0., 0.), (1., 0., 0.))
    state = replace(state, environment_ref="synthetic:isolated")
    return MolecularState3D(state, coordinates if points is None else points, LengthUnit.ANGSTROM,
                            "synthetic:provided-points-not-physical-conformer",
                            CoordinateProvenance("accuracy:synthetic-points", "synthetic-not-physical", "synthetic:lab"))


def geometric_challenges():
    context = GeometryObservableContext("squared-distances", LengthUnit.ANGSTROM, "synthetic:lab", "synthetic:isolated")
    tetra = geometry_fixture()
    root = geometry_fixture(tetrahedral=False)
    integer = create_chain(tetra, (Translation((8., -4., 2.), root.unit), ProperRotation.from_quaternion((1, 0, 0, 1))))
    rational = create_chain(root, (ProperRotation.from_quaternion((1, 2, 3, 4)),)*16)
    cancellation = create_chain(root, (Translation((1e16, 0., 0.), root.unit), Translation((-1e16, 0., 0.), root.unit)))
    axis_root = geometry_fixture(tetrahedral=False, points=((0., 0., 0.), (1e8, 1., 1.)))
    axis = create_chain(axis_root, (ProperRotation(((0, 1, 0), (0, 0, 1), (1, 0, 0))),))
    motion = create_chain(root, (Translation((1., 0., 0.), root.unit),))
    probe = GeometryObservableContext("fixed-probe-distance", root.unit, "synthetic:lab", "synthetic:isolated",
                                      atoms=(1,), probe=(Fraction(0),)*3)
    ledgers, assessments = {}, {}
    for name, record in (("integer_rigid", integer), ("rational_rotation_16", rational),
                         ("large_translation_roundtrip", cancellation), ("axis_cycle", axis)):
        ledgers[name] = analyze_rigid_errors(record).to_dict()
        assessments[name] = asdict(rigid_observable_assessment(record, context))
    mirror = replace(tetra, coordinates=tuple((-p[0], p[1], p[2]) for p in tetra.coordinates))
    volume = oriented_volume6(tetra.coordinates[1:])
    mirror_volume = oriented_volume6(mirror.coordinates[1:])
    if squared_distances(tetra.coordinates) != squared_distances(mirror.coordinates) or not volume or mirror_volume != -volume:
        raise ValueError("Independent reflection/distance/volume reference failed.")
    epsilon = 2.**-52
    flat = geometry_fixture(points=((0., 0., 0.), (0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (0., 0., epsilon)))
    flat_mirror = replace(flat, coordinates=flat.coordinates[:-1]+((0., 0., -epsilon),))
    # Independent three-edge determinant is epsilon here, by construction.
    if oriented_volume6(flat.coordinates[1:]) != Fraction(epsilon) or oriented_volume6(flat_mirror.coordinates[1:]) != -Fraction(epsilon):
        raise ValueError("Near-planar independent determinant reference disagrees.")
    unsafe_distances = [
        _case("mirror_tetrahedron", False, _decision(squared_distances(tetra.coordinates) == squared_distances(mirror.coordinates))),
        _case("near_planar_mirror", False, _decision(squared_distances(flat.coordinates) == squared_distances(flat_mirror.coordinates)))]
    axis_target = replace(axis_root, coordinates=tuple(tuple(row) for row in axis.to_dict()["steps"][-1]["output"]["coordinates"]))
    diagnostic_delta = max(abs(a-b) for a, b in zip(binary64_squared_distances(axis_root), binary64_squared_distances(axis_target)))
    ledger = analyze_rigid_errors(cancellation)
    exact_final = tuple(tuple(row) for row in cancellation.to_dict()["steps"][-1]["output"]["coordinates"])
    observed_error = abs(squared_distances(root.coordinates)[0]-squared_distances(exact_final)[0])
    gain = Fraction(2**20)
    amplified_bound = compose_numerical_bounds(ledger.steps[-1].squared_distance_error_bound,
                                               (NumericalBoundStage(gain, Fraction(0), "analytic scalar multiplication"),))
    perturbed = replace(root, coordinates=(root.coordinates[0], (math.nextafter(1., math.inf), 0., 0.)))
    original_distance, changed_distance = squared_distances(root.coordinates)[0], squared_distances(perturbed.coordinates)[0]
    rounded_collision = round(float(original_distance), 8) == round(float(changed_distance), 8)
    return dict(
        assessments=assessments, numerical_error_ledgers=ledgers,
        intrinsic_vs_external=dict(intrinsic=rigid_observable_assessment(motion, context).status,
                                   fixed_external_probe=rigid_observable_assessment(motion, probe).status),
        mirror_reference=dict(volume6=fraction_json(volume), mirror_volume6=fraction_json(mirror_volume),
                              exact_pairwise_tables_equal=True, proper_rigid_superposition_possible=False),
        unsafe_distance_only_stereo=classification_counts(unsafe_distances),
        near_degenerate=dict(epsilon=fraction_json(Fraction(epsilon)), coordinate_change_inf=fraction_json(2*Fraction(epsilon)),
                             orientation_sign_change=2, sign_sensitivity_ratio=fraction_json(1/Fraction(epsilon)),
                             interpretation="Sign is ill-conditioned near planarity; this is not a physical conformer or biological uncertainty estimate."),
        analytic_scalar_amplification=dict(gain=fraction_json(gain), input_observable_error=fraction_json(observed_error),
                                          output_observable_error=fraction_json(gain*observed_error), conditional_bound=fraction_json(amplified_bound),
                                          model_or_biological_calibration=False),
        single_ulp_coordinate_perturbation=dict(
            coordinate_delta=fraction_json(Fraction(perturbed.coordinates[1][0])-Fraction(1)),
            exact_squared_distance_delta=fraction_json(changed_distance-original_distance),
            rounded_eight_decimal_collision=rounded_collision,
            unsafe_rounded_distance_equivalence=classification_counts([_case("one_ulp", False, _decision(rounded_collision))]),
            preservation_evidence="No rigid/transformation certificate: a one-atom displacement is not a permitted equivalence rule."),
        exact_propagation_bound_violations=sum(step["bound_violations"] for data in ledgers.values() for step in data["steps"]),
        ideal_invariant_numerical_violations=sum(a["mathematical_preservation"] is True and a["numerical_agreement"] is False for a in assessments.values()),
        diagnostic_float64_distance_deviations=int(diagnostic_delta != 0), diagnostic_float64_distance_delta=diagnostic_delta,
        floating_routine_invariance_was_never_authorized=True), tetra, mirror


def _bits(tensor):
    return tensor.detach().contiguous().view(torch.int32)


def model_diagnostics(states, tetra, mirror):
    # Untrained weights diagnose representation and arithmetic only. No model
    # accuracy/calibration is inferred from these deterministic toy forwards.
    with deterministic_validation_environment(), torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as directory:
        torch.manual_seed(123)
        model = FunctorGNN(in_dim=13).eval()
        store = CommitStore(Path(directory) / "commits")
        commit = store.commit(model, message="accuracy-study-untrained-diagnostic-only")
        store.load_into(model, commit)
        contexts = [("identity", None)]+[(name, PROJECTIONS[name]) for name in sorted(PROJECTIONS)]
        rows = []
        with torch.no_grad():
            for name, projection in contexts:
                left = prepare_execution(states["ethanol"], projection, "canonical")[:3]
                right = prepare_execution(states["dimethyl_ether"], projection, "canonical")[:3]
                logits_l, logits_r = model(*left), model(*right)
                stereo_l = prepare_execution(tetra.constitution, projection, "canonical")[:3]
                stereo_r = prepare_execution(mirror.constitution, projection, "canonical")[:3]
                input_equal = all(torch.equal(_bits(a), _bits(b)) for a, b in zip(stereo_l, stereo_r))
                output_equal = torch.equal(_bits(model(*stereo_l)), _bits(model(*stereo_r)))
                probe_l = projection_response(states["ethanol"].to_graph(), projection)
                probe_r = projection_response(states["dimethyl_ether"].to_graph(), projection)
                rows.append(dict(projection_id=name, projection_digest=projection_definition_digest(projection) if projection else None,
                                 projection_descriptor=asdict(projection) if projection else None,
                                 ethanol_logits=logits_l.tolist(), dimethyl_ether_logits=logits_r.tolist(),
                                 isomer_probe_values=[probe_l, probe_r], isomer_probe_collision=probe_l == probe_r,
                                 isomer_logit_bitwise_equal=torch.equal(_bits(logits_l), _bits(logits_r)),
                                 isomer_logit_max_abs_difference=float((logits_l-logits_r).abs().max()),
                                 mirror_inputs_bitwise_equal=input_equal, mirror_logits_bitwise_equal=output_equal))
            old_states = controlled_states()
            numerical = []
            for a, b in ((8, 9), (24, 25), (24, 27)):
                result = dict(source_index=a, target_index=b)
                for order in ("legacy", "canonical"):
                    l = model(*prepare_execution(old_states[a], get_projection("assay_charge"), order)[:3])
                    r = model(*prepare_execution(old_states[b], get_projection("assay_charge"), order)[:3])
                    result[order] = dict(bitwise_equal=torch.equal(_bits(l), _bits(r)),
                                         max_abs_logit_difference=float((l-r).abs().max()),
                                         differing_words=int((_bits(l) != _bits(r)).sum()),
                                         argmax_equal=int(l.argmax()) == int(r.argmax()))
                numerical.append(result)
                diagnosis = diagnose_pair(model, old_states[a], old_states[b], get_projection("assay_charge"))
                result["aligned_stage_numerical_differences"] = diagnosis["aligned_stages"]
                result["first_aligned_difference"] = diagnosis["first_aligned_difference"]
                result["canonical_all_stages_bitwise_equal"] = diagnosis["canonical_all_trace_stages_bitwise_equal"]
                nonzero = [d["max_absolute_difference"] for d in diagnosis["aligned_stages"].values() if d["max_absolute_difference"]]
                result["peak_stage_error_over_first_nonzero"] = max(nonzero)/nonzero[0] if nonzero else None
                result["stage_ratio_scope"] = "Descriptive arithmetic differences across uncalibrated layer units, not an endpoint/model-error bound."
        return dict(model_commit=commit, model_config=model.config, seed=123, trained=False,
                    execution_environment=execution_environment(), projections=rows, reordered_numerical_controls=numerical,
                    same_molecule_projection_switches=[dict(
                        source=a["projection_id"], target=b["projection_id"],
                        logits_equal=a["ethanol_logits"] == b["ethanol_logits"],
                        max_abs_logit_difference=max(abs(x-y) for x, y in zip(a["ethanol_logits"], b["ethanol_logits"])),
                        cross_context_preservation_contract="unsupported; different feature lens/context") for a, b in combinations(rows, 2)],
                    unsafe_equal_probe_equivalence=classification_counts([
                        _case(row["projection_id"], False, _decision(row["isomer_probe_collision"])) for row in rows]),
                    representation_limit="Identical graph inputs cannot encode opposite handedness or any 3D difference; no weights or feature-only projection can recover an omitted dimension.",
                    balanced_synthetic_handedness_task_error_lower_bound=0.5,
                    lower_bound_scope="Two equally weighted, graph-identical fixtures with opposite binary orientation labels; mathematical identifiability limit, NOT measured biological/model endpoint error.",
                    model_error_estimate=None, biological_error_estimate=None, chemical_endpoint_accuracy_measured=False)


def run_accuracy_study(*, include_model=True):
    if type(include_model) is not bool:
        raise ValueError("Explicit model-diagnostic selection required.")
    current = definitions()
    structures, states = constitutional_challenges()
    contexts = context_challenges()
    geometries, tetra, mirror = geometric_challenges()
    result = dict(study_version=STUDY_VERSION, definitions=current, references=references(),
                  constitutional=structures, context_symmetry=contexts, geometry_and_error=geometries,
                  model_diagnostics=model_diagnostics(states, tetra, mirror) if include_model else None,
                  prediction_reuse_authorized=False, numerical_replay_reduction_authorized=False,
                  chemical_or_toxicological_accuracy_improvement_established=False,
                  model_uncertainty_estimate=None, biological_uncertainty_estimate=None, total_scientific_error_bound=None,
                  scope="Controlled distinction/invariant/collision tests, not an empirical QSAR accuracy or population-frequency study.")
    if definitions() != current:
        raise ValueError("Accuracy-study definitions changed during validation.")
    return result


_LOADED_SHA = definitions()["study_sha256"]
_LOADED_HELPERS = definitions()["diagnostic_helpers"]

if __name__ == "__main__":
    print(json.dumps(run_accuracy_study(), indent=2))
