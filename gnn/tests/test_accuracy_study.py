"""Not a Contribution. Controlled distinctions are not clinical/toxicological accuracy."""

from dataclasses import replace
from fractions import Fraction
import math
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functor_gnn import accuracy_study as study
from functor_gnn import reuse_validation
from functor_gnn.accuracy_study import (run_accuracy_study, constitutional_challenges, context_challenges,
                                       geometric_challenges, references, _check_isomer_reference)
from functor_gnn.molecular_state import MolecularState, AtomState, BondState
from functor_gnn.observable_equivalence import structural_assessment, squared_distances, oriented_volume6


def test_chemical_reference_cases_and_rare_attribute_adversaries_are_distinguished():
    report, states = constitutional_challenges()
    counts = report["chemical_metrics"]
    assert counts["true_equivalence"] == 2 and counts["true_distinction"] == 4
    assert counts["false_equivalence"] == counts["false_rejection"] == 0
    assert counts["known_reference_coverage"] == 1
    assert report["attribute_metrics"]["true_distinction"] == 2
    assert report["deliberately_unsafe_baselines"]["formula_only"]["false_equivalence"] == 6
    assert report["deliberately_unsafe_baselines"]["literal_order_only"]["false_rejection"] == 2
    assert report["unsupported_scientific_claims"]["unknown_reference"] == 2
    assert report["unsupported_scientific_claims"]["unsupported_unknown"] == 2
    assert "group:alcohol" in report["ontology_memberships"]["ethanol"]
    assert "group:ether" in report["ontology_memberships"]["dimethyl_ether"]
    assert "group:alcohol" not in report["ontology_memberships"]["dimethyl_ether"]
    for name in ("ethanol", "ethanol_reindexed", "ethanol_other_recipe"):
        _check_isomer_reference(states[name], ether=False)
    _check_isomer_reference(states["dimethyl_ether"], ether=True)
    with pytest.raises(ValueError):
        _check_isomer_reference(states["ethanol"], ether=True)


def test_same_formula_and_local_valence_are_not_sufficient_for_reference_identity():
    # Disconnected oxirane + H2: same C2H6O total and valid neutral local
    # valences, but not dimethyl ether. Prevent reference labels by name alone.
    atoms = tuple(AtomState(s) for s in ("C", "C", "O", "H", "H", "H", "H", "H", "H"))
    bonds = tuple(BondState(a, b, "single") for a, b in ((0, 1), (1, 2), (2, 0), (0, 3), (0, 4), (1, 5), (1, 6), (7, 8)))
    with pytest.raises(ValueError, match="connected"):
        _check_isomer_reference(MolecularState(atoms, bonds), ether=True)


def test_context_challenges_separate_errors_abstentions_and_scope_changes():
    report = context_challenges()
    assert report["tetrahedral_inventory_group_order"] == 24
    assert report["tetrahedral_handed_group_order"] == 12
    assert report["handed_pairs"]["true_equivalence"] == 132
    assert report["handed_pairs"]["true_distinction"] == 144
    assert report["handed_pairs"]["false_equivalence"] == report["handed_pairs"]["false_rejection"] == 0
    assert report["unsafe_graph_only_stereo"]["false_equivalence"] == 144
    assert report["benzene_base_group_order"] == 12 and report["anchored_group_order"] == 2
    assert report["anchored_pairs"]["true_distinction"] == 80
    assert report["anchored_pairs"]["unsupported_positive"] == 70
    assert report["anchored_pairs"]["false_rejection"] == 0
    assert report["anchored_pairs"]["answered_known"] == 110
    assert report["unsafe_unchanged_group"]["false_equivalence"] == 80
    assert report["overlapping_ontology_group_agreement"]
    assert report["context_switch_example"] == dict(inventory="equivalent", handed="not_equivalent", mismatched_context="unsupported")


def test_error_report_uses_independent_references_and_keeps_error_kinds_separate():
    report, source, mirror = geometric_challenges()
    assert structural_assessment(source.constitution, mirror.constitution).status == "equivalent"
    assert squared_distances(source.coordinates) == squared_distances(mirror.coordinates)
    assert oriented_volume6(source.coordinates[1:]) == -oriented_volume6(mirror.coordinates[1:])
    assert report["unsafe_distance_only_stereo"]["false_equivalence"] == 2
    assert report["intrinsic_vs_external"] == dict(intrinsic="equivalent", fixed_external_probe="not_equivalent")
    assert report["exact_propagation_bound_violations"] == 0
    assert report["ideal_invariant_numerical_violations"] == 2
    assert report["diagnostic_float64_distance_deviations"] == 1
    assert report["diagnostic_float64_distance_delta"] == 2
    near = report["near_degenerate"]
    assert int(near["sign_sensitivity_ratio"]["numerator"]) == 2**52
    assert near["orientation_sign_change"] == 2
    ulp = report["single_ulp_coordinate_perturbation"]
    assert Fraction(int(ulp["coordinate_delta"]["numerator"]), int(ulp["coordinate_delta"]["denominator"])) == Fraction(1, 2**52)
    assert ulp["unsafe_rounded_distance_equivalence"]["false_equivalence"] == 1
    assert report["analytic_scalar_amplification"]["output_observable_error"] == dict(numerator=str(2**20), denominator="1")
    for ledger in report["numerical_error_ledgers"].values():
        assert ledger["model_error_bound"] is ledger["biological_variability_bound"] is ledger["total_scientific_error_bound"] is None


def test_unchanged_gnn_is_observationally_blind_to_coordinates_not_a_biological_accuracy_score():
    _, states = constitutional_challenges()
    _, source, mirror = geometric_challenges()
    before_rng = torch.random.get_rng_state().clone()
    before_threads, before_flags = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    report = study.model_diagnostics(states, source, mirror)
    assert torch.equal(before_rng, torch.random.get_rng_state())
    assert torch.get_num_threads() == before_threads and torch.are_deterministic_algorithms_enabled() == before_flags
    assert report["trained"] is False
    assert report["model_commit"]
    assert report["unsafe_equal_probe_equivalence"]["false_equivalence"] == 8
    assert len(report["projections"]) == 8
    for row in report["projections"]:
        assert row["isomer_probe_collision"]
        assert row["mirror_inputs_bitwise_equal"] and row["mirror_logits_bitwise_equal"]
        if row["projection_id"] != "identity":
            assert row["projection_descriptor"]["projection_id"] == row["projection_id"]
            assert row["projection_digest"]
    assert len(report["same_molecule_projection_switches"]) == 28
    assert any(not row["logits_equal"] for row in report["same_molecule_projection_switches"])
    assert all("unsupported" in row["cross_context_preservation_contract"] for row in report["same_molecule_projection_switches"])
    for row in report["reordered_numerical_controls"]:
        assert row["canonical"]["bitwise_equal"] and row["canonical_all_stages_bitwise_equal"]
        assert row["canonical"]["max_abs_logit_difference"] == 0
        assert "layer0.aggregate" in row["aligned_stage_numerical_differences"]
        # Historical legacy discrepancies may vary by CPU/backend; report, never force.
        assert row["legacy"]["max_abs_logit_difference"] >= 0
    assert report["balanced_synthetic_handedness_task_error_lower_bound"] == .5
    assert report["model_error_estimate"] is report["biological_error_estimate"] is None
    assert not report["chemical_endpoint_accuracy_measured"]


def test_study_integration_never_calls_or_changes_prediction_cache_authorization(monkeypatch):
    assert reuse_validation._semantics_digest() == reuse_validation.REVIEWED_SEMANTICS

    def forbidden(*args, **kwargs):
        raise AssertionError("Accuracy research must not authorize prediction reuse.")

    monkeypatch.setattr(reuse_validation, "authorize_inference_reuse", forbidden)
    monkeypatch.setattr(reuse_validation, "build_validation_artifact", forbidden)
    report = run_accuracy_study(include_model=False)
    assert report["model_diagnostics"] is None
    assert not report["prediction_reuse_authorized"] and not report["numerical_replay_reduction_authorized"]
    assert not report["chemical_or_toxicological_accuracy_improvement_established"]
    assert report["model_uncertainty_estimate"] is report["biological_uncertainty_estimate"] is report["total_scientific_error_bound"] is None


def test_reference_fixture_is_bound_not_a_self_declared_ground_truth_file(monkeypatch):
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: original(p)+(b" " if p.name == "accuracy_references.v1.json" else b""))
    with pytest.raises(ValueError, match="Unreviewed scientific reference"):
        references()


@pytest.mark.parametrize("value", [0, 1, "yes", None])
def test_study_selection_is_explicit(value):
    with pytest.raises(ValueError):
        run_accuracy_study(include_model=value)


def test_unsupported_stereo_isotopes_and_nonrigid_changes_cannot_be_dropped():
    _, states = constitutional_challenges()
    for atom_key, value in (("isotope", 13), ("stereo", "R")):
        data = states["ethanol"].to_dict()
        data["atoms"][0][atom_key] = value
        with pytest.raises((ValueError, TypeError)):
            MolecularState.from_dict(data)
    with pytest.raises(ValueError):
        replace(states["ethanol"], stereochemistry="R")
