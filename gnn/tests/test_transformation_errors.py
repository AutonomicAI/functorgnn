"""Not a Contribution. Numerical bounds do not calibrate model or biological uncertainty."""

from dataclasses import FrozenInstanceError
from fractions import Fraction
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functor_gnn import transformation_errors as errors
from functor_gnn.accuracy_study import geometry_fixture
from functor_gnn.rigid_geometry import Translation, ProperRotation, RigidChainRecord, create_chain
from functor_gnn.transformation_errors import (analyze_rigid_errors, NumericalBoundStage,
                                              compose_numerical_bounds, fraction_json)


def test_exact_chain_has_zero_roundoff_but_unknown_total_scientific_error():
    root = geometry_fixture()
    record = create_chain(root, (Translation((4., -2., 1.), root.unit), ProperRotation.from_quaternion((1, 0, 0, 1))))
    ledger = analyze_rigid_errors(record)
    assert all(step.local_roundoff_inf == step.actual_reference_error_inf == step.propagated_bound_inf == 0 for step in ledger.steps)
    assert ledger.model_error_bound is None and ledger.biological_variability_bound is None
    assert ledger.initial_measurement_uncertainty is None and ledger.total_scientific_error_bound is None
    assert not ledger.prediction_reuse_authorized
    assert ledger.to_dict()["coordinate_error_amplification_from_first_nonzero"] is None
    with pytest.raises(FrozenInstanceError):
        ledger.steps = ()


def test_independent_large_translation_roundtrip_reference_and_bound():
    root = geometry_fixture(tetrahedral=False)
    record = create_chain(root, (Translation((1e16, 0., 0.), root.unit), Translation((-1e16, 0., 0.), root.unit)))
    rows = analyze_rigid_errors(record).steps
    # Direct IEEE representation: fl(2^? + 1) at 1e16 loses one; subtracting
    # the offset cannot recover it. The intended final map is identity.
    assert float(1e16+1.) == 1e16
    assert [row.local_roundoff_inf for row in rows] == [1, 0]
    assert all(row.actual_reference_error_inf == row.propagated_bound_inf == 1 for row in rows)
    assert all(row.max_squared_distance_error == 1 and row.squared_distance_error_bound == 16 for row in rows)
    assert sum(row.bound_violations for row in rows) == 0


def test_rotation_error_accumulates_with_a_valid_bound_not_biological_uncertainty():
    root = geometry_fixture(tetrahedral=False)
    rotation = ProperRotation.from_quaternion((1, 2, 3, 4))
    record = create_chain(root, (rotation,)*16)
    ledger = analyze_rigid_errors(record)
    old_bound = Fraction(0)
    for row in ledger.steps:
        assert row.propagated_bound_inf == row.operator_norm_inf*old_bound+row.local_roundoff_inf
        assert row.actual_reference_error_inf <= row.propagated_bound_inf
        assert row.max_squared_distance_error <= row.squared_distance_error_bound
        assert row.mathematical_euclidean_lipschitz == 1
        old_bound = row.propagated_bound_inf
    assert ledger.steps[-1].actual_reference_error_inf > ledger.steps[0].actual_reference_error_inf > 0
    assert ledger.steps[-1].operator_norm_inf > 1  # Different norm, not an expansive ideal Euclidean motion.
    assert ledger.to_dict()["total_scientific_error_bound"] is None


def test_axis_permutation_can_change_float_observable_without_coordinate_error():
    root = geometry_fixture(tetrahedral=False, points=((0., 0., 0.), (1e8, 1., 1.)))
    record = create_chain(root, (ProperRotation(((0, 1, 0), (0, 0, 1), (1, 0, 0))),))
    row = analyze_rigid_errors(record).steps[0]
    assert row.actual_reference_error_inf == row.max_squared_distance_error == 0
    assert row.bound_violations == 0


def test_conditional_numerical_composition_and_unknown_are_separate():
    stages = (NumericalBoundStage(Fraction(3), Fraction(1, 10), "first analytic map"),
              NumericalBoundStage(Fraction(2), Fraction(1, 5), "second analytic map"))
    assert compose_numerical_bounds(Fraction(1, 2), stages) == Fraction(17, 5)
    assert compose_numerical_bounds(None, stages) is None
    assert compose_numerical_bounds(Fraction(0), ()) == 0
    assert fraction_json(None) is None
    assert fraction_json(Fraction(2, 3)) == dict(numerator="2", denominator="3")


@pytest.mark.parametrize("lipschitz,bound,label", [(1., Fraction(0), "x"), (Fraction(-1), Fraction(0), "x"),
                                                 (Fraction(1), Fraction(-1), "x"), (Fraction(1), Fraction(0), "")])
def test_unjustified_or_invalid_numerical_bound_inputs_fail(lipschitz, bound, label):
    with pytest.raises(ValueError):
        NumericalBoundStage(lipschitz, bound, label)


@pytest.mark.parametrize("initial,stages", [(True, ()), (Fraction(-1), ()), (Fraction(1), []),
                                          (Fraction(1), (object(),))])
def test_bound_composition_is_typed(initial, stages):
    with pytest.raises(ValueError):
        compose_numerical_bounds(initial, stages)


def test_claimed_outputs_must_be_independently_replayed_before_analysis():
    root = geometry_fixture(tetrahedral=False)
    value = create_chain(root, (Translation((1., 0., 0.), root.unit),)).to_dict()
    value["steps"][0]["output"]["coordinates"][1][0] += 1.
    with pytest.raises(ValueError):
        analyze_rigid_errors(RigidChainRecord.from_dict(value))
    for invalid in (object(), RigidChainRecord.from_dict(dict(version="bad", definitions={}, root={}, steps=[{}]))):
        with pytest.raises(ValueError):
            analyze_rigid_errors(invalid)


def test_resource_limits_and_unreviewed_versions_fail_closed(monkeypatch):
    root = geometry_fixture(tetrahedral=False)
    record = create_chain(root, (Translation((1., 0., 0.), root.unit),)*17)
    with pytest.raises(ValueError, match="restricted"):
        analyze_rigid_errors(record)
    short = create_chain(root, (Translation((1., 0., 0.), root.unit),))
    read = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: read(p)+(b"\n# edited" if p.name == "transformation_errors.py" else b""))
    with pytest.raises(ValueError, match="since import"):
        analyze_rigid_errors(short)
