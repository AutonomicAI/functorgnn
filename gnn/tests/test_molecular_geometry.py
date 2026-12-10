"""Not a Contribution. Explicit coordinates are not a physical validation claim."""

from dataclasses import FrozenInstanceError, replace
import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functor_gnn.molecular_state import MolecularState, AtomState, BondState
from functor_gnn.molecular_geometry import MolecularState3D, CoordinateProvenance, LengthUnit


def water():
    return MolecularState((AtomState("O"), AtomState("H"), AtomState("H")),
                          (BondState(0, 1, "single"), BondState(0, 2, "single")))


def state3d(**changes):
    values = dict(constitution=water(), coordinates=((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)),
                  unit=LengthUnit.ANGSTROM, conformer_id="fixture:synthetic-water", provenance=CoordinateProvenance(
                      "fixture:water-grid", "synthetic-not-physical", "fixture:cartesian"))
    values.update(changes)
    return MolecularState3D(**values)


@pytest.mark.parametrize("unit", list(LengthUnit))
def test_3d_state_is_immutable_strict_versioned_composition(unit):
    state = state3d(unit=unit)
    assert MolecularState3D.from_dict(state.to_dict()) == state
    assert len(state.digest) == 64
    assert state.constitution == water()
    with pytest.raises(FrozenInstanceError):
        state.coordinates = ()
    with pytest.raises(FrozenInstanceError):
        state.provenance.method = "changed"
    payload = state.to_dict()
    payload["coordinates"][0][0] = 2
    assert payload != state.to_dict()
    assert not hasattr(state, "to_graph")  # No silent downgrade to GNN structure.
    with pytest.raises(ValueError):
        MolecularState.from_dict(state.to_dict())


@pytest.mark.parametrize("changes", [
    {"schema_version": "1"}, {"coordinate_format": "float32"}, {"unit": "angstrom"},
    {"conformer_id": ""}, {"provenance": None}, {"constitution": {}},
    {"coordinates": []}, {"coordinates": ()}, {"coordinates": ((0., 0., 0.),)},
    {"coordinates": ([0., 0., 0.], (1., 0., 0.), (0., 1., 0.))},
    {"coordinates": ((0., 0.), (1., 0., 0.), (0., 1., 0.))},
    {"coordinates": ((True, 0., 0.), (1., 0., 0.), (0., 1., 0.))},
    {"coordinates": (("1", 0., 0.), (1., 0., 0.), (0., 1., 0.))},
    {"coordinates": ((math.nan, 0., 0.), (1., 0., 0.), (0., 1., 0.))},
    {"coordinates": ((math.inf, 0., 0.), (1., 0., 0.), (0., 1., 0.))},
    {"coordinates": ((10**400, 0., 0.), (1., 0., 0.), (0., 1., 0.))},
    {"constitution": replace(water(), conformational_state_ref="other")},
])
def test_invalid_3d_states_fail_closed(changes):
    with pytest.raises(ValueError):
        state3d(**changes)


@pytest.mark.parametrize("mutation", [
    lambda v: v.update(isotope=18),
    lambda v: v.update(unit="bohr"),
    lambda v: v["constitution"].update(stereochemistry="R"),
    lambda v: v["constitution"]["atoms"][0].update(isotope=18),
    lambda v: v["provenance"].update(verified=True),
    lambda v: v["provenance"].update(source_content_sha256="not-a-hash"),
    lambda v: v.pop("conformer_id"),
    lambda v: v.update(coordinates="xyz"),
])
def test_strict_loading_does_not_drop_unsupported_attributes(mutation):
    value = state3d().to_dict()
    mutation(value)
    with pytest.raises((ValueError, TypeError)):
        MolecularState3D.from_dict(value)


def test_digest_binds_context_units_provenance_order_and_signed_zero():
    state = state3d()
    alternatives = [replace(state, unit=LengthUnit.NANOMETER), replace(state, conformer_id="another"),
                    replace(state, constitution=replace(water(), environment_ref="different")),
                    replace(state, provenance=replace(state.provenance, frame_id="other")),
                    replace(state, coordinates=tuple(reversed(state.coordinates))),
                    replace(state, coordinates=((-0., 0., 0.),)+state.coordinates[1:])]
    assert all(s.digest != state.digest for s in alternatives)
    assert replace(state, constitution=replace(water(), conformational_state_ref=state.conformer_id)).conformer_id == state.conformer_id


def test_atom_budget_and_provenance_validation():
    base = MolecularState((AtomState("H"),)*513, ())
    with pytest.raises(ValueError):
        state3d(constitution=base, coordinates=((0., 0., 0.),)*513)
    for changes in ({"source_id": ""}, {"method": " "}, {"frame_id": 4},
                    {"parent_state_digest": "a"*63}, {"source_content_sha256": "G"*64}):
        with pytest.raises(ValueError):
            replace(state3d().provenance, **changes)
