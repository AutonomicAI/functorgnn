"""Not a Contribution. Graph, site and ideal spatial groups stay distinct."""

from dataclasses import FrozenInstanceError, replace
from itertools import combinations
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functor_gnn.finite_group import Permutation, FiniteGroup, polya_inventory, orbit_stabilizer
from functor_gnn.chemical_symmetry import (
    SiteAction, SiteConfiguration, ConstructionProblem, CONSTITUTION, ORIENTED,
    benzene_problem, tetrahedral_problem, chon_problem, plan_orbits,
    construct_configuration, construct_representatives, check_site_witness,
    lift_witness, ideal_tetrahedral_rotation, grammar_term, deduplicate, restrict_taxonomy,
)
from functor_gnn.chemical_grammar import construct
from functor_gnn.chemical_taxonomy import Taxon, Taxonomy, ChemicalOntology
from functor_gnn.molecular_state import MolecularState, AtomState, BondState
from functor_gnn.equivalence import find_labeled_graph_isomorphism


def test_benzene_ortho_meta_para_orbits_and_graph_equivalence():
    problem = benzene_problem()
    plan, states, fallback = construct_representatives(problem)
    assert len(plan.witnesses) == 15 and len(states) == plan.predicted_orbits == fallback["classes"] == 3
    gaps = []
    for config in plan.representatives:
        a, b = [i for i, label in enumerate(config.labels) if label == "Cl"]
        distance = min(b-a, 6-(b-a))
        gaps.append(distance)
        report = orbit_stabilizer(problem.action.group, config.labels)
        assert report["orbit_size"] == (3 if distance == 3 else 6)
        assert report["stabilizer_order"] == (4 if distance == 3 else 2)
    assert sorted(gaps) == [1, 2, 3]
    for source, target, witness in plan.witnesses:
        left, right = construct_configuration(problem, source), construct_configuration(problem, target)
        assert lift_witness(problem, source, target, witness, left, right)
        assert find_labeled_graph_isomorphism(left.to_graph(), right.to_graph()) is not None
    for i, j in combinations(range(3), 2):
        assert find_labeled_graph_isomorphism(states[i].to_graph(), states[j].to_graph()) is None


@pytest.mark.parametrize("k,expected", [(0, 1), (1, 1), (2, 3), (3, 3), (4, 3), (5, 1), (6, 1)])
def test_benzene_fixed_inventory_counts(k, expected):
    problem = benzene_problem(k)
    assert plan_orbits(problem).predicted_orbits == polya_inventory(problem.action.group, problem.counts) == expected


def test_tetrahedral_s4_vs_a4_and_graph_only_stereo_collapse():
    plain, oriented = tetrahedral_problem(False), tetrahedral_problem(True)
    ordinary = plan_orbits(plain)
    plan, states, fallback = construct_representatives(oriented)
    assert len(plain.action.group.elements) == 24 and len(oriented.action.group.elements) == 12
    assert ordinary.predicted_orbits == 1
    assert plan.predicted_orbits == fallback["classes"] == 2
    assert find_labeled_graph_isomorphism(states[0].to_graph(), states[1].to_graph()) is not None
    assert all(s.stereochemistry == "unknown" for s in states)  # NOT exported as CIP stereochemistry.
    with pytest.raises(ValueError):
        check_site_witness(oriented.action, plan.representatives[0], plan.representatives[1], Permutation((1, 0, 2, 3)))
    assert deduplicate(plain, plan.representatives, states, indexed=False)["classes"] == 1
    for source, target, witness in plan.witnesses:
        assert witness.parity == 0
        assert lift_witness(oriented, source, target, witness,
                            construct_configuration(oriented, source), construct_configuration(oriented, target))


@pytest.mark.parametrize("counts", [(2, 1, 1, 0), (3, 1, 0, 0), (2, 2, 0, 0), (4, 0, 0, 0)])
def test_repeated_tetrahedral_ligands_do_not_invent_chirality(counts):
    for oriented in (False, True):
        problem = tetrahedral_problem(oriented, counts)
        assert construct_representatives(problem)[2]["classes"] == 1


def test_ideal_tetrahedral_spatial_realization_is_checked_not_assumed():
    for p in tetrahedral_problem(True).action.group.elements:
        assert ideal_tetrahedral_rotation(p).matrix
    for p in tetrahedral_problem(False).action.group.elements:
        if p.parity:
            with pytest.raises(ValueError, match="proper"):
                ideal_tetrahedral_rotation(p)
    with pytest.raises(ValueError):
        replace(tetrahedral_problem(True).action, group=tetrahedral_problem(False).action.group)
    with pytest.raises(ValueError):
        replace(chon_problem().action, mode=ORIENTED)


@pytest.mark.parametrize("n,k,expected", [(4, 2, 4), (6, 2, 9), (8, 4, 38)])
def test_chon_pure_variant_constructions_and_checked_lifts(n, k, expected):
    problem = chon_problem(n, k)
    plan, states, fallback = construct_representatives(problem)
    assert plan.predicted_orbits == fallback["classes"] == expected
    for c in plan.representatives:
        assert construct_configuration(problem, c) == construct(grammar_term(problem, c)).state
    for source, target, p in plan.witnesses:
        assert lift_witness(problem, source, target, p, construct_configuration(problem, source), construct_configuration(problem, target))
    with pytest.raises(ValueError, match="not supported"):
        grammar_term(benzene_problem(), benzene_problem().configurations()[0])


def test_incomplete_symmetry_information_falls_back_to_existing_exact_search():
    problem = chon_problem()
    incomplete = replace(problem, action=replace(problem.action, group=FiniteGroup.generated(4, ())))
    plan, states, fallback = construct_representatives(incomplete)
    assert len(states) == plan.predicted_orbits == 6
    assert fallback["classes"] == 4 and fallback["exact_searches"] > 0


def test_typed_graph_actions_preserve_all_atom_bond_attributes():
    action = benzene_problem().action
    bad_atoms = (replace(action.scaffold.atoms[0], formal_charge=1),)+action.scaffold.atoms[1:]
    with pytest.raises(ValueError, match="attribute-preserving"):
        replace(action, scaffold=replace(action.scaffold, atoms=bad_atoms))
    bad_bonds = (replace(action.scaffold.bonds[0], kind="single"),)+action.scaffold.bonds[1:]
    with pytest.raises(ValueError, match="attribute-preserving"):
        replace(action, scaffold=replace(action.scaffold, bonds=bad_bonds))
    with pytest.raises(ValueError):
        replace(action, sites=(0, 0, 2, 3, 4, 5))
    with pytest.raises(ValueError):
        replace(action, sites=(True, 1, 2, 3, 4, 5))
    with pytest.raises(ValueError):
        replace(action, version="future")
    with pytest.raises(ValueError):
        replace(action, mode="actual-spatial-rotations")


def test_supported_graph_schema_still_rejects_specified_stereo_and_isotopes():
    state = tetrahedral_problem().action.scaffold
    with pytest.raises(ValueError):
        replace(state, stereochemistry="R")
    value = state.to_dict()
    value["atoms"][0]["isotope"] = 13
    with pytest.raises((TypeError, ValueError)):
        MolecularState.from_dict(value)


def test_independent_atom_witness_rejects_changed_graph_and_context():
    problem = chon_problem()
    source, target, p = plan_orbits(problem).witnesses[1]
    left, right = construct_configuration(problem, source), construct_configuration(problem, target)
    for changed in (replace(right, environment_ref="changed"),
                    replace(right, atoms=(AtomState("N"),)+right.atoms[1:]),
                    replace(right, bonds=(replace(right.bonds[0], kind="double"),)+right.bonds[1:])):
        with pytest.raises(ValueError, match="exact"):
            lift_witness(problem, source, target, p, left, changed)


def test_overlapping_taxonomy_constraints_restrict_the_group_consistently():
    common = Taxon("site:carbon", "Carbon construction site.")
    selected = Taxon("site:anchored", "An externally distinguished site.", requires=("site:carbon",))
    ontology = ChemicalOntology((Taxonomy("constitution", (common, selected)), Taxonomy("assembly", (common, selected))))
    original = chon_problem().action
    seeds = (("site:anchored",), ("site:carbon",), ("site:carbon",), ("site:carbon",))
    restricted = restrict_taxonomy(original, ontology, seeds)
    assert len(restricted.group.elements) == 1
    assert "site:carbon" in restricted.memberships[0]
    with pytest.raises(ValueError, match="taxonomy"):
        replace(original, ontology=ontology, membership_seeds=seeds)
    with pytest.raises(ValueError, match="Conflicting"):
        ChemicalOntology((Taxonomy("one", (common,)), Taxonomy("two", (Taxon("site:carbon", "Different definition"),))))
    a, b = Taxon("a", "A", requires=("b",)), Taxon("b", "B", requires=("a",))
    with pytest.raises(ValueError, match="cycle"):
        ChemicalOntology((Taxonomy("one", (a, b)),))


@pytest.mark.parametrize("factory,args", [(benzene_problem, (True,)), (benzene_problem, (7,)),
                                          (chon_problem, (1, 0)), (chon_problem, (9, 1)),
                                          (chon_problem, (4, -1)), (tetrahedral_problem, ("yes",))])
def test_unsupported_construction_domains_fail_closed(factory, args):
    with pytest.raises(ValueError):
        factory(*args)


def test_configuration_immutability_versions_inventory_and_domain():
    problem = chon_problem()
    c = problem.configurations()[0]
    with pytest.raises(FrozenInstanceError):
        c.labels = ()
    with pytest.raises(ValueError):
        SiteConfiguration(c.labels, "future")
    for labels in ([], ("C",)*4, ("OH",)*4, ("H",)*3):
        with pytest.raises(ValueError):
            construct_configuration(problem, SiteConfiguration(labels))
    with pytest.raises(ValueError):
        replace(problem, production="unreviewed-rule")


def test_fingerprint_collisions_never_merge_nonisomorphic_classes(monkeypatch):
    from functor_gnn import chemical_symmetry as module
    problem = chon_problem()
    configs = problem.configurations()
    states = tuple(construct_configuration(problem, c) for c in configs)
    expected = deduplicate(problem, configs, states, indexed=False)
    monkeypatch.setattr(module, "candidate_fingerprint", lambda state: "collision")
    actual = deduplicate(problem, configs, states, indexed=True)
    assert actual["classes"] == 4 and actual["assignments"] == expected["assignments"]
    assert actual["exact_searches"] == expected["exact_searches"]


def test_orbit_pruning_does_not_construct_discarded_molecular_graphs(monkeypatch):
    from functor_gnn import chemical_symmetry as module
    original, calls = module.construct_configuration, []

    def counted(problem, config):
        calls.append(config)
        return original(problem, config)

    monkeypatch.setattr(module, "construct_configuration", counted)
    plan, states, _ = module.construct_representatives(benzene_problem())
    assert len(calls) == len(states) == 3  # Domain has fifteen possible structures.
    assert set(calls) == set(plan.representatives)


def test_taxonomy_partition_survives_exact_fallback_not_just_group_filter():
    problem = chon_problem()
    base = Taxon("site:carbon", "Carbon site")
    anchor = Taxon("site:anchored", "Distinguished end", requires=("site:carbon",))
    ontology = ChemicalOntology((Taxonomy("sites", (base, anchor)),))
    action = restrict_taxonomy(problem.action, ontology,
                               (("site:anchored",), ("site:carbon",), ("site:carbon",), ("site:carbon",)))
    restricted = replace(problem, action=action)
    plan, states, found = construct_representatives(restricted)
    assert plan.predicted_orbits == len(states) == found["classes"] == 6


def test_actual_join_and_cap_example_has_checked_graph_not_spatial_wreath_symmetry():
    from functor_gnn.chemical_symmetry import ethane_graph_action
    from functor_gnn.chemical_derivation import check_labeled_witness
    action = ethane_graph_action()
    assert len(action.group.elements) == 72  # 2*(3!)^2, independently known.
    assert len(action.scaffold.atoms) == 8 and len(action.scaffold.bonds) == 7
    assert action.mode == CONSTITUTION
    for p in action.group.elements:
        assert check_labeled_witness(action.scaffold, action.scaffold, p.images)
    with pytest.raises(ValueError):
        ideal_tetrahedral_rotation(action.group.elements[0])  # Graph != proper-spatial action.


def test_cartesian_state_is_not_silently_downgraded_to_a_graph_action():
    from functor_gnn.molecular_geometry import MolecularState3D, CoordinateProvenance, LengthUnit
    action = tetrahedral_problem().action
    state = MolecularState3D(action.scaffold, tuple((float(i), 0., 0.) for i in range(5)),
                             LengthUnit.ANGSTROM, "synthetic:degenerate",
                             CoordinateProvenance("test", "synthetic-not-physical", "test:frame"))
    with pytest.raises(ValueError, match="schema-1"):
        replace(action, scaffold=state)


def test_abstract_product_must_be_rechecked_on_joined_connectivity():
    from functor_gnn.finite_group import compatible_product
    swap = FiniteGroup.generated(2, (Permutation((1, 0)),))
    _, product = compatible_product(swap, ("a", "b"), swap, ("c", "d"))
    assert len(product.elements) == 4
    with pytest.raises(ValueError, match="automorphism"):
        replace(chon_problem().action, group=product)  # Independent swaps do not preserve a C4 path.
