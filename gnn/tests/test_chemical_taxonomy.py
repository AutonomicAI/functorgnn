"""Not a Contribution. Overlap is allowed; inconsistent logical closure is not."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from functor_gnn.chemical_taxonomy import Taxon, Taxonomy, ChemicalOntology, example_ontology


def test_overlapping_taxonomies_and_multiple_parents_are_not_disjoint_partitions():
    ontology = example_ontology()
    alcohol = ontology.memberships(("group:alcohol",))
    ether = ontology.memberships(("group:ether",))
    assert {"chem:carbon", "chem:oxygen", "chem:molecule"} <= alcohol & ether
    assert "group:OH" in alcohol and "group:OH" not in ether
    assert len(set(n.node_id for n in ontology.taxonomies[0].nodes) &
               set(n.node_id for n in ontology.taxonomies[1].nodes)) == 3
    # A molecule can have BOTH motifs: these categories are not falsely exclusive.
    assert ontology.memberships(("group:alcohol", "group:ether")) == alcohol | ether
    assert ontology.memberships(()) == frozenset()


def test_conflicting_memberships_and_unknown_assignments_are_detected():
    ontology = example_ontology()
    with pytest.raises(ValueError, match="Conflicting"):
        ontology.memberships(("group:alcohol", "chem:oxygen-free"))
    with pytest.raises(ValueError, match="Unknown"):
        ontology.memberships(("not-declared",))
    with pytest.raises(ValueError):
        ontology.memberships(["group:alcohol"])


def test_cycles_within_each_taxonomy_and_across_union():
    a, b = Taxon("a", "A"), Taxon("b", "B")
    with pytest.raises(ValueError, match="cycle"):
        Taxonomy("cyclic", (a, b), (("a", "b"), ("b", "a")))
    left = Taxonomy("left", (a, b), (("a", "b"),))
    right = Taxonomy("right", (a, b), (("b", "a"),))
    with pytest.raises(ValueError, match="cycle"):
        ChemicalOntology((left, right))


def test_dependencies_cycles_and_transitive_exclusion_conflicts():
    with pytest.raises(ValueError, match="cycle"):
        ChemicalOntology((Taxonomy("deps", (Taxon("a", "A", requires=("b",)),
                                           Taxon("b", "B", requires=("a",)))),))
    with pytest.raises(ValueError, match="Conflicting"):
        ChemicalOntology((Taxonomy("deps", (
            Taxon("a", "A", requires=("b", "c")),
            Taxon("b", "B", excludes=("c",)), Taxon("c", "C"))),))
    with pytest.raises(ValueError, match="Unknown"):
        ChemicalOntology((Taxonomy("deps", (Taxon("a", "A", requires=("missing",)),)),))


def test_conflicting_shared_declarations_and_schema_errors():
    with pytest.raises(ValueError, match="Conflicting"):
        ChemicalOntology((Taxonomy("one", (Taxon("a", "A"),)),
                          Taxonomy("two", (Taxon("a", "Different meaning"),))))
    with pytest.raises(ValueError):
        ChemicalOntology((Taxonomy("one", (Taxon("a", "A"),)),), version="2")
    with pytest.raises(ValueError):
        Taxon("a", "A", requires=("a",))
    with pytest.raises(ValueError):
        Taxonomy("one", (Taxon("a", "A"),), (("a", "missing"),))
    with pytest.raises(ValueError):
        Taxonomy("one", (Taxon("a", "A"), Taxon("a", "A")))


def test_explicit_motif_classifier_supports_a_molecule_in_both_groups():
    from functor_gnn.chemical_grammar import AtomTerm, JoinTerm, JoinPorts, MoleculeTerm, construct
    from functor_gnn.chemical_taxonomy import motif_memberships
    from functor_gnn.grammar_benchmark import example_terms
    ethanol = construct(example_terms()["ethanol"]).state
    ether = construct(example_terms()["dimethyl_ether"]).state
    assert "group:alcohol" in motif_memberships(ethanol)
    assert "group:ether" not in motif_memberships(ethanol)
    assert "group:ether" in motif_memberships(ether)
    assert "group:OH" not in motif_memberships(ether)
    # C-O-C-C-O skeleton, capped explicitly: both C-O-C and C-O-H motifs.
    chain = AtomTerm("C")
    for index, symbol in enumerate(("O", "C", "C", "O")):
        chain = JoinTerm(chain, AtomTerm(symbol), JoinPorts(index, 0))
    both = motif_memberships(construct(MoleculeTerm(chain)).state)
    assert {"group:alcohol", "group:ether", "group:OH"} <= both


def test_mixed_hierarchy_and_requirement_cycles_are_rejected():
    a = Taxon("a", "A", requires=("b",))
    b = Taxon("b", "B")
    with pytest.raises(ValueError, match="cycle"):
        ChemicalOntology((Taxonomy("mixed", (a, b), (("a", "b"),)),))
    with pytest.raises(ValueError, match="Unknown"):
        ChemicalOntology((Taxonomy("bad-exclusion", (Taxon("a", "A", excludes=("absent",)),)),))


def test_acid_and_ester_oxygen_are_not_mislabeled_as_alcohol_or_dialkyl_ether():
    from functor_gnn.chemical_grammar import AtomTerm, JoinTerm, JoinPorts, MoleculeTerm, construct
    from functor_gnn.chemical_taxonomy import motif_memberships
    c, o = AtomTerm("C"), AtomTerm("O")
    cc = JoinTerm(c, c, JoinPorts(0, 0))
    carbonyl = JoinTerm(cc, o, JoinPorts(1, 0, "double"))
    acid = JoinTerm(carbonyl, o, JoinPorts(1, 0))
    ester = JoinTerm(acid, c, JoinPorts(3, 0))
    acid_members = motif_memberships(construct(MoleculeTerm(acid)).state)
    ester_members = motif_memberships(construct(MoleculeTerm(ester)).state)
    assert "group:OH" in acid_members
    assert "group:alcohol" not in acid_members
    assert "group:ether" not in ester_members
    assert "group:OH" not in ester_members
