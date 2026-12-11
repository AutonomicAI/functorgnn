"""Not a Contribution. Exact finite-group identities and independent counts."""

from dataclasses import FrozenInstanceError
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functor_gnn.finite_group import (
    Permutation as P, FiniteGroup as G, orbit, stabilizer, orbit_stabilizer,
    representative_witness, check_witness, burnside, cycle_index,
    polya_colors, polya_inventory, colorings, compatible_product,
)


def s4():
    return G.generated(4, (P((1, 2, 3, 0)), P((1, 0, 2, 3))))


def a4():
    return G.generated(4, (P((1, 2, 0, 3)), P((1, 0, 3, 2))))


def d6():
    return G.generated(6, (P((1, 2, 3, 4, 5, 0)), P((0, 5, 4, 3, 2, 1))))


def test_convention_composition_inverse_and_immutability():
    p, q = P((1, 2, 0)), P((1, 0, 2))
    c = ("a", "b", "c")
    assert p.act(c) == ("c", "a", "b")
    assert p.then(q).act(c) == q.act(p.act(c))
    assert p.then(p.inverse()) == P.identity(3)
    assert p.cycles == ((0, 1, 2),) and p.parity == 0 and q.parity == 1
    with pytest.raises(FrozenInstanceError):
        p.images = ()


@pytest.mark.parametrize("images", [(), (0, 0), (1, 2), (False,), (0.,), [0], tuple(range(13))])
def test_invalid_permutations(images):
    with pytest.raises(ValueError):
        P(images)


@pytest.mark.parametrize("group,expected_order,expected", [(d6(), 12, 3), (s4(), 24, 1), (a4(), 12, 2)])
def test_independent_explicit_burnside_polya_and_orbit_stabilizer(group, expected_order, expected):
    domain = colorings(("H", "Cl"), (4, 2)) if group.degree == 6 else colorings(("a", "b", "c", "d"), (1, 1, 1, 1))
    counts = (4, 2) if group.degree == 6 else (1, 1, 1, 1)
    assert len(group.elements) == expected_order
    reps = {representative_witness(group, c)[0] for c in domain}
    assert len(reps) == burnside(group, domain) == polya_inventory(group, counts) == expected
    for c in domain:
        report = orbit_stabilizer(group, c)
        assert report["orbit_size"]*report["stabilizer_order"] == expected_order
        rep, witness = representative_witness(group, c)
        assert check_witness(group, c, rep, witness)
        assert len(stabilizer(group, c)) == report["stabilizer_order"]


def test_known_cycle_indices_and_full_binary_counts():
    # S4: (a1^4 + 6 a1^2 a2 + 3 a2^2 + 8 a1 a3 + 6 a4)/24.
    assert dict(cycle_index(s4())) == {(4, 0, 0, 0): Fraction(1, 24), (2, 1, 0, 0): Fraction(1, 4),
                                     (0, 2, 0, 0): Fraction(1, 8), (1, 0, 1, 0): Fraction(1, 3),
                                     (0, 0, 0, 1): Fraction(1, 4)}
    assert dict(cycle_index(a4())) == {(4, 0, 0, 0): Fraction(1, 12), (0, 2, 0, 0): Fraction(1, 4),
                                     (1, 0, 1, 0): Fraction(2, 3)}
    assert polya_colors(d6(), 2) == 13
    assert burnside(d6(), tuple(product(("a", "b"), repeat=6))) == 13
    assert polya_colors(s4(), 2) == 5
    assert sum(polya_inventory(d6(), (6-i, i)) for i in range(7)) == 13


def test_counts_need_not_generate_configurations_and_zero_inventory():
    group = G.generated(12, ())
    assert polya_inventory(group, (6, 6)) == 924
    assert polya_colors(group, 8) == 8**12
    assert polya_inventory(s4(), (4, 0)) == 1
    with pytest.raises(ValueError, match="budget"):
        colorings(tuple("abcdefgh"), (2, 2, 2, 2, 1, 1, 1, 1))


def test_independent_witness_checker_does_not_call_action(monkeypatch):
    group = d6()
    c = ("H", "Cl", "H", "H", "H", "Cl")
    rep, witness = representative_witness(group, c)
    monkeypatch.setattr(P, "act", lambda *a: (_ for _ in ()).throw(AssertionError()))
    assert check_witness(group, c, rep, witness)
    with pytest.raises(ValueError):
        check_witness(group, c, ("Cl",)*6, witness)


@pytest.mark.parametrize("elements", [(), (P.identity(3), P((1, 2, 0))),
                                      (P.identity(3), P.identity(3)), (P.identity(2),)])
def test_non_groups_fail_closed(elements):
    with pytest.raises(ValueError):
        G(3, elements)


def test_unclosed_domains_and_forged_witness_membership():
    with pytest.raises(ValueError, match="invariant"):
        burnside(d6(), (("Cl", "Cl", "H", "H", "H", "H"),))
    with pytest.raises(ValueError, match="duplicates"):
        burnside(s4(), (("a",)*4,)*2)
    with pytest.raises(ValueError, match="declared group"):
        check_witness(a4(), ("a", "b", "c", "d"), ("b", "a", "c", "d"), P((1, 0, 2, 3)))


@pytest.mark.parametrize("counts", [(True, 3), (2, -1, 3), (1, 1), [2, 2]])
def test_invalid_inventory(counts):
    with pytest.raises(ValueError):
        polya_inventory(s4(), counts)


def test_explicit_budgets_and_domains():
    with pytest.raises(ValueError, match="budget"):
        G.generated(7, (P((1, 2, 3, 4, 5, 6, 0)), P((1, 0, 2, 3, 4, 5, 6))))
    for n in (True, 0, 13):
        with pytest.raises(ValueError):
            P.identity(n)
    with pytest.raises(ValueError):
        s4().elements[0].then(P.identity(3))
    with pytest.raises(ValueError):
        orbit(s4(), ("a",)*3)
    with pytest.raises(ValueError):
        G(4, s4().elements, version="future")


def test_shared_site_composition_is_not_naive_independent_product():
    swap = G.generated(2, (P((1, 0)),))
    sites, disjoint = compatible_product(swap, ("a", "b"), swap, ("c", "d"))
    assert sites == ("a", "b", "c", "d") and len(disjoint.elements) == 4
    sites, shared = compatible_product(swap, ("a", "b"), swap, ("b", "c"))
    assert sites == ("a", "b", "c") and len(shared.elements) == 1
    sites, diagonal = compatible_product(s4(), tuple("abcd"), s4(), tuple("abcd"))
    assert len(diagonal.elements) == 24
    with pytest.raises(ValueError):
        compatible_product(swap, ("a", "a"), swap, ("b", "c"))


def test_d6_cycle_index_has_distinct_vertex_and_edge_reflections():
    assert dict(cycle_index(d6())) == {
        (6, 0, 0, 0, 0, 0): Fraction(1, 12),
        (0, 0, 0, 0, 0, 1): Fraction(1, 6),
        (0, 0, 2, 0, 0, 0): Fraction(1, 6),
        (0, 3, 0, 0, 0, 0): Fraction(1, 3),
        (2, 2, 0, 0, 0, 0): Fraction(1, 4),
    }


def test_pure_variant_constructions_are_not_group_generators():
    from functor_gnn.chemical_grammar import PureVariant, Operation
    with pytest.raises(ValueError):
        G.generated(2, (PureVariant(Operation.JOIN),))
    with pytest.raises(ValueError):
        G.generated(2, (PureVariant(Operation.CAP),))
