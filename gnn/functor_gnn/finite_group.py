"""Not a Contribution under Apache-2.0; proprietary to this session.

Bounded exact finite permutation groups, not molecular/spatial authority.
Convention: images[old_index] = new_index (NOT grammar ReindexMap's convention).
Pólya counting and representative generation are deliberately separate APIs.
"""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import factorial, prod

GROUP_VERSION = "explicit-permutation-groups-v1"
MAX_DEGREE, MAX_ORDER, MAX_CONFIGURATIONS = 12, 256, 4096


def _degree(n):
    if type(n) is not int or not 1 <= n <= MAX_DEGREE:
        raise ValueError("Permutation degree must be an integer in 1..12.")


def _configuration(value, n):
    if (type(value) is not tuple or len(value) != n
            or any(type(x) is not str or not x or len(x) > 128 for x in value)):
        raise ValueError("An immutable, bounded string coloring of the declared degree is required.")


@dataclass(frozen=True)
class Permutation:
    images: tuple[int, ...]

    def __post_init__(self):
        if type(self.images) is not tuple:
            raise ValueError("Immutable permutation required.")
        _degree(len(self.images))
        if any(type(x) is not int for x in self.images) or sorted(self.images) != list(range(len(self.images))):
            raise ValueError("Permutation must be a bijection, not booleans or repeated indices.")

    @classmethod
    def identity(cls, n):
        _degree(n)
        return cls(tuple(range(n)))

    def then(self, after):
        if type(after) is not Permutation or len(after.images) != len(self.images):
            raise ValueError("Composition domains differ.")
        return Permutation(tuple(after.images[i] for i in self.images))

    def inverse(self):
        result = [0]*len(self.images)
        for old, new in enumerate(self.images):
            result[new] = old
        return Permutation(tuple(result))

    @property
    def cycles(self):
        seen, cycles = set(), []
        for start in range(len(self.images)):
            if start not in seen:
                cycle, index = [], start
                while index not in seen:
                    seen.add(index)
                    cycle.append(index)
                    index = self.images[index]
                cycles.append(tuple(cycle))
        return tuple(cycles)

    @property
    def parity(self):
        return (len(self.images)-len(self.cycles)) % 2  # 0 even, 1 odd.

    def act(self, configuration):
        _configuration(configuration, len(self.images))
        result = [None]*len(self.images)
        for old, new in enumerate(self.images):
            result[new] = configuration[old]
        return tuple(result)


@dataclass(frozen=True)
class FiniteGroup:
    degree: int
    elements: tuple[Permutation, ...]
    version: str = GROUP_VERSION

    def __post_init__(self):
        _degree(self.degree)
        if (self.version != GROUP_VERSION or type(self.elements) is not tuple
                or not 1 <= len(self.elements) <= MAX_ORDER
                or any(type(p) is not Permutation or len(p.images) != self.degree for p in self.elements)):
            raise ValueError("Unsupported version or bounded immutable group required.")
        members = set(self.elements)
        if len(members) != len(self.elements) or Permutation.identity(self.degree) not in members:
            raise ValueError("Distinct elements and identity required.")
        for p in members:
            if p.inverse() not in members or any(p.then(q) not in members for q in members):
                raise ValueError("Elements are not a group (inverse/closure failure).")
        object.__setattr__(self, "elements", tuple(sorted(members, key=lambda p: p.images)))

    @classmethod
    def generated(cls, degree, generators):
        _degree(degree)
        if (type(generators) is not tuple or len(generators) > MAX_ORDER
                or any(type(p) is not Permutation or len(p.images) != degree for p in generators)):
            raise ValueError("Typed, bounded generators of one degree required.")
        identity = Permutation.identity(degree)
        members, todo = {identity}, [identity]
        while todo:
            current = todo.pop()
            for generator in generators:
                candidate = current.then(generator)
                if candidate not in members:
                    if len(members) >= MAX_ORDER:
                        raise ValueError("Explicit group-order budget exceeded.")
                    members.add(candidate)
                    todo.append(candidate)
        return cls(degree, tuple(members))


def _group(group):
    if type(group) is not FiniteGroup:
        raise ValueError("A checked finite permutation group is required.")


def orbit(group, configuration):
    _group(group)
    _configuration(configuration, group.degree)
    return tuple(sorted({p.act(configuration) for p in group.elements}))


def stabilizer(group, configuration):
    _group(group)
    _configuration(configuration, group.degree)
    return tuple(p for p in group.elements if p.act(configuration) == configuration)


def orbit_stabilizer(group, configuration):
    o, s = orbit(group, configuration), stabilizer(group, configuration)
    if len(o)*len(s) != len(group.elements):
        raise ValueError("Orbit-stabilizer check failed.")
    return dict(group_order=len(group.elements), orbit_size=len(o), stabilizer_order=len(s))


def representative_witness(group, configuration):
    representative = min(orbit(group, configuration))
    return representative, next(p for p in group.elements if p.act(configuration) == representative)


def check_witness(group, source, target, witness):
    """Independent pointwise check; does not invoke act()/orbit()/producer."""
    _group(group)
    _configuration(source, group.degree)
    _configuration(target, group.degree)
    if type(witness) is not Permutation or witness not in group.elements:
        raise ValueError("Witness is not in the declared group.")
    if any(source[i] != target[witness.images[i]] for i in range(group.degree)):
        raise ValueError("Permutation witness does not map the declared colorings.")
    return True


def burnside(group, configurations):
    """Explicit invariant-domain fixed-point count, independent of cycle indices."""
    _group(group)
    if type(configurations) is not tuple or not 1 <= len(configurations) <= MAX_CONFIGURATIONS:
        raise ValueError("A nonempty bounded immutable invariant domain is required.")
    for c in configurations:
        _configuration(c, group.degree)
    domain = set(configurations)
    if len(domain) != len(configurations):
        raise ValueError("Domain contains duplicates.")
    fixed = 0
    for p in group.elements:
        inverse = p.inverse()
        for c in configurations:
            image = tuple(c[inverse.images[j]] for j in range(group.degree))
            if image not in domain:
                raise ValueError("Domain is not invariant under the group.")
            fixed += all(c[i] == c[p.images[i]] for i in range(group.degree))
    result, remainder = divmod(fixed, len(group.elements))
    if remainder:
        raise ValueError("Nonintegral Burnside result.")
    return result


def cycle_index(group):
    """Sparse Z_G = (1/|G|) sum_g product_l a_l**c_l(g), exact Fractions.

    Each signature has degree entries c_1,...,c_n; terms are immutable.
    """
    _group(group)
    signatures = Counter()
    for p in group.elements:
        signature = tuple(sum(len(c) == length for c in p.cycles) for length in range(1, group.degree+1))
        signatures[signature] += 1
    return tuple((signature, Fraction(count, len(group.elements))) for signature, count in sorted(signatures.items()))


def polya_colors(group, colors):
    if type(colors) is not int or not 1 <= colors <= 1024:
        raise ValueError("A bounded positive color count is required.")
    value = sum((coefficient*colors**sum(signature) for signature, coefficient in cycle_index(group)), Fraction(0))
    if value.denominator != 1:
        raise ValueError("Nonintegral Pólya result.")
    return int(value)


def _inventory(counts, degree):
    if (type(counts) is not tuple or not 1 <= len(counts) <= 8
            or any(type(v) is not int or v < 0 for v in counts) or sum(counts) != degree):
        raise ValueError("Nonnegative integer color inventory must sum to the group degree.")


def polya_inventory(group, counts):
    """Coefficient of x**counts after a_l -> sum_color x_color**l.

    DP counts monochromatic cycles, NOT explicit site configurations. Zero
    inventory entries are allowed; arbitrary additional constraints are not.
    """
    _group(group)
    _inventory(counts, group.degree)
    result = Fraction(0)
    for signature, coefficient in cycle_index(group):
        polynomial = {(0,)*len(counts): 1}
        for length, multiplicity in enumerate(signature, 1):
            for _ in range(multiplicity):
                updated = Counter()
                for exponents, ways in polynomial.items():
                    for color in range(len(counts)):
                        if exponents[color]+length <= counts[color]:
                            new = list(exponents)
                            new[color] += length
                            updated[tuple(new)] += ways
                polynomial = updated
        result += coefficient*polynomial.get(counts, 0)
    if result.denominator != 1:
        raise ValueError("Nonintegral inventory count.")
    return int(result)


def colorings(palette, counts):
    """Explicit multiset enumeration, separately budgeted from counting."""
    if (type(palette) is not tuple or not palette or len(set(palette)) != len(palette)
            or any(type(c) is not str or not c or len(c) > 128 for c in palette)):
        raise ValueError("Distinct, bounded string colors required.")
    if type(counts) is not tuple or len(counts) != len(palette) or any(type(c) is not int or c < 0 for c in counts):
        raise ValueError("Invalid color counts.")
    degree = sum(counts)
    _degree(degree)
    _inventory(counts, degree)
    if factorial(degree)//prod(factorial(c) for c in counts) > MAX_CONFIGURATIONS:
        raise ValueError("Explicit configuration budget exceeded; count without enumeration instead.")
    remaining, prefix, result = list(counts), [], []

    def visit():
        if len(prefix) == degree:
            result.append(tuple(prefix))
        else:
            for color, available in enumerate(remaining):
                if available:
                    remaining[color] -= 1
                    prefix.append(palette[color])
                    visit()
                    prefix.pop()
                    remaining[color] += 1
    visit()
    return tuple(result)


def compatible_product(left, left_sites, right, right_sites):
    """Abstract shared-site fiber product, NOT an action on a chemical join.

    Restrict to permutations stabilizing the overlap set, then retain pairs
    agreeing on it. Disjoint sets give a direct product; full overlap requires
    agreement, not independent copies. Revalidate any resulting molecular action.
    """
    _group(left)
    _group(right)
    for group, sites in ((left, left_sites), (right, right_sites)):
        _configuration(sites, group.degree)
        if len(set(sites)) != len(sites):
            raise ValueError("Distinct global site identifiers required.")
    sites = tuple(sorted(set(left_sites) | set(right_sites)))
    _degree(len(sites))
    shared = set(left_sites) & set(right_sites)
    members = set()
    for p in left.elements:
        lp = {s: left_sites[p.images[i]] for i, s in enumerate(left_sites)}
        if {lp[s] for s in shared} != shared:
            continue
        for q in right.elements:
            rp = {s: right_sites[q.images[i]] for i, s in enumerate(right_sites)}
            if {rp[s] for s in shared} != shared or any(lp[s] != rp[s] for s in shared):
                continue
            merged = dict(lp, **rp)
            members.add(Permutation(tuple(sites.index(merged[s]) for s in sites)))
            if len(members) > MAX_ORDER:
                raise ValueError("Compatible product exceeds explicit group budget.")
    return sites, FiniteGroup(len(sites), tuple(members))
