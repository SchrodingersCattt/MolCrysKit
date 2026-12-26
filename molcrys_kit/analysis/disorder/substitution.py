"""Where substitutional disorder conserves atom counts.

A *position* is a set of coincident sites of different elements whose
occupancies add up to one: it holds exactly one of them.  Occupants that are
bonded and refined alike go together, which ties their positions into a
*unit*.  Counts are conserved by the smallest of these whose occupancies add up
to whole numbers of each element: the unit, the finite molecule it is in
(metal bonds cut), the finite complex.  A molecule or complex includes the
other occupants of its positions, so both orientations of a disordered
molecule are counted together.  Where none does, the positions are a solid
solution: each unit is independent and one cell has no count to keep.  An
infinite framework never conserves.
"""

from __future__ import annotations

import re
import math
from collections import Counter
from dataclasses import dataclass, field
from itertools import product

import numpy as np

from ...constants import get_atomic_radius, has_atomic_radius, is_metal_element
from ...constants.config import DISORDER_GROUPING_CONFIG as CONFIG
from ...constants.config import SANITY_CHECK_CONFIG
from ...chemistry.models import DEFAULT_VALENCE

_FULL = 0.999
_SAME_OCCUPANCY_TOL = 0.02
# Occupancies are printed to three decimals.
_ROUNDING = 0.005
_BOND_SLACK_A = 0.45
_HYDROGEN = ("H", "D")
# No two non-H atoms are bonded this short, so sites this close whose
# occupancies add to one are occupants of one position.
_SAME_POSITION_A = 0.6
# Shorter than any bond between two non-H atoms.
_SAME_DONOR_A = 1.0
# Bonds to one atom that differ by less than this are not told apart.
_SAME_BOND_A = 0.1
# An atom bonded to one this much nearer to a metal stands behind it and is
# not a donor (the C between the two N of an amidinate).
_BEHIND_A = 0.3


@dataclass
class Entity:
    """Units of positions that keep their counts together, or one that cannot."""

    level: str  # "unit", "molecule", "complex" or "solid_solution"
    units: list = field(default_factory=list)  # each a list of positions
    sums: dict = field(default_factory=dict)  # occupancy sum per element
    ambiguous: bool = False
    members: frozenset = frozenset()  # its partly occupied non-H sites
    counts: dict = field(default_factory=dict)  # atoms per element it conserves

    @property
    def sites(self) -> list[int]:
        return sorted(i for unit in self.units for place in unit for i in place)


class _Sets:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i: int, j: int) -> None:
        a, b = self.find(i), self.find(j)
        self.parent[max(a, b)] = min(a, b)


def _neighbours(frac, lattice, radii):
    """``(i, j, image)`` of every pair within bonding reach."""
    n = len(frac)
    shifts = np.array(
        [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    )
    for i in range(n):
        delta = frac - frac[i]
        wrap = -np.round(delta)
        delta += wrap
        lengths = np.linalg.norm((delta[None] + shifts[:, None]) @ lattice, axis=2)
        reach = radii[i] + radii + _BOND_SLACK_A
        for s, j in zip(*np.nonzero(lengths <= reach[None])):
            if lengths[s, j] > 0.4:
                yield i, int(j), tuple(int(x) for x in wrap[j] + shifts[s])


def positions_of(info, lattice) -> list[list[int]]:
    """Sites of different elements, occupancies adding to one, on one position.

    They coincide, or they are the atoms by which the two forms of a linkage
    isomer (M-NO2, M-ONO) coordinate the same metal.
    """
    occupancy, symbols = info.occupancies, info.symbols
    frac = np.asarray(info.frac_coords, float)
    partial = [
        i
        for i, x in enumerate(occupancy)
        if 0 < x < _FULL and symbols[i] not in _HYDROGEN
    ]
    if not partial:
        return []
    found, seen = [], set()
    coords = frac[partial]
    for i in partial:
        if i in seen:
            continue
        delta = coords - frac[i]
        delta -= np.round(delta)
        lengths = np.linalg.norm(delta @ lattice, axis=1)
        place = [
            j
            for j, d in zip(partial, lengths)
            if d <= _SAME_POSITION_A and j not in seen
        ]
        seen.update(place)
        if (
            len({symbols[j] for j in place}) > 1
            and abs(sum(occupancy[j] for j in place) - 1.0)
            <= CONFIG["CONSERVATION_TOLERANCE"]
        ):
            found.append(sorted(place))
    return found + _donor_positions(info, lattice, partial, found)


def _donor_positions(info, lattice, partial, found) -> list[list[int]]:
    """Donor atoms of one metal too close to be two ligands."""
    frac = np.asarray(info.frac_coords, float)

    def length(i: int, j: int) -> float:
        d = frac[i] - frac[j]
        return float(np.linalg.norm((d - np.round(d)) @ lattice))

    def radius(i: int) -> float:
        symbol = info.symbols[i]
        return get_atomic_radius(symbol) if has_atomic_radius(symbol) else 1.5

    used = {i for place in found for i in place}
    positions = []
    for metal, symbol in enumerate(info.symbols):
        if not is_metal_element(symbol):
            continue
        donors = [
            i
            for i in partial
            if i not in used
            and not is_metal_element(info.symbols[i])
            and length(metal, i) <= radius(metal) + radius(i) + _BOND_SLACK_A
        ]
        for n, i in enumerate(donors):
            for j in donors[n + 1 :]:
                if (
                    not {i, j} & used
                    and info.symbols[i] != info.symbols[j]
                    and length(i, j) <= _SAME_DONOR_A
                    and abs(info.occupancies[i] + info.occupancies[j] - 1.0)
                    <= CONFIG["CONSERVATION_TOLERANCE"]
                ):
                    used.update((i, j))
                    positions.append(sorted((i, j)))
    return positions


def _alike(info, i: int, j: int) -> bool:
    return abs(info.occupancies[i] - info.occupancies[j]) <= _SAME_OCCUPANCY_TOL


def _exclusive(info, i: int, j: int) -> bool:
    """Whether two sites are written as, or can only be, alternatives."""
    a = info.assemblies[i] if i < len(info.assemblies) else ""
    b = info.assemblies[j] if j < len(info.assemblies) else ""
    g, h = info.disorder_groups[i], info.disorder_groups[j]
    if a == b and g and h and g != h:
        return True
    return (
        info.occupancies[i] + info.occupancies[j]
        <= 1.0 + CONFIG["CONSERVATION_TOLERANCE"]
        and not _alike(info, i, j)
    )


def _component(start: int, bonds) -> tuple[set[int], bool]:
    """Sites of the molecule holding ``start`` and whether it is periodic."""
    images = {start: (0, 0, 0)}
    stack, periodic = [start], False
    while stack:
        i = stack.pop()
        for j, image in bonds.get(i, ()):
            there = tuple(a + b for a, b in zip(images[i], image))
            if j not in images:
                images[j] = there
                stack.append(j)
            elif images[j] != there:
                periodic = True
    return set(images), periodic


def _sums(info, sites) -> dict[str, float]:
    sums: dict[str, float] = {}
    for i in sites:
        sums[info.symbols[i]] = sums.get(info.symbols[i], 0.0) + info.occupancies[i]
    return {s: round(float(x), 3) for s, x in sorted(sums.items())}


def _partial(info, sites) -> frozenset:
    return frozenset(
        i
        for i in sites
        if info.occupancies[i] < _FULL and info.symbols[i] not in _HYDROGEN
    )


def _whole(info, sites) -> dict[str, int]:
    """Atoms per element whose occupancies add up to a whole, non-zero number.

    Where the CIF gives standard uncertainties the sum has to agree with the
    number within them.
    """
    found = {}
    for symbol, total in _sums(info, sites).items():
        su = sum(
            (info.occupancy_su or {}).get(info.asym_id[i], 0.0)
            for i in sites
            if info.symbols[i] == symbol
        )
        allowed = CONFIG["CONSERVATION_TOLERANCE"]
        if su:
            allowed = min(allowed, max(su, _ROUNDING))
        if round(total) >= 1 and abs(total - round(total)) <= allowed:
            found[symbol] = int(round(total))
    return found


def _closure(info, sites, bonds, position_of) -> tuple[frozenset, bool]:
    """``sites``, their molecules and the other occupants of their positions.

    Alternatives are not bonded to each other, so the two orientations of a
    molecule, or a molecule and the one replacing it, are separate molecules
    until the positions they share join them.
    """
    found: set[int] = set()
    stack, periodic = list(sites), False
    while stack:
        start = stack.pop()
        if start in found:
            continue
        members, loops = _component(start, bonds)
        periodic = periodic or loops
        found |= members
        for i in members:
            stack.extend(j for j in position_of.get(i, ()) if j not in found)
    return frozenset(found), periodic


def _written(info, elements) -> bool:
    """Whether the CIF moiety names all ``elements`` within one species.

    A formula sum, or an average composition, reads the same for a mixed
    compound and for a statistical mixture, so only the moiety is consulted.
    """
    return any(
        set(elements) <= set(re.findall(r"[A-Z][a-z]?", part))
        for part in (info.formula_moiety or "").split(",")
    )


def _undecided(info, held) -> bool:
    """Whether only equal occupancies pair the units of one entity."""
    sites = [i for unit in held for place in unit for i in place]
    return (
        len(held) > 1
        and not any(info.disorder_groups[i] for i in sites)
        and all(_alike(info, sites[0], i) for i in sites)
        and not _written(info, {info.symbols[i] for i in sites})
    )


def _written_orientations(info, positions) -> list[bool]:
    """Positions that only two written orientations of one set cross on.

    The occupants are in different PARTs of one assembly and both PARTs hold as
    many atoms of each of their elements: the PARTs are chosen whole, and the
    coincidence replaces nothing.  NO against CN is not such a pair, nor is an
    ammonium against a metal ion.
    """
    held: dict[tuple, Counter] = {}
    for i, group in enumerate(info.disorder_groups):
        if group:
            assembly = info.assemblies[i] if i < len(info.assemblies) else ""
            held.setdefault((assembly, group), Counter())[info.symbols[i]] += 1

    def key(i):
        assembly = info.assemblies[i] if i < len(info.assemblies) else ""
        return assembly, info.disorder_groups[i]

    found = []
    for place in positions:
        keys = {key(i) for i in place}
        found.append(
            len(keys) == len(place)
            and len({a for a, _g in keys}) == 1
            and all(g for _a, g in keys)
            and all(
                len({held[k][info.symbols[i]] for k in keys}) == 1 for i in place
            )
        )
    return found


def _crossed_groups(info, positions, pairs) -> list[bool]:
    """Positions where two larger groups of different PARTs only cross.

    An occupant replaces another when all of one of them is in the positions
    they share.  Where the group of each occupant (the non-H atoms of its PART
    bonded to it) also has atoms elsewhere, the groups are two orientations or
    two ligands, chosen whole.
    """
    shared = {i for place in positions for i in place}
    groups, symbols = info.disorder_groups, info.symbols

    def counts(i: int) -> bool:
        return symbols[i] not in _HYDROGEN and not is_metal_element(symbols[i])

    bonded: dict[int, set[int]] = {}
    for i, j, _image in pairs:
        if groups[i] and groups[i] == groups[j] and counts(i) and counts(j):
            if not _exclusive(info, i, j):
                bonded.setdefault(i, set()).add(j)
                bonded.setdefault(j, set()).add(i)

    def larger(start: int) -> bool:
        seen, stack = {start}, [start]
        while stack:
            i = stack.pop()
            if i not in shared:
                return True
            fresh = bonded.get(i, set()) - seen
            seen |= fresh
            stack.extend(fresh)
        return False

    return [
        len({groups[i] for i in place}) == len(place)
        and all(groups[i] and larger(i) for i in place)
        for place in positions
    ]


def linkage_positions(info, lattice) -> list[list[int]]:
    """Positions of written orientations that give a metal another donor."""
    lattice = np.asarray(lattice, float)
    positions = positions_of(info, lattice)
    frac = np.asarray(info.frac_coords, float)

    def radius(i: int) -> float:
        symbol = info.symbols[i]
        return get_atomic_radius(symbol) if has_atomic_radius(symbol) else 1.5

    metals = [i for i, s in enumerate(info.symbols) if is_metal_element(s)]

    radii = np.array([radius(i) for i in range(len(info.symbols))])
    bonded: dict[int, list[int]] = {}
    for i, j, _image in _neighbours(frac, lattice, radii):
        if not (_exclusive(info, i, j) or is_metal_element(info.symbols[j])):
            bonded.setdefault(i, []).append(j)

    def lengths(metal: int, atoms: list[int]) -> np.ndarray:
        delta = frac[atoms] - frac[metal]
        delta -= np.round(delta)
        return np.linalg.norm(delta @ lattice, axis=1)

    def donates(metal: int, place) -> bool:
        return all(
            d <= radius(metal) + radius(i) + _BOND_SLACK_A
            and not (
                bonded.get(i) and lengths(metal, bonded[i]).min() < d - _BEHIND_A
            )
            for i, d in zip(place, lengths(metal, place))
        )

    return [
        place
        for place, written in zip(positions, _written_orientations(info, positions))
        if written
        and not any(is_metal_element(info.symbols[i]) for i in place)
        and any(donates(metal, place) for metal in metals)
    ]


def analyze(info, lattice) -> list[Entity]:
    """The substitutional entities of a CIF, each with its conservation level."""
    lattice = np.asarray(lattice, float)
    positions = positions_of(info, lattice)
    if not positions:
        return []
    radii = np.array(
        [get_atomic_radius(s) if has_atomic_radius(s) else 1.5 for s in info.symbols]
    )
    pairs = list(_neighbours(np.asarray(info.frac_coords, float), lattice, radii))
    positions = [
        place
        for place, written in zip(positions, _written_orientations(info, positions))
        if not written
    ]
    if not positions:
        return []
    place_of = {i: n for n, place in enumerate(positions) for i in place}
    position_of = {i: place for place in positions for i in place}
    covalent: dict[int, list] = {}
    every: dict[int, list] = {}
    for i, j, image in pairs:
        if _exclusive(info, i, j):
            continue
        every.setdefault(i, []).append((j, image))
        if not (is_metal_element(info.symbols[i]) or is_metal_element(info.symbols[j])):
            covalent.setdefault(i, []).append((j, image))

    # Occupants bonded and refined alike tie their positions into one unit.
    joined = _Sets(len(positions))
    for i, p in place_of.items():
        for j, _image in covalent.get(i, ()):
            q = place_of.get(j)
            if q is not None and q != p and _alike(info, i, j):
                joined.join(p, q)
    units: dict[int, list] = {}
    for n, place in enumerate(positions):
        units.setdefault(joined.find(n), []).append(place)
    # Equal occupancies and no PART: which occupant goes with which is open.
    crosswise = set()
    for root, unit in units.items():
        sites = [i for place in unit for i in place]
        if (
            len(unit) > 1
            and not any(info.disorder_groups[i] for i in sites)
            and all(_alike(info, sites[0], i) for i in sites)
        ):
            crosswise.add(root)

    entities: list[Entity] = []

    def add(level, held, members) -> None:
        units_held = [unit for _root, unit in held]
        entities.append(
            Entity(
                level,
                units_held,
                _sums(info, members),
                any(root in crosswise for root, _unit in held)
                or (level != "unit" and _undecided(info, units_held)),
                members,
                {} if level == "solid_solution" else _whole(info, members),
            )
        )

    waiting: list[tuple[int, list]] = []
    for root, unit in sorted(units.items()):
        members = frozenset(i for place in unit for i in place)
        if len(_whole(info, members)) == len(_sums(info, members)):
            add("unit", [(root, unit)], members)
        else:
            waiting.append((root, unit))

    # The smallest entity in which every element is whole; failing that, the
    # largest finite one in which some element is.
    for every_element in (True, False):
        for level, bonds in (("molecule", covalent), ("complex", every)):
            if not every_element:
                level, bonds = (
                    ("complex", every) if level == "molecule" else ("molecule", covalent)
                )
            groups: dict[frozenset, list] = {}
            left = []
            for root, unit in waiting:
                members, periodic = _closure(info, unit[0], bonds, position_of)
                if periodic:
                    left.append((root, unit))
                else:
                    groups.setdefault(members, []).append((root, unit))
            for closure, held in groups.items():
                members = _partial(info, closure)
                whole = _whole(info, members)
                if len(whole) == len(_sums(info, members)) or (
                    not every_element and whole
                ):
                    add(level, held, members)
                else:
                    left.extend(held)
            waiting = left
    for root, unit in waiting:
        add(
            "solid_solution",
            [(root, unit)],
            frozenset(i for place in unit for i in place),
        )
    # Ordinary disorder, as a whole: an entity that keeps all its counts and has
    # orientations that cross, or one whose positions are all such crossings.
    crossed = {
        place[0]
        for place, crosses in zip(positions, _crossed_groups(info, positions, pairs))
        if crosses
    }

    def ordinary(entity) -> bool:
        crosses = [place[0] in crossed for unit in entity.units for place in unit]
        return all(crosses) or (
            any(crosses) and len(entity.counts) == len(entity.sums)
        )

    return [entity for entity in entities if not ordinary(entity)]


# Largest number of joint configurations tabulated for coupled components.
_MAX_CONFIGURATIONS = 4096


@dataclass
class Plan:
    """How to choose the decision components that substitution touches."""

    components: list  # the solver's ``(members, weight)`` alternatives
    info: object = None
    sites: set = field(default_factory=set)  # held to no cell-wide count
    # (sites, number of them every structure holds)
    constraints: list = field(default_factory=list)
    # (sites of one row, occupancy sum) where the choice is left to the pipeline
    rows: list = field(default_factory=list)
    # (component indices, configurations, probabilities) of coupled ones
    joint: list = field(default_factory=list)
    free: list = field(default_factory=list)  # independent ones that differ
    # Single positions of a solid solution, each chosen on its own whatever
    # the solver's components hold together.
    positions: list = field(default_factory=list)
    solid: set = field(default_factory=set)  # elements without a cell count
    # (position indices, their fillings that hold the counts, weights) of an
    # entity whose positions are filled together
    together: list = field(default_factory=list)
    # Positions where linkage isomers differ (:func:`linkage_positions`)
    linkage: list = field(default_factory=list)

    def off(self, kept) -> int:
        """Atoms by which ``kept`` misses the conserved counts."""
        had = set(kept)
        missed = sum(abs(len(sites & had) - n) for sites, n in self.constraints)
        # A row may round its occupancy either way, not further.
        return missed + sum(abs(len(sites & had) - x) > _FULL for sites, x in self.rows)

    def sample(self, rng) -> dict[int, int]:
        """Alternatives of the coupled components and occupants of the solid
        solution's positions; other components are independent.

        Position ``n`` is keyed ``-1 - n``; its pick is the occupying site.
        """
        held = {n for places, _f, _w in self.together for n in places}
        picks: dict[int, int] = {
            -1 - n: rng.choices(
                place, [self.info.occupancies[i] for i in place]
            )[0]
            for n, place in enumerate(self.positions)
            if n not in held
        }
        for places, fillings, weights in self.together:
            filling = rng.choices(fillings, weights)[0]
            picks.update((-1 - n, site) for n, site in zip(places, filling))
        for group, configurations, weights in self.joint:
            picks.update(zip(group, rng.choices(configurations, weights)[0]))
        for k in self.free:
            picks[k] = rng.choices(
                range(len(self.components[k])),
                [self._occupancy(members) for members, _w in self.components[k]],
            )[0]
        return picks

    def _occupancy(self, members) -> float:
        """Of an alternative: a mean, so that its number of atoms (the H of an
        ammonium against a bare ion) does not weigh in."""
        heavy = [i for i in members if self.info.symbols[i] not in _HYDROGEN]
        heavy = heavy or list(members)
        return float(np.mean([self.info.occupancies[i] for i in heavy]))

    def representative(self) -> dict[int, int]:
        """The alternatives of one typical cell.

        Coupled components take their most probable configuration.  Of the
        independent ones that are images of each other, each alternative gets
        the whole number nearest its share.
        """
        picks = {}
        for group, configurations, weights in self.joint:
            best = max(range(len(weights)), key=lambda n: (round(weights[n], 9), -n))
            picks.update(zip(group, configurations[best]))

        def name(members):
            return tuple(sorted({self.info.asym_id[i] for i in members}))

        images: dict[tuple, list[int]] = {}
        for k in self.free:
            signature = tuple(sorted(name(m) for m, _w in self.components[k]))
            images.setdefault(signature, []).append(k)
        for signature, group in sorted(images.items()):
            first = self.components[group[0]]
            total = sum(w for _m, w in first)
            shares = {name(m): w / total for m, w in first}
            for k, key in zip(group, _quota(shares, len(group))):
                picks[k] = next(
                    n
                    for n, (m, _w) in enumerate(self.components[k])
                    if name(m) == key
                )
        images = {}
        for places, fillings, weights in self.together:
            key = tuple(name(self.positions[n]) for n in places)
            images.setdefault(key, []).append((places, fillings, weights))
        for _key, group in sorted(images.items()):

            def names(filling):
                return tuple(self.info.asym_id[i] for i in filling)

            _places, fillings, weights = group[0]
            shares: dict = {}
            for filling, weight in zip(fillings, weights):
                key = names(filling)
                shares[key] = shares.get(key, 0.0) + weight / sum(weights)
            for (places, choices, _w), key in zip(group, _quota(shares, len(group))):
                filling = next(c for c in choices if names(c) == key)
                picks.update((-1 - n, site) for n, site in zip(places, filling))
        held = {n for places, _f, _w in self.together for n in places}
        images = {}
        for n, place in enumerate(self.positions):
            if n not in held:
                images.setdefault(name(place), []).append(n)
        for _signature, group in sorted(images.items()):
            first = self.positions[group[0]]
            shares = {self.info.asym_id[i]: self.info.occupancies[i] for i in first}
            for n, row in zip(group, _quota(shares, len(group))):
                picks[-1 - n] = next(
                    i for i in self.positions[n] if self.info.asym_id[i] == row
                )
        return picks

    def apply(self, selected, picks) -> list[int]:
        """``selected`` with the held components replaced by ``picks``."""
        if not picks:
            return list(selected)
        chosen = set(selected)
        for k in picks:
            if k < 0:
                chosen.difference_update(self.positions[-1 - k])
            else:
                for members, _w in self.components[k]:
                    chosen.difference_update(members)
        for k, n in picks.items():
            if k >= 0:
                chosen.update(self.components[k][n][0])
        for k, site in picks.items():
            if k < 0:
                chosen.add(site)
        return list(selected) if chosen == set(selected) else sorted(chosen)


def _quota(shares: dict, number: int) -> list:
    """``number`` keys, each as often as the integer nearest its share."""
    wanted = {key: share * number for key, share in shares.items()}
    held = {key: int(x + 1e-9) for key, x in wanted.items()}
    for key in sorted(wanted, key=lambda k: (held[k] - wanted[k], k)):
        if sum(held.values()) < number:
            held[key] += 1
    return [key for key in sorted(held) for _n in range(held[key])]


def _fit(configurations, weights, marginals) -> list[float]:
    """``weights`` scaled until each component keeps its own probabilities."""
    table = np.array(configurations)
    p = np.array(weights, float)
    p /= p.sum()
    for _round in range(200):
        for column, wanted in enumerate(marginals):
            have = np.bincount(table[:, column], p, len(wanted))
            scale = np.divide(wanted, have, out=np.zeros_like(have), where=have > 0)
            q = p * scale[table[:, column]]
            if q.sum() > 0:
                p = q / q.sum()
    return p.tolist()


def _unpaired(info, entity, counted=None) -> set[str]:
    """Elements the CIF leaves a site or a vacancy of unwritten.

    Each position holds one occupant, so an element that trades places with a
    conserved one is conserved with it, unless it also has sites here that
    trade with nothing and do not add up.
    """
    counted = set(entity.counts) if counted is None else counted
    traded: set[str] = set()
    placed: set[int] = set()
    for unit in entity.units:
        for place in unit:
            placed.update(place)
            symbols = {info.symbols[i] for i in place}
            if symbols & counted:
                traded |= symbols - counted
    return {
        symbol
        for symbol in traded
        if any(info.symbols[i] == symbol for i in entity.members - placed)
    }


def _attainable(info, entity, symbol: str, count: int) -> bool:
    """Whether choosing unit by unit can give ``count`` atoms of ``symbol``."""
    reached = {0}
    placed: set[int] = set()
    for unit in entity.units:
        sites = [i for place in unit for i in place]
        placed.update(sites)
        shares = {round(info.occupancies[i], 2) for i in sites}
        if len(shares) > 1:
            # One occupancy, one alternative of the unit.
            options = {
                sum(
                    info.symbols[i] == symbol
                    for i in sites
                    if round(info.occupancies[i], 2) == share
                )
                for share in shares
            }
        else:
            options = {0}
            for place in unit:
                here = {int(info.symbols[i] == symbol) for i in place}
                options = {a + b for a in options for b in here}
        reached = {a + b for a in reached for b in options}
    others = sum(
        info.occupancies[i]
        for i in entity.members - placed
        if info.symbols[i] == symbol
    )
    return count - round(others) in reached


def _fill_together(result: Plan, info, entities, held) -> bool:
    """Choose the positions of each entity jointly, subject to its counts.

    Only where the components ``held`` consist of these positions alone, and
    the sites of each unit share one occupancy: a unit refined at two is one
    group of atoms or the other, never a mix.
    """
    if any(
        len({round(info.occupancies[i], 2) for p in unit for i in p}) > 1
        for e in entities
        for unit in e.units
    ):
        return False
    places = {i for e in entities for unit in e.units for p in unit for i in p}
    if not all(atoms_ <= places for atoms_ in held):
        return False
    found = []
    for entity in entities:
        positions = [place for unit in entity.units for place in unit]
        if math.prod(map(len, positions)) > _MAX_CONFIGURATIONS:
            return False
        fillings = [
            filling
            for filling in product(*positions)
            if all(
                sum(info.symbols[i] == symbol for i in filling) == count
                for symbol, count in entity.counts.items()
            )
        ]
        if not fillings:
            return False
        found.append((positions, fillings))
    for positions, fillings in found:
        start = len(result.positions)
        result.positions.extend(positions)
        result.together.append(
            (
                list(range(start, len(result.positions))),
                fillings,
                [math.prod(info.occupancies[i] for i in f) for f in fillings],
            )
        )
    return True


def plan(info, entities, components, linkage=()) -> Plan:
    """Tie the entities to the solver's decision components."""
    result = Plan(components, info=info)
    atoms = [{i for m, _w in alts for i in m} for alts in components]
    open_ = {k for k, alts in enumerate(components) if len(alts) > 1}
    touched = [{k for k in open_ if atoms[k] & e.members} for e in entities]
    groups = _Sets(len(entities))
    owner: dict[int, int] = {}
    for n, ks in enumerate(touched):
        for k in ks:
            groups.join(owner.setdefault(k, n), n)
    merged: dict[int, list[int]] = {}
    for n in range(len(entities)):
        merged.setdefault(groups.find(n), []).append(n)

    every = [set(place) for e in entities for unit in e.units for place in unit]
    for held in merged.values():
        group = sorted(set().union(*(touched[n] for n in held)))
        members = set().union(*(entities[n].members for n in held))
        # An alternative holding nothing of the entity is not an occupant of
        # its positions; such disorder is left to the conflict graph.
        if not group or any(
            not members.intersection(atoms_)
            for k in group
            for atoms_, _w in components[k]
        ):
            continue
        constraints = []
        for n in held:
            entity = entities[n]
            for symbol, count in sorted(entity.counts.items()):
                sites = frozenset(
                    i for i in entity.members if info.symbols[i] == symbol
                )
                constraints.append((sites, count))
        size = 1
        for k in group:
            size *= len(components[k])
        if size > _MAX_CONFIGURATIONS:
            continue
        configurations = list(product(*(range(len(components[k])) for k in group)))
        chosen = [
            {i for k, n in zip(group, c) for i in components[k][n][0]}
            for c in configurations
        ]
        fixed = {
            i for k, alts in enumerate(components) if k not in open_ for i in atoms[k]
        }

        def meets(n, sites, count) -> bool:
            return len(sites & (chosen[n] | fixed)) == count

        # A count is conserved only if every alternative of every component
        # occurs in some configuration that has it: F of a BF4 or a ClO4 and
        # the C of a C 0.95 / I 0.05 site are not.
        def covers(support) -> bool:
            return all(
                len({configurations[n][i] for n in support}) == len(components[k])
                for i, k in enumerate(group)
            )

        def matching(wanted):
            return [
                n for n in range(len(chosen)) if all(meets(n, *c) for c in wanted)
            ]

        kept: list = []
        for constraint in constraints:
            if covers(matching([*kept, constraint])):
                kept.append(constraint)
        support = matching(kept)
        # The solver's components can tie positions that the entity does not
        # (one PART over separate positions, images locked by ``coupled``).  A count it could reach position
        # by position is then left to the count repair over the cell, with the
        # entity's counts still to be met.
        tied = any(
            sum(bool(place & {i for m, _w in components[k] for i in m})
                for place in every) > 1
            for k in group
        )
        if tied and any(
            (sites, count) not in kept
            and _attainable(info, entities[n], info.symbols[min(sites)], count)
            for n in held
            for sites, count in constraints
            if sites and sites <= entities[n].members
        ):
            result.constraints.extend(constraints)
            # Where no choice of the components meets the counts (both images
            # of a site take the same occupant), the positions of each entity
            # are filled together instead.
            if not matching(constraints) and _fill_together(
                result, info, [entities[n] for n in held],
                [{i for m, _w in components[k] for i in m} for k in group],
            ):
                continue
            rows: dict[int, set] = {}
            for n in held:
                for i in entities[n].sites:
                    rows.setdefault(info.asym_id[i], set()).add(i)
            result.rows.extend(
                (frozenset(sites), sum(info.occupancies[i] for i in sites))
                for sites in rows.values()
            )
            continue
        result.constraints.extend(kept)
        counted = {info.symbols[i] for sites, _n in kept for i in sites}
        traded = {s for n in held for s in _unpaired(info, entities[n], counted)}
        solid = {info.symbols[i] for i in members} - counted - traded
        result.solid |= solid
        # A conserved element stays in the row and element counts of the cell,
        # which the count repair and the whole-cell program choose together;
        # only what has no count is taken out of them.
        result.sites |= {i for i in members if info.symbols[i] in solid}
        alone = [
            unit[0]
            for n in held
            for unit in entities[n].units
            if len(unit) == 1
            and not {info.symbols[i] for i in unit[0]} & (counted | traded)
        ]
        # Not where a component carries other atoms with the occupant (the F
        # of a PF6 sharing its place with ClO4): that is chosen as a whole.
        whole = [{i for m, _w in components[k] for i in m} for k in group]
        while True:
            inside = {i for place in alone for i in place}
            fit = [
                place
                for place in alone
                if all(atoms_ <= inside for atoms_ in whole if atoms_ & set(place))
            ]
            if len(fit) == len(alone):
                break
            alone = fit
        result.positions.extend(alone)
        # What comes and goes with a whole occupant has no cell count either.
        replaced = {i for place in alone for i in place}
        for k in group:
            carried = {i for m, _w in components[k] for i in m}
            if carried & {i for n in held for i in entities[n].members
                          if info.symbols[i] not in counted} and not carried <= replaced:
                result.solid |= {
                    info.symbols[i]
                    for i in carried - members
                    if info.occupancies[i] < _FULL
                    and info.symbols[i] not in (*_HYDROGEN, *counted)
                }
        placed = {i for place in alone for i in place}
        group = [k for k in group if any(set(m) - placed for m, _w in components[k])]
        if not group:
            continue
        if len(support) == len(configurations):

            # Free: the alternatives differ in what they hold, or in which
            # element they put on a position (linkage isomers).
            places = [p for n in held for unit in entities[n].units for p in unit]

            def content(atoms_):
                have = set(atoms_)
                return (
                    tuple(
                        sorted(
                            info.symbols[i]
                            for i in have
                            if info.symbols[i] not in _HYDROGEN
                        )
                    ),
                    tuple(
                        sorted(
                            (n, info.symbols[i])
                            for n, place in enumerate(places)
                            for i in have.intersection(place)
                        )
                    ),
                )

            result.free.extend(
                k for k in group if len({content(m) for m, _w in components[k]}) > 1
            )
            continue
        probability = [
            [w / sum(x for _m, x in components[k]) for _m, w in components[k]]
            for k in group
        ]
        weights = [
            float(np.prod([probability[i][a] for i, a in enumerate(configurations[n])]))
            for n in support
        ]
        support_configs = [configurations[n] for n in support]
        result.joint.append(
            (group, support_configs, _fit(support_configs, weights, probability))
        )
    result.linkage = list(linkage)
    _free_linkage(result, linkage)
    return result


def _free_linkage(result: Plan, linkage) -> None:
    """Share out linkage isomers by occupancy, whole alternatives at a time."""
    info = result.info
    taken = set(result.free) | {k for group, _c, _w in result.joint for k in group}
    for k, alternatives in enumerate(result.components):
        donors = {
            tuple(
                sorted(
                    (n, info.symbols[i])
                    for n, place in enumerate(linkage)
                    for i in set(members).intersection(place)
                )
            )
            for members, _w in alternatives
        }
        if k not in taken and len(donors) > 1:
            result.free.append(k)


def _bare(info, lattice, entities) -> list[int]:
    """Occupants with nothing bonded that stand where a metal ion can stand.

    A lone N or O that replaces a cation is an ion or molecule listed without
    its H.
    """
    places = [p for e in entities for unit in e.units for p in unit]
    candidates = {
        i
        for place in places
        if any(is_metal_element(info.symbols[j]) for j in place)
        for i in place
        if info.symbols[i] in SANITY_CHECK_CONFIG["isolated_atom_elements"]
    }
    if not candidates:
        return []
    radii = np.array(
        [get_atomic_radius(s) if has_atomic_radius(s) else 1.5 for s in info.symbols]
    )
    bonded = {
        i
        for i, j, _image in _neighbours(
            np.asarray(info.frac_coords, float), np.asarray(lattice, float), radii
        )
        if not _exclusive(info, i, j) and not is_metal_element(info.symbols[j])
    }
    return sorted(candidates - bonded)


def input_findings(info, lattice, entities, stated_h=None) -> list[dict]:
    """What the CIF leaves out of its substitutional disorder.

    ``stated_h`` is the number of H per cell the formula states.
    """
    found = []
    seen = set()
    for entity in entities:
        if entity.level == "solid_solution":
            continue
        for symbol in sorted(_unpaired(info, entity) - seen):
            seen.add(symbol)
            found.append(
                {
                    "check": "unlisted",
                    "cause": "incomplete_input",
                    "element": symbol,
                    "found": entity.sums[symbol],
                }
            )
    for symbol in sorted({info.symbols[i] for i in _bare(info, lattice, entities)}):
        found.append(
            {
                "check": "unlisted",
                "cause": "incomplete_input",
                "element": symbol,
                "bare": True,
            }
        )
    if entities and stated_h:
        listed = sum(
            x for s, x in zip(info.symbols, info.occupancies) if s in _HYDROGEN
        )
        if stated_h - listed > 0.5:
            found.append(
                {
                    "check": "unlisted",
                    "cause": "incomplete_input",
                    "element": "H",
                    "found": round(float(listed), 2),
                    "expected": stated_h,
                }
            )
    return found


# Supercells tried for one that holds the refined occupancies.
_MAX_MULTIPLE = 200


def _supercell(info, positions) -> int | None:
    """Smallest number of cells that holds every occupancy within its s.u."""
    rows: dict[int, list[int]] = {}
    for place in positions:
        for i in place:
            rows.setdefault(info.asym_id[i], []).append(i)
    for k in range(1, _MAX_MULTIPLE + 1):
        if all(
            abs(
                round(k * len(sites) * info.occupancies[sites[0]]) / (k * len(sites))
                - info.occupancies[sites[0]]
            )
            <= max((info.occupancy_su or {}).get(row, 0.0), _ROUNDING)
            for row, sites in rows.items()
        ):
            return k
    return None


def _charges(info) -> dict[int, float]:
    """Charge the CIF states for a site: its own, or its atom type's."""
    types = {
        row["symbol"]: row["oxidation_number"]["value"]
        for row in (info.cif_chemistry or {}).get("atom_types", ())
        if row.get("oxidation_number")
    }
    charges = {}
    for i, symbol in enumerate(info.raw_type_symbols):
        site = (info.site_formal_charges or [None] * len(info.symbols))[i]
        if site is not None:
            charges[i] = site
        elif symbol in types:
            charges[i] = types[symbol]
    return charges


def replica_notes(info, entities, plan, kept, method: str) -> list[str]:
    """What one structure does not say about the disorder it stands for."""
    notes = []
    had = set(kept)
    if plan.solid:
        contents = []
        for symbol in sorted(plan.solid & {info.symbols[i] for i in plan.sites}):
            sites = [i for i in plan.sites if info.symbols[i] == symbol]
            refined = sum(info.occupancies[i] for i in sites)
            contents.append(
                f"{symbol} {len(had.intersection(sites))} (refined {refined:.2f})"
            )
        positions = [
            place
            for entity in entities
            for unit in entity.units
            for place in unit
            if any(info.symbols[i] in plan.solid for i in place)
        ]
        multiple = _supercell(info, positions)
        # Where one cell holds the refined composition and this one does,
        # there is nothing to say.
        exact = multiple == 1 and all(
            abs(
                len(had.intersection(i for i in plan.sites if info.symbols[i] == s))
                - sum(info.occupancies[i] for i in plan.sites if info.symbols[i] == s)
            )
            <= _ROUNDING
            for s in plan.solid & {info.symbols[i] for i in plan.sites}
        )
        if not exact:
            size = (
                f"{multiple} cell(s)" if multiple else f"over {_MAX_MULTIPLE} cells"
            )
            kind = "one random cell" if method == "random" else "a representative cell"
            notes.append(
                f"Solid solution: this is {kind}, holding {', '.join(contents)} per "
                f"cell; {size} are needed to hold the refined occupancies within "
                "their uncertainties."
            )
        if method == "enumerate":
            notes.append(
                "method='enumerate' lists arrangements of this one composition, "
                "not every composition of the solid solution."
            )
        charges = _charges(info)
        if any(
            len({charges[i] for i in place if i in charges}) > 1 for place in positions
        ):
            notes.append(
                "Occupants of different formal charge replace each other; check "
                "that the cell is charge balanced."
            )
    if method == "optimal" and not plan.solid and plan.free:
        chosen = {i for k in plan.free for m, _w in plan.components[k] for i in m}
        places = [p for entity in entities for unit in entity.units for p in unit]
        multiple = _supercell(
            info, [p for p in [*places, *plan.linkage] if chosen.intersection(p)]
        )
        if multiple != 1:
            size = (
                f"{multiple} cells" if multiple else f"over {_MAX_MULTIPLE} cells"
            )
            notes.append(
                "This is a representative cell: the arrangements are apportioned "
                f"to the nearest whole numbers; {size} are needed to hold the "
                "refined occupancies within their uncertainties."
            )
    ambiguous = [e for e in entities if e.ambiguous]
    if ambiguous:
        site = ambiguous[0].sites[0]
        notes.append(
            "Which occupant goes with which is not determined by the CIF (equal "
            f"occupancies, no PART) near site {info.labels[site]}; the reading "
            "with the fewest distinct species was taken."
        )
    return notes


# An H this close to an atom is bonded to it; metal hydrides are longer.
_X_H_A = 1.15


def displaced_hydrogens(info, lattice, entities, kept) -> set[int]:
    """H of an occupant that a metal replaces (NH4 by Ag or Na).

    H goes with its occupant.  Where the CIF lists it at the shared place as if
    the non-metal were always there, it is left on the metal.
    """
    lattice = np.asarray(lattice, float)
    frac = np.asarray(info.frac_coords, float)
    had = set(kept)
    metals = [
        i
        for entity in entities
        for unit in entity.units
        for place in unit
        if any(not is_metal_element(info.symbols[j]) for j in place)
        for i in place
        if i in had and is_metal_element(info.symbols[i])
    ]
    hydrogens = [i for i in had if info.symbols[i] in _HYDROGEN]
    if not metals or not hydrogens:
        return set()

    def near(i):
        delta = frac[hydrogens] - frac[i]
        delta -= np.round(delta)
        close = np.linalg.norm(delta @ lattice, axis=1) <= _X_H_A
        return {h for h, hit in zip(hydrogens, close) if hit}

    found = set().union(*(near(i) for i in metals))
    for i in had:
        if not found:
            break
        if info.symbols[i] not in _HYDROGEN and not is_metal_element(info.symbols[i]):
            found -= near(i)
    return found


def followers(info, lattice, entities) -> list[list[tuple[int, frozenset]]]:
    """Per position, each occupant with the partial atoms that come with it.

    These are bonded to it and to nothing else, refined like it and on no
    shared place: the H of an ammonium, the O of a nitro group.
    """
    places = [p for e in entities for unit in e.units for p in unit]
    shared = {i for place in places for i in place}
    if not shared:
        return []
    radii = np.array(
        [get_atomic_radius(s) if has_atomic_radius(s) else 1.5 for s in info.symbols]
    )
    bonds: dict[int, list[int]] = {}
    for i, j, _image in _neighbours(
        np.asarray(info.frac_coords, float), np.asarray(lattice, float), radii
    ):
        if not (
            _exclusive(info, i, j)
            or is_metal_element(info.symbols[i])
            or is_metal_element(info.symbols[j])
        ):
            bonds.setdefault(i, []).append(j)
    _one_owner(info, np.asarray(lattice, float), places, shared, bonds)

    frac, cell = np.asarray(info.frac_coords, float), np.asarray(lattice, float)

    def close(i: int, others: list[int], reach: float) -> bool:
        if not others:
            return False
        delta = frac[others] - frac[i]
        delta -= np.round(delta)
        return bool(np.any(np.linalg.norm(delta @ cell, axis=1) <= reach))

    hydrogens = [
        j
        for j, symbol in enumerate(info.symbols)
        if symbol in _HYDROGEN and info.occupancies[j] < _FULL
    ]

    def group(i: int) -> frozenset:
        held = [
            j
            for j in set(bonds.get(i, ()))
            if j not in shared
            and info.occupancies[j] < _FULL
            and _alike(info, i, j)
        ]
        # Only atoms that end on it (H, the O of a nitro group): a longer chain
        # is a fragment with orientations of its own, and so is an occupant
        # with other partial H or two of these on one place.  There the
        # conflict graph chooses.
        if (
            not held
            or any(set(bonds.get(j, ())) - {i} for j in held)
            or any(close(j, held[n + 1 :], _SAME_DONOR_A) for n, j in enumerate(held))
            or close(i, [j for j in hydrogens if j not in held], _X_H_A)
        ):
            return frozenset()
        return frozenset(held)

    return [[(i, group(i)) for i in place] for place in places]


def _one_owner(info, lattice, places, shared, bonds) -> None:
    """Leave an atom bonded to several occupants of one position to one of them.

    Occupants refined at one place see the same neighbours.  It goes with the
    nearest, or at equal distance with the one of highest ordinary valence: the
    H of an amide disordered over its O and N positions is on N.
    """

    def length(i: int, j: int) -> float:
        d = np.asarray(info.frac_coords[i], float) - info.frac_coords[j]
        return float(np.linalg.norm((d - np.round(d)) @ lattice))

    def radius(i: int) -> float:
        symbol = info.symbols[i]
        return get_atomic_radius(symbol) if has_atomic_radius(symbol) else 1.5

    for place in places:
        claims: dict[int, list[int]] = {}
        for i in place:
            for j in set(bonds.get(i, ())) - shared:
                claims.setdefault(j, []).append(i)
        for j, owners in claims.items():
            # Not one at a distance far too short for a bond (the Cl on the
            # place of a nitro N, seen from its O).
            able = [
                i
                for i in owners
                if length(i, j) >= radius(i) + radius(j) - _BOND_SLACK_A
            ] or owners
            nearest = min(length(i, j) for i in able)
            close = [i for i in able if length(i, j) <= nearest + _SAME_BOND_A]
            top = max(DEFAULT_VALENCE.get(info.symbols[i], 0.0) for i in close)
            for i in owners:
                if i not in close or DEFAULT_VALENCE.get(info.symbols[i], 0.0) < top:
                    bonds[i] = [k for k in bonds[i] if k != j]
                    bonds[j] = [k for k in bonds.get(j, ()) if k != i]


def follow(groups, kept) -> list[int]:
    """``kept`` with the atoms of each position's occupant, and no other's."""
    had = set(kept)
    wanted: set[int] = set()
    unwanted: set[int] = set()
    for occupants in groups:
        here = [i for i, _g in occupants if i in had]
        if len(here) != 1:
            continue
        for i, group in occupants:
            (wanted if i == here[0] else unwanted).update(group)
    gone = unwanted - wanted
    added = sorted(wanted - had)
    if not added and not gone & had:
        return list(kept)
    return [i for i in kept if i not in gone] + added
