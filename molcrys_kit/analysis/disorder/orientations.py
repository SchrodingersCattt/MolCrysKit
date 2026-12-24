"""The geometry of a disordered molecule as the file lists it.

A refinement states each orientation of a disordered molecule once, in the
asymmetric unit, and the space group makes the others.  So inside one molecule
of a replica the partly occupied atoms keep the bond lengths and 1-3 distances
their rows have where they are listed; a molecule that has others was put
together from two orientations.  The same relations say which sites of the
cell form one orientation.

Rows are compared only with rows of the same assembly and disorder group, and
only pairs that are bonded, or bonded to one common row, where listed.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from ...analysis.interactions.bonding import get_bonding_threshold
from ...constants import get_atomic_radius, has_atomic_radius, is_metal_element
from ...constants.config import DISORDER_GROUPING_CONFIG as CONFIG
from ...utils.lattice_mic import fractional_minimum_image

_HYDROGEN = ("H", "D")


class _Geometry:
    def __init__(self, info, lattice, frac) -> None:
        self.info = info
        self.lattice = np.asarray(lattice, dtype=float)
        pbc = getattr(info, "pbc", None)
        self.pbc = (True, True, True) if pbc is None else pbc
        self.symbols = list(info.symbols)
        self.frac = np.asarray(frac, dtype=float)
        self.radius = np.array(
            [
                get_atomic_radius(s) if has_atomic_radius(s) else 0.5
                for s in self.symbols
            ]
        )
        self.metal = [bool(is_metal_element(s)) for s in self.symbols]
        self.partial = [
            o < CONFIG["FULL_OCCUPANCY"] and not m
            for o, m in zip(info.occupancies, self.metal)
        ]

    def vectors(self, frac_from, frac_to) -> np.ndarray:
        delta = fractional_minimum_image(
            np.atleast_2d(frac_to - frac_from), self.lattice, self.pbc
        )
        return np.atleast_2d(delta) @ self.lattice

    def distances(self, i, others, within=None) -> np.ndarray:
        """From site ``i``; ``inf`` for some sites farther than ``within``."""
        others = np.asarray(others, dtype=int)
        if within is None:
            return self.pairs([i], others)[0]
        deltas, near = self.screen(i, others, within)
        found = np.full(len(others), np.inf)
        if len(near):
            found[near] = np.linalg.norm(self.vectors(0.0, deltas[near]), axis=1)
        return found

    def screen(self, i, others, within):
        """Fractional displacements, and which of them can be within ``within``."""
        # A displacement is at least as long as its fractional component times
        # the spacing of those lattice planes, whichever image is taken.
        deltas = self.frac[others] - self.frac[i]
        folded = deltas - np.rint(deltas) * np.asarray(self.pbc, dtype=bool)
        bound = np.max(np.abs(folded) * self.plane_spacing, axis=1, initial=0.0)
        return deltas, np.flatnonzero(bound <= within + 1e-6)

    @cached_property
    def plane_spacing(self) -> np.ndarray:
        try:
            return 1.0 / np.linalg.norm(np.linalg.inv(self.lattice), axis=0)
        except np.linalg.LinAlgError:
            return np.zeros(3)

    def pairs(self, first, second) -> np.ndarray:
        """``[n, m]``: from site ``first[n]`` to ``second[m]``, in one call."""
        start = self.frac[np.asarray(first, dtype=int)]
        end = self.frac[np.asarray(second, dtype=int)]
        delta = (end[None, :, :] - start[:, None, :]).reshape(-1, 3)
        vectors = self.vectors(0.0, delta)
        return np.linalg.norm(vectors, axis=1).reshape(len(start), len(end))

    def overlap(self, i, j, distance) -> bool:
        return distance < CONFIG["CLASH_FRACTION"] * (self.radius[i] + self.radius[j])

    def within_bond(self, i, j, distance) -> bool:
        return distance < get_bonding_threshold(
            self.radius[i], self.radius[j], self.metal[i], self.metal[j]
        )

    def bonded(self, i, j, distance) -> bool:
        return not self.overlap(i, j, distance) and self.within_bond(i, j, distance)


@dataclass
class ListedGeometry:
    """Relations between asymmetric-unit rows, from their listed coordinates."""

    bonds: dict  # (row, row) -> distance
    angles: dict  # (row, row) -> list of 1-3 distances
    neighbours: dict  # row -> bonded rows

    def lengths(self, a, b) -> list:
        found = list(self.angles.get((a, b), ()))
        if (a, b) in self.bonds:
            found.append(self.bonds[a, b])
        return found


def listed_geometry(info, lattice) -> ListedGeometry | None:
    rows = getattr(info, "asym_id", None)
    source = getattr(info, "source_asu_fractional", None)
    if not rows or source is None or len(source) != len(rows):
        return None
    first: dict[int, int] = {}
    for site, row in enumerate(rows):
        first.setdefault(row, site)
    geometry = _Geometry(info, lattice, source)
    kinds: dict[tuple, list[int]] = defaultdict(list)
    for row, site in first.items():
        if geometry.partial[site]:
            assembly = info.assemblies[site] if info.assemblies else ""
            kinds[assembly, info.disorder_groups[site]].append(site)
    bonds, angles, neighbours = {}, defaultdict(list), defaultdict(set)
    for sites in kinds.values():
        near: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
        for n, i in enumerate(sites[:-1]):
            others = sites[n + 1 :]
            vectors = geometry.vectors(geometry.frac[i], geometry.frac[others])
            for j, vector in zip(others, vectors):
                distance = float(np.linalg.norm(vector))
                if geometry.bonded(i, j, distance):
                    a, b = rows[i], rows[j]
                    bonds[a, b] = bonds[b, a] = distance
                    neighbours[a].add(b)
                    neighbours[b].add(a)
                    near[i][j] = vector
                    near[j][i] = -vector
        for arms in near.values():
            for i, left in arms.items():
                for j, right in arms.items():
                    distance = float(np.linalg.norm(left - right))
                    if i != j and not geometry.overlap(i, j, distance):
                        angles[rows[i], rows[j]].append(distance)
    _complete_by_symmetry(info, lattice, first, neighbours, angles)
    return ListedGeometry(bonds, dict(angles), dict(neighbours))


def _complete_by_symmetry(info, lattice, first, neighbours, angles) -> None:
    """Add 1-3 distances of a molecule that the site symmetry completes.

    Around a centre on a special position (the P of a PF6) several images of a
    listed ligand are there together, so two rows are also trans where they are
    listed cis.  All sites of two rows around the listed centre count if none
    of them overlaps another; where some do, they are alternatives.
    """
    geometry = _Geometry(info, lattice, info.frac_coords)
    sites_of: dict[int, list[int]] = defaultdict(list)
    for site, row in enumerate(info.asym_id):
        sites_of[row].append(site)
    for centre_row, arms in neighbours.items():
        centre = first[centre_row]
        around = {}
        for row in arms:
            distances = geometry.distances(centre, sites_of[row])
            around[row] = [
                i
                for i, d in zip(sites_of[row], distances)
                if geometry.bonded(centre, i, d)
            ]
        # One image of each row is what the listed coordinates already show.
        if all(len(found) <= 1 for found in around.values()):
            continue
        for a in arms:
            for b in arms:
                sites = sorted(set(around[a]) | set(around[b]))
                if len(sites) < 2:
                    continue
                table = {i: geometry.distances(i, sites) for i in sites}
                if any(
                    i != j and geometry.overlap(i, j, d)
                    for i in sites
                    for j, d in zip(sites, table[i])
                ):
                    continue
                known = angles[a, b]
                for i in around[a]:
                    for j, d in zip(sites, table[i]):
                        if i != j and j in around[b]:
                            if all(abs(d - x) > 1e-3 for x in known):
                                known.append(float(d))


def geometry_findings(info, lattice, listed, frac, kept) -> list[dict]:
    """Partly occupied pairs of ``kept`` at a distance their rows never have."""
    if listed is None or not listed.bonds:
        return []
    geometry = _Geometry(info, lattice, frac)
    rows = info.asym_id
    atoms = [
        int(i)
        for i in kept
        if not geometry.metal[i] and geometry.symbols[i] not in _HYDROGEN
    ]
    if not atoms:
        return []
    arms: dict[int, list] = defaultdict(list)
    wrong: dict[tuple[int, int], tuple[float, float]] = {}
    tolerance = CONFIG["ORIENTATION_TOLERANCE_A"]

    def judge(i, j, distance, expected):
        if expected and min(abs(distance - d) for d in expected) > tolerance:
            closest = min(expected, key=lambda d: abs(distance - d))
            wrong.setdefault((min(i, j), max(i, j)), (distance, closest))

    # Only pairs with a partly occupied atom are judged, so only those are met.
    for i in (i for i in atoms if geometry.partial[i]):
        vectors = geometry.vectors(geometry.frac[i], geometry.frac[atoms])
        lengths = np.linalg.norm(vectors, axis=1)
        for j, vector, distance in zip(atoms, vectors, lengths):
            if i == j or not geometry.within_bond(i, j, distance):
                continue
            # Two atoms of one molecule may also sit too close to be real.
            listed_bond = (rows[i], rows[j]) in listed.bonds
            if geometry.overlap(i, j, distance) and not listed_bond:
                continue
            arms[j].append((i, -vector))
            if i < j and listed_bond and geometry.partial[j]:
                judge(i, j, float(distance), listed.lengths(rows[i], rows[j]))
    for partners in arms.values():
        for n, (i, left) in enumerate(partners):
            for j, right in partners[n + 1 :]:
                pair = (rows[i], rows[j])
                if pair in listed.angles:
                    distance = float(np.linalg.norm(left - right))
                    if not geometry.overlap(i, j, distance):
                        judge(i, j, distance, listed.lengths(*pair))
    if not wrong:
        return []
    (i, j), (found, expected) = sorted(wrong.items())[0]
    torn = _input_cannot_join(geometry, listed, rows, arms, wrong)
    return [
        {
            "check": "geometry",
            "cause": "input_disagreement" if torn else "resolver",
            "atoms": [str(info.labels[i]), str(info.labels[j])],
            "count": len(wrong),
            "expected": round(expected, 2),
            "found": round(found, 2),
        }
    ]


def _input_cannot_join(geometry, listed, rows, arms, wrong) -> bool:
    """Whether the input's own sites, and not the choice, make ``wrong``.

    An atom bonded to two images of one row (two ring atoms mirrored into each
    other) is torn when no site of its row has the listed length to both.  True
    when every wrong pair hangs on such an atom.
    """
    sites_of: dict[int, list[int]] = defaultdict(list)
    for site, row in enumerate(rows):
        sites_of[row].append(site)
    tolerance = CONFIG["ORIENTATION_TOLERANCE_A"]
    torn: list[tuple[int, set[int]]] = []
    for centre, partners in arms.items():
        mates: dict[int, list[int]] = defaultdict(list)
        for i, _vector in partners:
            if (rows[centre], rows[i]) in listed.bonds:
                mates[rows[i]].append(i)
        for row, found in mates.items():
            if len(found) != 2:
                continue
            length = listed.bonds[rows[centre], row]
            apart = geometry.pairs(found, sites_of[rows[centre]])
            if not np.any(np.all(np.abs(apart - length) <= tolerance, axis=0)):
                torn.append((centre, {i for i, _vector in partners}))
    return all(
        any(c in (i, j) or {i, j} <= around for c, around in torn)
        for i, j in wrong
    )


def orientation_places(info, lattice, listed) -> list[list[tuple[int, ...]]]:
    """Competing orientations of whole disordered molecules.

    An orientation is one site for every row of a listed fragment, with all the
    listed bond lengths and 1-3 distances.  A place is returned only if its
    orientations account for the occupancies: they overlap or share sites,
    their weights add up to one, the weights on each site add up to its
    occupancy, and none of them bonds to an atom outside it that could be there
    with it (the fragment is a whole molecule).
    """
    if listed is None or not listed.bonds:
        return []
    geometry = _Geometry(info, lattice, info.frac_coords)
    sites_of: dict[int, list[int]] = defaultdict(list)
    for site, row in enumerate(info.asym_id):
        sites_of[row].append(site)
    heavy = [i for i, s in enumerate(geometry.symbols) if s not in _HYDROGEN]
    result, seen = [], set()
    for start in sorted(listed.neighbours):
        if start in seen:
            continue
        fragment, pending = {start}, [start]
        while pending:
            for row in listed.neighbours[pending.pop()]:
                if row not in fragment:
                    fragment.add(row)
                    pending.append(row)
        seen |= fragment
        orientations = _orientations(geometry, listed, sites_of, fragment)
        nested = not orientations
        if nested:
            orientations = _nested(geometry, listed, sites_of, fragment)
        if not orientations:
            continue
        covered = set().union(*orientations)
        if covered != {i for row in fragment for i in sites_of[row]}:
            continue
        if nested:
            # A position the whole group gives up to one atom (Cl or NO2).
            orientations += [
                frozenset([j]) for j in _rivals(geometry, covered, heavy)
            ]
        for group in _competing(geometry, orientations):
            # The ligand sets of one parent exclude each other by occupancy,
            # even where two of their sites are a bond length apart.
            together = frozenset().union(*group) if nested else frozenset()
            if _accounts_for(geometry, group, heavy, together):
                result.append(sorted(tuple(sorted(o)) for o in group))
    return result


def _orientations(geometry, listed, sites_of, fragment) -> list[frozenset]:
    """Every choice of one site per row that has the listed distances."""
    start = min(fragment, key=lambda row: (len(sites_of[row]), row))
    order = [start]
    for row in order:
        order += sorted(listed.neighbours[row] - set(order))
    tolerance = CONFIG["ORIENTATION_TOLERANCE_A"]
    budget = [CONFIG["CONFIGURATION_LIMIT"] * 5]
    found: set[frozenset] = set()
    tables: dict[tuple[int, int], np.ndarray] = {}

    def table(other, row):
        """``[n, m]``: whether site m of ``row`` fits site n of ``other``."""
        if (other, row) not in tables:
            candidates = sites_of[row]
            rows = []
            apart = geometry.pairs(sites_of[other], candidates)
            for i, distances in zip(sites_of[other], apart):
                if (row, other) in listed.bonds:
                    fits = np.abs(distances - listed.bonds[row, other]) <= tolerance
                elif (row, other) in listed.angles:
                    expected = np.array(listed.angles[row, other])
                    fits = (
                        np.abs(distances[:, None] - expected[None]).min(axis=1)
                        <= tolerance
                    )
                else:
                    fits = distances >= CONFIG["CLASH_FRACTION"] * (
                        geometry.radius[i] + geometry.radius[candidates]
                    )
                rows.append(fits)
            tables[other, row] = np.array(rows)
        return tables[other, row]

    def search(chosen):
        budget[0] -= 1
        if budget[0] < 0:
            return
        if len(chosen) == len(order):
            found.add(frozenset(sites_of[r][n] for r, n in zip(order, chosen)))
            return
        row = order[len(chosen)]
        fits = np.ones(len(sites_of[row]), dtype=bool)
        for n, other in zip(chosen, order):
            fits &= table(other, row)[n]
        for n in np.flatnonzero(fits):
            search([*chosen, int(n)])

    for n in range(len(sites_of[start])):
        search([n])
    return sorted(found, key=sorted) if budget[0] >= 0 else []


def _nested(geometry, listed, sites_of, fragment) -> list[frozenset]:
    """Orientations of a partial parent whose ligands divide its occupancy.

    NO2 at 0.5 with its O listed at 0.35 and 0.15 is two orientations: the
    parent rows with the child rows of one occupancy.  The child occupancies
    add up to the parent's.
    """
    occupancy = geometry.info.occupancies
    of_row = {row: round(float(occupancy[sites_of[row][0]]), 3) for row in fragment}
    top = max(of_row.values())
    parents = {row for row, value in of_row.items() if value == top}
    classes = sorted(set(of_row.values()) - {top})
    if len(classes) < 2 or abs(sum(classes) - top) > CONFIG["UNIT_OCCUPANCY_SLACK"]:
        return []
    found = []
    for value in classes:
        rows = parents | {row for row, v in of_row.items() if v == value}
        if any(not listed.neighbours[row] & parents for row in rows - parents):
            return []
        within = {row: listed.neighbours[row] & rows for row in rows}
        part = _orientations(
            geometry, replace(listed, neighbours=within), sites_of, rows
        )
        if not part:
            return []
        found += part
    return found


def _rivals(geometry, covered, heavy) -> list[int]:
    """Partly occupied sites outside ``covered`` that overlap one of its sites."""
    found = set()
    for i in covered:
        distances = geometry.distances(i, heavy, within=CONFIG["NEIGHBOR_CUTOFF_A"])
        found.update(
            int(j)
            for j, d in zip(heavy, distances)
            if j not in covered and geometry.partial[j] and geometry.overlap(i, j, d)
        )
    return sorted(found)


def _overlapping_sites(geometry, sites):
    """Pairs of ``sites`` (with themselves too) closer than the clash limit."""
    first, second, deltas = [], [], []
    largest = geometry.radius[sites].max(initial=0.0)
    for position, i in enumerate(sites.tolist()):
        others = sites[position:]
        reach = CONFIG["CLASH_FRACTION"] * (geometry.radius[i] + largest)
        delta, near = geometry.screen(i, others, reach)
        first.append(np.full(len(near), i))
        second.append(others[near])
        deltas.append(delta[near])
    if not first:
        return []
    i, j = np.concatenate(first), np.concatenate(second)
    # One minimum-image call for all of them.
    lengths = np.linalg.norm(geometry.vectors(0.0, np.concatenate(deltas)), axis=1)
    close = lengths < CONFIG["CLASH_FRACTION"] * (
        geometry.radius[i] + geometry.radius[j]
    )
    return zip(i[close].tolist(), j[close].tolist())


def _competing(geometry, orientations) -> list[list[frozenset]]:
    """Groups of orientations that share a site or hold overlapping atoms."""
    parent = list(range(len(orientations)))

    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    holders: dict[int, list[int]] = defaultdict(list)
    for n, orientation in enumerate(orientations):
        for i in orientation:
            holders[i].append(n)
    for i, j in _overlapping_sites(geometry, np.array(sorted(holders), dtype=int)):
        for n in holders[i]:
            for m in holders[j]:
                parent[find(n)] = find(m)
    groups: dict[int, list[frozenset]] = defaultdict(list)
    for n, orientation in enumerate(orientations):
        groups[find(n)].append(orientation)
    return list(groups.values())


def _accounts_for(geometry, orientations, heavy, apart=frozenset()) -> bool:
    if len(orientations) < 2:
        return False
    occupancy = geometry.info.occupancies
    slack = CONFIG["UNIT_OCCUPANCY_SLACK"]
    weights = [min(occupancy[i] for i in o) for o in orientations]
    if abs(sum(weights) - 1.0) > slack:
        return False
    on_site: dict[int, float] = defaultdict(float)
    for orientation, weight in zip(orientations, weights):
        for i in orientation:
            on_site[i] += weight
    if any(
        abs(total - occupancy[i]) > CONFIG["OCCUPANCY_TOLERANCE"]
        for i, total in on_site.items()
    ):
        return False
    others = np.array([j for j in heavy if not geometry.metal[j]], dtype=int)
    contacts: dict[int, tuple[set, set]] = {}
    for orientation in orientations:
        overlapped: set[int] = set()
        reached: set[int] = set()
        for i in orientation:
            if i not in contacts:
                distances = geometry.distances(
                    i, others, within=CONFIG["NEIGHBOR_CUTOFF_A"]
                )
                near = np.flatnonzero(distances < CONFIG["NEIGHBOR_CUTOFF_A"])
                pairs = [(int(others[n]), float(distances[n])) for n in near]
                contacts[i] = (
                    {j for j, d in pairs if geometry.overlap(i, j, d)},
                    {j for j, d in pairs if geometry.bonded(i, j, d)},
                )
            overlapped |= contacts[i][0]
            reached |= contacts[i][1]
        if reached - overlapped - orientation - apart:
            return False
    return True
