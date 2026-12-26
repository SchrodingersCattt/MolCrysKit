"""Whole orientations of molecules that sit on a symmetry element.

A small molecule or ion on a site of high symmetry is refined as a few atoms of
low occupancy, and the site symmetry makes many images of each.  One
orientation holds ``occupancy x images`` of every row: often a whole number of
copies of what is listed (the listed atoms as they stand), sometimes more (two
listed Cl of a VOCl4 stand for four).  Which images belong together is not
written in the file.  The general resolver decides that pairwise and can end
with a molecule put together from several orientations.

This module lists the complete orientations first and then chooses one for
every place:

1. A *place* is a point whose site symmetry turns the listed atoms into each
   other so that every row adds up to a whole number there.
2. One orientation is built from images of the listed fragments, each fragment
   moved as a whole.  Where several images are needed, the ones that repel each
   other least and keep the listed bond lengths are taken.
3. The site symmetry gives the other orientations, all equally occupied.
4. One orientation per place is chosen so that neighbours do not collide.

Nothing here knows an element, a compound or a space group; radii and the usual
number of bonds of an atom are the only chemistry used.
"""

from __future__ import annotations

import random
import warnings
from dataclasses import dataclass, field, replace
from itertools import combinations

import numpy as np

from ...chemistry.models import ALLOWED_VALENCES
from .balance import _formula_sum
from ...constants import (
    get_atomic_radius,
    get_vdw_radius,
    has_atomic_radius,
    is_metal_element,
)

_FULL = 0.999
_HYDROGEN = ("H", "D")
_BOND_SLACK_A = 0.45
_SAME_SITE_A = 0.15
# Images of one row nearer than this are one atom of the molecule, seen twice.
_SAME_ATOM_A = 1.0
# Largest departure of occupancy x images from a whole number.
_WHOLE_TOL = 0.12
# How far the images of one place may lie apart.
_PLACE_RADIUS_A = 4.0
_BEAM = 120
# H of one molecule are further apart than this (1.5 A in water, 1.6 in CH3).
_H_APART_A = 1.3
_MAX_SITES = 6000
_MAX_ORIENTATIONS = 400
# Contacts below this share of the van der Waals sum count against a choice.
_CONTACT = 0.85
_STARTS = 24
# What the least occupied alternative costs against the most occupied one.
_FAVOUR = 0.5


@dataclass
class Place:
    """One point of the cell and the complete orientations it can hold."""

    sites: frozenset  # every partial site that belongs here
    orientations: list  # sorted tuples of sites
    weights: list = field(default_factory=list)  # sums to one
    shares: list = field(default_factory=list)  # of the alternative each is of
    several: bool = False  # an orientation needs several images of a listed atom


class _Cell:
    """Sites, symmetry permutations and distances of one structure."""

    def __init__(self, info, lattice) -> None:
        self.info = info
        self.lattice = np.asarray(lattice, dtype=float)
        self.frac = np.asarray(info.frac_coords, dtype=float)
        self.n = len(info.labels)
        self.rows = list(info.asym_id)
        self.occupancy = np.asarray(info.occupancies, dtype=float)
        self.symbols = info.symbols
        self.radius = np.array(
            [get_atomic_radius(s) if has_atomic_radius(s) else 1.5 for s in self.symbols]
        )
        self.heavy = np.array([s not in _HYDROGEN for s in self.symbols])
        symmetry = info.crystal_symmetry or info.source_symmetry
        self.operations = list(symmetry.operations) if symmetry is not None else []
        self.sites_of: dict[int, list[int]] = {}
        for site, row in enumerate(self.rows):
            self.sites_of.setdefault(row, []).append(site)
        shifts = np.array(
            [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
        )
        self.shifts = shifts @ self.lattice

    def distances(self, points, others) -> np.ndarray:
        """Shortest distances between two sets of fractional points."""
        delta = np.asarray(points)[:, None, :] - np.asarray(others)[None, :, :]
        delta = (delta - np.round(delta)) @ self.lattice
        best = np.full(delta.shape[:2], np.inf)
        for shift in self.shifts:
            np.minimum(best, np.einsum("ijk,ijk->ij", delta + shift, delta + shift), best)
        return np.sqrt(best)

    def nearest_images(self, point, others) -> np.ndarray:
        """``others`` moved by lattice vectors next to ``point`` (fractional)."""
        others = np.asarray(others, dtype=float)
        delta = others - point
        return others - np.round(delta)

    def permutation(self, operation) -> np.ndarray | None:
        """Site that each site is moved to, ``None`` where one is missing."""
        moved = operation.apply(self.frac)
        target = np.full(self.n, -1)
        for sites in self.sites_of.values():
            sites = np.asarray(sites)
            delta = moved[sites][:, None, :] - self.frac[sites][None, :, :]
            delta = (delta - np.round(delta)) @ self.lattice
            distance = np.einsum("ijk,ijk->ij", delta, delta)
            nearest = distance.argmin(axis=1)
            if distance[np.arange(len(sites)), nearest].max() > _SAME_SITE_A**2:
                return None
            target[sites] = sites[nearest]
        return target


def _listed(cell: _Cell) -> dict[int, tuple[int, np.ndarray]]:
    """For each partial row its site at the listed coordinates, and those."""
    source = cell.info.source_asu_fractional
    found = {}
    for row, sites in cell.sites_of.items():
        if not 0 < cell.occupancy[sites[0]] < _FULL:
            continue
        point = np.asarray(source[sites[0]], dtype=float)
        distance = cell.distances(point[None], cell.frac[sites])[0]
        site = sites[int(distance.argmin())]
        found[row] = (site, cell.nearest_images(point, cell.frac[site][None])[0])
    return found


def _same_group(info, a: int, b: int) -> bool:
    """Whether the PART numbers allow two sites in one orientation."""
    left, right = info.disorder_groups[a], info.disorder_groups[b]
    return not left or not right or left == right


def _fragments(cell: _Cell, listed) -> list[dict]:
    """Listed partial atoms bonded to each other, with unwrapped positions.

    Atoms of one PART that hang on the same full atom are one fragment too.
    """
    info, rows = cell.info, sorted(listed)
    sites = np.array([listed[r][0] for r in rows])
    points = np.array([listed[r][1] for r in rows])
    if not len(rows):
        return []
    distance = cell.distances(points, points)
    reach = cell.radius[sites][:, None] + cell.radius[sites][None, :] + _BOND_SLACK_A
    joined = distance <= reach
    metal = np.array([is_metal_element(cell.symbols[s]) for s in sites])
    full = np.flatnonzero(cell.occupancy >= _FULL)
    hold = {}
    if len(full):
        near = cell.distances(points, cell.frac[full])
        bonded = near <= cell.radius[sites][:, None] + cell.radius[full][None] + _BOND_SLACK_A
        for a, b in combinations(range(len(rows)), 2):
            if (
                info.disorder_groups[sites[a]]
                and info.disorder_groups[sites[a]] == info.disorder_groups[sites[b]]
                and info.assemblies[sites[a]] == info.assemblies[sites[b]]
                and np.any(bonded[a] & bonded[b])
            ):
                hold[a, b] = True
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for a, b in combinations(range(len(rows)), 2):
        hydrogens = not cell.heavy[sites[a]] and not cell.heavy[sites[b]]
        if hydrogens or not _same_group(info, sites[a], sites[b]):
            continue
        if joined[a, b] or hold.get((a, b)):
            parent[max(find(a), find(b))] = min(find(a), find(b))
    groups: dict[int, list[int]] = {}
    for k in range(len(rows)):
        groups.setdefault(find(k), []).append(k)
    fragments = []
    for members in groups.values():
        # Unwrap along contacts so that the fragment is in one piece.
        place = {members[0]: points[members[0]]}
        while len(place) < len(members):
            a, b = min(
                ((a, b) for a in place for b in members if b not in place),
                key=lambda pair: (distance[pair], pair),
            )
            place[b] = cell.nearest_images(place[a], points[b][None])[0]
        fragments.append(
            {
                "sites": [int(sites[k]) for k in members],
                "points": np.array([place[k] for k in members]),
                "metal": bool(metal[members].any()),
                "group": max(
                    (int(info.disorder_groups[sites[k]]) for k in members),
                    key=lambda g: (abs(g), g),
                ),
            }
        )
    return fragments


def _anchors(cell: _Cell, fragment) -> list[tuple[int, np.ndarray]]:
    """Full non-H atoms bonded to a fragment: ``(site, position beside it)``."""
    heavy = [k for k, s in enumerate(fragment["sites"]) if cell.heavy[s]]
    full = [i for i in range(cell.n) if cell.occupancy[i] >= _FULL and cell.heavy[i]]
    if not heavy or not full:
        return []
    found = {}
    distance = cell.distances(fragment["points"][heavy], cell.frac[full])
    for a, k in enumerate(heavy):
        reach = cell.radius[fragment["sites"][k]] + cell.radius[full] + _BOND_SLACK_A
        for b in np.flatnonzero(distance[a] <= reach):
            image = cell.nearest_images(fragment["points"][k], cell.frac[full[b]][None])
            found[full[b]] = image[0]
    return sorted(found.items())


def _fixing(cell: _Cell, point) -> list[int]:
    """Operations that leave a point where it is, up to a lattice vector."""
    kept = []
    for n, operation in enumerate(cell.operations):
        delta = operation.apply(point[None])[0] - point
        delta -= np.round(delta)
        if np.linalg.norm(delta @ cell.lattice) < 0.01:
            kept.append(n)
    return kept


def _images(cell: _Cell, permutations, operations, site: int) -> list[int]:
    return sorted({int(permutations[g][site]) for g in operations})


def _centres(cell: _Cell, fragment, anchors):
    """Points about which the images of a fragment could be one place."""
    heavy = [k for k, s in enumerate(fragment["sites"]) if cell.heavy[s]]
    if not heavy:
        return
    if len(anchors) == 1:
        yield anchors[0][1]
        return
    middle = fragment["points"][heavy].mean(axis=0)
    if anchors:
        middle = np.mean([point for _site, point in anchors], axis=0)
    moved = []
    for operation in cell.operations:
        image = operation.apply(middle[None])[0]
        image = cell.nearest_images(middle, image[None])[0]
        moved.append((float(np.linalg.norm((image - middle) @ cell.lattice)), tuple(image)))
    moved.sort()
    seen: list[np.ndarray] = []
    for count in range(1, len(moved) + 1):
        if moved[count - 1][0] > _PLACE_RADIUS_A:
            break
        if count < len(moved) and moved[count][0] - moved[count - 1][0] < 0.02:
            continue
        point = np.mean([image for _d, image in moved[:count]], axis=0)
        if any(np.linalg.norm((point - p) @ cell.lattice) < 1e-3 for p in seen):
            continue
        seen.append(point)
        yield point
    # Or the points one operation and its powers leave in place.
    for operation in cell.operations:
        orbit = [middle]
        while len(orbit) <= 12:
            image = operation.apply(orbit[-1][None])[0]
            image = cell.nearest_images(middle, image[None])[0]
            if np.linalg.norm((image - middle) @ cell.lattice) > _PLACE_RADIUS_A:
                break
            if np.linalg.norm((image - middle) @ cell.lattice) < 1e-3:
                point = np.mean(orbit, axis=0)
                if not any(np.linalg.norm((point - p) @ cell.lattice) < 1e-3 for p in seen):
                    seen.append(point)
                    yield point
                break
            orbit.append(image)


def _bond_limit(symbol: str) -> int:
    return int(max(ALLOWED_VALENCES.get(symbol, (12.0,))))


class _Builder:
    """Beam search for the best complete orientation at one place."""

    def __init__(self, cell: _Cell, centre, operations, permutations, fragments, counts):
        self.cell, self.counts = cell, counts
        sites = sorted(
            {
                int(permutations[g][s])
                for fragment in fragments
                for s in fragment["sites"]
                for g in operations
            }
        )
        full = np.flatnonzero((cell.occupancy >= _FULL) & cell.heavy)
        around = cell.distances(centre[None], cell.frac[full])[0] if len(full) else []
        self.fixed = [int(i) for i, d in zip(full, around) if d < _PLACE_RADIUS_A]
        self.sites = sites + self.fixed
        self.at = {s: k for k, s in enumerate(self.sites)}
        points = cell.nearest_images(centre, cell.frac[self.sites])
        cartesian = points @ cell.lattice
        self.distance = np.linalg.norm(cartesian[:, None] - cartesian[None], axis=2)
        radius = cell.radius[self.sites]
        self.touch = radius[:, None] + radius[None, :]
        # Listed bond lengths between rows.
        self.bonds: dict[tuple[int, int], float] = {}
        for fragment in fragments:
            where = fragment["points"] @ cell.lattice
            for a, b in combinations(range(len(where)), 2):
                i, j = fragment["sites"][a], fragment["sites"][b]
                d = float(np.linalg.norm(where[a] - where[b]))
                if not cell.heavy[i] and not cell.heavy[j]:
                    continue
                if d <= cell.radius[i] + cell.radius[j] + _BOND_SLACK_A:
                    self.bonds[cell.rows[i], cell.rows[j]] = d
                    self.bonds[cell.rows[j], cell.rows[i]] = d

    def cost(self, chosen) -> float:
        """Repulsion of a set of sites plus the strain of its listed bonds."""
        cell = self.cell
        members = [*chosen, *self.fixed]
        index = [self.at[s] for s in members]
        distance = self.distance[np.ix_(index, index)]
        touch = self.touch[np.ix_(index, index)]
        near = distance <= touch + _BOND_SLACK_A
        np.fill_diagonal(near, False)
        limits = np.array([_bond_limit(cell.symbols[s]) for s in members])
        total = 0.0
        new = len(chosen)
        crowded = near.sum(axis=1) > limits
        # Bonds of the listed kind, once per atom and neighbouring row.
        for a in range(new):
            row = cell.rows[members[a]]
            for b in range(new):
                if a == b:
                    continue
                length = self.bonds.get((row, cell.rows[members[b]]))
                if length is not None and near[a, b]:
                    total += 20.0 * (distance[a, b] - length) ** 2
        ratio = (touch + 1.4) / np.maximum(distance, 0.05)
        push = ratio**6
        bonded = near & ~(crowded[:, None] | crowded[None, :]) & (distance > 0.75 * touch)
        # Two atoms on one centre repel; unlisted three-membered rings are not made.
        listed = np.array(
            [[(cell.rows[a], cell.rows[b]) in self.bonds for b in members] for a in members]
        )
        bonded &= listed | ((near.astype(int) @ near.astype(int)) == 0)
        push[bonded] = 0.0
        # A site left out by the fixed atoms' own distances does not count.
        block = np.triu(push, 1)
        block[new:, new:] = 0.0
        hydrogen = ~cell.heavy[members]
        weight = np.where(hydrogen[:, None] | hydrogen[None, :], 0.05, 1.0)
        return total + float((block * weight).sum())

    def loose(self, chosen) -> int:
        """Atoms without the listed neighbours that the full set should have."""
        cell = self.cell
        index = [self.at[s] for s in chosen]
        missing = 0
        for a, site in zip(index, chosen):
            row = cell.rows[site]
            for (r, other), length in self.bonds.items():
                # How many H an atom has is for their own row to say.
                if r != row or not cell.heavy[cell.sites_of[other][0]]:
                    continue
                gaps = [
                    abs(self.distance[a, b] - length)
                    for b, s in zip(index, chosen)
                    if cell.rows[s] == other
                ]
                missing += not gaps or min(gaps) > 0.35
        return missing

    def add(self, chosen: tuple, extra) -> tuple | None:
        """``chosen`` with a fragment image, or ``None`` if there is no room."""
        cell = self.cell
        result = list(chosen)
        have: dict[int, list[int]] = {}
        for s in result:
            have.setdefault(cell.rows[s], []).append(s)
        for s in extra:
            row = cell.rows[s]
            mates = have.setdefault(row, [])
            if s in mates:
                continue
            if len(mates) >= self.counts[row]:
                k = self.at[s]
                if cell.heavy[s] and min(self.distance[k, self.at[m]] for m in mates) > _SAME_ATOM_A:
                    return None
                continue
            mates.append(s)
            result.append(s)
        return tuple(sorted(result))

    def build(self, blocks) -> tuple | None:
        """The best orientation from the images in ``blocks`` (a list per fragment)."""
        beam: list[tuple[float, tuple]] = [(0.0, ())]
        for images in blocks:
            rows = {self.cell.rows[s] for image in images for s in image}
            need = max(self.counts[r] for r in rows)
            first = beam == [(0.0, ())]
            for _step in range(need):
                pool: dict[tuple, float] = {}
                for score, chosen in beam:
                    counted = {r: 0 for r in rows}
                    for s in chosen:
                        if self.cell.rows[s] in counted:
                            counted[self.cell.rows[s]] += 1
                    if all(counted[r] >= self.counts[r] for r in rows):
                        pool.setdefault(chosen, score)
                        continue
                    # The first image can be any: the others follow by symmetry.
                    options = images[:1] if first and not chosen else images
                    for image in options:
                        grown = self.add(chosen, image)
                        if grown is None or grown == chosen or grown in pool:
                            continue
                        pool[grown] = self.cost(grown)
                if not pool:
                    return None
                ranked = sorted(pool.items(), key=lambda item: (round(item[1], 6), item[0]))
                beam = [(score, chosen) for chosen, score in ranked[:_BEAM]]
        for _score, chosen in beam:
            held: dict[int, int] = {}
            for s in chosen:
                held[self.cell.rows[s]] = held.get(self.cell.rows[s], 0) + 1
            if held == self.counts and not self.loose(chosen) and self.possible(chosen):
                return self.with_hydrogens(chosen, blocks)
        return None

    def with_hydrogens(self, chosen, blocks) -> tuple:
        """``chosen`` with its H chosen one by one, where that is less crowded.

        H rows of a fragment on a special position need not come in the same
        number of images as its other atoms, so the images taken for those can
        leave H on top of each other.
        """
        cell = self.cell
        hydrogens = [s for s in chosen if not cell.heavy[s]]
        if len(hydrogens) < 2:
            return chosen
        index = [self.at[s] for s in hydrogens]
        gaps = self.distance[np.ix_(index, index)] + 9.0 * np.eye(len(index))
        if gaps.min() > _H_APART_A:
            return chosen
        kept = [s for s in chosen if cell.heavy[s]]
        sites = {s for images in blocks for image in images for s in image}
        beam = [(self.cost(kept), tuple(kept))]
        for row in sorted({cell.rows[s] for s in hydrogens}):
            options = [
                s
                for s in sorted(sites)
                if cell.rows[s] == row
                and any(
                    abs(self.distance[self.at[s], self.at[k]] - length) < 0.1
                    for k in kept
                    for length in [self.bonds.get((row, cell.rows[k]))]
                    if length is not None
                )
            ]
            for _n in range(self.counts[row]):
                pool = {
                    tuple(sorted((*state, s)))
                    for _score, state in beam
                    for s in options
                    if s not in state
                }
                if not pool:
                    return chosen
                beam = sorted((round(self.cost(state), 6), state) for state in pool)[:_BEAM]
        best = beam[0][1]
        return best if self.cost(best) < self.cost(chosen) else chosen

    def possible(self, chosen) -> bool:
        """No two non-H atoms on top of each other."""
        index = [self.at[s] for s in chosen if self.cell.heavy[s]]
        index += [self.at[s] for s in self.fixed]
        distance = self.distance[np.ix_(index, index)] + 9.0 * np.eye(len(index))
        return bool(np.all(distance > 0.65 * self.touch[np.ix_(index, index)]))


def _whole(value: float) -> int | None:
    count = int(round(value))
    return count if count >= 1 and abs(value - count) <= _WHOLE_TOL * max(1, count**0.5) else None


def find_places(info, lattice) -> list[Place]:
    """Places of the cell whose complete orientations could be listed."""
    if not info.asym_id or info.source_asu_fractional is None:
        return []
    cell = _Cell(info, lattice)
    if len(cell.operations) < 2 or cell.n > _MAX_SITES:
        return []
    if abs(np.linalg.det(cell.lattice)) < 1e-8:
        return []
    fragments = _fragments(cell, _listed(cell))
    permutations: dict[int, np.ndarray] = {}

    def prepare(operations) -> bool:
        for g in operations:
            if g not in permutations:
                moved = cell.permutation(cell.operations[g])
                if moved is None:
                    return False
                permutations[g] = moved
        return True

    # Where each fragment belongs.
    seats, homeless = [], []
    for fragment in fragments:
        anchors = _anchors(cell, fragment)
        seat = None
        for centre in _centres(cell, fragment, anchors):
            operations = _fixing(cell, centre)
            if len(operations) < 2 or not prepare(operations):
                continue
            share = [
                cell.occupancy[s] * len(_images(cell, permutations, operations, s))
                for s in fragment["sites"]
            ]
            heavy = [x for x, s in zip(share, fragment["sites"]) if cell.heavy[s]]
            least = min(heavy)
            if least > 1.0 + _WHOLE_TOL and any(_whole(x) is None for x in heavy):
                continue
            weight = 1.0 if least > 1.0 - _WHOLE_TOL else least
            if weight < 0.05 or any(_whole(x / weight) is None for x in heavy):
                continue
            if seat is None or weight > seat[4] + 0.01:
                seat = (centre, operations, fragment, share, weight)
            if weight == 1.0:
                break
        if seat is not None:
            seats.append(seat)
        elif any(cell.heavy[s] for s in fragment["sites"]):
            homeless.append(fragment)
    if not seats:
        return []
    # A fragment without a place of its own may share one it overlaps: water
    # on the side of a bridge that the other alternative leaves free.
    for fragment in homeless:
        for centre, operations, other, _share, weight in list(seats):
            joined = _join(cell, permutations, prepare, fragment, operations, other)
            if joined is not None:
                moved, share = joined
                seats.append((centre, operations, moved, share, weight))
                break

    # Fragments about one point (or its images) are one place.
    places: list[Place] = []
    used = [False] * len(seats)
    taken: set[int] = set()
    for n, (centre, operations, _fragment, _share, _weight) in enumerate(seats):
        if used[n]:
            continue
        images = np.array([cell.operations[g].apply(centre[None])[0] for g in range(len(cell.operations))])
        together = []
        for m in range(n, len(seats)):
            if used[m]:
                continue
            gap = cell.distances(seats[m][0][None], images)[0]
            same = gap.min() < 0.1
            if (
                not same
                and gap.min() < _PLACE_RADIUS_A
                and (
                    max(_weight, seats[m][4]) < 1.0
                    or _overlap(cell, permutations, seats[n], seats[m])
                )
            ):
                # Alternatives on one axis or plane need not share a middle.
                image = cell.nearest_images(centre, seats[m][0][None])[0]
                for k in np.argsort(gap, kind="stable"):
                    if gap[k] > gap.min() + 0.01:
                        break
                    inverse = cell.operations[int(k)].inverse()
                    image = inverse.apply(seats[m][0][None])[0]
                    if _fixing(cell, image) == list(operations):
                        same = True
                        gap[k] = -1.0
                        break
            if same:
                used[m] = True
                # Move the fragment to this centre.
                g = int(gap.argmin())
                if not prepare([g]):
                    return []
                back = np.argsort(permutations[g])
                moved = dict(seats[m][2])
                moved["sites"] = [int(back[s]) for s in moved["sites"]]
                together.append((moved, seats[m][3], seats[m][4]))
        found = _orientations(cell, centre, operations, permutations, together)
        if not found:
            continue
        seen = set()
        for g in range(len(cell.operations)):
            key = tuple(np.round((images[g] % 1.0) % 1.0, 3) % 1.0)
            if key in seen:
                continue
            seen.add(key)
            if not prepare([g]):
                return []
            mapped = permutations[g]
            options = [tuple(sorted(int(mapped[s]) for s in o)) for o, _w, _share in found]
            members = frozenset(
                int(mapped[permutations[h][s]])
                for fragment, _share, _weight in together
                for s in fragment["sites"]
                for h in operations
            )
            if members & taken:
                return []
            taken |= members
            places.append(
                Place(
                    members,
                    options,
                    [w for _o, w, _share in found],
                    [share for _o, _w, share in found],
                    any(
                        len({cell.rows[s] for s in o}) < len(o) for o, _w, _s in found
                    ),
                )
            )
    # Dropping one place can show that another goes on beyond it.
    while True:
        held = {s for place in places for s in place.sites}
        kept = [place for place in places if not _continues(cell, place.sites, held)]
        if len(kept) == len(places):
            return places
        places = kept


def _overlap(cell, permutations, first, second) -> bool:
    """Whether images of two fragments lie on top of each other."""
    clouds = []
    for _centre, operations, fragment, _share, _weight in (first, second):
        heavy = [s for s in fragment["sites"] if cell.heavy[s]]
        clouds.append(sorted({int(permutations[g][s]) for g in operations for s in heavy}))
    return bool(cell.distances(cell.frac[clouds[0]], cell.frac[clouds[1]]).min() < _SAME_ATOM_A)


def _join(cell, permutations, prepare, fragment, operations, other):
    """``fragment`` moved onto the place of ``other``, if it is whole there."""
    around = sorted(
        {int(permutations[g][s]) for g in operations for s in other["sites"] if cell.heavy[s]}
    )
    heavy = [k for k, s in enumerate(fragment["sites"]) if cell.heavy[s]]
    for g, operation in enumerate(cell.operations):
        points = operation.apply(fragment["points"])
        if cell.distances(points[heavy], cell.frac[around]).min() >= _SAME_ATOM_A:
            continue
        if not prepare([g]):
            return None
        sites = [int(permutations[g][s]) for s in fragment["sites"]]
        share = [
            cell.occupancy[s] * len(_images(cell, permutations, operations, s)) for s in sites
        ]
        if all(_whole(x) is not None for x, s in zip(share, sites) if cell.heavy[s]):
            return dict(fragment, sites=sites, points=points), share
    return None


def _continues(cell, members, held) -> bool:
    """Whether partial atoms outside a place are bonded to it.

    The place is then part of something larger (a framework) or has further
    alternatives, and listing its orientations alone would be wrong.
    """
    inside = [s for s in members if cell.heavy[s]]
    outside = [
        i
        for i in range(cell.n)
        if cell.heavy[i] and i not in held and 0 < cell.occupancy[i] < _FULL
    ]
    if not outside:
        return False
    distance = cell.distances(cell.frac[inside], cell.frac[outside])
    reach = cell.radius[inside][:, None] + cell.radius[outside][None] + _BOND_SLACK_A
    return bool(np.any(distance <= reach))


def _orientations(cell, centre, operations, permutations, together):
    """``(orientation, its share, share of its alternative)`` for one place."""
    alternatives: dict[int, list] = {}
    if all(weight == 1.0 for _f, _s, weight in together):
        alternatives[0] = together
    else:
        for item in together:
            alternatives.setdefault(item[0]["group"], []).append(item)
    result = []
    total = 0.0
    for items in alternatives.values():
        weight = min(item[2] for item in items)
        total += weight
        counts: dict[int, int] = {}
        blocks = []
        items = sorted(
            items,
            key=lambda item: float(
                np.min(cell.distances(cell.frac[item[0]["sites"]], centre[None]))
            ),
        )
        for fragment, share, _weight in items:
            for s, x in zip(fragment["sites"], share):
                count = _whole(x / weight)
                if count is None and not cell.heavy[s]:
                    count = max(1, int(round(x / weight)))
                if count is None:
                    return []
                counts[cell.rows[s]] = count
            blocks.append(
                sorted(
                    {
                        tuple(sorted({int(permutations[g][s]) for s in fragment["sites"]}))
                        for g in operations
                    }
                )
            )
        builder = _Builder(
            cell, centre, operations, permutations, [i[0] for i in items], counts
        )
        best = builder.build(blocks)
        if best is None:
            return []
        orbit = sorted(
            {tuple(sorted(int(permutations[g][s]) for s in best)) for g in operations}
        )
        result += [(o, weight / len(orbit), weight) for o in orbit]
    if abs(total - 1.0) > _WHOLE_TOL or not 1 < len(result) <= _MAX_ORIENTATIONS:
        return []
    return result


def _contact_radius(symbol: str) -> float:
    try:
        return get_vdw_radius(symbol)
    except KeyError:
        return get_atomic_radius(symbol) + 0.8 if has_atomic_radius(symbol) else 2.0


class Arrangement:
    """Chooses one orientation per place so that neighbours do not collide."""

    def __init__(self, info, lattice, places) -> None:
        self.places = places
        cell = _Cell(info, lattice)
        held = {s for place in places for s in place.sites}
        full = [i for i in range(cell.n) if i not in held and cell.occupancy[i] >= _FULL]
        vdw = np.array([_contact_radius(s) for s in cell.symbols])
        self.own, self.pair = [], {}

        def penalty(a, b) -> np.ndarray:
            limit = _CONTACT * (vdw[a][:, None] + vdw[b][None, :])
            # Two H, or an H bond, come closer than the sum of the radii says.
            light = ~cell.heavy[a][:, None] | ~cell.heavy[b][None, :]
            limit = np.where(light, 0.8 * limit, limit)
            distance = cell.distances(cell.frac[a], cell.frac[b])
            return np.maximum(0.0, limit / np.maximum(distance, 0.1) - 1.0) ** 2

        def member(place) -> np.ndarray:
            index = {s: k for k, s in enumerate(sorted(place.sites))}
            matrix = np.zeros((len(place.orientations), len(index)))
            for n, orientation in enumerate(place.orientations):
                matrix[n, [index[s] for s in orientation]] = 1.0
            return matrix

        groups = [np.array(sorted(place.sites)) for place in places]
        matrices = [member(place) for place in places]
        full = np.array(full, dtype=int)
        for group, matrix in zip(groups, matrices):
            if len(full):
                # Atoms bonded to the place are its own molecule.
                distance = cell.distances(cell.frac[group], cell.frac[full])
                bonded = np.any(
                    (distance <= cell.radius[group][:, None] + cell.radius[full][None] + 0.2)
                    & cell.heavy[group][:, None]
                    & cell.heavy[full][None],
                    axis=0,
                )
                outside = full[~bonded]
                cost = penalty(group, outside).sum(axis=1) if len(outside) else 0.0
                self.own.append(matrix @ (np.zeros(len(group)) + cost))
            else:
                self.own.append(np.zeros(len(matrix)))
        for p, q in combinations(range(len(places)), 2):
            table = matrices[p] @ penalty(groups[p], groups[q]) @ matrices[q].T
            if table.any():
                self.pair[p, q] = table
                self.pair[q, p] = table.T
        self.near = [[q for q in range(len(places)) if (p, q) in self.pair] for p in range(len(places))]

    def total(self, state) -> float:
        own = sum(self.own[p][o] for p, o in enumerate(state))
        return own + sum(
            self.pair[p, q][state[p], state[q]] for p, q in self.pair if p < q
        )

    def relax(self, state, rng=None) -> list[int]:
        """Change one place at a time while that lowers the cost."""
        state = list(state)
        order = list(range(len(state)))
        for _sweep in range(50):
            changed = False
            if rng is not None:
                rng.shuffle(order)
            for p in order:
                cost = self.own[p].copy()
                for q in self.near[p]:
                    cost += self.pair[p, q][:, state[q]]
                if cost[state[p]] > cost.min() + 1e-9:
                    best = np.flatnonzero(cost <= cost.min() + 1e-9)
                    state[p] = int(best[0] if rng is None else rng.choice(best.tolist()))
                    changed = True
            if not changed:
                break
        return state

    def draw(self, rng) -> list[int]:
        """A random arrangement, relaxed only where neighbours collide."""
        state = [
            rng.choices(range(len(place.orientations)), place.weights)[0]
            for place in self.places
        ]
        return self.relax(state, rng)

    def best(self) -> list[int]:
        """The least crowded arrangement found from fixed starting points."""
        rng = random.Random(0)
        # The alternative the refinement favours, unless it does not fit.
        own = self.own
        self.own = [
            cost + _FAVOUR * (1.0 - np.array(p.shares) / max(p.shares))
            for cost, p in zip(own, self.places)
        ]
        states = [self.relax([0] * len(self.places))]
        states += [self.draw(rng) for _ in range(_STARTS)]
        best = min(states, key=lambda s: (round(self.total(s), 9), s))
        self.own = own
        return best

    def sites(self, state) -> list[int]:
        return sorted(
            s for place, o in zip(self.places, state) for s in place.orientations[o]
        )


def reduced(info, places, chosen):
    """``(info without what was left out, its sites in the original)``."""
    from .ice_rules import _subset

    held = {s for place in places for s in place.sites}
    chosen = set(chosen)
    keep = [i for i in range(len(info.labels)) if i not in held or i in chosen]
    smaller = _subset(info, keep)
    return (
        replace(
            smaller,
            # The cell as a whole still holds the stated formula.
            formula_moiety=info.formula_moiety,
            z_value=info.z_value,
            occupancies=[1.0 if i in chosen else x for i, x in zip(keep, smaller.occupancies)],
            disorder_groups=[
                0 if i in chosen else g for i, g in zip(keep, smaller.disorder_groups)
            ],
            assemblies=["" if i in chosen else a for i, a in zip(keep, smaller.assemblies)],
        ),
        keep,
    )


def faults(results, totals: bool = True) -> float:
    """What the checks hold against the resolver, averaged over the replicas.

    Without ``totals`` the element counts of the cell are left out.
    """
    from .composition_check import finding_size

    if not results:
        return float("inf")
    total = 0.0
    for crystal, _kept in results:
        provenance = crystal.disorder_provenance
        for finding in provenance.composition_findings:
            if finding["cause"] == "resolver" and (
                totals or finding["check"] not in ("formula", "element", "graph")
            ):
                total += finding_size(finding)
        for finding in provenance.geometry_findings:
            total += max(1, finding.get("count", 1))
        # A lone H, or half of the replica's atoms adrift, is no molecule.
        total += sum(
            len(m) == 1 and m.get_chemical_symbols()[0] in _HYDROGEN
            for m in crystal.molecules
        )
    return total / len(results)


def atoms_off(info, results) -> float:
    """Atoms by which the element totals miss what the file states, on average.

    That is the formula times Z where it can be read; an atom listed beside its
    mirror plane with a halved occupancy makes the occupancy sum too small.
    """
    if not results:
        return float("inf")
    listed: dict[str, float] = {}
    for symbol, x in zip(info.symbols, info.occupancies):
        listed[symbol] = listed.get(symbol, 0.0) + x
    for symbol in listed:
        listed[symbol] = _formula_sum(info, symbol) or listed[symbol]
    total = 0.0
    for _crystal, kept in results:
        held = dict.fromkeys(listed, 0)
        for i in kept:
            held[info.symbols[i]] += 1
        total += sum(abs(held[s] - listed[s]) for s in listed)
    return total / len(results)


def _states(arrangement, method, wanted, seed):
    """Distinct arrangements to try, in order."""
    if method == "optimal":
        yield arrangement.best()
        return
    rng = random.Random(seed if method == "random" else 0)
    seen = set()
    if method == "enumerate":
        first = arrangement.best()
        seen.add(tuple(first))
        yield first
    misses = 0
    while misses < 60:
        state = arrangement.draw(rng)
        if tuple(state) in seen:
            misses += 1
            continue
        misses = 0
        seen.add(tuple(state))
        yield state


def _others(info, lattice, *, seed, coupled, independent_assemblies) -> list[int]:
    """Sites kept of what is still disordered once the places are chosen."""
    from .graph import DisorderGraphBuilder
    from .ice_rules import order_hydrogen_bond_networks
    from .solver import DisorderSolver

    if all(x >= _FULL for x in info.occupancies) and not any(info.disorder_groups):
        return list(range(len(info.labels)))
    method = "optimal" if seed is None else "random"
    options = dict(
        num_structures=1,
        method=method,
        random_seed=seed,
        return_kept_indices=True,
        symmetry_audit=False,
    )
    ordered = order_hydrogen_bond_networks(
        info,
        lattice,
        coupled=coupled,
        independent_assemblies=independent_assemblies,
        strict_formula=False,
        symmetry_consistent=False,
        **options,
    )
    if ordered is None:
        graph = DisorderGraphBuilder(
            info, lattice, coupled=coupled, independent_assemblies=independent_assemblies
        ).build()
        ordered = DisorderSolver(info, graph, lattice, coupled=coupled).solve(
            report_unresolved=False, **options
        )
    return list(ordered[0][1])


def whole_orientation_replicas(
    info,
    lattice,
    graph,
    places,
    *,
    num_structures,
    method,
    random_seed,
    coupled,
    independent_assemblies,
    strict_formula,
    symmetry_audit,
):
    """``(replicas, warnings about them)`` with one orientation per place."""
    from .solver import DisorderSolver

    arrangement = Arrangement(info, lattice, places)
    wanted = 1 if method == "optimal" else max(1, num_structures or 1)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        solver = DisorderSolver(info, graph, lattice, coupled=coupled)
        candidates, seen, resolved = [], set(), set()
        for number, state in enumerate(_states(arrangement, method, wanted, random_seed)):
            chosen = arrangement.sites(state)
            smaller, keep = reduced(info, places, chosen)
            rest = _others(
                smaller,
                lattice,
                seed=random_seed + number if method == "random" else None,
                coupled=coupled,
                independent_assemblies=independent_assemblies,
            )
            kept = tuple(sorted(keep[i] for i in rest))
            if kept in seen or (strict_formula and not solver._is_formula_valid(list(kept))):
                continue
            seen.add(kept)
            resolved.update(set(chosen) & set(kept))
            candidates.append((list(kept), None))
            if len(candidates) >= wanted:
                break
        if not candidates:
            return [], []
        said.clear()
        solver._resolved_to_one = frozenset(resolved)
        solver._settled = frozenset(s for place in places for s in place.sites)
        record = {}
        if method == "random":
            record["random_record"] = {
                "random_seed": random_seed,
                "requested_count": wanted,
            }
        replicas = solver._emit_replicas(
            candidates,
            method,
            symmetry_audit=symmetry_audit,
            audits={},
            return_kept_indices=True,
            report_unresolved=True,
            **record,
        )
    return replicas, list(said)


__all__ = [
    "Arrangement",
    "Place",
    "atoms_off",
    "find_places",
    "reduced",
    "faults",
    "whole_orientation_replicas",
]
