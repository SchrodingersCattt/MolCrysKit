"""Chemical plausibility of a grouping's local geometry.

Private helper of :mod:`molcrys_kit.analysis.disorder.grouping`. Both costs are
in units of one bond of ideal length, never negative, and never fall as the
search assigns more sites, so they bound it.
"""

from __future__ import annotations

import numpy as np

from ...constants.config import DISORDER_GROUPING_CONFIG as CONFIG

# A centre with n neighbours is scored by how far the sum of 1/chord between
# their directions lies above the lowest value n points on a sphere can reach
# (zero for linear, trigonal, tetrahedral and octahedral arrangements).
_SPHERE_MINIMA = (
    0.0,
    0.0,
    0.5,
    1.7321,
    3.6742,
    6.4747,
    9.9853,
    14.4530,
    19.6753,
    25.7600,
    32.7169,
    40.5964,
    49.1653,
)


def strain_terms(geometry, inside, position, k) -> dict[int, list]:
    """Angular strain of each centre, keyed by where the search can price it.

    A term is due once every site that could neighbour the centre has a colour.
    """
    centres = set(inside)
    for i in inside:
        centres.update(
            j for j in geometry.bonded[i] if geometry.occ[j] >= CONFIG["FULL_OCCUPANCY"]
        )
    terms: dict[int, list] = {}
    for centre in sorted(centres):
        if geometry.metal[centre]:
            continue
        geometry.neighbours(centre)
        sites = sorted(j for j in geometry.bonded[centre] if j in inside)
        fixed = sorted(
            j
            for j in geometry.bonded[centre]
            if geometry.occ[j] >= CONFIG["FULL_OCCUPANCY"]
        )
        if not sites or len(sites) + len(fixed) < 2:
            continue
        unit = {
            j: geometry.near[centre][j][0] / max(geometry.near[centre][j][1], 1e-9)
            for j in sites + fixed
        }
        repulsion = {
            (a, b): 1.0 / max(float(np.linalg.norm(unit[a] - unit[b])), 0.05)
            for a in unit
            for b in unit
            if a < b
        }
        due = max(position[j] for j in sites + [centre] if j in position)
        terms.setdefault(due, []).append(
            _strain(centre if centre in inside else None, sites, fixed, repulsion, k)
        )
    return terms


def _strain(centre, sites, fixed, repulsion, k):
    def term(colours) -> float:
        total = 0.0
        # A centre that is always there has one neighbourhood per alternative.
        for colour in (colours[centre],) if centre is not None else range(k):
            found = sorted(fixed + [j for j in sites if colours[j] == colour])
            if 1 < len(found) < len(_SPHERE_MINIMA):
                energy = sum(
                    repulsion[(a, b)]
                    for n, a in enumerate(found)
                    for b in found[n + 1 :]
                )
                total += CONFIG["ANGLE_WEIGHT"] * max(
                    0.0, energy - _SPHERE_MINIMA[len(found)]
                )
        return total

    term.dependencies = sites if centre is None else [centre, *sites]
    return term


class Lengths:
    """Running scatter of like bond lengths, priced as the search adds sites.

    Scatter never falls when a bond is added, so it bounds the search.
    """

    def __init__(self, geometry, inside, position) -> None:
        self.at: dict[int, list] = {}
        for i in inside:
            for j in geometry.bonded[i]:
                fixed = geometry.occ[j] >= CONFIG["FULL_OCCUPANCY"]
                if not fixed and not (j in inside and position[j] < position[i]):
                    continue
                key = tuple(sorted((geometry.elem[i], geometry.elem[j])))
                self.at.setdefault(position[i], []).append(
                    (i, None if fixed else j, key, geometry.near[i][j][1])
                )
        #: kind of bond -> (number, mean length)
        self.seen: dict[tuple, tuple[int, float]] = {}

    def add(self, colours, n) -> tuple[float, list]:
        """Cost of the bonds drawn by position ``n``, and how to undo it."""
        cost, undo = 0.0, []
        for i, j, key, length in self.at.get(n, ()):
            if j is not None and colours[i] != colours[j]:
                continue
            number, mean = self.seen.get(key, (0, 0.0))
            undo.append((key, (number, mean)))
            cost += (
                CONFIG["LENGTH_WEIGHT"] * number / (number + 1) * (length - mean) ** 2
            )
            self.seen[key] = (number + 1, mean + (length - mean) / (number + 1))
        return cost, undo

    def undo(self, undo) -> None:
        for key, before in reversed(undo):
            self.seen[key] = before

    def total(self, colours, size) -> float:
        self.seen = {}
        cost = sum(self.add(colours, n)[0] for n in range(size))
        self.seen = {}
        return cost
