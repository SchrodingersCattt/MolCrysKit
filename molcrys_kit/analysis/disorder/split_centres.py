"""Ligand counts of partly occupied centres.

The exclusion graph chooses a partly occupied centre (a ClO4 across an
inversion centre, BF4 at half occupancy) and each of its ligands on their
own.  The occupancies still say how many ligands each position holds.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from ...constants import get_atomic_radius, has_atomic_radius, is_metal_element
from ...constants.config import DISORDER_GROUPING_CONFIG as CONFIG

_FULL = 0.999
_HYDROGEN = ("H", "D")
# Distances this close to the shortest count as equal.
_NEARER = 0.1


def split_centres(solver) -> list[tuple[frozenset[int], frozenset[int], int]]:
    """``(centre sites, ligand sites, ligand count)`` per partly occupied centre.

    Only terminal ligands (no H, no neighbour outside the group) of partly
    occupied non-metal centres, and only where the sites nearest to each
    position add up to the same whole number of ligands.  Anything else is left undescribed.
    """
    info = solver.info
    symbols = info.symbols
    occupancy = info.occupancies
    heavy = [
        i
        for i, s in enumerate(symbols)
        if s not in _HYDROGEN and not is_metal_element(s)
    ]
    partial = [i for i in heavy if occupancy[i] < _FULL]
    if not partial:
        return []
    hydrogens = [i for i, s in enumerate(symbols) if s in _HYDROGEN]
    cache: dict[int, dict[int, float]] = {}

    def near(i):
        if i not in cache:
            others = heavy + hydrogens
            distances = solver._minimum_image_distances(i, others)
            cache[i] = {
                j: float(d)
                for j, d in zip(others, distances)
                if 0.1 < d < solver._bond_threshold(i, j)
            }
        return cache[i]

    result = []
    for element in sorted({symbols[i] for i in partial}):
        ligands_of = {}
        for centre in partial:
            if symbols[centre] != element:
                continue
            found = {
                j
                for j in near(centre)
                if symbols[j] not in (element, *_HYDROGEN) and occupancy[j] < _FULL
            }
            # One kind of ligand, none so close that it is another position
            # of the centre itself (Cl and NO2 sharing a coordination site).
            if (
                len(found) >= 2
                and len({symbols[j] for j in found}) == 1
                and all(near(centre)[j] >= _overlap(solver, centre, j) for j in found)
            ):
                ligands_of[centre] = found
        unseen = set(ligands_of)
        while unseen:
            family, ligands = [unseen.pop()], set()
            for centre in family:
                ligands |= ligands_of[centre]
                linked = {c for c in unseen if ligands_of[c] & ligands}
                unseen -= linked
                family.extend(sorted(linked))
            shell = ligands.union(family)
            if any(
                symbols[k] in _HYDROGEN
                # A site of the same element near a ligand is that ligand's
                # other position.
                or (k in heavy and k not in shell and symbols[k] != symbols[j])
                for j in ligands
                for k in near(j)
            ):
                continue
            positions = _positions(solver, sorted(family), sorted(ligands))
            result.extend(positions)
    return result


def _overlap(solver, i, j) -> float:
    symbols = solver.info.symbols
    radii = sum(
        get_atomic_radius(s) if has_atomic_radius(s) else 0.5
        for s in (symbols[i], symbols[j])
    )
    return CONFIG["CLASH_FRACTION"] * radii


def _positions(solver, family, ligands):
    """``(centre sites, ligand sites, count)`` of each position of a family.

    Centre sites on top of each other are one position; empty if the counts
    do not come out.
    """
    occupancy = solver.info.occupancies
    graph = nx.Graph()
    graph.add_nodes_from(family)
    for n, i in enumerate(family):
        graph.add_edges_from(
            (i, j)
            for j in family[n + 1 :]
            if solver._minimum_image_distance(i, j) < _overlap(solver, i, j)
        )
    places = sorted(sorted(c) for c in nx.connected_components(graph))
    distances = np.array(
        [
            np.min([solver._minimum_image_distances(c, ligands) for c in place], axis=0)
            for place in places
        ]
    )
    # A site as near to two positions (on a mirror between them) serves either.
    holds = distances <= distances.min(axis=0) + _NEARER
    shares = holds.sum(axis=0)
    found, counts = [], set()
    for row, place in enumerate(places):
        own = [column for column in range(len(ligands)) if holds[row, column]]
        total = float(sum(occupancy[ligands[n]] / shares[n] for n in own))
        weight = float(sum(occupancy[c] for c in place))
        if not 0 < weight <= 1 + CONFIG["CONSERVATION_TOLERANCE"]:
            return []
        count = int(round(total / weight))
        # Each listed occupancy is rounded; the error of their sum grows with
        # their number.
        rounding = max(
            CONFIG["CONSERVATION_TOLERANCE"] * weight,
            CONFIG["OCCUPANCY_TOLERANCE"] * len(own),
        )
        if abs(total - count * weight) > rounding or count > len(own):
            return []
        counts.add(count)
        found.append((frozenset(place), frozenset(ligands[n] for n in own), count))
    return found if len(counts) == 1 and min(counts) >= 2 else []


def split_faults(positions, selected) -> int:
    """Ligands a chosen centre lacks or has too many, and any no centre holds."""
    selected = set(selected)
    wrong, sites, held = 0, set(), set()
    for centres, ligands, count in positions:
        sites |= ligands
        if centres & selected:
            held |= ligands
            wrong += abs(len(ligands & selected) - count)
    return wrong + len((sites - held) & selected)
