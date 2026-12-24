"""Alternatives from conservation of ligands around ordered centres.

Private helper of :mod:`molcrys_kit.analysis.disorder.grouping`.

A refinement model is an average over complete local configurations,
``occ_i = sum_k w_k x_ik``.  Around a fully occupied covalent centre every
configuration holds the same number of neighbours, so that number is the sum
of their occupancies (the per-donor count of the ice rules, for any centre).
Among the ways to split the partial neighbours into configurations that
reproduce the occupancies, the fewest configurations are taken, and of those
the one with the lowest repulsion ``sum 1/r`` between the neighbours of one
configuration.  No element list, template or angle limit enters the choice (an
angle limit only marks a distorted split as ambiguous).

Scope: fragments of fully occupied non-metal centres whose partial non-H
neighbours are bonded to nothing else (halogens, oxygens, rotor carbons), in
disjoint configurations, without partly occupied H of their own (the H could
not be assigned by these counts).  Anything else is left to the geometric inference.
"""

from __future__ import annotations

from itertools import combinations, product

import numpy as np

from ...constants.config import DISORDER_GROUPING_CONFIG as CONFIG
from ..interactions.bonding import get_bonding_threshold, get_bonding_thresholds
from ._grouping_search import _NARROW as NARROW
from ._grouping_search import Record

_HYDROGEN = ("H", "D")


def solve_fragments(shared, sites, records) -> tuple[dict[int, Record], list, dict]:
    """Records of the fragments conservation decides.

    Returns ``(records, incomplete, doubts)``; ``incomplete`` lists ``(centre,
    sum)`` for centres whose neighbour occupancies are not a whole number, so
    that the model holds no complete set there.  ``doubts`` names assemblies
    whose split, though the only one that conserves ligands, keeps an
    implausibly narrow angle (a distorted model).
    """
    full = CONFIG["FULL_OCCUPANCY"]
    partial = {
        i
        for i, occupancy in enumerate(shared.occ)
        if occupancy < full and shared.elem[i] not in _HYDROGEN
    }
    if not partial:
        return {}, [], {}
    bonded: dict[int, dict[int, np.ndarray]] = {}
    repeated: set[int] = set()
    # Ligands carrying partly occupied H, which belongs to their alternative.
    protonated: set[int] = set()

    def neighbours(i):
        if i not in bonded:
            found: dict[int, np.ndarray] = {}
            for hit in _within_bonding(shared, i):
                j = int(shared.origin[hit])
                vector = shared.images[hit] - shared.home[i]
                length = float(np.sqrt(vector @ vector))
                if length < 1e-3 or length >= get_bonding_threshold(
                    shared.radius[i], shared.radius[j], shared.metal[i], shared.metal[j]
                ):
                    continue
                if shared.elem[j] in _HYDROGEN:
                    if shared.occ[j] < full:
                        protonated.add(i)
                    continue
                if j in found:
                    repeated.add(i)
                    if length >= np.linalg.norm(found[j]):
                        continue
                found[j] = vector
            bonded[i] = found
        return bonded[i]

    centres = sorted(
        {
            k
            for i in partial
            for k in neighbours(i)
            if shared.occ[k] >= full and not shared.metal[k]
        }
    )
    ligands = {k: sorted(j for j in neighbours(k) if j in partial) for k in centres}
    # Fragments: centres that share a partial neighbour.
    owner: dict[int, int] = {}
    parent = {k: k for k in centres}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for k in centres:
        for i in ligands[k]:
            parent[find(k)] = find(owner.setdefault(i, k))
    fragments: dict[int, list[int]] = {}
    for k in centres:
        fragments.setdefault(find(k), []).append(k)

    result: dict[int, Record] = {}
    incomplete: list = []
    doubts: dict[str, list[str]] = {}
    taken = {record.assembly for record in records.values()}
    number = 0
    for members in fragments.values():
        pool = sorted({i for k in members for i in ligands[k]})
        inside = set(members)
        totals = {
            k: float(sum(shared.occ[j] for j in neighbours(k)))
            for k in members
            if k not in repeated
        }
        broken = {
            k: total
            for k, total in totals.items()
            if abs(total - round(total)) > CONFIG["CONSERVATION_TOLERANCE"]
        }
        incomplete.extend(sorted(broken.items()))
        for i in pool:
            neighbours(i)
        if (
            len(pool) < 2
            or repeated & inside
            or protonated.intersection(pool)
            or broken
            or any(i in records for i in pool)
            # a neighbour that leads out of the fragment: a chain or ring
            or any(
                j not in inside and j not in pool for i in pool for j in neighbours(i)
            )
        ):
            continue
        need = [
            round(totals[k]) - (len(neighbours(k)) - len(ligands[k])) for k in members
        ]
        if any(n < 1 for n in need):
            continue
        split = _split(shared, neighbours, members, ligands, pool, need)
        if split is None:
            continue
        name = f"site{number}"
        while name in taken:
            name += "'"
        taken.add(name)
        number += 1
        if any(
            _narrow(neighbours(k), part.intersection(ligands[k]))
            for k in members
            for part in map(set, split)
        ):
            doubts[name] = [NARROW]
        images = [{sites[i].sym_op for i in part} for part in split]
        provenance = "inferred" if set.intersection(*images) else "symmetry"
        for label, part in enumerate(split):
            for i in part:
                result[i] = Record(name, f"0.{label}", provenance)
    return result, incomplete, doubts


def _within_bonding(shared, i):
    """The images near ``i`` that can be bonded to it, in the tree's order."""
    hits = np.asarray(
        shared.tree.query_ball_point(shared.home[i], CONFIG["NEIGHBOR_CUTOFF_A"]),
        dtype=int,
    )
    other = shared.origin[hits]
    vectors = shared.images[hits] - shared.home[i]
    limit = get_bonding_thresholds(
        shared.radius[i],
        np.asarray(shared.radius)[other],
        shared.metal[i],
        np.asarray(shared.metal)[other],
    )
    # The margin keeps the exact test, made by the caller, in charge.
    return hits[np.einsum("ij,ij->i", vectors, vectors) < (limit + 1e-6) ** 2].tolist()


def _narrow(vectors, chosen) -> bool:
    """Whether two of one centre's neighbours are closer in angle than atoms are."""
    limit = np.cos(np.radians(CONFIG["MIN_ANGLE_CENTRE_DEG"]))
    units = [vectors[i] / np.linalg.norm(vectors[i]) for i in chosen]
    return any(float(a @ b) > limit for a, b in combinations(units, 2))


def _split(shared, neighbours, members, ligands, pool, need):
    """Partition ``pool`` into the fewest, then least repulsive, configurations."""
    per_centre = []
    size = 1
    for k, n in zip(members, need):
        choices = list(combinations(ligands[k], n))
        size *= len(choices)
        if not choices or size > CONFIG["CONFIGURATION_LIMIT"]:
            return None
        per_centre.append(choices)
    configurations = []
    for picked in product(*per_centre):
        chosen = frozenset(i for part in picked for i in part)
        if all(
            len(chosen.intersection(ligands[k])) == n for k, n in zip(members, need)
        ):
            configurations.append(chosen)
    configurations = sorted(set(configurations), key=sorted)

    where = {}
    for k in members:
        for i, vector in neighbours(k).items():
            where.setdefault(i, shared.home[k] + vector)
    # Sites of one place (the axial O of a ClO4 turned about that bond) are
    # interchangeable: compare them as one point, so that the order of the
    # input decides and not the third decimal of a coordinate.
    ordered = sorted(where)
    for n, i in enumerate(ordered):
        for j in ordered[n + 1 :]:
            if np.linalg.norm(where[i] - where[j]) < CONFIG["SAME_PLACE_A"]:
                where[j] = where[i]

    def energy(part):
        points = np.array([where[i] for i in sorted(part)])
        lengths = np.linalg.norm(points[:, None] - points[None], axis=2)
        upper = lengths[np.triu_indices(len(points), 1)]
        return float(np.sum(1.0 / np.maximum(upper, 1e-2)))

    tolerance = CONFIG["CONSERVATION_TOLERANCE"]

    def usable(part):
        values = [shared.occ[i] for i in part]
        return max(values) - min(values) <= tolerance

    usable_parts = [(part, energy(part)) for part in configurations if usable(part)]
    by_site: dict[int, list] = {i: [] for i in pool}
    for part, cost in usable_parts:
        for i in part:
            by_site[i].append((part, cost))
    budget = [CONFIG["CONFIGURATION_LIMIT"]]
    smallest = min(len(part) for part, _cost in usable_parts) if usable_parts else 0
    if not smallest:
        return None

    for count in range(2, len(pool) // smallest + 1):
        best: list = [np.inf, None]

        def search(left, chosen, cost, weight):
            budget[0] -= 1
            if budget[0] < 0 or cost >= best[0] - 1e-9:
                return
            if not left:
                if len(chosen) == count and abs(weight - 1.0) <= tolerance:
                    best[0], best[1] = cost, list(chosen)
                return
            if len(chosen) == count:
                return
            first = min(left, key=lambda i: (-shared.occ[i], i))
            for part, extra in by_site[first]:
                if part <= left:
                    mean = float(np.mean([shared.occ[i] for i in part]))
                    chosen.append(part)
                    search(left - part, chosen, cost + extra, weight + mean)
                    chosen.pop()

        search(frozenset(pool), [], 0.0, 0.0)
        if budget[0] < 0:
            return None
        if best[1] is not None:
            return [sorted(part) for part in best[1]]
    return None
