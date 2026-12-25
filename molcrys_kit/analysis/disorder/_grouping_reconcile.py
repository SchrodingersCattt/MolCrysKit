"""Alternatives of different assemblies that cannot both be there.

Private helper of :mod:`molcrys_kit.analysis.disorder.grouping`.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...constants.config import DISORDER_GROUPING_CONFIG as CONFIG
from ..interactions.bonding import get_bonding_threshold, get_bonding_thresholds


def reconcile(shared, records):
    """Merge assemblies whose alternatives hold impossibly close atoms.

    The tags still say which sites belong together: the unit here is one
    alternative of one assembly, and it is never split. Two units that clash
    exclude each other with all their atoms, so their assemblies become one.
    Inside it, units that bond and may coexist share a new alternative, and a
    fully occupied site that the exclusions would cut off becomes ordered.

    Returns ``(records, overlaps, notes)``: the new records, the clashing atom
    pairs and, per merged assembly, ``(reason, doubtful)``.
    """
    units: dict[tuple[str, str], list[int]] = {}
    for index in sorted(records):
        record = records[index]
        units.setdefault((record.assembly, record.alternative), []).append(index)
    if len({assembly for assembly, _name in units}) < 2:
        return records, [], [], {}

    unit_of = {i: unit for unit, members in units.items() for i in members}
    overlaps: set[tuple[int, int]] = set()
    contacts: dict[tuple, set[tuple[int, int]]] = {}
    #: pairs of units of one assembly that touch somewhere
    apart: set[tuple] = set()
    for i, j, vector in _near(shared, unit_of, CONFIG["NEIGHBOR_CUTOFF_A"]):
        unit, other = unit_of[i], unit_of.get(j)
        if other is None or other == unit:
            continue
        distance = float(np.sqrt(vector @ vector))
        clash = distance < CONFIG["CLASH_FRACTION"] * (
            shared.radius[i] + shared.radius[j]
        )
        if clash and other[0] != unit[0]:
            overlaps.add((min(i, j), max(i, j)))
            continue
        # Two light atoms in contact are not a bond that argues for anything.
        if not clash and (
            max(shared.radius[i], shared.radius[j]) < CONFIG["LIGHT_RADIUS_A"]
            or distance
            >= get_bonding_threshold(
                shared.radius[i], shared.radius[j], shared.metal[i], shared.metal[j]
            )
        ):
            continue
        if other[0] == unit[0]:
            apart.add(tuple(sorted((unit, other))))
        else:
            contacts.setdefault(tuple(sorted((unit, other))), set()).add(
                (min(i, j), max(i, j))
            )
    crowded = _around_centres(shared, unit_of)
    if not overlaps and not crowded:
        return records, [], [], {}
    overlaps -= crowded

    clashing = {tuple(sorted((unit_of[i], unit_of[j]))) for i, j in overlaps | crowded}

    def excluded(a, b) -> bool:
        pair = tuple(sorted((a, b)))
        if a[0] != b[0] or a == b:
            return pair in clashing
        # Symmetry copies of one group that never touch may be listed together:
        # another assembly can bond to all of them.
        return a[1].split("@")[0] != b[1].split("@")[0] or pair in apart

    # Assemblies joined by a clash.
    root = {assembly: assembly for assembly, _name in units}

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a

    for a, b in sorted(clashing):
        root[find(a[0])] = find(b[0])
    merged: dict[str, list] = {}
    for unit in units:
        merged.setdefault(find(unit[0]), []).append(unit)

    # A fully occupied site is in every alternative, whatever its tag says.
    # Where the exclusions would cut it off from a neighbour in another
    # assembly, it becomes ordered, unless it is itself one of the clashing atoms.
    clashed = {i for pair in overlaps | crowded for i in pair}
    certain = {
        i
        for (a, b), found in contacts.items()
        if excluded(a, b)
        for pair in found
        for i in pair
        if shared.occ[i] >= CONFIG["FULL_OCCUPANCY"] and i not in clashed
    }
    bonded_units = {
        pair: found
        for pair, found in (
            (p, {(i, j) for i, j in f if i not in certain and j not in certain})
            for p, f in contacts.items()
        )
        if found
    }

    result = dict(records)
    notes: dict[str, tuple[str, bool]] = {}
    taken = {assembly for assembly, _name in units}
    for cluster in merged.values():
        assemblies = sorted({unit[0] for unit in cluster})
        if len(assemblies) < 2:
            continue
        classes = {unit: [unit] for unit in cluster}

        def join(a, b) -> None:
            first, second = classes[a], classes[b]
            if first is second or any(excluded(x, y) for x in first for y in second):
                return
            first.extend(second)
            for unit in second:
                classes[unit] = first

        inside = set(cluster)
        bonded = {p: f for p, f in bonded_units.items() if inside.issuperset(p)}
        # Most bonds first; then the same disorder group in another assembly.
        for a, b in sorted(
            bonded, key=lambda p: (-len(bonded[p]), p[0][1] != p[1][1], p)
        ):
            join(a, b)
        for a in sorted(cluster):
            for b in sorted(cluster):
                if a[1] == b[1]:
                    join(a, b)

        name = "+".join(a or "." for a in assemblies)
        while name in taken:
            name += "'"
        taken.add(name)
        for unit in cluster:
            alternative = "+".join(f"{a or '.'}/{n}" for a, n in sorted(classes[unit]))
            for i in units[unit]:
                if i in certain:
                    del result[i]
                    continue
                result[i] = replace(records[i], assembly=name, alternative=alternative)
        lost = any(
            classes[a] is not classes[b] and not excluded(a, b) for a, b in bonded
        )
        reason = (
            f"assemblies {', '.join(a or '(blank)' for a in assemblies)} hold atoms "
            "too close to coexist, so their alternatives exclude each other"
        )
        if lost:
            reason += "; atoms that could bond ended up in different alternatives"
        notes[name] = (reason, lost)
    return result, sorted(overlaps), sorted(crowded), notes


def _near(shared, atoms, reach):
    """``(i, j, vector)`` for every image of an atom ``j`` within ``reach``.

    Both atoms are in ``atoms``, a map from atom to unit.  Pairs of one unit,
    and pairs too far apart to clash or bond, are left out: most are.
    """
    index = np.fromiter(atoms, dtype=int)
    found = shared.tree.query_ball_point(shared.home[index], reach)
    first = np.repeat(index, [len(hits) for hits in found])
    hits = np.fromiter((h for row in found for h in row), dtype=int)
    second = shared.origin[hits]
    wanted = np.isin(second, index) & (second != first)
    first, hits, second = first[wanted], hits[wanted], second[wanted]
    number: dict = {}
    unit = np.full(len(shared.radius), -1)
    for i, key in atoms.items():
        unit[i] = number.setdefault(key, len(number))
    vectors = shared.images[hits] - shared.home[first]
    radius, metal = np.asarray(shared.radius), np.asarray(shared.metal)
    limit = np.maximum(
        CONFIG["CLASH_FRACTION"] * (radius[first] + radius[second]),
        get_bonding_thresholds(
            radius[first], radius[second], metal[first], metal[second]
        ),
    )
    # The margin keeps the exact test, made by the caller, in charge.
    wanted = (unit[first] != unit[second]) & (
        np.einsum("ij,ij->i", vectors, vectors) < (limit + 1e-6) ** 2
    )
    return zip(first[wanted].tolist(), second[wanted].tolist(), vectors[wanted])


def _around_centres(shared, unit_of) -> set[tuple[int, int]]:
    """Atoms of two assemblies that crowd a centre which is certainly there."""
    around: dict[int, list[tuple[int, np.ndarray]]] = {}
    reach = CONFIG["NEIGHBOR_CUTOFF_A"]
    origin = np.asarray(shared.origin, dtype=int)
    occupancy = np.asarray(shared.occ, dtype=float)
    centre = ~np.asarray(shared.metal, dtype=bool) & (
        np.asarray(shared.radius, dtype=float) >= CONFIG["LIGHT_RADIUS_A"]
    )
    for i in unit_of:
        hits = np.asarray(
            shared.tree.query_ball_point(shared.home[i], reach), dtype=int
        )
        sites = origin[hits]
        keep = (
            (sites != i)
            & centre[sites]
            & (occupancy[sites] + occupancy[i] > 1.0 + CONFIG["OCCUPANCY_TOLERANCE"])
        )
        for hit, k in zip(hits[keep].tolist(), sites[keep].tolist()):
            vector = shared.home[i] - shared.images[hit]
            if float((vector @ vector) ** 0.5) < get_bonding_threshold(
                shared.radius[i], shared.radius[k], shared.metal[i], False
            ):
                # keyed by the image of the centre that lies next to atom i
                around.setdefault(k, []).append((i, vector))
    low, high = CONFIG["RING_ANGLES_DEG"]
    found: set[tuple[int, int]] = set()
    for members in around.values():
        for n, (i, u) in enumerate(members):
            for j, v in members[n + 1 :]:
                if i == j or unit_of[i][0] == unit_of[j][0]:
                    continue
                cosine = float(u @ v / np.sqrt((u @ u) * (v @ v)))
                angle = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
                if angle < CONFIG["IMPOSSIBLE_ANGLE_CENTRE_DEG"] and not (
                    low <= angle <= high
                ):
                    found.add((min(i, j), max(i, j)))
    return found
