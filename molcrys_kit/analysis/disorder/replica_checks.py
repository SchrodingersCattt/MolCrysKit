"""Check the connectivity of a replica against what the CIF itself draws.

The count checks of :mod:`composition_check` cannot see atoms that are all
there but joined wrongly.  Two statements of the input can: its bond table,
the occupancies along a bond, and (in :mod:`orientations`) its distances.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ...constants.config import (
    DISORDER_CONFIG,
    DISORDER_GROUPING_CONFIG as CONFIG,
    ICE_RULE_CONFIG,
)
from ...geometry.neighbors import iter_neighbor_images
from .orientations import _HYDROGEN, _Geometry

# Occupancies further apart than this belong to different alternatives; sites
# closer than this (A) are two positions of one atom.  Sites this close are the
# same position, whatever their labels.
_OCCUPANCY_APART = 0.25
_SAME_ATOM_A = 1.1
_SAME_PLACE_A = 0.3
# Closer than any bond with an H.
_H_CONTACT_A = 0.6


def final_contacts(info, lattice, kept):
    """Check the selected coordinates, including full sites and periodic images.

    Independent of candidate ranking. In particular the ice solver combines
    two selections whose mutual contacts have never been tested.
    """
    positions = np.asarray(info.frac_coords)[list(kept)] @ lattice
    pbc = info.pbc if info.pbc is not None else (True, True, True)
    cutoff = DISORDER_CONFIG["MIN_REPLICA_CONTACT_A"]
    geometry = _Geometry(info, lattice, info.frac_coords)
    # Keep the existing radius criterion for heavy sites. The universal
    # contact floor also covers hydrogen, metals and exact coincidences.
    largest = max(
        (geometry.radius[i] for i in kept if info.symbols[i] not in _HYDROGEN),
        default=0.0,
    )
    reach = max(cutoff, 2 * CONFIG["CLASH_FRACTION"] * largest)
    closest = None
    count = 0
    for pair in iter_neighbor_images(positions, lattice, pbc, reach):
        i, j = kept[pair.first], kept[pair.second]
        if pair.distance >= cutoff and (
            info.symbols[i] in _HYDROGEN
            or info.symbols[j] in _HYDROGEN
            or not geometry.overlap(i, j, pair.distance)
        ):
            continue
        count += 1
        if closest is None or pair.distance < closest.distance:
            closest = pair
    shared = shared_hydrogen_bonds(
        positions, [info.symbols[i] for i in kept], lattice, pbc
    )
    # Two full H on one bond are how the file was refined.
    shared = [
        pair for pair in shared if min(info.occupancies[kept[k]] for k in pair[:2]) < 0.999
    ]
    found = [
        {
            "check": "shared_hbond",
            "cause": "resolver",
            "atoms": [str(info.labels[kept[k]]) for k in shared[0][:2]],
            "count": len(shared),
            "distance": shared[0][2],
            # A fully occupied H is where the file puts it.
            "forced": any(info.occupancies[kept[k]] >= 0.999 for k in shared[0][:2]),
        }
    ] if shared else []
    if closest is None:
        return found
    return found + [
        {
            "check": "overlap",
            "cause": "resolver",
            "atoms": [
                str(info.labels[kept[i]]) for i in (closest.first, closest.second)
            ],
            "count": count,
            "distance": float(closest.distance),
            "image": list(map(int, closest.shift)),
        }
    ]


def shared_hydrogen_bonds(positions, symbols, lattice, pbc) -> list[tuple]:
    """``(H, H, distance)`` of every hydrogen bond that holds two H.

    Two H on different O, N or F at a hydrogen-bond distance, both on the line
    between them.
    """
    config = ICE_RULE_CONFIG
    chosen = [
        i
        for i, s in enumerate(symbols)
        if s in _HYDROGEN or s in config["DONOR_ELEMENTS"]
    ]
    hydrogen = [symbols[i] in _HYDROGEN for i in chosen]
    if sum(hydrogen) < 2:
        return []
    points = np.asarray(positions, dtype=float)[chosen]
    owner: dict[int, tuple[float, int, np.ndarray]] = {}
    pairs = []
    reach = max(config["MAX_DONOR_H"], config["SHARED_BOND_H_H"])
    for image in iter_neighbor_images(points, lattice, pbc, reach):
        a, b = image.first, image.second
        if hydrogen[a] == hydrogen[b] and not hydrogen[a]:
            continue
        step = points[b] + np.asarray(image.shift) @ lattice - points[a]
        if hydrogen[a] and hydrogen[b]:
            pairs.append((a, b, image.distance, step))
            continue
        h, donor, vector = (a, b, step) if hydrogen[a] else (b, a, -step)
        if config["MIN_DONOR_H"] <= image.distance <= config["MAX_DONOR_H"] and (
            h not in owner or image.distance < owner[h][0]
        ):
            owner[h] = (image.distance, donor, vector)
    limit = np.cos(np.radians(config["MAX_HBOND_ANGLE_DEG"]))
    found = []
    for a, b, distance, step in pairs:
        if a not in owner or b not in owner or distance >= config["SHARED_BOND_H_H"]:
            continue
        left, right = owner[a][2], owner[b][2]
        between = step + right - left
        length = np.linalg.norm(between)
        if not config["MIN_DONOR_DONOR"] <= length <= config["MAX_DONOR_DONOR"]:
            continue
        if (
            -left @ between >= limit * length * np.linalg.norm(left)
            and right @ between >= limit * length * np.linalg.norm(right)
        ):
            found.append((chosen[a], chosen[b], round(float(distance), 3)))
    return sorted(found, key=lambda item: (item[2], item[:2]))


def connectivity_findings(info, lattice, frac, kept) -> list[dict]:
    """Findings on how the atoms of one replica are joined, as plain data."""
    if all(o >= CONFIG["FULL_OCCUPANCY"] for o in info.occupancies):
        return []
    geometry = _Geometry(info, lattice, frac)
    kept = sorted({int(i) for i in kept})
    atoms = [i for i in kept if not geometry.metal[i]]
    everything = np.asarray(kept, dtype=int)
    table: dict[int, list[tuple[int, float]]] = {}

    def near(i) -> list[tuple[int, float]]:
        """Kept sites around ``i`` with their distances."""
        if i not in table:
            distances = geometry.distances(i, everything, within=3.5)
            hits = np.flatnonzero(np.isfinite(distances))
            table[i] = [
                (j, d)
                for j, d in zip(everything[hits].tolist(), distances[hits].tolist())
                if j != i
            ]
        return table[i]

    partners: dict[int, dict[int, float]] = defaultdict(dict)
    for i in (i for i in atoms if geometry.partial[i]):
        for j, d in near(i):
            if not geometry.metal[j] and geometry.bonded(i, j, d):
                partners[i][j] = partners[j][i] = d
    overlaps, narrow = _impossible(geometry, kept, atoms, near)
    found = []
    for check, pairs in (
        ("overlap", overlaps),
        ("narrow_angle", narrow),
        ("unlisted_bond", _unlisted(info, geometry, partners)),
        ("mixed_occupancy", _mixed(info, geometry, partners, set(kept))),
    ):
        if pairs:
            found.append(
                {
                    "check": check,
                    "cause": "resolver",
                    "atoms": [str(info.labels[i]) for i in pairs[0]],
                    "count": len(pairs),
                }
            )
    return found


def _impossible(geometry, kept, atoms, near) -> tuple[list, list]:
    """What no crystal can hold, unless fully occupied sites already force it.

    Two atoms closer than any bond, and two terminal ligands of one atom at
    less than the angle that two neighbours can make (a three-membered ring,
    whose ligands are a real bond apart, is not one of those).
    """
    hydrogen = [s in _HYDROGEN for s in geometry.symbols]
    overlaps: set[tuple[int, int]] = set()
    for i in (i for i in kept if geometry.partial[i] or hydrogen[i]):
        for j, d in near(i):
            if not (geometry.partial[i] or geometry.partial[j]):
                continue
            if hydrogen[i] or hydrogen[j]:
                if d < _H_CONTACT_A:
                    overlaps.add((min(i, j), max(i, j)))
            elif geometry.overlap(i, j, d):
                overlaps.add((min(i, j), max(i, j)))

    limit = CONFIG["IMPOSSIBLE_ANGLE_CENTRE_DEG"]
    low, high = CONFIG["RING_BOND_RATIOS"]
    narrow = []
    heavy = [i for i in atoms if not hydrogen[i]]
    bonded: dict[int, list[int]] = {}

    def neighbours(atom) -> list[int]:
        if atom not in bonded:
            bonded[atom] = [
                j
                for j, d in near(atom)
                if not hydrogen[j]
                and not geometry.metal[j]
                and geometry.bonded(atom, j, d)
            ]
        return bonded[atom]

    for centre in heavy:
        ligands = neighbours(centre)
        if len(ligands) < 2 or not any(geometry.partial[j] for j in ligands):
            continue
        vectors = geometry.vectors(geometry.frac[centre], geometry.frac[ligands])
        unit = vectors / np.linalg.norm(vectors, axis=1)[:, None]
        for a, b in zip(*np.triu_indices(len(ligands), 1)):
            i, j = ligands[a], ligands[b]
            if not (geometry.partial[i] or geometry.partial[j]):
                continue
            if unit[a] @ unit[b] <= np.cos(np.radians(limit)):
                continue
            gap = float(np.linalg.norm(vectors[a] - vectors[b]))
            if low <= gap / (geometry.radius[i] + geometry.radius[j]) <= high:
                continue
            # Atoms of a cage have other neighbours; ligands of an anion do not.
            if all(set(neighbours(x)) <= {centre, i, j} for x in (i, j)):
                narrow.append((i, j))
    return sorted(overlaps), narrow


def _unlisted(info, geometry, partners) -> list[tuple[int, int]]:
    """Bonds between two atoms the CIF's bond table never joins."""
    table = (getattr(info, "cif_chemistry", None) or {}).get("published_bonds")
    if not table:
        return []
    listed = {frozenset((b["atom1_label"], b["atom2_label"])) for b in table}
    covered = set().union(*listed)
    # A table that names atoms the file does not have (a molecule drawn with
    # labels of its own for the symmetry images) cannot be matched to sites.
    if not covered <= set(info.labels):
        return []
    hydrogen = [s in _HYDROGEN for s in geometry.symbols]
    everyone = np.arange(len(geometry.symbols))

    def joined(i, j) -> bool:
        """Whether the table joins ``i`` to the position of ``j``."""
        here = geometry.distances(j, everyone, within=_SAME_PLACE_A)
        return any(
            frozenset((info.labels[i], info.labels[k])) in listed
            for k in everyone[here < _SAME_PLACE_A].tolist()
        )

    wrong = []
    for i, near in sorted(partners.items()):
        for j, d in near.items():
            if j < i or (hydrogen[i] and hydrogen[j]):
                continue
            # An H belongs to its nearest atom only.
            if any(
                hydrogen[h] and min(partners[h].values()) < d - 1e-6 for h in (i, j)
            ):
                continue
            pair = (info.labels[i], info.labels[j])
            if set(pair) <= covered and not (joined(i, j) or joined(j, i)):
                wrong.append((i, j))
    return wrong


def _mixed(info, geometry, partners, kept) -> list[tuple[int, int]]:
    """Bonds across alternatives although one with the right weight was there."""
    occupancy = info.occupancies
    dropped = [
        k
        for k, s in enumerate(geometry.symbols)
        if k not in kept and geometry.partial[k] and s not in _HYDROGEN
    ]
    if not dropped:
        return []
    wrong = []
    for i, near in sorted(partners.items()):
        if not geometry.partial[i] or geometry.symbols[i] in _HYDROGEN:
            continue
        others = [
            j
            for j in near
            if geometry.partial[j]
            and geometry.symbols[j] not in _HYDROGEN
            and occupancy[j] - occupancy[i] > _OCCUPANCY_APART
        ]
        if not others:
            continue
        distances = geometry.distances(i, dropped, within=_SAME_ATOM_A)
        rivals = [k for k, d in zip(dropped, distances) if d < _SAME_ATOM_A]
        for j in others:
            if any(
                abs(occupancy[k] - occupancy[j]) < 0.1
                and geometry.bonded(j, k, float(geometry.distances(j, [k])[0]))
                for k in rivals
            ):
                wrong.append((i, j))
    return wrong
