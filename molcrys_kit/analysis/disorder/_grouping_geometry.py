"""Periodic neighbours of the partial sites and which pairs exclude each other.

Private helper of :mod:`molcrys_kit.analysis.disorder.grouping`.
"""

from __future__ import annotations

from dataclasses import replace

from itertools import product

import numpy as np

from ...constants import get_atomic_radius, has_atomic_radius, is_metal_element
from ...constants.config import DISORDER_GROUPING_CONFIG as CONFIG
from ..interactions.bonding import get_bonding_threshold


def _neighbour_tree(points: np.ndarray):
    """``query_ball_point`` over ``points``; SciPy is a desktop dependency."""
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return _CellList(points)
    return cKDTree(points)


class _CellList:
    """The part of ``cKDTree`` the grouping needs, in NumPy."""

    SIZE = 3.5  # A, not below any search radius used here

    def __init__(self, points: np.ndarray) -> None:
        self.points = points
        self.cells: dict[tuple, list[int]] = {}
        for index, key in enumerate(np.floor(points / self.SIZE).astype(int)):
            self.cells.setdefault(tuple(key), []).append(index)

    def query_ball_point(self, x, r):
        x = np.asarray(x, dtype=float)
        if x.ndim == 2:
            return [self.query_ball_point(row, r) for row in x]
        reach = int(np.ceil(r / self.SIZE))
        low = np.floor(x / self.SIZE).astype(int)
        near = [
            i
            for step in product(range(-reach, reach + 1), repeat=3)
            for i in self.cells.get(tuple(low + step), ())
        ]
        if not near:
            return []
        near = np.sort(near)
        delta = self.points[near] - x
        return near[np.einsum("ij,ij->i", delta, delta) <= r * r].tolist()


class SiteImages:
    """Every site and its adjacent lattice images, shared by the geometries.

    ``lattice`` has the cell vectors as rows. Only periodic axes are repeated.
    """

    def __init__(self, sites, lattice, pbc) -> None:
        self.elem = [site.element for site in sites]
        self.occ = [site.occupancy for site in sites]
        radius = {
            e: get_atomic_radius(e) if has_atomic_radius(e) else 0.5
            for e in set(self.elem)
        }
        self.radius = [radius[e] for e in self.elem]
        self.metal = [bool(is_metal_element(e)) for e in self.elem]
        # Converted once for the callers that index them for every site.
        self.radius_array = np.asarray(self.radius)
        self.metal_array = np.asarray(self.metal)
        periodic = np.asarray(pbc, dtype=bool)
        frac = np.asarray([site.frac for site in sites], dtype=float)
        frac = frac - np.floor(frac) * periodic
        steps = [(-1, 0, 1) if axis else (0,) for axis in periodic]
        shifts = np.array(
            [(i, j, k) for i in steps[0] for j in steps[1] for k in steps[2]]
        )
        self.images = (frac[None, :, :] + shifts[:, None, :]).reshape(-1, 3) @ lattice
        self.origin = np.tile(np.arange(len(sites)), len(shifts))
        self.tree = _neighbour_tree(self.images)
        self.home = frac @ lattice


class Geometry:
    """Neighbours and exclusions of the sites in ``pool``."""

    def __init__(self, shared: SiteImages, pool, centre_angle=None) -> None:
        self.shared = shared
        self.pool = pool
        #: narrowest angle two neighbours of a fully present centre may make
        self.centre_angle = centre_angle or CONFIG["MIN_ANGLE_CENTRE_DEG"]
        self.elem, self.occ = shared.elem, shared.occ
        self.radius, self.metal = shared.radius, shared.metal
        #: atom -> {neighbour: (vector, distance)}, nearest image
        self.near: dict[int, dict[int, tuple[np.ndarray, float]]] = {}
        #: atom -> set of bonded neighbours
        self.bonded: dict[int, set[int]] = {}
        for i in pool:
            self.neighbours(i)
        self.clash: dict[int, set[int]] = {i: set() for i in pool}
        #: (i, j) -> why the two cannot both be occupied
        self.excluded: dict[tuple[int, int], str] = {}
        self.acute: list[tuple[int, int, int]] = []
        #: fully present centres whose partial neighbours exclude each other
        self.centres: set[int] = set()
        #: excluded or crowded pair -> repulsion on the centre's unit sphere
        self.crowding: dict[tuple[int, int], float] = {}
        self._centre_members: dict[int, list[int]] = {}

    def neighbours(self, i: int) -> None:
        """Fill ``near`` and ``bonded`` for atom ``i`` once."""
        if i in self.near:
            return
        shared = self.shared
        table: dict[int, tuple[np.ndarray, float]] = {}
        for hit in shared.tree.query_ball_point(
            shared.home[i], CONFIG["NEIGHBOR_CUTOFF_A"]
        ):
            j = int(shared.origin[hit])
            if j == i:
                continue
            vector = shared.images[hit] - shared.home[i]
            distance = float(np.linalg.norm(vector))
            if j not in table or distance < table[j][1]:
                table[j] = (vector, distance)
        self.near[i] = table
        self.bonded[i] = {
            j
            for j, (_v, d) in table.items()
            if d
            < get_bonding_threshold(
                self.radius[i], self.radius[j], self.metal[i], self.metal[j]
            )
        }

    def angle(self, centre: int, i: int, j: int) -> float:
        """Angle i-centre-j, each end at its image nearest the centre."""
        self.neighbours(centre)
        u = self.near[centre][i][0]
        v = self.near[centre][j][0]
        norm = np.linalg.norm(u) * np.linalg.norm(v)
        if norm < 1e-9:
            return 0.0
        return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / norm, -1.0, 1.0))))

    def find_exclusions(self) -> None:
        members = set(self.pool)
        for i in self.pool:
            for j, (_vector, distance) in self.near[i].items():
                if j <= i or j not in members:
                    continue
                if self.occ[i] + self.occ[j] > 1.0 + CONFIG["OCCUPANCY_TOLERANCE"]:
                    continue
                if distance < CONFIG["CLASH_FRACTION"] * (
                    self.radius[i] + self.radius[j]
                ):
                    self._exclude(i, j, "overlap")
                    continue
                centres = [
                    k for k in self.bonded[i] & self.bonded[j] if not self.metal[k]
                ]
                if max(self.radius[i], self.radius[j]) < CONFIG["LIGHT_RADIUS_A"]:
                    if centres:
                        # The centre they are closest to is the one that holds
                        # both; a farther one only looks bonded.
                        for k in centres:
                            self.neighbours(k)
                        k = min(
                            centres,
                            key=lambda k: self.near[k][i][1] + self.near[k][j][1],
                        )
                        if self.angle(k, i, j) < CONFIG["MIN_ANGLE_LIGHT_DEG"]:
                            self._exclude(i, j, "crowded")
                    elif distance < CONFIG["LIGHT_CONTACT_A"]:
                        self._exclude(i, j, "crowded")
                    continue
                for k in centres:
                    angle = self.angle(k, i, j)
                    if angle < CONFIG["MIN_ANGLE_DEG"] and not self._ring_like(
                        k, i, j, angle
                    ):
                        self.acute.append((i, j, k))
        self._exclude_around_centres()

    def _exclude_around_centres(self) -> None:
        """Rotational disorder: too many neighbours on a centre that is there.

        A non-metal centre that does not compete with two partial neighbours
        cannot hold both at an angle no single molecule has.
        """
        members = set(self.pool)
        around: dict[int, list[int]] = {}
        for i in self.pool:
            for k in self.bonded[i]:
                if not self.metal[k] and self.radius[k] >= CONFIG["LIGHT_RADIUS_A"]:
                    if self.occ[k] + self.occ[i] > 1.0 + CONFIG["OCCUPANCY_TOLERANCE"]:
                        around.setdefault(k, []).append(i)
        for k, found in sorted(around.items()):
            pairs = [
                (i, j, self.angle(k, i, j))
                for a, i in enumerate(sorted(found))
                for j in sorted(found)[a + 1 :]
                if j in self.near[i]
                and self.occ[i] + self.occ[j] <= 1.0 + CONFIG["OCCUPANCY_TOLERANCE"]
            ]
            excluded = False
            for i, j, angle in pairs:
                if angle >= self.centre_angle:
                    continue
                if self._ring_like(k, i, j, angle):
                    self.acute = [t for t in self.acute if t != (i, j, k)]
                    continue
                self._exclude(i, j, "crowded")
                excluded = True
            if not excluded:
                continue
            self.centres.add(k)
            for i in found:
                for j in found:
                    if i < j and j in members and j in self.near[i]:
                        chord = 2.0 * np.sin(np.radians(self.angle(k, i, j)) / 2.0)
                        self.crowding[(i, j)] = 1.0 / max(float(chord), 0.05)
        self._centre_members = {k: around[k] for k in self.centres}

    def _ring_like(self, k: int, i: int, j: int, angle: float) -> bool:
        """``i``-``j``-``k`` reads as a three-membered ring of real bonds."""
        length = self.near[i][j][1] / (self.radius[i] + self.radius[j])
        low, high = CONFIG["RING_BOND_RATIOS"]
        low_angle, high_angle = CONFIG["RING_ANGLES_DEG"]
        if not (low_angle <= angle <= high_angle and low <= length <= high):
            return False
        if abs(self.occ[i] - self.occ[j]) > CONFIG["OCCUPANCY_TOLERANCE"]:
            return False
        self.neighbours(k)
        # A ring atom carries its own substituents; a rotor's sites do not.
        return any(
            n != k and n not in self.bonded[k] and n not in self.clash.get(m, ())
            for m in (i, j)
            for n in self.bonded[m]
        )

    def _exclude(self, i: int, j: int, kind: str) -> None:
        self.excluded.setdefault((min(i, j), max(i, j)), kind)
        self.clash[i].add(j)
        self.clash[j].add(i)

    def weight(self, i: int, j: int) -> float:
        """How much a bond argues for keeping two sites together."""
        ratio = self.near[i][j][1] / (self.radius[i] + self.radius[j])
        off = abs(ratio - 1.0)
        return (
            1.0
            - CONFIG["BOND_PENALTY"] * max(0.0, off - CONFIG["BOND_TOLERANCE"])
            - CONFIG["BOND_SLOPE"] * off
        )

    def assemblies(self) -> list[list[int]]:
        """Partial sites linked by a clash, an equal-occupancy bond or a centre."""
        parent = {i: i for i in self.pool}

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in self.pool:
            linked = set(self.clash[i])
            linked.update(
                j
                for j in self.bonded[i]
                if j in parent
                and abs(self.occ[i] - self.occ[j]) <= CONFIG["OCCUPANCY_TOLERANCE"]
            )
            for j in linked:
                parent[find(i)] = find(j)
        for found in self._centre_members.values():
            for i in found[1:]:
                parent[find(i)] = find(found[0])
        groups: dict[int, list[int]] = {}
        for i in self.pool:
            groups.setdefault(find(i), []).append(i)
        return [
            members
            for members in groups.values()
            if any(self.clash[i] for i in members)
        ]


def split_overlapping_images(shared, sites, records) -> None:
    """Separate symmetry images of one CIF PART that occupy the same space.

    A positive PART may bond to its symmetry equivalents, which is right when
    an image completes the molecule and wrong when it lies on top of it. An
    image lies on top when two of its sites clash, or when bonding it would
    make a narrow angle no molecule has.
    """
    groups: dict[tuple[str, str], list[int]] = {}
    for index, entry in sorted(records.items()):
        if entry.provenance == "cif_part":
            groups.setdefault((entry.assembly, entry.alternative), []).append(index)
    for (_assembly, name), members in groups.items():
        images = [sites[i].sym_op for i in members]
        if len(set(images)) < 2:
            continue
        geometry = Geometry(shared, members)
        overlapping: dict[int, set[int]] = {image: set() for image in images}
        image_of = dict(zip(members, images))

        def overlap(a: int, b: int) -> None:
            if image_of[a] != image_of[b]:
                overlapping[image_of[a]].add(image_of[b])
                overlapping[image_of[b]].add(image_of[a])

        for i in members:
            for j, (_vector, distance) in geometry.near[i].items():
                if j in image_of and distance < CONFIG["CLASH_FRACTION"] * (
                    geometry.radius[i] + geometry.radius[j]
                ):
                    overlap(i, j)
            if geometry.metal[i]:
                continue
            bonded = sorted(j for j in geometry.bonded[i] if j in image_of)
            for a, j in enumerate(bonded):
                for k in bonded[a + 1 :]:
                    if geometry.angle(i, j, k) < CONFIG["MIN_ANGLE_DEG"]:
                        overlap(j, k)
                        overlap(i, j)
                        overlap(i, k)
        copy: dict[int, int] = {}
        for image in sorted(overlapping):
            taken = {copy[other] for other in overlapping[image] if other in copy}
            copy[image] = next(n for n in range(len(copy) + 1) if n not in taken)
        if len(set(copy.values())) < 2:
            continue
        for i in members:
            records[i] = replace(
                records[i],
                alternative=f"{name}@{copy[image_of[i]]}",
                provenance="symmetry",
            )
