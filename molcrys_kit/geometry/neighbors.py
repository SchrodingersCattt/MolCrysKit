"""Cutoff neighbors on finite and periodic domains.

An image shift translates the second atom. A pair has first <= second in
input order. For self-images retain the lexicographically smaller of ±shift.
All distances are Cartesian angstroms, with a strict upper cutoff.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from itertools import product
from typing import NamedTuple

import numpy as np

from ..constants.config import KINEMATICS_CONTACT_PAIR_BATCH_SIZE
from ..utils.lattice_mic import minimum_image_cartesian, translations_within_cartesian

Shift = tuple[int, int, int]
_ZERO: Shift = (0, 0, 0)


class NeighborImage(NamedTuple):
    first: int
    second: int
    shift: Shift
    distance: float


class NeighborIndex:
    """Incremental conservative bin index with exact per-candidate image tests."""

    def __init__(self, cell, pbc: Sequence[bool], radius: float):
        self.cell = None if cell is None else np.asarray(cell, dtype=float)
        self.pbc = np.asarray(pbc, dtype=bool)
        self.radius = float(radius)
        if not np.isfinite(self.radius) or self.radius < 0:
            raise ValueError("neighbor cutoff must be finite and nonnegative")
        if self.pbc.shape != (3,):
            raise ValueError("periodic flags must have three components")
        self.inverse = np.linalg.inv(self.cell) if self.pbc.any() else np.eye(3)
        radius_for_bins = self.radius if self.radius > 0 else 1.
        # |delta @ inverse| times bin scale is bounded by the cutoff. Use
        # a slightly wider bin so a numerically rounded boundary stays safe.
        extent = radius_for_bins * np.linalg.norm(self.inverse, axis=0)
        self.counts = np.where(
            self.pbc, np.maximum(1, np.floor(1 / np.maximum(extent, 1e-12))), 0
        ).astype(np.int64)
        self.scale = np.array(self.counts, dtype=float)
        self.scale[~self.pbc] = 1 / extent[~self.pbc]
        self.items: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        self.positions: list[np.ndarray] = []
        gram = np.eye(3) if self.cell is None else self.cell @ self.cell.T
        self.orthogonal = bool(np.array_equal(gram, np.diag(np.diag(gram))))

    def key(self, position) -> tuple[int, int, int]:
        coord = np.asarray(position, dtype=float) @ self.inverse
        coord[self.pbc] %= 1.
        scaled = np.floor(coord * self.scale)
        return tuple(
            int(value) % int(count) if count else int(value)
            for value, count in zip(scaled, self.counts)
        )

    def insert(self, position) -> int:
        index = len(self.positions)
        value = np.asarray(position, dtype=float).copy()
        self.positions.append(value)
        self.items[self.key(value)].append(index)
        return index

    def candidates(self, position) -> Iterator[int]:
        key = self.key(position)
        # Two bins on either side cover upper boundaries and floating-point ties.
        ranges = [
            sorted({(value + offset) % int(count) for offset in range(-2, 3)})
            if count else range(value - 2, value + 3)
            for value, count in zip(key, self.counts)
        ]
        for neighbor in product(*ranges):
            yield from self.items.get(neighbor, ())

    def can_insert(self, position, excluded=()) -> bool:
        if self.radius == 0:
            return True
        radius2 = self.radius ** 2
        for index in self.candidates(position):
            if index in excluded:
                continue
            delta = self.positions[index] - position
            if self.pbc.any():
                if self.orthogonal:
                    fraction = delta @ self.inverse
                    shifts = np.where(self.pbc, np.rint(fraction), 0)
                    delta = delta - shifts @ self.cell
                else:
                    delta = minimum_image_cartesian(delta, self.cell, self.pbc)
            if delta @ delta < radius2:
                return False
        return True


def candidate_list_needs_rebuild(
    reference, positions, cell, pbc, reference_cell, reference_pbc, *, skin: float,
) -> bool:
    """Return whether a fixed-cell pair list built with a skin is stale.

    This criterion applies to lists of atom *pairs* that re-evaluate their
    images at each frame. Rebuild a list with frozen image offsets after a
    gauge change even if the physical motion is zero.
    """
    if (
        np.shape(positions) != np.shape(reference) or np.shape(cell) != (3, 3)
        or np.shape(pbc) != (3,) or not np.array_equal(pbc, reference_pbc)
        or not np.array_equal(cell, reference_cell)
    ):
        return True
    displacement = np.asarray(positions, dtype=float) - reference
    if not np.isfinite(displacement).all():
        return True
    if np.any(pbc):
        fraction = displacement @ np.linalg.inv(cell)
        fraction[:, pbc] -= np.rint(fraction[:, pbc])
        displacement = fraction @ cell
    return float(np.linalg.norm(displacement, axis=1).max(initial=0.0)) > skin * .5


def _all_pair_batches(size):
    for first in range(size):
        for start in range(first, size, KINEMATICS_CONTACT_PAIR_BATCH_SIZE):
            second = np.arange(start, min(size, start + KINEMATICS_CONTACT_PAIR_BATCH_SIZE))
            yield np.full_like(second, first), second


def _candidate_batches(positions, cell, flags, radius):
    size = len(positions)
    if size <= 128 or (flags.any() and cell is None):
        first, second = np.triu_indices(size)
        for start in range(0, len(first), KINEMATICS_CONTACT_PAIR_BATCH_SIZE):
            stop = start + KINEMATICS_CONTACT_PAIR_BATCH_SIZE
            yield first[start:stop], second[start:stop]
        return
    try:
        index = NeighborIndex(cell, flags, radius)
    except np.linalg.LinAlgError:
        # The exact image search also supports independent active rows of a
        # singular 3D cell. No inverse-based pruning is possible here.
        yield from _all_pair_batches(size)
        return
    projected_size = np.max(np.abs(positions), axis=0) @ np.abs(index.inverse)
    if np.any(projected_size * index.scale >= 2**45):
        # Avoid assigning bins whose width is too close to fractional
        # arithmetic error. The bounded exact pair search remains usable.
        yield from _all_pair_batches(size)
        return
    for position in positions:
        index.insert(position)
    left: list[int] = []
    right: list[int] = []
    for first, position in enumerate(positions):
        for second in sorted(index.candidates(position)):
            if second >= first:
                left.append(first)
                right.append(second)
            if len(left) == KINEMATICS_CONTACT_PAIR_BATCH_SIZE:
                yield np.asarray(left), np.asarray(right)
                left.clear()
                right.clear()
    if left:
        yield np.asarray(left), np.asarray(right)


def _marked_pair_batches(positions, cell, flags, radius, inverse, marked):
    """Batches of the pairs with a marked point that have an image in reach.

    A superset in the order of :func:`_candidate_batches`, for the exact test to
    decide; found with a KD tree over the periodic images, since few points are
    marked in a large cell. ``None`` without SciPy.
    """
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return None
    fractional = positions @ inverse
    home = fractional - np.where(flags, np.floor(fractional), 0)
    margin = (radius + 1e-5) * np.linalg.norm(inverse, axis=0)
    steps = [
        range(-int(m) - 1, int(m) + 2) if periodic else (0,)
        for periodic, m in zip(flags, margin)
    ]
    chosen = np.flatnonzero(marked)
    if not len(chosen):
        return iter(())
    tree = cKDTree(home[chosen] @ cell)
    low, high = home[chosen].min(axis=0) - margin, home[chosen].max(axis=0) + margin
    size = len(positions)
    found = []
    for step in product(*steps):
        image = home + step
        near = np.flatnonzero(np.all((image >= low) & (image <= high), axis=1))
        if not len(near):
            continue
        hits = tree.query_ball_point(image[near] @ cell, radius + 1e-5)
        second = np.repeat(near, [len(row) for row in hits])
        first = chosen[
            np.fromiter((i for row in hits for i in row), dtype=int, count=len(second))
        ]
        found.append(
            np.unique(np.minimum(first, second) * size + np.maximum(first, second))
        )
    keys = np.unique(np.concatenate(found)) if found else np.zeros(0, dtype=int)
    step = KINEMATICS_CONTACT_PAIR_BATCH_SIZE
    return (
        np.divmod(keys[start : start + step], size)
        for start in range(0, len(keys), step)
    )


def _batch_images(first, second, direct, cell, flags, radius, inverse, check_deadline, marked=None):
    """Use the reciprocal-axis bound when the exact image box stays small."""
    fractional = direct @ inverse
    if np.any(np.abs(fractional) > 2**30):
        return None
    bounds = radius * np.linalg.norm(inverse, axis=0)
    rounding = np.finfo(float).eps * (1 + np.max(np.abs(direct) @ np.abs(inverse), axis=0)) * 16
    width = np.where(flags, np.floor(bounds + .5 + rounding), 0)
    if np.prod(2 * width + 1, dtype=float) > 125:
        return None
    center = np.zeros_like(fractional, dtype=int)
    center[:, flags] = -np.rint(fractional[:, flags]).astype(int)
    fractional += center
    centered = direct + center @ cell
    wanted = True if marked is None else marked[first] | marked[second]
    images = []
    for offset in product(*(range(-int(w), int(w) + 1) for w in width)):
        if check_deadline is not None:
            check_deadline()
        possible = np.flatnonzero((np.abs(fractional + offset) <= bounds + rounding).all(axis=1) & wanted)
        distances = np.linalg.norm(centered[possible] + np.asarray(offset) @ cell, axis=1)
        for row, distance in zip(possible[distances < radius], distances[distances < radius]):
            shift = tuple(map(int, center[row] + offset))
            if first[row] != second[row] or shift < _ZERO:
                images.append(NeighborImage(int(first[row]), int(second[row]), shift, float(distance)))
    return sorted(images)


def iter_neighbor_images(
    positions,
    cell,
    pbc: Sequence[bool],
    radius: float,
    *,
    backend: str = "numpy",
    check_deadline: Callable[[], None] | None = None,
    involving: np.ndarray | None = None,
) -> Iterator[NeighborImage]:
    """Enumerate each pair/image within the cutoff with fresh coordinates.

    The NumPy backend streams bounded pair batches from spatial bins. ASE is
    an optional backend for nonsingular cells. Both use the same orientation
    and strict cutoff. ``involving``, one flag per point, keeps only the
    pairs with a flagged point, without building the others.
    """
    points = np.asarray(positions, dtype=float)
    flags = np.asarray(pbc, dtype=bool)
    lattice = None if cell is None else np.asarray(cell, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("neighbor positions must be a finite N×3 array")
    if flags.shape != (3,) or (flags.any() and lattice is None):
        raise ValueError("periodic neighbors require three flags and a lattice")
    if lattice is not None and (lattice.shape != (3, 3) or not np.isfinite(lattice).all()):
        raise ValueError("neighbor lattice must be a finite 3×3 array")
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("neighbor cutoff must be finite and nonnegative")
    if backend not in {"numpy", "ase"}:
        raise ValueError("neighbor backend must be numpy or ase")
    if not len(points) or radius == 0:
        return
    marked = None if involving is None else np.asarray(involving, dtype=bool)

    def skip(a, b) -> bool:
        return marked is not None and not (marked[a] or marked[b])

    if backend == "ase":
        from ase.neighborlist import primitive_neighbor_list

        primitive_cell = np.eye(3) if lattice is None else lattice
        i, j, shifts, distances = primitive_neighbor_list(
            "ijSd", flags, primitive_cell, points, radius, self_interaction=False
        )
        yield from sorted(
            NeighborImage(int(a), int(b), tuple(map(int, shift)), float(distance))
            for a, b, shift, distance in zip(i, j, shifts, distances)
            if (a < b or (a == b and tuple(shift) < _ZERO)) and distance < radius
            and not skip(a, b)
        )
        return

    inverse = None
    if flags.any() and np.linalg.cond(lattice) <= 1e6:
        inverse = np.linalg.inv(lattice)
    batches = None
    if marked is not None and inverse is not None and len(points) > 128:
        batches = _marked_pair_batches(points, lattice, flags, radius, inverse, marked)
    if batches is None:
        batches = _candidate_batches(points, lattice, flags, radius)
    for first, second in batches:
        if check_deadline is not None:
            check_deadline()
        direct = points[second] - points[first]
        if not flags.any():
            distances = np.linalg.norm(direct, axis=1)
            keep = (first != second) & (distances < radius)
            for a, b, distance in zip(first[keep], second[keep], distances[keep]):
                if not skip(a, b):
                    yield NeighborImage(int(a), int(b), _ZERO, float(distance))
            continue
        if inverse is not None:
            images = _batch_images(first, second, direct, lattice, flags, radius, inverse, check_deadline, marked)
            if images is not None:
                yield from images
                continue
        for a, b, delta in zip(first, second, direct):
            if check_deadline is not None:
                check_deadline()
            if skip(a, b):
                continue
            for shift in translations_within_cartesian(delta, lattice, flags, radius):
                image = tuple(map(int, shift))
                if a != b or image < _ZERO:
                    yield NeighborImage(int(a), int(b), image, float(np.linalg.norm(delta + shift @ lattice)))


def minimum_cross_distance(left, right, cell=None, pbc=(False, False, False)) -> float:
    """Minimum distance between two point sets, using bounded memory."""
    first = np.atleast_2d(left)
    second = np.atleast_2d(right)
    if not len(first) or not len(second):
        return float("inf")
    nearest2 = float("inf")
    for point in first:
        for start in range(0, len(second), KINEMATICS_CONTACT_PAIR_BATCH_SIZE):
            offsets = second[start:start + KINEMATICS_CONTACT_PAIR_BATCH_SIZE] - point
            if cell is not None and any(pbc):
                offsets = np.asarray([minimum_image_cartesian(offset, cell, pbc) for offset in offsets])
            nearest2 = min(nearest2, float(np.min(np.einsum("ij,ij->i", offsets, offsets))))
            if nearest2 == 0:
                return 0.
    return float(np.sqrt(nearest2))
