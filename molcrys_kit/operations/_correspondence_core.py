"""Molecule-pair fitting, periodic lifting and global assignment.

These primitives are shared by the fixed-cell planner in
:mod:`molcrys_kit.operations.symmetry_path` and the variable-cell search in
:mod:`molcrys_kit.operations.crystal_correspondence`. They were extracted from
the former without a change of behaviour; the planner keeps its private names
as aliases. The module owns no public API, no tolerance of its own, and no
policy: callers pass the lattice, periodic flags and numerical bounds.

* :func:`fit_molecule_pair` fits one molecule to another through an element
  graph isomorphism, honouring periodic contacts when a molecule is a chain,
  layer or framework, and reports the rotation, the unweighted and the
  mass-weighted RMSD and the largest relative bond-length error.
* :func:`rigid_geometry` lifts the bonded pieces of every molecule into one
  image and keeps the residual cycle translations.
* :func:`solve_assignment` and :func:`k_best_assignments` choose the global
  molecule-to-molecule assignment, the best one or the best ``k``.
"""

from __future__ import annotations

import heapq
from itertools import islice
from typing import NamedTuple, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..constants import get_atomic_mass
from ..constants.symmetry_path import (
    AFFINE_METRIC_TOLERANCE,
    ASSIGNMENT_ATOM_RMSD_WEIGHT,
    ASSIGNMENT_COM_DISTANCE_WEIGHT,
    ASSIGNMENT_INFEASIBLE_COST,
)
from ..periodic._translation import independent_translations
from ..structures._supercell_periodic import periodic_contacts, unwrap_contact_images
from ..utils.geometry import kabsch_align
from ._path_core import minimum_image_displacement
from .interpolation import _iter_isomorphism_mappings, best_atom_mapping


class PairFit(NamedTuple):
    """One molecule pair fitted through an atom mapping."""

    mapping: np.ndarray
    rotation: np.ndarray
    unweighted_rmsd: float
    weighted_rmsd: float
    bond_error: float
    target_com: np.ndarray


def require_resolved_occupancy(crystal, allow_partial: bool, label: str) -> None:
    """Refuse a crystal whose molecules carry partial occupancy."""
    if allow_partial:
        return
    for molecule_index, molecule in enumerate(crystal.molecules):
        occupancy = molecule.arrays.get("occupancy")
        if occupancy is not None and not np.allclose(occupancy, 1.0):
            raise ValueError(
                f"{label} molecule {molecule_index} has partial occupancy; "
                "resolve disorder before building a symmetry path"
            )


def mass_weighted_rmsd(
    source_positions: np.ndarray,
    target_positions: np.ndarray,
    symbols: Sequence[str],
    rotation: np.ndarray,
) -> float:
    weights = np.asarray([get_atomic_mass(symbol) for symbol in symbols], dtype=float)
    source_center = np.average(source_positions, axis=0, weights=weights)
    target_center = np.average(target_positions, axis=0, weights=weights)
    fitted = (source_positions - source_center) @ rotation.T + target_center
    squared = np.sum((fitted - target_positions) ** 2, axis=1)
    return float(np.sqrt(np.average(squared, weights=weights)))


def max_bond_relative_error(
    source_molecule,
    target_positions: np.ndarray,
    contacts,
    lattice: np.ndarray,
) -> float:
    source_positions = source_molecule.get_positions()
    if contacts:
        edges = ((i, j, shift @ lattice) for i, j, shift, _ in contacts if i <= j)
    else:
        edges = ((i, j, 0) for i, j in source_molecule.get_graph().edges)
    errors = []
    for left, right, offset in edges:
        source_length = np.linalg.norm(
            source_positions[right] - source_positions[left] + offset
        )
        target_length = np.linalg.norm(
            target_positions[right] - target_positions[left] + offset
        )
        if source_length > 0:
            errors.append(abs(target_length / source_length - 1.0))
    return float(max(errors, default=0.0))


def mapped_positions(target, order, source_contacts, target_contacts, lattice):
    """Express target atoms in the source contact convention after mapping.

    If atom j moves by q[j] cells, every i -> j image loses q[j] - q[i].
    Parallel contacts therefore differ by a common translation, obtained by
    comparing their lexicographically first shifts. Solve on a spanning tree
    and verify every contact, including parallel edges and self images.
    """
    positions = target.positions[order]
    if not source_contacts:
        return positions
    mapped = {
        (order[i], order[j], shift, role) for i, j, shift, role in source_contacts
    }
    if mapped == target_contacts:
        return positions

    def first_shifts(contacts):
        first = {}
        for i, j, shift, _ in contacts:
            if i < j:
                first[i, j] = min(first.get((i, j), shift), shift)
        return first

    left, right = first_shifts(mapped), first_shifts(target_contacts)
    if left.keys() != right.keys():
        return None
    differences = [
        (i, j, np.subtract(right[i, j], shift), None) for (i, j), shift in left.items()
    ]
    images = unwrap_contact_images(len(order), differences)
    adjusted = {
        (i, j, tuple(images[j] - images[i] + shift), role)
        for i, j, shift, role in mapped
    }
    if adjusted != target_contacts:
        return None
    return positions + images[order] @ lattice


def periodic_fit(
    source,
    target,
    source_contacts,
    target_contacts,
    lattice,
    pbc,
    *,
    max_isomorphisms: int,
    tolerance: float,
    preferred_rotation,
):
    """Fit only mappings that preserve the oriented contacts in the lifted cell.

    Include the independent cycle translations as fixed vectors in the fit.
    One or two positions alone leave the rotation underdetermined. Check the
    generators separately so the fit cannot trade a turn of the period for a
    smaller position error.
    """
    generators = independent_translations(shift for _, _, shift, _ in source_contacts)
    periods = np.asarray(generators) @ lattice
    source_com = source.get_center_of_mass()
    start = source.positions - source_com
    masses = target.get_masses()
    candidates = _iter_isomorphism_mappings(source.get_graph(), target.get_graph())
    best = None
    best_score = None
    for mapping in islice(candidates, int(max_isomorphisms)):
        order = np.array([mapping[i] for i in range(len(source))])
        if not np.array_equal(source.numbers, target.numbers[order]):
            continue
        positions = mapped_positions(
            target, order, source_contacts, target_contacts, lattice
        )
        if positions is None:
            continue
        center = np.average(positions, axis=0, weights=masses[order])
        end = positions - center
        rotation, _ = kabsch_align(
            np.vstack((start, periods)), np.vstack((end, periods))
        )
        errors = np.linalg.norm(periods @ rotation.T - periods, axis=1)
        if np.any(errors > tolerance):
            continue
        rmsd = np.linalg.norm(start @ rotation.T - end) / np.sqrt(len(start))
        # Resolve numerically tied fits independently of the stored images.
        # Prefer the requested proper turn, or a slide for an improper one.
        translation, _ = minimum_image_displacement(center - source_com, lattice, pbc)
        displacement = np.max(np.linalg.norm(end + translation - start, axis=1))
        score = (
            max(rmsd, AFFINE_METRIC_TOLERANCE),
            displacement > tolerance,
            max(np.linalg.norm(rotation - preferred_rotation), AFFINE_METRIC_TOLERANCE),
            np.linalg.norm(translation),
        )
        if best_score is None or score < best_score:
            best_score = score
            best = order, rotation, rmsd, positions, center
    return best


def fit_molecule_pair(
    source,
    target,
    source_contacts,
    target_contacts,
    lattice,
    pbc,
    *,
    max_isomorphisms: int,
    tolerance: float,
    preferred_rotation,
) -> PairFit | None:
    """Fit ``source`` onto ``target``; ``None`` when no mapping is admissible.

    ``lattice`` and ``pbc`` describe the cell in which both molecules and their
    contact shifts are expressed. They matter only for molecules joined by
    periodic contacts.
    """
    if (
        len(source) != len(target)
        or source.get_chemical_formula() != target.get_chemical_formula()
        or bool(source_contacts) != bool(target_contacts)
    ):
        return None
    if source_contacts:
        fit = periodic_fit(
            source,
            target,
            source_contacts,
            target_contacts,
            lattice,
            pbc,
            max_isomorphisms=max_isomorphisms,
            tolerance=tolerance,
            preferred_rotation=preferred_rotation,
        )
        if fit is None:
            return None
        mapping, rotation, unweighted_rmsd, target_positions, target_com = fit
    else:
        mapping = best_atom_mapping(source, target, max_isomorphisms=max_isomorphisms)
        target_positions = target.positions[mapping]
        target_com = target.get_center_of_mass()
        rotation, unweighted_rmsd = kabsch_align(
            source.positions - source.get_center_of_mass(),
            target_positions - target_com,
        )
    source_positions = source.get_positions()
    weighted_rmsd = mass_weighted_rmsd(
        source_positions,
        target_positions,
        source.get_chemical_symbols(),
        rotation,
    )
    bond_error = max_bond_relative_error(
        source, target_positions, source_contacts, lattice
    )
    return PairFit(
        mapping,
        rotation,
        float(unweighted_rmsd),
        weighted_rmsd,
        bond_error,
        target_com,
    )


def rigid_geometry(crystal):
    """Lift bonded pieces into one image for fitting and retain cycle shifts.

    Measure contact offsets from the stored coordinates.
    Prefer directly bonded pairs in the spanning forest so an already contiguous
    component stays put. After the lift only cycles can have a residual shift,
    including parallel contacts and self images. The temporary coordinates are
    used only for the fit and interpolation, never as the output crystal.
    """
    geometry = crystal
    periodic = {}
    for index, contacts in periodic_contacts(crystal).items():
        images = unwrap_contact_images(len(crystal.molecules[index]), contacts)
        if np.any(images):
            if geometry is crystal:
                geometry = crystal.copy()
            geometry.molecules[index].positions[:] += images @ crystal.lattice

        # Store both orientations so reversing the endpoints (including a
        # self-image contact) cannot change the comparison after atom mapping.
        lifted = set()
        for left, right, shift, record in contacts:
            residual = images[left] + shift - images[right]
            lifted.add((left, right, tuple(residual), record.role))
            lifted.add((right, left, tuple(-residual), record.role))
        if any(any(shift) for _, _, shift, _ in lifted):
            periodic[index] = lifted
    return geometry, periodic


def pair_cost(unweighted_rmsd: float, com_distance: float) -> float:
    """Assignment cost of one molecule pair.

    Shape agreement leads; the centre-of-mass distance resolves near-equal fits.
    """
    return float(
        ASSIGNMENT_ATOM_RMSD_WEIGHT * unweighted_rmsd
        + ASSIGNMENT_COM_DISTANCE_WEIGHT * com_distance
    )


def solve_assignment(costs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-cost one-to-one assignment of a square cost matrix."""
    return linear_sum_assignment(costs)


def assignment_is_feasible(costs, rows, columns) -> bool:
    """Whether an assignment uses no pair marked infeasible in ``costs``."""
    return bool(np.all(costs[rows, columns] < ASSIGNMENT_INFEASIBLE_COST))


def k_best_assignments(
    costs: np.ndarray, count: int
) -> list[tuple[float, tuple[tuple[int, int], ...]]]:
    """Return up to ``count`` feasible assignments in order of increasing cost.

    Murty's partitioning of the assignment problem: every returned assignment
    is distinct, none uses a pair whose cost is the infeasible sentinel, and the
    first is exactly what :func:`solve_assignment` returns. Each entry is the
    total cost and the ``(source, target)`` pairs ordered by source. Equal costs
    keep the order in which the partitions were created, which is deterministic.
    """
    costs = np.asarray(costs, dtype=float)
    size = costs.shape[0]
    if costs.shape != (size, size) or count < 1:
        raise ValueError("costs must be square and count at least 1")

    def solve(fixed: dict[int, int], excluded: frozenset):
        rows = [row for row in range(size) if row not in fixed]
        used = set(fixed.values())
        columns = [column for column in range(size) if column not in used]
        if any(
            costs[row, column] >= ASSIGNMENT_INFEASIBLE_COST
            for row, column in fixed.items()
        ):
            return None
        reduced = costs[np.ix_(rows, columns)].copy()
        row_at = {row: position for position, row in enumerate(rows)}
        column_at = {column: position for position, column in enumerate(columns)}
        for row, column in excluded:
            if row in row_at and column in column_at:
                reduced[row_at[row], column_at[column]] = ASSIGNMENT_INFEASIBLE_COST
        if reduced.size:
            chosen_rows, chosen_columns = linear_sum_assignment(reduced)
            if not assignment_is_feasible(reduced, chosen_rows, chosen_columns):
                return None
            pairs = {rows[r]: columns[c] for r, c in zip(chosen_rows, chosen_columns)}
        else:
            pairs = {}
        pairs.update(fixed)
        total = float(sum(costs[row, column] for row, column in pairs.items()))
        return total, pairs

    results: list[tuple[float, tuple[tuple[int, int], ...]]] = []
    root = solve({}, frozenset())
    if root is None:
        return results
    counter = 0
    queue = [(root[0], counter, root[1], {}, frozenset())]
    while queue and len(results) < count:
        total, _, pairs, fixed, excluded = heapq.heappop(queue)
        results.append((total, tuple(sorted(pairs.items()))))
        free_rows = [row for row in range(size) if row not in fixed]
        grown = dict(fixed)
        for row in free_rows:
            child_excluded = excluded | {(row, pairs[row])}
            child = solve(dict(grown), child_excluded)
            if child is not None:
                counter += 1
                heapq.heappush(
                    queue, (child[0], counter, child[1], dict(grown), child_excluded)
                )
            grown[row] = pairs[row]
    return results
