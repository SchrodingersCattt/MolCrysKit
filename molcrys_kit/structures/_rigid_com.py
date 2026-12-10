"""Finite-molecule embeddings for ``position_mode="rigid_fractional_com"``.

:meth:`MolecularCrystal.transform_cell` moves each finite molecule or ion as one
rigid body whose mass-weighted fractional centre of mass is unchanged.  That
needs an intact copy of every molecule.  It is recovered here by walking the
stored bond and image records; chemistry is never re-perceived from the target
geometry and atoms are never wrapped independently.

Cells use row vectors.  A bond vector is ``r_right + shift @ cell - r_left``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..constants.config import (
    CELL_TRANSFORM_RIGID_TOLERANCE_A,
    KEY_ATOM_ID,
    KEY_DISORDER_GROUP,
    KEY_OCCUPANCY,
    PARTIAL_OCCUPANCY_TOLERANCE,
)
from ..periodic import PeriodicQuotientGraph, analyze_periodic_graph

_ZERO_SHIFT = np.zeros(3, dtype=int)


def require_ordered_sites(crystal) -> None:
    """Refuse a structure whose site disorder has not been resolved.

    An ordered replica carries ``disorder_provenance`` and may keep the refined
    occupancies and PART labels of the sites it selected, so it is accepted.
    """
    if crystal.disorder_provenance is not None:
        return
    for index, molecule in enumerate(crystal.molecules):
        occupancy = np.asarray(
            molecule.arrays.get(KEY_OCCUPANCY, np.ones(len(molecule))), dtype=float
        )
        groups = np.asarray(
            molecule.arrays.get(KEY_DISORDER_GROUP, np.zeros(len(molecule), dtype=int))
        )
        if np.any(occupancy < 1.0 - PARTIAL_OCCUPANCY_TOLERANCE) or any(
            str(group).strip() not in {"", ".", "0"} for group in groups
        ):
            raise ValueError(
                "position_mode='rigid_fractional_com' requires an ordered structure; "
                f"molecule {index} has unresolved disorder. Generate ordered replicas "
                "first."
            )


def _stored_bonds(molecule, positions, lattice) -> list[tuple[int, int, np.ndarray]]:
    """Return ``(left, right, vector)`` in local indices from the source records.

    Explicit ``bond_records`` are authoritative.  Graph edges supply pairs that
    have no record.  A geometry-inferred graph is consulted only when the
    molecule carries no records at all.
    """
    global_indices = molecule.info.get("atom_indices")
    if global_indices is None:
        global_indices = range(len(molecule))
    local = {int(value): index for index, value in enumerate(global_indices)}

    bonds = []
    for raw in molecule.info.get("bond_records") or ():
        try:
            left = local[int(raw["left"])]
            right = local[int(raw["right"])]
            vector = np.asarray(raw["vector"], dtype=float)
        except (KeyError, TypeError, ValueError):
            continue
        if vector.shape == (3,):
            bonds.append((left, right, vector))

    graph = molecule._graph
    if bonds and (graph is None or graph.graph.get("_molcrys_geometry_inferred")):
        return bonds

    recorded = {frozenset((left, right)) for left, right, _ in bonds}
    for first, second, data in molecule.graph.edges(data=True):
        left, right = sorted((int(first), int(second)))
        if frozenset((left, right)) in recorded:
            continue
        shift = np.asarray(data.get("image_shift", _ZERO_SHIFT), dtype=int)
        bonds.append((left, right, positions[right] - positions[left] + shift @ lattice))
    return bonds


def contiguous_positions(molecule, lattice: np.ndarray, pbc) -> np.ndarray:
    """Return Cartesian positions with every stored bond of ``molecule`` intact.

    Raises ``ValueError`` when the molecule is a periodic (rank > 0) component,
    when its records disagree with its coordinates, or when its atoms are not all
    connected, because no unique finite centre of mass exists in those cases.
    """
    positions = np.array(molecule.get_positions(), dtype=float)
    if len(molecule) == 0:
        return positions
    periodic = np.asarray(pbc, dtype=bool)
    inverse = np.linalg.inv(lattice)
    label = f"molecule {molecule.get_chemical_formula()}"

    edges = []
    for left, right, vector in _stored_bonds(molecule, positions, lattice):
        residual = vector - (positions[right] - positions[left])
        shift = np.rint(residual @ inverse).astype(int)
        shift[~periodic] = 0
        if np.linalg.norm(residual - shift @ lattice) > CELL_TRANSFORM_RIGID_TOLERANCE_A:
            raise ValueError(
                f"Cannot recover an intact {label}: a bond record is inconsistent "
                "with the atom coordinates."
            )
        edges.append((str(left), str(right), tuple(int(value) for value in shift)))

    graph = PeriodicQuotientGraph.from_edges(
        tuple(str(index) for index in range(len(molecule))),
        edges,
        pbc=tuple(bool(value) for value in periodic),
    )
    analysis = analyze_periodic_graph(graph)
    if analysis.periodic_rank:
        raise ValueError(
            f"{label} is a periodic (rank {analysis.periodic_rank}) covalent or "
            "coordination component with no finite center of mass; "
            "position_mode='rigid_fractional_com' accepts only finite molecules "
            "and ions."
        )
    if len(analysis.quotient_components) != 1:
        raise ValueError(
            f"Cannot recover an intact {label}: its atoms are not all connected by "
            "the stored bonds."
        )

    adjacency: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(len(molecule))]
    for left, right, shift in edges:
        adjacency[int(left)].append((int(right), np.asarray(shift)))
        adjacency[int(right)].append((int(left), -np.asarray(shift)))
    offsets = np.zeros((len(molecule), 3), dtype=int)
    visited = {0}
    queue = [0]
    while queue:
        current = queue.pop()
        for neighbour, shift in adjacency[current]:
            if neighbour not in visited:
                offsets[neighbour] = offsets[current] + shift
                visited.add(neighbour)
                queue.append(neighbour)
    return positions + offsets @ lattice


def translate_to_fractional_com(
    molecule,
    positions: np.ndarray,
    inverse_source: np.ndarray,
    target_lattice: np.ndarray,
) -> np.ndarray:
    """Translate intact ``positions`` so the fractional centre of mass is kept."""
    if len(molecule) == 0:
        return positions.copy()
    masses = np.asarray(molecule.get_masses(), dtype=float)
    if not np.all(np.isfinite(masses)) or np.any(masses <= 0):
        raise ValueError(
            f"molecule {molecule.get_chemical_formula()} has no positive atomic "
            "masses; set them before using position_mode='rigid_fractional_com'."
        )
    center = np.average(positions, axis=0, weights=masses)
    return positions + (center @ inverse_source @ target_lattice - center)


def refresh_rigid_geometry(
    molecule, positions: np.ndarray, image_shifts: np.ndarray, *, reimaged: bool
) -> None:
    """Make record images and cached graph vectors match the new embedding.

    ``positions`` are contiguous, so each record image is the difference of the
    coordinate-derived atom images.  The caller refreshes record vectors.
    """
    global_indices = molecule.info.get("atom_indices")
    if global_indices is None:
        global_indices = range(len(molecule))
    local = {int(value): index for index, value in enumerate(global_indices)}
    records = molecule.info.get("bond_records")
    if records:
        rebased = []
        for raw in records:
            record = dict(raw)
            try:
                left = local[int(record["left"])]
                right = local[int(record["right"])]
            except (KeyError, TypeError, ValueError):
                rebased.append(record)
                continue
            record["right_image_shift"] = [
                int(value) for value in image_shifts[right] - image_shifts[left]
            ]
            rebased.append(record)
        molecule.info["bond_records"] = rebased

    graph = molecule._graph
    if graph is None:
        return
    if reimaged and graph.graph.get("_molcrys_geometry_inferred"):
        # Inferred from coordinates that split the molecule; rebuild on demand.
        molecule._graph = None
        return
    for first, second, data in graph.edges(data=True):
        left, right = sorted((int(first), int(second)))
        vector = positions[right] - positions[left]
        data["vector"] = vector.copy()
        data["distance"] = float(np.linalg.norm(vector))
        data["image_shift"] = _ZERO_SHIFT.copy()


def reembed_chemical_entity(molecule, lattice: np.ndarray):
    """Return the molecule's chemical entity with its embedding moved along.

    Entity bonds of a finite body use the contiguous embedding, so their image
    shifts become zero.  An embedding that cannot be matched by atom identity is
    dropped instead of being left stale.
    """
    entity = molecule.chemical_entity
    if entity is None or entity.embedding is None:
        return entity
    coordinates = {
        str(atom_id): tuple(float(value) for value in position)
        for atom_id, position in zip(molecule.arrays[KEY_ATOM_ID], molecule.positions)
    }
    embedding = None
    if all(atom.atom_id in coordinates for atom in entity.atoms):
        embedding = replace(
            entity.embedding,
            coordinates_A=tuple(
                (atom.atom_id, coordinates[atom.atom_id]) for atom in entity.atoms
            ),
            coordinate_system="cartesian",
            cell_A=tuple(tuple(float(value) for value in row) for row in lattice),
        )
    return replace(
        entity,
        embedding=embedding,
        bonds=tuple(
            replace(bond, atom2_image_shift=(0, 0, 0)) for bond in entity.bonds
        ),
    )
