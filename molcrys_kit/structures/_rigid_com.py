"""Finite-molecule embeddings for ``position_mode="rigid_fractional_com"``.

:meth:`MolecularCrystal.transform_cell` moves each finite molecule or ion as one
rigid body whose mass-weighted fractional centre of mass is unchanged.  That
needs an intact copy of every molecule.  It is recovered here by walking the
stored bond and image records; chemistry is never re-perceived from the target
geometry and atoms are never wrapped independently.

Cells use row vectors.  A bond vector is ``r_right + shift @ cell - r_left``.
A record's ``right_image_shift`` is expressed in the images its producer used,
which geometry edits do not rewrite.  It is therefore compared with the vectors
only through quantities that do not depend on that choice: around every closed
walk the two must agree.
"""

from __future__ import annotations

from dataclasses import replace

import networkx as nx
import numpy as np
from ase.geometry import find_mic

from ..analysis.interactions.bonding import get_bonding_threshold
from ..constants import get_atomic_radius, has_atomic_radius, is_metal_element
from ..constants.config import CELL_TRANSFORM_RIGID_TOLERANCE_A, KEY_ATOM_ID
from ..periodic import PeriodicQuotientGraph, analyze_periodic_graph

_ZERO_SHIFT = np.zeros(3, dtype=int)
_EDGE_ANNOTATIONS = (
    "bond_type",
    "bond_type_known",
    "order",
    "order_known",
    "kind",
)


def require_ordered_sites(crystal) -> None:
    """Refuse a structure whose site disorder has not been resolved.

    "Ordered" has the meaning of :func:`disorder_input_stats`: an ordered
    replica carries ``disorder_provenance`` and may keep the refined
    occupancies and PART labels of the sites it selected.
    """
    from ..operations.disorder_input import disorder_input_stats

    stats = disorder_input_stats(crystal)
    if not stats["all_atom_ordered"]:
        raise ValueError(
            "position_mode='rigid_fractional_com' requires an ordered structure; "
            f"found {stats['nonunit_occupancy_count']} non-unit occupancies, "
            f"{stats['retained_disorder_group_label_count']} disorder-group labels "
            f"and {stats['retained_disorder_assembly_label_count']} assembly labels. "
            "Generate ordered replicas first."
        )


def _local_indices(molecule) -> dict[int, int]:
    global_indices = molecule.info.get("atom_indices")
    if global_indices is None:
        global_indices = range(len(molecule))
    return {int(value): index for index, value in enumerate(global_indices)}


def _record_bonds(molecule, label: str) -> list[tuple]:
    """Parse ``bond_records`` into ``(left, right, vector, shift, record)``.

    Records are authoritative, so a malformed one is an error rather than a
    contact to skip.
    """
    local = _local_indices(molecule)
    bonds = []
    for number, record in enumerate(molecule.info.get("bond_records") or ()):
        try:
            left = local.get(record["left"])
            right = local.get(record["right"])
            vector = np.asarray(record["vector"], dtype=float)
            shift = np.asarray(record["right_image_shift"], dtype=float)
        except (KeyError, TypeError, ValueError):
            left = right = None
        if (
            left is None
            or right is None
            or vector.shape != (3,)
            or shift.shape != (3,)
            or not np.isfinite(vector).all()
            or not np.isfinite(shift).all()
            or np.any(shift != np.rint(shift))
        ):
            raise ValueError(
                f"Cannot recover an intact {label}: bond record {number} is "
                "malformed or names an atom outside the molecule."
            )
        bonds.append((left, right, vector, shift.astype(int), record))
    return bonds


def _stored_bonds(molecule, positions, lattice, label: str) -> list[tuple]:
    """Return ``(left, right, vector, shift, record)`` in local indices.

    Explicit ``bond_records`` are authoritative.  Graph edges supply pairs that
    have no record, with ``shift`` and ``record`` set to ``None``.  A
    geometry-inferred graph is consulted only when the molecule carries no
    records at all.
    """
    bonds = _record_bonds(molecule, label)
    graph = molecule._graph
    if bonds and (graph is None or graph.graph.get("_molcrys_geometry_inferred")):
        return bonds

    recorded = {frozenset(bond[:2]) for bond in bonds}
    for first, second, data in molecule.graph.edges(data=True):
        left, right = sorted((int(first), int(second)))
        if frozenset((left, right)) in recorded:
            continue
        shift = np.asarray(data.get("image_shift", _ZERO_SHIFT), dtype=int)
        vector = positions[right] - positions[left] + shift @ lattice
        bonds.append((left, right, vector, None, None))
    return bonds


def _analyze(size: int, edges: list[tuple], periodic: np.ndarray):
    return analyze_periodic_graph(
        PeriodicQuotientGraph.from_edges(
            tuple(str(index) for index in range(size)),
            [
                (str(left), str(right), tuple(int(value) for value in shift))
                for left, right, shift in edges
            ],
            pbc=tuple(bool(value) for value in periodic),
        )
    )


def _require_plausible_images(
    molecule, positions, lattice, periodic, bonds, label: str
) -> None:
    """Refuse a record too long to be a bond when a closer image exists.

    Such a record agrees with the coordinates modulo the lattice but points at
    the wrong image, so walking it would stretch the molecule.  Geometry edits
    can produce one from input that lay outside the primary cell.
    """
    recorded = [
        (left, right, vector)
        for left, right, vector, declared, _ in bonds
        if declared is not None and left != right
    ]
    if not recorded:
        return
    _, closest = find_mic(
        np.array([positions[right] - positions[left] for left, right, _ in recorded]),
        lattice,
        periodic,
    )
    symbols = molecule.get_chemical_symbols()
    for (left, right, vector), nearest in zip(recorded, closest):
        length = float(np.linalg.norm(vector))
        pair = (symbols[left], symbols[right])
        if length <= nearest + CELL_TRANSFORM_RIGID_TOLERANCE_A or not all(
            has_atomic_radius(symbol) for symbol in pair
        ):
            continue
        if length >= get_bonding_threshold(
            *(get_atomic_radius(symbol) for symbol in pair),
            *(is_metal_element(symbol) for symbol in pair),
        ):
            raise ValueError(
                f"Cannot recover an intact {label}: a bond record spans "
                f"{length:.2f} angstrom although a periodic image of the pair is "
                f"{nearest:.2f} angstrom apart."
            )


def finite_embedding(
    molecule, lattice: np.ndarray, pbc
) -> tuple[np.ndarray, list[tuple]]:
    """Return intact Cartesian positions and the bonds that define them.

    The bonds are ``(left, right, record)`` in local indices; ``record`` is
    ``None`` for a pair known only from the molecule graph.

    Raises ``ValueError`` when the molecule is a periodic (rank > 0) component,
    when its records are malformed or contradict each other or the coordinates,
    or when its atoms are not all connected, because no unique finite centre of
    mass exists in those cases.
    """
    positions = np.array(molecule.get_positions(), dtype=float)
    if len(molecule) == 0:
        return positions, []
    periodic = np.asarray(pbc, dtype=bool)
    inverse = np.linalg.inv(lattice)
    label = f"molecule {molecule.get_chemical_formula()}"

    bonds = _stored_bonds(molecule, positions, lattice, label)
    edges = []  # images that place the bonded atoms
    disagreements = []  # record images relative to those
    for left, right, vector, declared, _ in bonds:
        residual = vector - (positions[right] - positions[left])
        shift = np.rint(residual @ inverse).astype(int)
        shift[~periodic] = 0
        if np.linalg.norm(residual - shift @ lattice) > CELL_TRANSFORM_RIGID_TOLERANCE_A:
            raise ValueError(
                f"Cannot recover an intact {label}: a bond record is inconsistent "
                "with the atom coordinates."
            )
        edges.append((left, right, shift))
        if declared is not None:
            disagreements.append((left, right, declared - shift))

    analysis = _analyze(len(molecule), edges, periodic)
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
    if any(np.any(shift[~periodic]) for _, _, shift in disagreements) or (
        _analyze(len(molecule), disagreements, periodic).periodic_rank
    ):
        raise ValueError(
            f"Cannot recover an intact {label}: the image shifts of its bond "
            "records contradict their vectors."
        )
    _require_plausible_images(molecule, positions, lattice, periodic, bonds, label)

    adjacency: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(len(molecule))]
    for left, right, shift in edges:
        adjacency[left].append((right, shift))
        adjacency[right].append((left, -shift))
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
    return (
        positions + offsets @ lattice,
        [(left, right, record) for left, right, _, _, record in bonds],
    )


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
    molecule, positions: np.ndarray, image_shifts: np.ndarray, bonds: list[tuple]
) -> None:
    """Make record images and the molecule graph match the new embedding.

    ``positions`` are contiguous, so each record image is the difference of the
    coordinate-derived atom images; the caller refreshes record vectors.  The
    graph is rebuilt from ``bonds`` so that writers and the integrity audit see
    the same topology as the transform.
    """
    records = molecule.info.get("bond_records")
    if records:
        local = _local_indices(molecule)
        rebased = []
        for raw in records:
            record = dict(raw)
            left, right = local[record["left"]], local[record["right"]]
            record["right_image_shift"] = [
                int(value) for value in image_shifts[right] - image_shifts[left]
            ]
            rebased.append(record)
        molecule.info["bond_records"] = rebased

    graph = nx.Graph() if molecule._graph is None else molecule._graph.copy()
    if records:
        graph.graph.pop("_molcrys_geometry_inferred", None)
    for index, symbol in enumerate(molecule.get_chemical_symbols()):
        graph.add_node(index, symbol=symbol)
    pairs = {
        (min(left, right), max(left, right)): record
        for left, right, record in bonds
        if left != right
    }
    graph.remove_edges_from(
        [edge for edge in graph.edges if tuple(sorted(edge)) not in pairs]
    )
    for (left, right), record in pairs.items():
        if not graph.has_edge(left, right):
            graph.add_edge(
                left,
                right,
                **{
                    key: record[key]
                    for key in _EDGE_ANNOTATIONS
                    if record is not None and key in record
                },
            )
        vector = positions[right] - positions[left]
        graph.edges[left, right].update(
            vector=vector.copy(),
            distance=float(np.linalg.norm(vector)),
            image_shift=_ZERO_SHIFT.copy(),
        )
    molecule._graph = graph
    molecule._topo_signature = None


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
