"""Carry the contacts of periodic components into a supercell.

A chain, layer or framework reaches neighbouring cells through its bond
records. Copying its molecule cell by cell would drop those contacts, so each
one is re-targeted to the replica it now lands in, and replicas joined by a
contact become one molecule. Finite molecules never reach this code.
"""

from __future__ import annotations

import warnings
from typing import Any

import networkx as nx
import numpy as np

from ..constants.config import PERIODIC_NEIGHBOR_TOLERANCE_A
from .connectivity import _translational_rank


def periodic_contacts(crystal: Any) -> dict[int, list[tuple]]:
    """Return ``(left, right, offset, record)`` rows for periodic molecules.

    ``left`` and ``right`` are local atom indices and ``offset`` is the lattice
    translation from the stored position of ``right`` to the image it contacts.
    A molecule is listed when its contacts wind around a periodic axis.
    """
    lattice = np.asarray(crystal.lattice, dtype=float)
    inverse = np.linalg.inv(lattice)
    pbc = np.asarray(crystal.pbc, dtype=bool)

    def offset(molecule, left, right, vector):
        positions = molecule.positions
        remainder = np.asarray(vector, dtype=float) - (
            positions[right] - positions[left]
        )
        images = np.where(pbc, np.rint(remainder @ inverse), 0).astype(int)
        if np.linalg.norm(remainder - images @ lattice) > PERIODIC_NEIGHBOR_TOLERANCE_A:
            return None
        return tuple(int(value) for value in images)

    # Only a stored record can leave its molecule's own coordinates, so look
    # at those before asking for the full records of the crystal.
    candidates = []
    for index, (molecule, global_indices) in enumerate(
        zip(crystal.molecules, crystal._molecule_global_indices())
    ):
        local = {int(value): i for i, value in enumerate(global_indices)}
        for raw in molecule.info.get("bond_records", ()):
            try:
                left, right = local[int(raw["left"])], local[int(raw["right"])]
                if offset(molecule, left, right, raw["vector"]) != (0, 0, 0):
                    candidates.append(index)
                    break
            except (KeyError, TypeError, ValueError):
                continue
    if not candidates:
        return {}

    records = crystal.get_bond_records()
    periodic = {}
    for index in candidates:
        molecule = crystal.molecules[index]
        contacts = [
            (
                record.left_local_index,
                record.right_local_index,
                offset(
                    molecule,
                    record.left_local_index,
                    record.right_local_index,
                    record.vector_A,
                ),
                record,
            )
            for record in records
            if record.molecule_index == index
        ]
        if any(shift is None for _, _, shift, _ in contacts):
            warnings.warn(
                f"Bond records of molecule {index} do not match its coordinates; "
                "the supercell perceives its bonds from geometry.",
                UserWarning,
                stacklevel=3,
            )
            continue
        rank, _ = _translational_rank(
            tuple(str(atom) for atom in range(len(molecule))),
            tuple((str(left), str(right), shift) for left, right, shift, _ in contacts),
            tuple(bool(flag) for flag in pbc),
        )
        if rank:
            periodic[index] = contacts
    return periodic


def join_replicas(
    n_atoms: int,
    contacts: list[tuple],
    cells: np.ndarray,
    repeats: tuple[int, int, int],
) -> list[tuple[list, list]]:
    """Split the replicas of one periodic molecule into supercell molecules.

    Returns ``(members, bonds)`` per molecule, ordered by first member.
    ``members`` are ``(cell index, atom)`` pairs and ``bonds`` are
    ``(left, right, cell_shift, record)`` with ``left`` and ``right`` indexing
    ``members`` and ``cell_shift`` counted in supercell lattice vectors.
    """
    cell_index = {tuple(int(v) for v in cell): i for i, cell in enumerate(cells)}
    graph = nx.Graph()
    graph.add_nodes_from(
        (cell, atom) for cell in range(len(cells)) for atom in range(n_atoms)
    )
    links = []
    for left, right, offset, record in contacts:
        for cell, translation in enumerate(cells):
            target = translation + np.asarray(offset, dtype=int)
            other = cell_index[tuple(int(v) for v in np.mod(target, repeats))]
            graph.add_edge((cell, left), (other, right))
            links.append(
                ((cell, left), (other, right), np.floor_divide(target, repeats), record)
            )

    parts = []
    place = {}
    for members in sorted(sorted(group) for group in nx.connected_components(graph)):
        place.update({node: (len(parts), i) for i, node in enumerate(members)})
        parts.append((members, []))
    for first, second, cell_shift, record in links:
        part, left = place[first]
        parts[part][1].append((left, place[second][1], cell_shift, record))
    return parts


def attach_contacts(
    target: Any,
    source: Any,
    members: list,
    bonds: list,
    images: np.ndarray,
    offset: int,
) -> None:
    """Give a replicated periodic molecule its bond records and graph.

    ``images`` are the lattice images of the atoms of ``target`` in the
    supercell and ``offset`` is the crystal-wide index of its first atom.
    """
    records = {}
    for left, right, cell_shift, record in bonds:
        # ``right_image_shift`` counts from the atoms' own lattice images.
        shift = cell_shift + images[right] - images[left]
        vector = np.asarray(record.vector_A, dtype=float)
        # Same orientation as CIF identification: left < right, and a
        # self-image shift starts with a negative component.
        if left > right:
            left, right, shift, vector = right, left, -shift, -vector
        elif left == right and next((v for v in shift if v), 0) > 0:
            shift, vector = -shift, -vector
        key = (left, right, tuple(int(value) for value in shift))
        records.setdefault(
            key,
            {
                "left": offset + left,
                "right": offset + right,
                "right_image_shift": list(key[2]),
                "vector": [float(value) for value in vector],
                "role": record.role,
            },
        )
    target.info["atom_indices"] = list(range(offset, offset + len(target)))
    target.info["bond_records"] = [records[key] for key in sorted(records)]
    target.info["bond_pairs"] = sorted(
        {(offset + left, offset + right) for left, right, _ in records if left != right}
    )

    # The geometry of ``target`` is not periodic, so its graph comes from the
    # contacts. Edge vectors follow CIF identification: position differences.
    original = source.graph
    graph = nx.Graph()
    graph.graph.update(original.graph)
    for atom, (_, source_atom) in enumerate(members):
        graph.add_node(atom, **original.nodes.get(source_atom, {}))
    positions = target.get_positions()
    for left, right, _ in sorted(records):
        if left == right or graph.has_edge(left, right):
            continue
        data = dict(
            original.get_edge_data(members[left][1], members[right][1]) or {}
        )
        vector = positions[right] - positions[left]
        data.update(
            vector=vector,
            distance=float(np.linalg.norm(vector)),
            image_shift=np.zeros(3, dtype=int),
        )
        graph.add_edge(left, right, **data)
    target._graph = graph
