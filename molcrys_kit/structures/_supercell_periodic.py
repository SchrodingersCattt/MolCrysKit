"""Keep the contacts of periodic components, which leave their coordinates.

A chain, layer or framework reaches neighbouring cells through bonds that its
molecule's coordinates alone cannot express, and so does a finite molecule
stored in pieces. Supercells, replica assembly, CIF export and the ASE round
trip take those contacts from ``get_bond_records``. In a supercell each contact
is re-targeted to the copy it now lands in, and copies joined by a contact
become one molecule. Other molecules are copied one by one.
"""

from __future__ import annotations

import warnings
from typing import Any

import networkx as nx
import numpy as np

try:
    from ase import Atoms
except ImportError:  # phone / minimal install
    from ..compat.atoms import Atoms

from ..constants import DEFAULT_NEIGHBOR_CUTOFF
from ..constants.config import (
    CIF_LEGACY_COINCIDENCE_TOLERANCE_A,
    KEY_BOND_RECORDS_INFO,
    KEY_DISORDER_GROUP,
    PERIODIC_NEIGHBOR_TOLERANCE_A,
    RESTORED_CONTACT_MAX_CHANGE_A,
)
from ..utils.geometry import unwrap_positions_along_bonds
from ..utils.lattice_mic import (
    fractional_minimum_image,
    minimum_image_cartesian,
    minimum_image_shifts,
)
from .molecule import CrystalMolecule


def _record_offset(positions, left, right, vector, lattice, inverse, pbc):
    """Lattice images between ``vector`` and the separation of its two atoms.

    ``None`` when no translation on the periodic axes reconciles the two: the
    record then describes other coordinates.
    """
    remainder = np.asarray(vector, dtype=float) - (positions[right] - positions[left])
    images = np.where(pbc, np.rint(remainder @ inverse), 0).astype(int)
    if np.abs(remainder - images @ lattice).max() > PERIODIC_NEIGHBOR_TOLERANCE_A:
        return None
    return tuple(int(value) for value in images)


def _stored_contacts(crystal: Any) -> dict[int, list]:
    """Bond records of the molecules with a contact that leaves its atoms.

    A geometric bond joins the stored atoms. Only a bond record or a graph edge
    with an image shift can reach another periodic image, so the records of the
    crystal are asked for only when a molecule has either. Everything comes from
    ``get_bond_records``, whichever of the two holds the contact.
    """
    lattice = np.asarray(crystal.lattice, dtype=float)
    inverse = np.linalg.pinv(lattice)

    candidates = set()
    for index, (molecule, global_indices) in enumerate(
        zip(crystal.molecules, crystal._molecule_global_indices())
    ):
        graph = getattr(molecule, "_graph", None)
        if graph is not None and any(
            np.any(data.get("image_shift", 0)) for *_, data in graph.edges(data=True)
        ):
            candidates.add(index)
            continue
        local = {int(value): i for i, value in enumerate(global_indices)}
        for raw in molecule.info.get("bond_records", ()):
            try:
                left, right = local[int(raw["left"])], local[int(raw["right"])]
                offset = _record_offset(
                    molecule.positions,
                    left,
                    right,
                    raw["vector"],
                    lattice,
                    inverse,
                    True,
                )
            except (KeyError, TypeError, ValueError):
                continue
            if offset != (0, 0, 0):
                candidates.add(index)
                break
    if not candidates:
        return {}

    stored = {index: [] for index in sorted(candidates)}
    for record in crystal.get_bond_records():
        if record.molecule_index in stored:
            stored[record.molecule_index].append(record)
    return stored


def crossing_contacts(crystal: Any) -> dict[int, dict]:
    """Contact vectors of the atom pairs bonded to another periodic image.

    Maps a molecule index to ``{(left, right): vectors}`` with local indices,
    ``left <= right``, and all contact vectors of that pair. Pairs whose
    contacts only join the two stored atoms are left out, as are records of
    other coordinates.
    """
    lattice = np.asarray(crystal.lattice, dtype=float)
    inverse = np.linalg.pinv(lattice)
    crossing = {}
    for index, records in _stored_contacts(crystal).items():
        positions = crystal.molecules[index].get_positions()
        vectors, leaving = {}, set()
        for record in records:
            left, right = record.left_local_index, record.right_local_index
            vector = np.asarray(record.vector_A, dtype=float)
            if left > right:
                left, right, vector = right, left, -vector
            offset = _record_offset(
                positions, left, right, vector, lattice, inverse, True
            )
            if offset is None:
                continue
            vectors.setdefault((left, right), []).append(vector)
            if any(offset):
                leaving.add((left, right))
        if leaving:
            crossing[index] = {pair: vectors[pair] for pair in leaving}
    return crossing


def periodic_contacts(
    crystal: Any, *, include_direct: bool = False
) -> dict[int, list[tuple]]:
    """Return ``(left, right, offset, record)`` rows for molecules to rejoin.

    ``left`` and ``right`` are local atom indices and ``offset`` is the lattice
    translation from the stored position of ``right`` to the image it contacts.
    A molecule is listed when a contact leaves its stored atoms: that of every
    chain, layer and framework, and of a finite molecule stored in pieces.
    Surface operations also need direct contacts to rebuild the rotated graph.
    """
    lattice = np.asarray(crystal.lattice, dtype=float)
    inverse = np.linalg.pinv(lattice)
    pbc = np.asarray(crystal.pbc, dtype=bool)

    if include_direct:
        # A deliberately empty graph must survive without a new search.
        stored = {i: [] for i in range(len(crystal.molecules))}
        for record in crystal.get_bond_records():
            stored[record.molecule_index].append(record)
    else:
        stored = _stored_contacts(crystal)

    periodic = {}
    for index, records in stored.items():
        molecule = crystal.molecules[index]
        contacts = [
            (
                record.left_local_index,
                record.right_local_index,
                _record_offset(
                    molecule.positions,
                    record.left_local_index,
                    record.right_local_index,
                    record.vector_A,
                    lattice,
                    inverse,
                    pbc,
                ),
                record,
            )
            for record in records
        ]
        if any(shift is None for _, _, shift, _ in contacts):
            warnings.warn(
                f"Bond records of molecule {index} do not match its coordinates; "
                "its bonds are perceived from geometry.",
                UserWarning,
                stacklevel=3,
            )
            continue
        if include_direct or any(any(shift) for _, _, shift, _ in contacts):
            periodic[index] = contacts
    return periodic


def unwrap_contact_images(n_atoms: int, contacts: list[tuple]) -> np.ndarray:
    """Integer images to add to stored positions along a spanning forest.

    Use rows from :func:`periodic_contacts`. Prefer unshifted contacts so
    contiguous pieces stay together. In a finite component, all contacts now
    join the chosen atoms. In a periodic one, subtract the image difference
    from each contact offset to find its residual cycle translation.
    """
    forest = nx.Graph()
    groups = nx.utils.UnionFind()
    for left, right, shift, _ in sorted(contacts, key=lambda row: any(row[2])):
        if groups[left] == groups[right]:
            continue
        groups.union(left, right)
        vector = np.asarray(shift)
        forest.add_edge(left, right, vector=vector if left < right else -vector)
    images = np.zeros((n_atoms, 3), dtype=int)
    for component in nx.connected_components(forest):
        nodes = sorted(component)
        images[nodes], _ = unwrap_positions_along_bonds(forest, nodes, images)
    return images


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


def _store_contacts(target: Any, atom_indices: list, rows: list) -> None:
    """Write ``(left, right, shift, vector, role)`` rows as bond records.

    ``left`` and ``right`` are local to ``target``, whose crystal-wide atom
    indices are ``atom_indices``.
    """
    records = {}
    for left, right, shift, vector, role in rows:
        shift = np.asarray(shift, dtype=int)
        vector = np.asarray(vector, dtype=float)
        # Same orientation as CIF identification: the lower crystal-wide index
        # is on the left, and a self-image shift starts with a negative value.
        if atom_indices[left] > atom_indices[right]:
            left, right, shift, vector = right, left, -shift, -vector
        elif left == right and next((v for v in shift if v), 0) > 0:
            shift, vector = -shift, -vector
        key = (
            atom_indices[left],
            atom_indices[right],
            tuple(int(value) for value in shift),
        )
        records.setdefault(
            key,
            {
                "left": key[0],
                "right": key[1],
                "right_image_shift": list(key[2]),
                "vector": [float(value) for value in vector],
                "role": role,
            },
        )
    target.info["atom_indices"] = list(atom_indices)
    target.info["bond_records"] = [records[key] for key in sorted(records)]
    target.info["bond_pairs"] = sorted(
        {(first, second) for first, second, _ in records if first != second}
    )


def _contact_graph(graph_attributes: dict, nodes: list, edges: list) -> nx.Graph:
    """Represent one actual contact per distinct atom pair.

    Each edge gives local endpoints, the lattice offset from the stored atoms,
    the contact vector and other attributes. Prefer a direct contact where
    possible. The records retain every parallel and self-image contact.
    """
    graph = nx.Graph()
    graph.graph.update(graph_attributes)
    for atom, data in enumerate(nodes):
        graph.add_node(atom, **data)
    for left, right, offset, vector, data in edges:
        if left == right or (graph.has_edge(left, right) and any(offset)):
            continue
        offset = np.asarray(offset, dtype=int)
        vector = np.asarray(vector, dtype=float)
        if left > right:
            left, right, offset, vector = right, left, -offset, -vector
        graph.add_edge(
            left,
            right,
            **{
                **data,
                "vector": vector,
                "distance": float(np.linalg.norm(vector)),
                "image_shift": offset,
            },
        )
    return graph


def copy_for_replica(source: CrystalMolecule) -> CrystalMolecule:
    """Copy direct bond roles before a replica drops source atom numbering.

    Bonds spanning replicas get their own roles from the rejoined contacts.
    An unjoined pair must not change its classification just because a
    translation puts its length on the other side of a numerical threshold.
    """
    # Classify a lazy distance graph once, at the source coordinates.
    if len(source) > 1:
        source.get_graph()
    molecule = source.copy()
    records = molecule.info.get("bond_records")
    if records:
        indices = molecule.info.get("atom_indices", range(len(molecule)))
        local = {index: i for i, index in enumerate(indices)}
        for record in records:
            if record.get("role") is None:
                continue
            left = local.get(record["left"])
            right = local.get(record["right"])
            if molecule.graph.has_edge(left, right):
                molecule.graph[left][right]["role"] = record["role"]
    return molecule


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
    _store_contacts(
        target,
        list(range(offset, offset + len(target))),
        [
            # ``right_image_shift`` counts from the atoms' own lattice images.
            (
                left,
                right,
                cell_shift + images[right] - images[left],
                record.vector_A,
                record.role,
            )
            for left, right, cell_shift, record in bonds
        ],
    )
    # The geometry of ``target`` is not periodic, so its graph comes from the
    # contacts.
    original = source.graph
    target._graph = _contact_graph(
        original.graph,
        [original.nodes.get(atom, {}) for _, atom in members],
        [
            (
                left,
                right,
                cell_shift,
                record.vector_A,
                {
                    **(original.get_edge_data(members[left][1], members[right][1]) or {}),
                    "role": record.role,
                },
            )
            for left, right, cell_shift, record in bonds
        ],
    )


def _atoms_with_images(positions, symbols, lattice, pbc):
    """Return a lookup of the atoms of ``symbol`` found at a point of the cell."""
    from scipy.spatial import cKDTree  # optional in minimal installs

    inverse = np.linalg.inv(lattice)

    def wrapped(points):
        fractional = (points @ inverse) % 1.0
        fractional[fractional >= 1.0] = 0.0
        return fractional

    tree = cKDTree(wrapped(positions), boxsize=1.0)
    # Generous in fractional space; each hit is checked in angstrom below.
    radius = 2.0 * CIF_LEGACY_COINCIDENCE_TOLERANCE_A * np.linalg.norm(inverse)

    def find(point, symbol):
        hits = []
        for index in tree.query_ball_point(wrapped(point), radius):
            delta = (point - positions[index]) @ inverse
            delta = fractional_minimum_image(delta, lattice, pbc)
            if (
                symbols[index] == symbol
                and np.linalg.norm(delta @ lattice)
                <= CIF_LEGACY_COINCIDENCE_TOLERANCE_A
            ):
                hits.append(index)
        return hits

    return find


def _gather(copies: list, sources: list) -> CrystalMolecule:
    """One molecule from ``(copy, atom)`` pairs taken across several copies."""
    arrays = {}
    for key in {key for index, _ in sources for key in copies[index].arrays}:
        sample = next(
            copies[index].arrays[key]
            for index, _ in sources
            if key in copies[index].arrays
        )
        # ``concatenate`` keeps the longest string type among the copies.
        arrays[key] = np.concatenate(
            [
                copies[index].arrays[key][[atom]]
                if key in copies[index].arrays
                else np.zeros_like(sample[:1])
                for index, atom in sources
            ]
        )
    first = copies[sources[0][0]]
    atoms = Atoms(
        numbers=arrays.pop("numbers"),
        positions=arrays.pop("positions"),
        cell=first.cell,
        pbc=first.pbc,
    )
    atoms.arrays.update(arrays)
    molecule = CrystalMolecule(atoms, check_pbc=False)
    # Keep the molecule information that all the copies agree on.
    others = [copies[index].info for index in dict.fromkeys(i for i, _ in sources)]
    molecule.info.update(
        {
            key: value
            for key, value in first.info.items()
            if all(key in info and repr(info[key]) == repr(value) for info in others)
        }
    )
    return molecule


def _align_periodic_images(
    copies: list, periodic: dict, unit_lattice: np.ndarray, pbc: np.ndarray
) -> None:
    """Store each site at one lattice image in every periodic copy.

    Replicas may unwrap a component differently, which would put two atoms on
    one site and leave another empty. A finite molecule cannot be re-imaged
    atom by atom, so its sites take precedence.
    """
    inverse = np.linalg.inv(unit_lattice)
    # An atom within the site tolerance of a face belongs to the upper cell.
    margin = CIF_LEGACY_COINCIDENCE_TOLERANCE_A / np.linalg.norm(unit_lattice, axis=1)
    order = sorted(range(len(copies)), key=lambda index: index in periodic)
    positions, images, symbols, owners = [], [], [], []
    for index in order:
        copy = copies[index]
        fractional = copy.get_positions() @ inverse - np.asarray(
            copy.info["unit_cell_translation"], dtype=float
        )
        image = np.where(pbc, np.floor(fractional + margin), 0.0)
        positions.extend((fractional - image) @ unit_lattice)
        images.extend(image)
        symbols.extend(copy.get_chemical_symbols())
        owners.extend((index, atom) for atom in range(len(copy)))

    find = _atoms_with_images(np.array(positions), symbols, unit_lattice, pbc)
    for point, image, symbol, (index, atom) in zip(positions, images, symbols, owners):
        if index not in periodic:
            continue
        shift = images[min(find(point, symbol))] - image
        if np.any(shift):
            copies[index].positions[atom] += shift @ unit_lattice


def assemble_contacts(
    copies: list,
    contacts: dict,
    unit_lattice: np.ndarray,
    lattice: np.ndarray,
    pbc: Any,
) -> tuple[list, int]:
    """Join the periodic copies of an assembled supercell.

    ``copies`` are the translated molecules in output order, and ``contacts``
    maps the position of each periodic copy to its :func:`periodic_contacts`
    rows. Copies may come from different replicas, so a contact that leaves a
    cell is checked against the atoms placed there: it is kept when the atom it
    reaches records it too, or when the replica there lacks the atom it came
    from and so cannot say otherwise. A pair that no replica holds, because
    both atoms differ, is left out.

    Returns the molecules and the number of contacts left out. Atoms keep their
    crystal-wide indices, listed in ``info['atom_indices']``.
    """
    pbc = np.asarray(pbc, dtype=bool)
    _align_periodic_images(copies, contacts, unit_lattice, pbc)
    unit_inverse = np.linalg.inv(unit_lattice)
    starts = np.cumsum([0] + [len(copy) for copy in copies])
    owners = [(index, atom) for index, c in enumerate(copies) for atom in range(len(c))]
    positions = np.concatenate([copy.get_positions() for copy in copies])
    symbols = [symbol for copy in copies for symbol in copy.get_chemical_symbols()]

    bonds = []  # (left, right, vector, role)
    claims = []  # (atom, partner symbol, vector, cells crossed, role)
    for index, rows in contacts.items():
        for left, right, _, record in rows:
            left, right = int(starts[index]) + left, int(starts[index]) + right
            vector = np.asarray(record.vector_A, dtype=float)
            offset = np.rint(
                (vector - (positions[right] - positions[left])) @ unit_inverse
            )
            if not np.any(offset):
                bonds.append((left, right, vector, record.role))
                continue
            claims.append((left, symbols[right], vector, offset, record.role))
            claims.append((right, symbols[left], -vector, -offset, record.role))

    find = _atoms_with_images(positions, symbols, lattice, pbc)
    reached = []
    claimed = {}
    for atom, symbol, vector, offset, role in claims:
        hits = find(positions[atom] + vector, symbol)
        # Does the replica in the cell reached also have this atom's site?
        witnessed = bool(
            find(positions[atom] + offset @ unit_lattice, symbols[atom])
        )
        reached.append((atom, hits, witnessed, vector, role))
        if len(hits) == 1:
            claimed.setdefault((atom, hits[0]), []).append(vector)

    left_out = 0
    for atom, hits, witnessed, vector, role in reached:
        if not hits and witnessed:
            continue  # That replica holds this site and bonds it its own way.
        if len(hits) == 1 and (
            not witnessed
            or any(
                np.linalg.norm(vector + back) <= CIF_LEGACY_COINCIDENCE_TOLERANCE_A
                for back in claimed.get((hits[0], atom), ())
            )
        ):
            bonds.append((atom, hits[0], vector, role))
        else:
            left_out += 1

    graph = nx.Graph()
    graph.add_nodes_from(
        atom for index in contacts for atom in range(starts[index], starts[index + 1])
    )
    graph.add_edges_from((left, right) for left, right, _, _ in bonds)
    components = sorted(sorted(group) for group in nx.connected_components(graph))
    component_of = {atom: i for i, group in enumerate(components) for atom in group}
    component_bonds = [[] for _ in components]
    for bond in bonds:
        component_bonds[component_of[bond[0]]].append(bond)

    inverse = np.linalg.inv(lattice)
    molecules = []  # (first atom index, molecule)
    for index, copy in enumerate(copies):
        if index not in contacts:
            copy.info["atom_indices"] = list(range(starts[index], starts[index + 1]))
            molecules.append((starts[index], copy))
    for members, rows in zip(components, component_bonds):
        index = owners[members[0]][0]
        whole = list(range(starts[index], starts[index + 1]))
        sources = [owners[atom] for atom in members]
        target = copies[index] if members == whole else _gather(copies, sources)
        local = {atom: i for i, atom in enumerate(members)}
        stored = []
        for left, right, vector, role in rows:
            shift = (positions[left] + vector - positions[right]) @ inverse
            stored.append(
                (
                    local[left],
                    local[right],
                    np.where(pbc, np.rint(shift), 0).astype(int),
                    vector,
                    role,
                )
            )
        _store_contacts(target, [int(atom) for atom in members], stored)

        def edge_data(left, right):
            (first, a), (second, b) = sources[left], sources[right]
            # A contact between two copies is the edge of one source molecule.
            return copies[first].graph.get_edge_data(a, b) or (
                copies[second].graph.get_edge_data(a, b) or {}
            )

        edges = [
            (left, right, shift, vector, {**edge_data(left, right), "role": role})
            for left, right, shift, vector, role in stored
        ]
        nodes = [copies[i].graph.nodes.get(atom, {}) for i, atom in sources]
        attributes = copies[index].graph.graph
        target._graph = _contact_graph(attributes, nodes, edges)
        molecules.append((members[0], target))
    return [molecule for _, molecule in sorted(molecules, key=lambda m: m[0])], left_out


def needs_contact_records(crystal: Any) -> bool:
    """Can a fresh ASE distance search lose the identity of a contact?

    In particular, a stored metal contact can keep its role across an edit
    that takes its distance through the covalent cutoff. Only inspect cached
    graphs here so exporting an ordinary molecule stays lazy.
    """
    from .connectivity import classify_bond_role
    from .records import BOND_ROLES

    for molecule, indices in zip(crystal.molecules, crystal._molecule_global_indices()):
        if has_disorder(molecule):
            return True
        local = {index: i for i, index in enumerate(indices)}
        roles = {}
        for raw in molecule.info.get("bond_records", ()):
            try:
                left = local[int(raw["left"])]
                right = local[int(raw["right"])]
            except (KeyError, TypeError, ValueError):
                continue
            pair = (min(left, right), max(left, right))
            if left == right or pair in roles:
                return True
            roles[pair] = raw.get("role")
        if molecule._graph is not None:
            for left, right, data in molecule._graph.edges(data=True):
                pair = (min(left, right), max(left, right))
                roles.setdefault(pair, data.get("role"))
        if not roles:
            continue
        symbols = molecule.get_chemical_symbols()
        for (left, right), role in roles.items():
            if not isinstance(role, str) or role not in BOND_ROLES:
                continue
            distance = np.linalg.norm(molecule.positions[right] - molecule.positions[left])
            if role != classify_bond_role(symbols[left], symbols[right], distance):
                return True
    return bool(crossing_contacts(crystal))


def has_disorder(molecule: Any) -> bool:
    """Whether any atom belongs to a disorder group."""
    groups = molecule.arrays.get(KEY_DISORDER_GROUP)
    return groups is not None and bool(np.any(np.asarray(groups) != 0))


def contact_images(
    previous: np.ndarray,
    separation: np.ndarray,
    lattice: np.ndarray,
    inverse: np.ndarray,
    pbc: np.ndarray,
    short_bonds: bool,
) -> np.ndarray | None:
    """Lattice images that join two moved atoms of a known contact, or ``None``.

    ``previous`` is the contact vector before the atoms moved and ``separation``
    their stored separation now. The image nearest ``previous`` is taken while
    the vector has changed by less than :data:`RESTORED_CONTACT_MAX_CHANGE_A`
    and by less than half the closest spacing of a periodic lattice plane, so no
    other image fits. With ``short_bonds``, a contact that was shorter than that
    half spacing may have changed further, to the one image of the pair that is
    still that short. It must also have kept its length, as a molecule that
    turned does, or be the image nearest ``previous``. An atom has no such
    image of itself, so a self contact only follows the first way.
    """
    with np.errstate(divide="ignore"):
        spacings = 1.0 / np.linalg.norm(inverse, axis=0)
    half = min([np.inf, *(0.5 * spacings[pbc])])

    def images(vector):
        # Integer image of ``separation`` nearest to ``vector``.
        return minimum_image_shifts(
            separation - np.asarray(vector, dtype=float), lattice, pbc
        )

    offset = images(previous)
    change = np.linalg.norm(separation + offset @ lattice - previous)
    if change < min(RESTORED_CONTACT_MAX_CHANGE_A, half):
        return offset
    if short_bonds and np.linalg.norm(previous) < half:
        nearest = (
            minimum_image_cartesian(separation, lattice, pbc)
            if pbc.any()
            else separation
        )
        length = np.linalg.norm(nearest)
        if 0 < length < half:
            chosen = images(nearest)
            stretch = abs(length - np.linalg.norm(previous))
            if stretch < RESTORED_CONTACT_MAX_CHANGE_A or np.array_equal(chosen, offset):
                return chosen
    return None


def _follow_atoms(positions, pairs, records, lattice, inverse, pbc, short_bonds):
    """Records and offsets of atoms moved since serialisation, or ``None``.

    A contact keeps its two atoms; :func:`contact_images` finds the image that
    now joins them, and every contact must have one.
    """
    moved, offsets = [], []
    for (left, right), record in zip(pairs, records):
        separation = positions[right] - positions[left]
        offset = contact_images(
            np.asarray(record["vector"], dtype=float),
            separation,
            lattice,
            inverse,
            pbc,
            short_bonds,
        )
        if offset is None:
            return None
        vector = separation + offset @ lattice
        moved.append({**record, "vector": [float(value) for value in vector]})
        offsets.append(tuple(int(value) for value in offset))
    return moved, offsets


def _atoms_requiring_bond_search(atoms, molecule_index, perceived, bond_scale):
    """Leave ordinary, contiguous molecules on their lazy geometric graph."""
    selected = np.flatnonzero(np.isin(molecule_index, perceived))
    if not selected.size or bond_scale != 1.0:
        # The lazy graph always uses the default scale, even for direct bonds.
        return selected

    from .bond import _maximum_threshold

    cutoff = _maximum_threshold(atoms.arrays["numbers"][selected])
    if cutoff > DEFAULT_NEIGHBOR_CUTOFF:
        # The lazy graph's search radius can miss even direct contacts here.
        return selected

    # A crossing bond requires a fractional extent of at least one lattice
    # plane spacing less the longest bond allowed for these elements.
    pbc = np.asarray(atoms.pbc, dtype=bool)
    inverse = np.linalg.pinv(np.asarray(atoms.cell, dtype=float))
    _, group = np.unique(molecule_index[selected], return_inverse=True)
    fractional = atoms.positions[selected] @ inverse
    lower = np.full((group.max() + 1, 3), np.inf)
    upper = -lower
    np.minimum.at(lower, group, fractional)
    np.maximum.at(upper, group, fractional)
    reach = (cutoff + PERIODIC_NEIGHBOR_TOLERANCE_A) * np.linalg.norm(inverse, axis=0)
    search = np.any((upper - lower + reach >= 1.0)[:, pbc], axis=1)
    disorder = atoms.arrays.get(KEY_DISORDER_GROUP)
    if disorder is not None:
        # Only the full search excludes mutually exclusive alternatives.
        np.logical_or.at(search, group, disorder[selected] != 0)
    return selected[search[group]]


def _piece_images(joined, crossing):
    """Assign one lattice image per directly bonded piece of a molecule."""
    # Atoms bonded to each other directly form a piece. Placing the pieces next
    # to each other along the contacts gives each a lattice image; a contact
    # that agrees with those images is a bond of the whole molecule.
    pieces = sorted(sorted(piece) for piece in nx.connected_components(joined))
    piece_of = np.empty(len(joined), dtype=int)
    for number, piece in enumerate(pieces):
        piece_of[piece] = number
    links = nx.Graph()
    links.add_nodes_from(range(len(pieces)))
    for left, right, shift, _, _ in crossing:
        first, second = int(piece_of[left]), int(piece_of[right])
        if first != second:
            links.add_edge(first, second, image={second: shift, first: -shift})
    images = np.zeros((len(pieces), 3), dtype=int)
    for component in nx.connected_components(links):
        for source, target in nx.bfs_edges(links, min(component)):
            images[target] = images[source] + links[source][target]["image"][target]

    return images[piece_of]


def link_split_molecules(
    atoms: Any,
    molecule_index: np.ndarray,
    molecules: list,
    perceived: list,
    bond_scale: float,
) -> None:
    """Keep bonds across a cell face in molecules bonded by distance.

    Use one neighbour search for direct and crossing contacts. A crossing
    contact that joins the pieces into a finite molecule becomes a graph edge
    with an image shift, leaving the given coordinates alone. Warn when a
    contact would close a period and cannot be kept this way.
    """
    selected = _atoms_requiring_bond_search(
        atoms, molecule_index, perceived, bond_scale
    )
    if not selected.size:
        return

    from ..io.cif import _build_molecule_graph  # io imports this package

    graph = _build_molecule_graph(atoms[selected], bond_scale=bond_scale)
    joined = nx.Graph(_molcrys_geometry_inferred=True)
    joined.add_nodes_from(graph.nodes(data=True))

    def add_contact(left, right, shift, vector, role):
        joined.add_edge(
            left,
            right,
            vector=vector,
            distance=float(np.linalg.norm(vector)),
            image_shift=shift,
            role=role,
        )

    crossing = []
    for contact in graph.graph["bond_records"]:
        left, right = contact["left"], contact["right"]
        if molecule_index[selected[left]] != molecule_index[selected[right]]:
            continue
        shift = np.asarray(contact["right_image_shift"], dtype=int)
        vector = np.asarray(contact["vector"], dtype=float)
        if shift.any():
            crossing.append((left, right, shift, vector, contact["role"]))
        else:
            add_contact(left, right, shift, vector, contact["role"])

    if crossing:
        images = _piece_images(joined, crossing)
        omitted = 0
        for left, right, shift, vector, role in crossing:
            if not np.array_equal(images[right] - images[left], shift):
                omitted += 1
                continue
            add_contact(left, right, shift, vector, role)
        if omitted:
            noun = "contact" if omitted == 1 else "contacts"
            warnings.warn(
                f"Omitted {omitted} periodic {noun} that would close a period "
                "in a molecule inferred from distances. Keep the bond records "
                "from to_ase() to preserve periodic topology.",
                UserWarning,
                stacklevel=3,
            )

    # Both the selected atoms and each molecule's local atoms follow ASE order.
    for index in np.unique(molecule_index[selected]):
        molecule = molecules[int(index)]
        members = np.searchsorted(selected, molecule.info["atom_indices"])
        molecule._graph = nx.convert_node_labels_to_integers(
            joined.subgraph(members), ordering="sorted"
        )


def restore_contacts(
    molecule: Any, records: list, lattice: Any, pbc: Any, annotated: bool = False
) -> str:
    """Attach serialised bond records to a molecule rebuilt from ASE atoms.

    The records are the molecule's topology: its graph is built from them, not
    from distances. Returns ``"kept"`` when they still describe the coordinates
    and ``"followed"`` when atoms moved and contacts that geometry cannot find
    again (periodic ones, or those of a disordered molecule) were moved with
    them. Otherwise returns ``"geometry"`` and leaves the molecule on its
    geometric bonds.

    An ``annotated`` molecule keeps its records whenever they can follow, by the
    rule that counts the images of its chemical bonds.

    Raises ``ValueError`` when self or parallel contacts cannot be followed.
    """
    local = {int(value): i for i, value in enumerate(molecule.info["atom_indices"])}
    pairs = [(local[record["left"]], local[record["right"]]) for record in records]
    lattice = np.asarray(lattice, dtype=float)
    inverse = np.linalg.pinv(lattice)
    pbc = np.asarray(pbc, dtype=bool)
    positions = molecule.get_positions()
    offsets = [
        _record_offset(
            positions, left, right, record["vector"], lattice, inverse, pbc
        )
        for (left, right), record in zip(pairs, records)
    ]
    status = "kept"
    if any(offset is None for offset in offsets):
        # Self and parallel contacts cannot be perceived from geometry again.
        distinct = all(left != right for left, right in pairs) and len(
            {frozenset(pair) for pair in pairs}
        ) == len(pairs)
        followed = _follow_atoms(
            positions, pairs, records, lattice, inverse, pbc, annotated
        )
        beyond_geometry = followed is not None and (
            not distinct
            or has_disorder(molecule)
            or any(any(offset) for offset in followed[1])
        )
        if beyond_geometry or (annotated and followed is not None):
            records, offsets = followed
            status = "followed" if beyond_geometry else "kept"
        elif distinct:
            return "geometry"
        else:
            raise ValueError(
                "Stored bond records no longer match the coordinates, and their "
                "self or parallel periodic contacts cannot be perceived from "
                "geometry. Keep the atoms closer to the serialised structure, or "
                f"delete atoms.info[{KEY_BOND_RECORDS_INFO!r}] to give those "
                "contacts up."
            )

    molecule.info["bond_records"] = records
    molecule.info["bond_pairs"] = sorted(
        {
            (record["left"], record["right"])
            for record in records
            if record["left"] != record["right"]
        }
    )
    original = molecule.graph
    attributes = dict(original.graph)
    attributes.pop("_molcrys_geometry_inferred", None)
    molecule._graph = _contact_graph(
        attributes,
        [original.nodes[atom] for atom in range(len(molecule))],
        [
            (
                left,
                right,
                offset,
                record["vector"],
                {
                    **(original.get_edge_data(left, right) or {}),
                    **({"role": record["role"]} if "role" in record else {}),
                },
            )
            for (left, right), offset, record in zip(pairs, offsets, records)
        ],
    )
    return status
