"""
Molecule representation for molecular crystals.

This module defines the CrystalMolecule class which represents a rigid body of atoms.
"""

import copy
from dataclasses import replace

import numpy as np
from typing import TYPE_CHECKING, Callable, Tuple
import networkx as nx

try:
    from ase import Atoms
    from ase.neighborlist import neighbor_list
except ImportError:  # phone / minimal install
    from ..compat.atoms import Atoms, neighbor_list

from ..constants import (
    get_atomic_radius,
    has_atomic_radius,
    is_metal_element,
    DEFAULT_NEIGHBOR_CUTOFF,
)
from ..constants.config import KEY_ATOM_ID, KEY_FRAC_X, KEY_FRAC_Y, KEY_FRAC_Z

if TYPE_CHECKING:
    from ..chemistry import FiniteChemicalEntity


def _strip_stale_frac_arrays(atoms_obj) -> None:
    """Remove stored CIF fractional-coordinate arrays from *atoms_obj*.

    Operations that modify Cartesian positions or the lattice render the
    CIF-origin ``frac_x``/``frac_y``/``frac_z`` arrays stale.  Calling this
    helper after such operations prevents downstream code (e.g.
    ``DisorderInfo.from_crystal()``) from silently using invalid fractional
    coordinates.

    This is an internal helper — not part of the public API.

    Parameters
    ----------
    atoms_obj : ase.Atoms or CrystalMolecule
        The atoms object whose stale fractional-coordinate arrays should be
        removed.  If the arrays do not exist, this is a no-op.
    """
    for key in (KEY_FRAC_X, KEY_FRAC_Y, KEY_FRAC_Z):
        if key in atoms_obj.arrays:
            del atoms_obj.arrays[key]


def _bond_frame(molecule: "CrystalMolecule") -> tuple[np.ndarray, np.ndarray]:
    """Select the same lattice and periodic axes as the public bond records.

    A molecule constructed from bare ASE atoms may lack its own cell.
    Standalone fragments use the cell and PBC they carry themselves.
    """
    crystal = molecule.crystal
    if crystal is None:
        cell, periodic = molecule.get_cell(), molecule.get_pbc()
    else:
        cell, periodic = crystal.lattice, crystal.pbc
    return np.asarray(cell, dtype=float), np.asarray(periodic, dtype=bool)


def _embedded_image_shifts(molecule: "CrystalMolecule") -> np.ndarray:
    """Return per-atom lattice images used to rebase legacy bond vectors.

    Use the same convention as get_site_records before an edit discards the
    CIF fractional coordinates. Only periodic axes contribute images, even in
    a slab whose open cell vector is zero.
    """
    cell, periodic = _bond_frame(molecule)
    stored = molecule.arrays.get("image_shift")
    if stored is not None and np.asarray(stored).shape == (len(molecule), 3):
        images = np.asarray(stored, dtype=int).copy()
    else:
        fractional = molecule.get_positions() @ np.linalg.pinv(cell)
        keys = (KEY_FRAC_X, KEY_FRAC_Y, KEY_FRAC_Z)
        if all(key in molecule.arrays for key in keys):
            source = np.asarray([molecule.arrays[key] for key in keys], dtype=float).T
            images = np.rint(fractional - source)
        else:
            images = np.floor(fractional + 1e-10)
        images = np.where(periodic, images, 0).astype(int)

    if molecule.info.get("bond_records"):
        from .crystal import _images_matching_records

        indices = molecule.info.get("atom_indices", range(len(molecule)))
        return _images_matching_records(molecule, indices, images, cell, periodic)
    return images


def _refresh_contiguous_bond_geometry(
    molecule: "CrystalMolecule",
    image_shifts: np.ndarray | None = None,
) -> None:
    """Refresh canonical edge geometry for contiguous molecular coordinates.

    A freshly unwrapped molecule has zero graph edge shifts. When an edit
    supplies the original ``image_shifts``, carry each graph edge's offset
    from the stored positions, including bonds split by ASE wrapping. Explicit
    ``info['bond_records']`` keep the endpoint indices and per-contact image
    shifts stored by their producer. CIF identification stores crystal-global
    endpoints, and ``MolecularCrystal.get_bond_records`` accepts a legacy
    record only when those endpoints belong to the molecule's global index
    map. Rewriting them as molecule-local indices drops the record, including
    signed and parallel periodic contacts that a simple graph cannot rebuild.

    Legacy records are refreshed even when the graph cache is empty. Pass
    ``image_shifts`` captured before a coordinate edit so a motion that crosses
    a cell face does not rebase those contacts onto a different lattice image.
    When it is omitted, stored images or the floors of the current coordinates
    are used. A missing record list is filled from the cached graph when
    the molecule has an atom index map or stands alone.
    """
    positions = np.asarray(molecule.get_positions(), dtype=float)
    legacy_records = molecule.info.get("bond_records")
    cell, _ = _bond_frame(molecule)
    if image_shifts is not None:
        image_shifts = np.asarray(image_shifts, dtype=int)
        if image_shifts.shape != (len(molecule), 3):
            raise ValueError("image_shifts must have shape (n_atoms, 3)")

    if molecule._graph is not None:
        symbols = molecule.get_chemical_symbols()
        from .connectivity import resolve_bond_role

        # New records name atoms the way ``get_bond_records`` looks them up.
        names = molecule.info.get("atom_indices")
        if names is None or len(names) != len(molecule):
            names = range(len(molecule))
        records = []
        for atom_i, atom_j, edge_data in molecule._graph.edges(data=True):
            left, right = sorted((int(atom_i), int(atom_j)))
            image_shift = np.zeros(3, dtype=int)
            record_shift = image_shift
            if image_shifts is not None:
                image_shift = np.asarray(
                    edge_data.get("image_shift", image_shift), dtype=int
                )
                record_shift = image_shift + image_shifts[right] - image_shifts[left]
            vector = positions[right] - positions[left] + image_shift @ cell
            edge_data["vector"] = vector.copy()
            distance = float(np.linalg.norm(vector))
            edge_data["distance"] = distance
            edge_data["image_shift"] = image_shift
            records.append(
                {
                    "left": int(names[left]),
                    "right": int(names[right]),
                    "right_image_shift": record_shift.tolist(),
                    "vector": [float(value) for value in vector],
                    "role": resolve_bond_role(
                        edge_data.get("role"), symbols[left], symbols[right], distance
                    ),
                }
            )
        if not legacy_records:
            if molecule.crystal is not None and molecule.info.get("atom_indices") is None:
                # Only the owning crystal knows the flat ordering of a replica.
                # Its public records already read the refreshed graph directly.
                return
            if records:
                # A standalone fragment may be inserted after other atoms.
                # Record its current numbering so the crystal can rebase it.
                molecule.info["atom_indices"] = list(names)
            molecule.info["bond_records"] = sorted(
                records,
                key=lambda record: (record["left"], record["right"]),
            )
            return

    if not legacy_records:
        return

    # ``graph`` is a simple graph and cannot carry parallel periodic contacts
    # or self-image edges.  Preserve the complete legacy payload and refresh
    # each vector against its own stored image shift instead of rebuilding the
    # payload from graph edges (which would silently drop those records).
    shifts_by_atom = (
        _embedded_image_shifts(molecule) if image_shifts is None else image_shifts
    )

    global_indices = molecule.info.get("atom_indices")
    if global_indices is None:
        global_indices = list(range(len(molecule)))
    global_to_local = {
        int(global_index): local_index
        for local_index, global_index in enumerate(np.asarray(global_indices).tolist())
    }

    refreshed = []
    for raw in legacy_records:
        try:
            left = int(raw["left"])
            right = int(raw["right"])
            record_shift = np.asarray(raw["right_image_shift"], dtype=int)
            if record_shift.shape != (3,):
                continue
            left_local = global_to_local[left]
            right_local = global_to_local[right]
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if not (0 <= left_local < len(molecule) and 0 <= right_local < len(molecule)):
            continue
        vector = positions[right_local] - positions[left_local]
        current_shift = shifts_by_atom[right_local] - shifts_by_atom[left_local]
        vector = vector + (record_shift - current_shift) @ cell
        refreshed_record = dict(raw)
        # Keep the producer's endpoint indices. CIF records are crystal-global;
        # ``MolecularCrystal.get_bond_records`` rejects endpoints that are not
        # in ``atom_indices``.
        refreshed_record["right_image_shift"] = [int(value) for value in record_shift]
        refreshed_record["vector"] = [float(value) for value in vector]
        refreshed.append(refreshed_record)
    molecule.info["bond_records"] = refreshed


def _entity_moved_with_atoms(
    entity,
    moves: dict,
    old_cell: np.ndarray,
    new_cell: np.ndarray | None,
):
    """``entity`` with its embedded coordinates moved along with its atoms.

    ``moves`` maps an atom ID to its old and new stored position. An embedded
    coordinate may sit at a lattice translate of the stored one; it keeps that
    translate, counted in ``new_cell`` when the lattice changes, so the bond
    image shifts stay valid. An embedding that cannot be matched is dropped
    instead of being left stale. The entity itself is never mutated.
    """
    components = getattr(entity, "components", None)
    if components is not None:
        return replace(
            entity,
            components=tuple(
                (_entity_moved_with_atoms(part, moves, old_cell, new_cell), count)
                for part, count in components
            ),
        )
    repeat_units = getattr(entity, "repeat_units", None)
    if repeat_units is not None:
        return replace(
            entity,
            repeat_units=tuple(
                _entity_moved_with_atoms(part, moves, old_cell, new_cell)
                for part in repeat_units
            ),
        )
    embedding = getattr(entity, "embedding", None)
    if embedding is None:
        return entity
    if embedding.coordinate_system != "cartesian" or any(
        atom_id not in moves for atom_id, _ in embedding.coordinates_A
    ):
        return replace(entity, embedding=None)

    cell = np.asarray(
        old_cell if embedding.cell_A is None else embedding.cell_A, dtype=float
    )
    target = None if new_cell is None else np.asarray(new_cell, dtype=float)
    relattice = target is not None and abs(float(np.linalg.det(cell))) > 1e-12
    coordinates = []
    for atom_id, point in embedding.coordinates_A:
        old, new = moves[atom_id]
        moved = np.asarray(point, dtype=float) + (new - old)
        if relattice:
            images = np.rint(np.linalg.solve(cell.T, np.asarray(point) - old))
            moved = moved + images @ (target - cell)
        coordinates.append((atom_id, tuple(float(value) for value in moved)))

    changes = {"coordinates_A": tuple(coordinates)}
    if target is not None:
        changes["cell_A"] = (
            tuple(tuple(float(value) for value in row) for row in target)
            if abs(float(np.linalg.det(target))) > 1e-12
            else None
        )
    return replace(entity, embedding=replace(embedding, **changes))


def _set_positions_carrying_bonds(
    molecule: "CrystalMolecule",
    positions: np.ndarray,
    new_cell: np.ndarray | None = None,
) -> Callable:
    """Move a molecule's atoms and carry its cached bond geometry with them.

    A contact vector is the separation of its endpoints in this molecule plus a
    lattice translation. The separation follows the new positions and the
    translation is kept, so a contact stays on its periodic image whichever
    coordinates its ``right_image_shift`` was counted from. Topology, shifts,
    and roles are not touched. CIF ``frac_*`` arrays are dropped. The
    embedding of ``molecule.chemical_entity`` moves with the atoms, as a new
    entity object. The same motion is returned as a function of an entity, for
    the other copies a crystal holds.

    Pass ``new_cell`` when the coordinates move into a different lattice: the
    translation then keeps its integer coefficients. ``molecule.cell`` must
    still be the lattice the cached vectors belong to.
    """
    old_positions = molecule.get_positions()
    old_cell = np.asarray(molecule.get_cell(), dtype=float)
    molecule.set_positions(np.asarray(positions, dtype=float))
    _strip_stale_frac_arrays(molecule)
    new_positions = molecule.get_positions()

    # Atom IDs that are missing or repeated cannot match an embedding.
    ids = [str(value) for value in molecule.arrays.get(KEY_ATOM_ID, ())]
    moves = (
        dict(zip(ids, zip(old_positions, new_positions)))
        if len(set(ids)) == len(ids)
        else {}
    )

    def moved_entity(entity):
        return _entity_moved_with_atoms(entity, moves, old_cell, new_cell)

    entity = getattr(molecule, "chemical_entity", None)
    if entity is not None:
        molecule.chemical_entity = moved_entity(entity)

    def carried(vector, left: int, right: int) -> np.ndarray:
        translation = np.asarray(vector, dtype=float) - (
            old_positions[right] - old_positions[left]
        )
        if new_cell is not None and abs(float(np.linalg.det(old_cell))) > 1e-12:
            images = np.rint(np.linalg.solve(old_cell.T, translation))
            translation = images @ np.asarray(new_cell, dtype=float)
        return new_positions[right] - new_positions[left] + translation

    graph = getattr(molecule, "_graph", None)
    if graph is not None:
        for first, second, edge_data in graph.edges(data=True):
            left, right = sorted((int(first), int(second)))
            if "vector" in edge_data:
                vector = carried(edge_data["vector"], left, right)
                edge_data["vector"] = vector
            else:
                vector = new_positions[right] - new_positions[left]
                if "image_shift" in edge_data:
                    # Bare ASE molecules need not carry their parent's cell.
                    cell = new_cell
                    if cell is None:
                        cell = getattr(molecule.crystal, "lattice", old_cell)
                    vector = vector + np.asarray(edge_data["image_shift"]) @ cell
                    edge_data["vector"] = vector
            edge_data["distance"] = float(np.linalg.norm(vector))

    records = molecule.info.get("bond_records")
    if not records:
        return moved_entity
    global_indices = molecule.info.get("atom_indices")
    if global_indices is None:
        global_indices = range(len(molecule))
    global_to_local = {int(index): local for local, index in enumerate(global_indices)}

    # Build new records: the payload may be shared with the molecule this one
    # was copied from.
    carried_records = []
    for raw in records:
        record = dict(raw)
        try:
            left = global_to_local[int(raw["left"])]
            right = global_to_local[int(raw["right"])]
            record["vector"] = [
                float(value) for value in carried(raw["vector"], left, right)
            ]
        except (KeyError, TypeError, ValueError):
            pass  # ``get_bond_records`` cannot map these records either.
        carried_records.append(record)
    molecule.info["bond_records"] = carried_records
    return moved_entity


def _move_contiguous_atoms(
    molecule: "CrystalMolecule",
    positions: np.ndarray,
) -> None:
    """:func:`_set_positions_carrying_bonds` for an edited contiguous molecule.

    A graph-only contact can reach a different image of a stored atom.
    Keep that graph after carrying its vectors instead of making it contiguous.
    """
    images = None
    if molecule._graph is not None and not molecule.info.get("bond_records"):
        images = _embedded_image_shifts(molecule)
    _set_positions_carrying_bonds(molecule, positions)
    if images is not None:
        _refresh_contiguous_bond_geometry(molecule, image_shifts=images)


def _rotate_bond_vectors(molecule: "CrystalMolecule", matrix: np.ndarray) -> None:
    """Rotate the cached bond vectors (``vector @ matrix``) with the molecule.

    Use this when the lattice rotates with the coordinates, so every contact
    stays on its periodic image.
    """
    graph = getattr(molecule, "_graph", None)
    if graph is not None:
        for _, _, edge_data in graph.edges(data=True):
            if "vector" in edge_data:
                edge_data["vector"] = np.asarray(edge_data["vector"]) @ matrix
    records = molecule.info.get("bond_records")
    if records:
        molecule.info["bond_records"] = [
            {**record, "vector": (np.asarray(record["vector"]) @ matrix).tolist()}
            if "vector" in record
            else dict(record)
            for record in records
        ]


class CrystalMolecule(Atoms):
    """
    A molecule represented as an ASE Atoms object with additional functionality.

    This class inherits from ASE Atoms and adds molecular-specific properties
    and methods including graph representation of internal connectivity.

    Attributes
    ----------
    graph : networkx.Graph
        Graph representation of the molecule's internal connectivity.
    crystal : object, optional
        Reference to the parent crystal structure, used for coordinate conversions.
    """

    def copy(self) -> "CrystalMolecule":
        """
        Create a copy of the CrystalMolecule preserving all metadata arrays.

        Returns
        -------
        CrystalMolecule
            A copy of the molecule with the same properties and metadata.
        """
        # Create a copy of the base Atoms object
        atoms_copy = super().copy()

        # Create a new CrystalMolecule from the copied atoms. ASE shares the
        # info dict on copy; bond-record refreshes replace that payload, so
        # the copy must own an independent metadata dictionary.
        new_mol = CrystalMolecule(atoms_copy, crystal=self.crystal, check_pbc=False)
        new_mol.info = copy.deepcopy(self.info)

        # Copy over any additional attributes that might exist in the original
        if hasattr(self, "_graph") and self._graph is not None:
            # Copy the graph if it exists
            new_mol._graph = copy.deepcopy(self._graph)

        # Propagate cached topo signature if available
        if getattr(self, "_topo_signature", None) is not None:
            new_mol._topo_signature = self._topo_signature

        # Chemical entities are immutable snapshots, so sharing the reference
        # is safe and preserves stable atom identities across geometry copies.
        new_mol.chemical_entity = self.chemical_entity

        return new_mol

    def to_ase(self) -> Atoms:
        """
        Convert the CrystalMolecule to an ASE Atoms object.

        This method returns the CrystalMolecule as an ASE Atoms object,
        preserving its positions and any associated cell information.

        Returns
        -------
        Atoms
            An ASE Atoms object representing this molecule.
        """
        # Since CrystalMolecule already inherits from Atoms, we can simply return self
        # But we'll make sure all relevant properties are preserved
        return Atoms(
            symbols=self.get_chemical_symbols(),
            positions=self.get_positions(),
            cell=self.get_cell()
            if hasattr(self, "get_cell") and self.get_cell() is not None
            else np.zeros((3, 3)),
            pbc=self.get_pbc()
            if hasattr(self, "get_pbc") and self.get_pbc() is not None
            else [False, False, False],
        )

    def __init__(
        self,
        atoms: Atoms = None,
        crystal=None,
        check_pbc: bool = True,
        chemical_entity: "FiniteChemicalEntity | None" = None,
        **kwargs,
    ):
        """
        Initialize a CrystalMolecule.

        Parameters
        ----------
        atoms : Atoms, optional
            ASE Atoms object to initialize the molecule with.
        crystal : object, optional
            Parent crystal structure containing this molecule.
        check_pbc : bool, default True
            Whether to check and fix PBC wrapping. Set to False if atoms are
            already known to be contiguous (unwrapped).
        chemical_entity : FiniteChemicalEntity, optional
            Immutable chemistry snapshot sharing this molecule's stable atom
            identities. The constructor never infers chemistry implicitly.
        **kwargs : dict
            Additional arguments passed to ASE Atoms constructor.
        """
        if atoms is not None:
            # Extract ALL custom arrays before initializing (super().__init__
            # may reset them).  We preserve every non-base array so that
            # disorder metadata (occupancy, disorder_group, assembly, label,
            # sym_op_index, asym_id, site_symmetry_order, …) survives molecule
            # construction.
            base_keys = {"numbers", "positions"}
            custom_arrays = {
                key: arr.copy()
                for key, arr in atoms.arrays.items()
                if key not in base_keys
            }
            n_atoms = len(atoms)

            # Initialize from existing ASE Atoms object
            super().__init__(atoms)

            # Restore ALL custom arrays after initialization
            for key, value in custom_arrays.items():
                if len(value) == n_atoms:
                    self.set_array(key, value)
        else:
            # Initialize with provided kwargs
            super().__init__(**kwargs)

        self.crystal = crystal
        self._graph = None
        self.chemical_entity = chemical_entity

        if check_pbc:
            self._adjust_positions_for_pbc()

    def __repr__(self):
        """String representation of the crystal molecule."""
        return f"CrystalMolecule(chemical_formula='{self.get_chemical_formula()}', atoms_count={len(self)})"

    def _adjust_positions_for_pbc(self):
        """
        Adjust atomic positions to be contiguous using graph traversal logic.
        Uses robust bonding thresholds to determine connectivity.
        """
        if len(self) <= 1 or not self.get_pbc().any():
            return

        cell = self.get_cell()
        if np.allclose(cell, 0) or np.abs(np.linalg.det(cell)) < 1e-6:
            return

        # Import locally to avoid circular imports
        from ..analysis.interactions.bonding import get_bonding_threshold

        # 1. Build a temporary connectivity graph considering PBC
        i_list, j_list, d_list, D_vectors = neighbor_list(
            "ijdD", self, cutoff=DEFAULT_NEIGHBOR_CUTOFF
        )

        g = nx.Graph()
        g.add_nodes_from(range(len(self)))
        symbols = self.get_chemical_symbols()

        for i, j, distance, vector in zip(i_list, j_list, d_list, D_vectors):
            if i < j:
                # Robust threshold calculation
                rad_i = (
                    get_atomic_radius(symbols[i])
                    if has_atomic_radius(symbols[i])
                    else 0.5
                )
                rad_j = (
                    get_atomic_radius(symbols[j])
                    if has_atomic_radius(symbols[j])
                    else 0.5
                )
                metal_i = is_metal_element(symbols[i])
                metal_j = is_metal_element(symbols[j])

                thresh = get_bonding_threshold(rad_i, rad_j, metal_i, metal_j)

                if distance < thresh:
                    g.add_edge(i, j, distance=distance, vector=vector)

        # 2. Unwrap using BFS from node 0
        visited = {0}
        queue = [0]
        positions = self.get_positions()

        while queue:
            u = queue.pop(0)
            for v in g.neighbors(u):
                if v not in visited:
                    small = min(u, v)
                    large = max(u, v)

                    edge_data = g[small][large]
                    vec_small_to_large = edge_data["vector"]

                    if u == small:
                        shift_vec = vec_small_to_large
                    else:
                        shift_vec = -vec_small_to_large

                    positions[v] = positions[u] + shift_vec

                    visited.add(v)
                    queue.append(v)

        self.set_positions(positions)

    def get_graph(self, neighbor_cutoff: float = DEFAULT_NEIGHBOR_CUTOFF) -> nx.Graph:
        if self._graph is None:
            self._build_graph(neighbor_cutoff=neighbor_cutoff)
        return self._graph

    @property
    def graph(self) -> nx.Graph:
        if self._graph is None:
            self._build_graph()
        return self._graph

    def build_graph(self, neighbor_cutoff: float = DEFAULT_NEIGHBOR_CUTOFF) -> nx.Graph:
        self._build_graph(neighbor_cutoff)
        return self._graph

    def _build_graph(self, neighbor_cutoff: float = DEFAULT_NEIGHBOR_CUTOFF):
        self._graph = nx.Graph()
        # This cache is inferred from the current *nonperiodic* coordinates.
        # Consumers must not mistake it for explicitly supplied bond topology,
        # especially after atoms have been wrapped independently into a cell.
        self._graph.graph["_molcrys_geometry_inferred"] = True
        symbols = self.get_chemical_symbols()
        for i, symbol in enumerate(symbols):
            self._graph.add_node(i, symbol=symbol)

        if len(self) > 1:
            temp_atoms = Atoms(
                symbols=symbols, positions=self.get_positions(), pbc=False
            )
            i_list, j_list, d_list = neighbor_list(
                "ijd", temp_atoms, cutoff=neighbor_cutoff
            )

            from ..constants import (
                get_atomic_radius,
                has_atomic_radius,
                is_metal_element,
            )
            from ..analysis.interactions.bonding import get_bonding_threshold

            from .connectivity import classify_bond_role

            radii = [
                get_atomic_radius(s) if has_atomic_radius(s) else 0.5 for s in symbols
            ]
            is_metal_flags = [is_metal_element(s) for s in symbols]

            for i, j, distance in zip(i_list, j_list, d_list):
                if i >= j:
                    continue
                threshold = get_bonding_threshold(
                    radii[i], radii[j], is_metal_flags[i], is_metal_flags[j]
                )
                if distance < threshold:
                    self._graph.add_edge(
                        i,
                        j,
                        distance=distance,
                        role=classify_bond_role(symbols[i], symbols[j], distance),
                    )

    def get_centroid(self) -> np.ndarray:
        """
        Calculate the centroid (geometric center) of the molecule.

        Returns
        -------
        np.ndarray
            Centroid coordinates (x, y, z).
        """
        return np.mean(self.get_positions(), axis=0)

    def get_centroid_frac(self) -> np.ndarray:
        """
        Calculate the centroid (geometric center) of the molecule in fractional coordinates.

        Returns
        -------
        np.ndarray
            Centroid coordinates in fractional coordinates (a, b, c).
        """
        if self.crystal is None:
            raise ValueError(
                "Cannot compute fractional coordinates: 'crystal' reference is not set."
            )
        centroid_cart = self.get_centroid()
        return self.crystal.cartesian_to_fractional(centroid_cart)

    def get_center_of_mass(self) -> np.ndarray:
        """
        Calculate the center of mass of the molecule.

        Returns
        -------
        np.ndarray
            Center of mass coordinates (x, y, z).
        """
        masses = self.get_masses()
        return np.average(self.get_positions(), axis=0, weights=masses)

    def get_ellipsoid_radii(self) -> Tuple[float, float, float]:
        """
        Calculate the radii of the ellipsoid that best fits the molecule.

        This method computes the principal axes based on the distribution of atoms
        in 3D space using singular value decomposition.

        Returns
        -------
        Tuple[float, float, float]
            The three radii (semi-axes) of the fitted ellipsoid, sorted in descending order.
        """
        # Handle single atom case
        if len(self) == 1:
            # For a single atom, use its atomic radius for all three axes
            symbol = self.get_chemical_symbols()[0]
            atomic_radius = (
                get_atomic_radius(symbol) if has_atomic_radius(symbol) else 0.5
            )
            return (atomic_radius, atomic_radius, atomic_radius)

        # Get positions relative to centroid
        centroid = self.get_centroid()
        rel_positions = self.get_positions() - centroid

        # Perform singular value decomposition
        # This gives us the principal axes and their scales
        try:
            _, singular_values, _ = np.linalg.svd(rel_positions, full_matrices=False)
        except np.linalg.LinAlgError:
            # Fallback in case of SVD failure
            return (0.01, 0.01, 0.01)

        # The singular values represent the scale (spread) along each principal axis
        # We convert them to effective radii by scaling with a factor that accounts
        # for the number of atoms and provides a more realistic size estimate
        n_atoms = len(self)
        # Use sqrt(5) factor to get a more reasonable estimate of the molecular extent
        # This is based on the idea that atoms are roughly distributed in a sphere
        radii = singular_values * np.sqrt(5 / n_atoms)

        # Sort in descending order
        sorted_radii = np.sort(radii)[::-1]

        # Ensure we always return 3 values
        while len(sorted_radii) < 3:
            sorted_radii = np.append(sorted_radii, 0.01)

        return tuple(sorted_radii[:3])

    def get_principal_axes(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calculate the principal axes of the molecule.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray, np.ndarray]
            The three principal axes as normalized vectors.
        """
        # Handle single atom case
        if len(self) == 1:
            # For a single atom, return arbitrary orthogonal axes
            return (
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]),
                np.array([0.0, 0.0, 1.0]),
            )

        # Get positions relative to centroid
        centroid = self.get_centroid()
        rel_positions = self.get_positions() - centroid

        # Perform singular value decomposition to get principal axes
        try:
            u, _, vh = np.linalg.svd(rel_positions, full_matrices=False)
        except np.linalg.LinAlgError:
            # Fallback in case of SVD failure
            return (
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]),
                np.array([0.0, 0.0, 1.0]),
            )

        # The principal axes are the rows of vh (V transpose)
        # They are already normalized by SVD
        axes = vh
        # Ensure we always return 3 axes
        while len(axes) < 3:
            axes = np.append(axes, [np.array([0.0, 0.0, 0.0])], axis=0)

        return tuple(
            axes[i] if np.linalg.norm(axes[i]) > 0 else np.array([1.0, 0.0, 0.0])
            for i in range(3)
        )
