"""
Molecular crystal representation.

This module defines the MolecularCrystal class which is the main container
for molecular crystals.
"""

import numpy as np
import networkx as nx
import hashlib
import warnings

from dataclasses import replace
from typing import Callable, List, Optional, Tuple

try:
    from ase import Atoms
    from ase.neighborlist import neighbor_list
except ImportError:  # phone / minimal install
    from ..compat.atoms import Atoms, neighbor_list

from .molecule import CrystalMolecule
from .records import BOND_ROLES, BondRecord, SiteRecord
from ..constants import (
    ATOMIC_RADII,
    DEFAULT_NEIGHBOR_CUTOFF,
    get_atomic_radius,
    has_atomic_radius,
    is_metal_element,
)
from ..constants.config import KEY_ATOM_ID, KEY_BOND_CELL_INFO, KEY_BOND_RECORDS_INFO
from ..utils.geometry import unwrap_positions_along_bonds
import itertools


_HASH_DECIMALS = 4


def _structure_hash(crystal: "MolecularCrystal") -> str:
    """Return a serialization-stable hash of the crystal geometry.

    CIF writers preserve cell lengths/angles and fractional coordinates, but
    may choose a different Cartesian orientation for the same lattice.  Hash
    those canonical quantities rather than raw Cartesian vectors so a valid
    CIF or ExtXYZ write/read round trip retains transform provenance.
    Values are quantized to the precision guaranteed by the text writers.
    """
    digest = hashlib.sha256()
    lattice = np.asarray(crystal.lattice, dtype=np.float64)
    lengths = np.linalg.norm(lattice, axis=1)
    angles = np.array(
        [
            np.degrees(
                np.arccos(
                    np.clip(
                        np.dot(lattice[1], lattice[2])
                        / (lengths[1] * lengths[2]),
                        -1.0,
                        1.0,
                    )
                )
            ),
            np.degrees(
                np.arccos(
                    np.clip(
                        np.dot(lattice[0], lattice[2])
                        / (lengths[0] * lengths[2]),
                        -1.0,
                        1.0,
                    )
                )
            ),
            np.degrees(
                np.arccos(
                    np.clip(
                        np.dot(lattice[0], lattice[1])
                        / (lengths[0] * lengths[1]),
                        -1.0,
                        1.0,
                    )
                )
            ),
        ],
        dtype=np.float64,
    )
    digest.update(np.round(np.concatenate((lengths, angles)), 4).tobytes())
    digest.update(np.asarray(crystal.pbc, dtype=np.uint8).tobytes())
    inverse = np.linalg.inv(lattice)
    for molecule in crystal.molecules:
        digest.update("|".join(molecule.get_chemical_symbols()).encode("utf-8"))
        fractional = np.asarray(molecule.get_positions(), dtype=np.float64) @ inverse
        digest.update(np.round(fractional, 4).tobytes())
    return digest.hexdigest()


def _refresh_legacy_bond_records(
    molecule: "CrystalMolecule",
    old_positions: np.ndarray,
    translation_map: np.ndarray,
    renumber: np.ndarray | None = None,
) -> None:
    """Update legacy bond vectors while retaining each contact's image.

    A record vector is the separation of its endpoints plus a lattice
    translation. The separation follows the molecule's new coordinates and the
    translation becomes ``translation @ translation_map``: the identity when
    the lattice itself is unchanged, otherwise the old-to-new lattice map,
    which keeps the translation's integer coefficients.

    ``bond_records`` is intentionally richer than the molecule graph: a
    simple graph can contain only one edge per atom pair, while a periodic
    pair may have several contacts to different images.  Each record keeps
    its own translation and image.  ``right_image_shift`` counts lattice
    vectors, so ``renumber`` rewrites it after a change of basis; the atoms'
    own images must be rewritten with it.
    """
    records = molecule.info.get("bond_records")
    if not records:
        return
    global_indices = molecule.info.get("atom_indices")
    if global_indices is None:
        global_indices = list(range(len(molecule)))
    global_to_local = {
        int(global_index): local_index
        for local_index, global_index in enumerate(np.asarray(global_indices).tolist())
    }

    old = np.asarray(old_positions, dtype=float)
    new = np.asarray(molecule.get_positions(), dtype=float)

    refreshed = []
    for raw in records:
        try:
            left = global_to_local[int(raw["left"])]
            right = global_to_local[int(raw["right"])]
            record_shift = np.asarray(raw["right_image_shift"], dtype=int)
            old_vector = np.asarray(raw["vector"], dtype=float)
            if record_shift.shape != (3,) or old_vector.shape != (3,):
                continue
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        translation = old_vector - (old[right] - old[left])
        vector = new[right] - new[left] + translation @ translation_map

        refreshed_record = dict(raw)
        if renumber is not None:
            record_shift = np.rint(record_shift @ renumber)
        refreshed_record["right_image_shift"] = [int(value) for value in record_shift]
        refreshed_record["vector"] = [float(value) for value in vector]
        refreshed.append(refreshed_record)
    molecule.info["bond_records"] = refreshed


def _entity_in_new_cell(
    entity,
    atom_ids,
    wraps: np.ndarray,
    renumber: np.ndarray,
    position_map: np.ndarray,
    lattice: np.ndarray,
    translation: np.ndarray | float = 0.0,
):
    """``entity`` after a cell change, counted as its molecule's records are.

    Bond image shifts and translation generators count lattice vectors.
    ``renumber`` writes them in the new basis: the inverse of the change of
    basis when the lattice itself stays, and the identity when it is deformed,
    which carries each translation along with its basis vectors. ``wraps`` are
    the translations each atom was then moved by. Embedded coordinates are
    mapped by ``position_map``, shifted by ``translation`` and moved with
    their atoms. A symmetry of the lattice is the same change with the turned
    lattice vectors as ``renumber``.
    """
    if getattr(entity, "bonds", None) is None:
        return entity
    wrap = dict(zip(atom_ids, wraps))
    still = np.zeros(3, dtype=int)

    def integers(vector) -> tuple:
        return tuple(int(value) for value in np.rint(vector))

    changes = {
        "bonds": tuple(
            replace(
                bond,
                atom2_image_shift=integers(
                    np.asarray(bond.atom2_image_shift) @ renumber
                    + wrap.get(bond.atom2_id, still)
                    - wrap.get(bond.atom1_id, still)
                ),
            )
            for bond in entity.bonds
        )
    }
    if hasattr(entity, "translation_generators"):
        changes["translation_generators"] = tuple(
            integers(np.asarray(generator) @ renumber)
            for generator in entity.translation_generators
        )
    embedding = entity.embedding
    if embedding is not None and embedding.coordinate_system != "cartesian":
        changes["embedding"] = None  # Dropped rather than left stale.
    elif embedding is not None:
        changes["embedding"] = replace(
            embedding,
            coordinates_A=tuple(
                (
                    atom_id,
                    tuple(
                        float(value)
                        for value in np.asarray(position) @ position_map
                        + translation
                        - wrap.get(atom_id, still) @ lattice
                    ),
                )
                for atom_id, position in embedding.coordinates_A
            ),
            cell_A=tuple(tuple(float(value) for value in row) for row in lattice),
        )
    return replace(entity, **changes)


def _mirrored_entity(entity):
    """``entity`` after a reflection of its geometry.

    A stored tetrahedral parity token describes the handedness of the neighbours
    in a fixed order, so a mirror image swaps ``@`` and ``@@``. A double-bond
    token describes cis or trans, which a reflection keeps.
    """
    atoms = getattr(entity, "atoms", None)
    if not atoms or all(atom.stereochemistry is None for atom in atoms):
        return entity
    swapped = {"@": "@@", "@@": "@"}
    return replace(
        entity,
        atoms=tuple(
            replace(
                atom,
                stereochemistry=swapped.get(atom.stereochemistry, atom.stereochemistry),
            )
            for atom in atoms
        ),
    )


def _move_by_lattice_symmetry(
    molecule: "CrystalMolecule",
    positions: np.ndarray,
    rotation: np.ndarray,
    lattice: np.ndarray,
) -> Callable:
    """Move a molecule and return the same operation for alternative entities.

    ``rotation`` is the fractional linear part ``R`` of the operation and
    ``positions`` are the old ones under ``f @ R.T`` plus one translation. A
    contact turns with its atoms: its vector rotates, and the lattice
    translation ``n`` in it becomes ``n @ R.T``. When ``R`` has determinant
    -1 (inversion, mirror) the atoms' stored tetrahedral parity is mirrored too.
    """
    from ..constants.config import KEY_IMAGE_SHIFT
    from .molecule import _rotate_bond_vectors, _strip_stale_frac_arrays

    lattice = np.asarray(lattice, dtype=float)
    coefficients = np.rint(rotation).astype(int).T
    cartesian = np.linalg.solve(lattice, np.asarray(rotation).T @ lattice)
    old = molecule.get_positions()
    molecule.set_positions(np.asarray(positions, dtype=float))
    _strip_stale_frac_arrays(molecule)
    translation = molecule.get_positions()[0] - old[0] @ cartesian

    def turned(shift) -> list:
        return [int(value) for value in np.asarray(shift) @ coefficients]

    _rotate_bond_vectors(molecule, cartesian)
    graph = getattr(molecule, "_graph", None)
    if graph is not None:
        for _, _, data in graph.edges(data=True):
            if "image_shift" in data:
                data["image_shift"] = np.asarray(turned(data["image_shift"]))
    if molecule.info.get("bond_records"):
        molecule.info["bond_records"] = [
            {**record, "right_image_shift": turned(record["right_image_shift"])}
            if "right_image_shift" in record
            else record
            for record in molecule.info["bond_records"]
        ]
    if KEY_IMAGE_SHIFT in molecule.arrays:
        molecule.arrays[KEY_IMAGE_SHIFT] = (
            molecule.arrays[KEY_IMAGE_SHIFT] @ coefficients
        )

    def moved_entity(entity):
        moved = _entity_in_new_cell(
            entity,
            molecule.arrays.get(KEY_ATOM_ID, ()),
            np.zeros((len(molecule), 3), dtype=int),
            coefficients,
            cartesian,
            lattice,
            translation,
        )
        return _mirrored_entity(moved) if np.linalg.det(cartesian) < 0 else moved

    molecule.chemical_entity = moved_entity(molecule.chemical_entity)
    return moved_entity


def _adopt_molecule_entities(
    crystal: "MolecularCrystal", motions: dict[int, Callable] | None = None
) -> None:
    """Give ``crystal.chemistry`` the entities its molecules now carry."""
    if crystal.chemistry is None:
        return
    # Components are matched by atom identity: entity ids need not be unique
    # across identical molecules.
    entities = {
        frozenset(atom.atom_id for atom in entity.atoms): entity
        for entity in (molecule.chemical_entity for molecule in crystal.molecules)
        if entity is not None
    }
    alternatives = crystal.chemistry.alternatives
    if motions and alternatives:
        # Each candidate has its own bond orders, images and parity. Carry
        # those through the same motion without replacing the candidate.
        by_atoms = {
            frozenset(crystal.molecules[i].arrays[KEY_ATOM_ID]): move
            for i, move in motions.items()
        }

        def moved_alternative(part):
            ids = frozenset(atom.atom_id for atom in getattr(part, "atoms", ()))
            return by_atoms[ids](part) if ids in by_atoms else part

        alternatives = tuple(
            tuple(moved_alternative(part) for part in option) for option in alternatives
        )
    crystal._set_chemistry(
        replace(
            crystal.chemistry,
            alternatives=alternatives,
            components=tuple(
                entities.get(
                    frozenset(atom.atom_id for atom in getattr(part, "atoms", ())),
                    part,
                )
                for part in crystal.chemistry.components
            ),
        )
    )


def _checked_image_shift(value, periodic: np.ndarray, label: str) -> np.ndarray:
    """Validate both the declared image and the axes it can translate along."""
    shift = np.asarray(value)
    if (
        shift.shape != (3,)
        or shift.dtype.kind not in "iuf"
        or not np.isfinite(shift).all()
        or not np.array_equal(shift, shift.astype(int))
    ):
        raise ValueError(f"{label} image shift must contain three integers.")
    if np.any(shift[~periodic]):
        raise ValueError(f"{label} has an image shift on a non-periodic axis.")
    return shift.astype(int, copy=False)


def _bond_basis_change(source, source_periodic, lattice, periodic):
    """Renumber serialized images only for a change of periodic basis."""
    from ..constants.config import PERIODIC_NEIGHBOR_TOLERANCE_A
    from .symmetry import LatticeBasisChange

    if (
        not periodic.any()
        or periodic.sum() != source_periodic.sum()
        or (np.array_equal(source, lattice) and np.array_equal(source_periodic, periodic))
    ):
        return None
    # Open cell vectors can change with the vacuum or be absent entirely.
    # The pseudoinverse gives only a projection, so verify every old vector.
    basis = np.zeros((3, 3))
    basis[~source_periodic, ~periodic] = 1
    basis[np.ix_(source_periodic, periodic)] = (
        source[source_periodic] @ np.linalg.pinv(lattice[periodic])
    )
    try:
        change = LatticeBasisChange(basis)
    except ValueError:
        return None  # A strained cell keeps its integer image labels.
    renumber = np.rint(change.matrix).astype(int)
    if not np.allclose(
        renumber[source_periodic] @ lattice, source[source_periodic],
        atol=PERIODIC_NEIGHBOR_TOLERANCE_A, rtol=0,
    ):
        return None
    return renumber


def _images_matching_records(
    molecule: "CrystalMolecule",
    global_indices,
    images: np.ndarray,
    lattice: np.ndarray,
    pbc,
) -> np.ndarray:
    """Atom images from which the stored bond records count their contacts.

    A record constrains only the difference of the two site images. Keep the
    first atom's guessed image in each connected group, and require every
    contact to agree with the result, including parallel and self contacts.
    """
    from ._supercell_periodic import _record_offset

    local = {int(value): index for index, value in enumerate(global_indices)}
    inverse = np.linalg.pinv(lattice)
    periodic = np.asarray(pbc, dtype=bool)
    positions = molecule.get_positions()
    links = []  # images[right] - images[left] has to equal the difference
    for number, raw in enumerate(molecule.info.get("bond_records", ())):
        label = f"Bond record {number}"
        try:
            left, right = local[raw["left"]], local[raw["right"]]
            raw_shift = raw["right_image_shift"]
            vector = np.asarray(raw["vector"], dtype=float)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"{label} is malformed or names an atom outside its molecule."
            ) from exc
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise ValueError(f"{label} has a malformed vector.")
        shift = _checked_image_shift(raw_shift, periodic, label)
        offset = _record_offset(
            positions, left, right, vector, lattice, inverse, periodic
        )
        if offset is None:
            warnings.warn(
                f"{label} ({raw['left']}-{raw['right']}) does not match the current "
                "coordinates under any periodic translation. Its vector cannot "
                "be reconstructed from the site images.",
                UserWarning,
                stacklevel=3,
            )
            continue
        links.append((left, right, shift - offset))
    if all(np.array_equal(images[b] - images[a], d) for a, b, d in links):
        return images

    adjacency = [[] for _ in images]
    for left, right, difference in links:
        adjacency[left].append((right, difference))
        adjacency[right].append((left, -difference))
    solved = images.copy()
    visited = set()
    for start in range(len(images)):
        if start in visited:
            continue
        visited.add(start)
        queue = [start]
        while queue:
            current = queue.pop()
            for other, difference in adjacency[current]:
                if other not in visited:
                    visited.add(other)
                    solved[other] = solved[current] + difference
                    queue.append(other)
    # Only the site-image differences must sum to zero around each cycle.
    # The bond shifts themselves may wind around a periodic network.
    for left, right, difference in links:
        if not np.array_equal(solved[right] - solved[left], difference):
            raise ValueError(
                "Bond records require inconsistent site images for atoms "
                f"{global_indices[left]} and {global_indices[right]}."
            )
    return solved


class MolecularCrystal:
    """
    Main container for a molecular crystal.

    Attributes
    ----------
    lattice : np.ndarray
        3x3 array representing the lattice vectors as rows.
    molecules : List[CrystalMolecule]
        List of molecules in the crystal, each represented as a CrystalMolecule object.
    pbc : Tuple[bool, bool, bool]
        Periodic boundary conditions along each lattice vector.
    formula_moiety : Optional[str]
        Raw CIF _chemical_formula_moiety value when available.
    disorder_provenance : optional
        Source-site audit trail for ordered replicas generated from disorder.
    """

    def __init__(
        self,
        lattice: np.ndarray,
        molecules: List[Atoms],
        pbc: Tuple[bool, bool, bool] = (True, True, True),
        formula_moiety: Optional[str] = None,
        disorder_provenance=None,
        calc_results: Optional[dict] = None,
        metadata: Optional[dict] = None,
        extra_arrays: Optional[dict] = None,
        _take_ownership: bool = False,
    ):
        """
        Initialize a MolecularCrystal.

        Parameters
        ----------
        lattice : np.ndarray
            3x3 array representing the lattice vectors as rows.
        molecules : List[Atoms]
            List of molecules in the crystal, each represented as an ASE Atoms object.
        pbc : Tuple[bool, bool, bool], default=(True, True, True)
            Periodic boundary conditions along each lattice vector.
        formula_moiety : Optional[str], default=None
            Raw CIF _chemical_formula_moiety value when available.
        disorder_provenance : optional, default=None
            Source-site audit trail for ordered disorder replicas.
        calc_results : Optional[dict], default=None
            Calculator results (energy, forces, stress, etc.) to attach
            when serialising via :meth:`to_ase`.  Populated automatically
            by :meth:`from_ase_atoms` when the source Atoms carries a
            :class:`~ase.calculators.singlepoint.SinglePointCalculator`.
        metadata : Optional[dict], default=None
            Extra per-frame metadata preserved through ExtXYZ ``atoms.info``.
        extra_arrays : Optional[dict], default=None
            Extra per-atom arrays preserved through ExtXYZ ``Properties``
            columns on the flattened ASE Atoms representation.
        _take_ownership : bool, default=False
            Internal fast path for operations that have already made private
            molecule copies.  Public callers retain the defensive-copy
            default; operation code may transfer ownership of freshly created
            ``CrystalMolecule`` objects to avoid a second full copy.
        """
        self.lattice = np.array(lattice)
        self.pbc = pbc
        self.formula_moiety = formula_moiety
        self.disorder_provenance = disorder_provenance
        self._calc_results: Optional[dict] = calc_results
        self.metadata: dict = dict(metadata or {})
        self.extra_arrays: dict = {
            key: np.asarray(value).copy()
            for key, value in (extra_arrays or {}).items()
        }
        self._chemistry = None

        # Wrap each ASE Atoms object in a CrystalMolecule
        self.molecules = []
        for molecule_index, mol in enumerate(molecules):
            if isinstance(mol, CrystalMolecule):
                # If it's already a CrystalMolecule, just update the reference
                # We assume it's already unwrapped correctly.
                
                # Ensure the atoms object contains the required disorder metadata arrays
                self._ensure_disorder_metadata(mol)
                self._ensure_atom_ids(mol, molecule_index)
                
                new_mol = (
                    mol if _take_ownership else mol.copy()
                )  # Public construction keeps the input list independent.
                new_mol.crystal = self
                # IMPORTANT: copy() logic in CrystalMolecule needs to respect unwrapped state,
                # but here we manually append to list.
                self.molecules.append(new_mol)
            else:
                # If it's a raw ASE Atoms, wrap it
                # Ensure the atoms object contains the required disorder metadata arrays
                self._ensure_disorder_metadata(mol)
                self._ensure_atom_ids(mol, molecule_index)
                self.molecules.append(CrystalMolecule(mol, self))

        self._deduplicate_atom_ids()
        self._renumber_bond_records()

    def _renumber_bond_records(self) -> None:
        """Re-point ``bond_records`` when the flat atom numbering changes.

        Records name atoms by their position in the crystal's flat order, which
        a molecule remembers in ``info['atom_indices']``. Once atoms are
        appended, or molecules dropped or combined, :meth:`_molecule_global_indices`
        numbers the atoms afresh. Atoms a molecule already had keep their local
        order.
        """
        for molecule, indices in zip(self.molecules, self._molecule_global_indices()):
            saved = molecule.info.get("atom_indices")
            records = molecule.info.get("bond_records")
            # With fewer atoms than before, which ones are gone is unknown.
            if saved is None or not records or len(saved) > len(indices):
                continue
            saved = [int(index) for index in saved]
            if saved == indices:
                continue
            new_index = dict(zip(saved, indices))
            kept = []
            for record in records:
                try:
                    left = new_index[int(record["left"])]
                    right = new_index[int(record["right"])]
                except (KeyError, TypeError, ValueError):
                    continue
                kept.append({**record, "left": left, "right": right})
            molecule.info["atom_indices"] = list(indices)
            molecule.info["bond_records"] = kept
            molecule.info["bond_pairs"] = sorted(
                {(r["left"], r["right"]) for r in kept if r["left"] != r["right"]}
            )

    def _ensure_disorder_metadata(self, atoms_obj):
        """
        Ensures that the atoms object has all required disorder metadata arrays.
        If any are missing, inject default values for the entire structure.
        """
        from ..constants.config import KEY_OCCUPANCY, KEY_DISORDER_GROUP, KEY_ASSEMBLY, KEY_LABEL
        
        n_atoms = len(atoms_obj)
        
        # Check if required arrays exist, if not, inject default values
        if KEY_OCCUPANCY not in atoms_obj.arrays:
            atoms_obj.set_array(KEY_OCCUPANCY, np.full(n_atoms, 1.0))
            
        if KEY_DISORDER_GROUP not in atoms_obj.arrays:
            atoms_obj.set_array(KEY_DISORDER_GROUP, np.full(n_atoms, 0, dtype=int))
            
        if KEY_ASSEMBLY not in atoms_obj.arrays:
            atoms_obj.set_array(KEY_ASSEMBLY, np.array([''] * n_atoms))
            
        if KEY_LABEL not in atoms_obj.arrays:
            # Use element symbols as default labels
            atoms_obj.set_array(KEY_LABEL, np.array(atoms_obj.get_chemical_symbols()))

    @staticmethod
    def _ensure_atom_ids(atoms_obj, molecule_index: int) -> None:
        """Attach deterministic atom identities when a source has none.

        The array is copied by ASE slicing and by :class:`CrystalMolecule`, so
        identities survive ordinary MolCrysKit copy/operation paths. Existing
        caller-provided identities are retained and validated at crystal level.
        """
        from ..constants.config import KEY_ATOM_ID

        if KEY_ATOM_ID in atoms_obj.arrays and len(atoms_obj.arrays[KEY_ATOM_ID]) == len(atoms_obj):
            return
        atoms_obj.set_array(
            KEY_ATOM_ID,
            np.asarray(
                [f"m{molecule_index}:a{local_index}" for local_index in range(len(atoms_obj))],
                dtype=str,
            ),
        )

    def _deduplicate_atom_ids(self) -> None:
        """Guarantee identity uniqueness after replication or concatenation."""
        from ..constants.config import KEY_ATOM_ID

        seen: set[str] = set()
        for molecule_index, molecule in enumerate(self.molecules):
            values = [str(value) for value in molecule.arrays[KEY_ATOM_ID]]
            changed = False
            for local_index, value in enumerate(values):
                candidate = value
                if not candidate or candidate in seen:
                    candidate = f"{value or 'atom'}~m{molecule_index}:a{local_index}"
                    suffix = 2
                    while candidate in seen:
                        candidate = f"{value or 'atom'}~m{molecule_index}:a{local_index}:{suffix}"
                        suffix += 1
                    values[local_index] = candidate
                    changed = True
                seen.add(candidate)
            if changed:
                del molecule.arrays[KEY_ATOM_ID]
                molecule.set_array(KEY_ATOM_ID, np.asarray(values, dtype=str))

    def __repr__(self):
        """String representation of the molecular crystal."""
        return f"MolecularCrystal(lattice={self.lattice.tolist()}, molecules_count={len(self.molecules)}, pbc={self.pbc})"

    def to_pymatgen(self):
        """Convert this crystal to a pymatgen ``Structure``.

        Preserves per-site occupancy (including partial occupancies).  See
        :func:`molcrys_kit.io.pymatgen_io.to_pymatgen_structure`.
        """
        from ..io.pymatgen_io import to_pymatgen_structure

        return to_pymatgen_structure(self)

    @classmethod
    def from_pymatgen(
        cls,
        structure,
        bond_thresholds=None,
        max_atoms=None,
        bond_scale: float = 1.0,
    ) -> "MolecularCrystal":
        """Create a MolecularCrystal from a pymatgen ``Structure``.

        Accepts partial and mixed occupancies (unlike ``AseAtomsAdaptor``).
        See :func:`molcrys_kit.io.pymatgen_io.from_pymatgen_structure`.
        """
        from ..io.pymatgen_io import from_pymatgen_structure

        return from_pymatgen_structure(
            structure,
            bond_scale=bond_scale,
            bond_thresholds=bond_thresholds,
            max_atoms=max_atoms,
        )

    @classmethod
    def from_ase(
        cls,
        atoms: Atoms,
        bond_thresholds=None,
        max_atoms=None,
        bond_scale: float = 1.0,
        *,
        disorder_policy: str = "as_refined",
    ) -> "MolecularCrystal":
        """
        Create a MolecularCrystal from an ASE Atoms object.

        This method takes an ASE Atoms object and identifies molecular units
        within it using graph-based approach, then creates a MolecularCrystal
        object containing these molecules.

        Parameters
        ----------
        atoms : Atoms
            ASE Atoms object representing the molecular crystal.
        bond_thresholds : dict, optional
            Custom dictionary with atom pairs as keys and bonding thresholds as values.
            Keys should be tuples of element symbols (e.g., ('H', 'O')), and values should
            be the distance thresholds for bonding in Angstroms.

        Returns
        -------
        MolecularCrystal
            A MolecularCrystal object containing the identified molecular units.
        """
        # Import identify_molecules inside the method to avoid circular import
        from ..io.cif import identify_molecules

        # Extract lattice (cell) from the ASE Atoms object
        lattice = atoms.get_cell()

        # Extract PBC (periodic boundary conditions) from the ASE Atoms object
        pbc = tuple(atoms.get_pbc())

        # Identify molecular units using graph-based approach
        molecules = identify_molecules(
            atoms,
            bond_thresholds=bond_thresholds,
            max_atoms=max_atoms,
            bond_scale=bond_scale,
            disorder_policy=disorder_policy,
        )

        # Create and return a new MolecularCrystal instance
        return cls(lattice, molecules, pbc)

    @classmethod
    def from_cif(
        cls,
        path: str,
        bond_thresholds=None,
        max_atoms=None,
        bond_scale: float = 1.0,
        use_asu_first: bool = False,
        *,
        disorder_policy: str = "as_refined",
    ) -> "MolecularCrystal":
        """
        Create a MolecularCrystal from a CIF file.

        Parameters
        ----------
        path : str
            Path to CIF file
        bond_thresholds : dict, optional
            Bond distance thresholds by element pair
        max_atoms : int, optional
            Maximum atoms per molecule
        bond_scale : float, optional
            Bond distance scaling factor
        use_asu_first : bool
            Use ASU-first approach (identify molecules on ASU, then replicate)
            This is more efficient but requires proper symmetry handling.
        disorder_policy : str
            ``"as_refined"`` (default) keeps every refined site.
            ``"major"`` or ``"exclusive"`` applies the disorder policy while
            molecules are identified.

        Returns
        -------
        MolecularCrystal
            Crystal with identified molecules
            
        Raises
        ------
        NotImplementedError
            If use_asu_first=True (feature not yet implemented)
        """
        if use_asu_first:
            # ASU-first path: identify molecules on ASU, then replicate via symops
            from ..io.cif import _identify_molecules_asu_first, read_mol_crystal
            try:
                return _identify_molecules_asu_first(
                    path,
                    bond_thresholds=bond_thresholds,
                    max_atoms=max_atoms,
                    bond_scale=bond_scale,
                    disorder_policy=disorder_policy,
                )
            except Exception:
                # Fallback to standard path on any failure
                return read_mol_crystal(
                    path,
                    bond_thresholds=bond_thresholds,
                    max_atoms=max_atoms,
                    bond_scale=bond_scale,
                    disorder_policy=disorder_policy,
                )
        
        # Standard path: expand to full cell, then identify molecules
        from ..io.cif import read_mol_crystal
        return read_mol_crystal(
            path,
            bond_thresholds=bond_thresholds,
            max_atoms=max_atoms,
            bond_scale=bond_scale,
            disorder_policy=disorder_policy,
        )

    def get_default_atomic_radii(self):
        """
        Get the default atomic radii parameters.

        Returns
        -------
        dict
            Dictionary containing atomic symbols as keys and their corresponding
            covalent radii (in Angstroms) as values.
        """
        return ATOMIC_RADII.copy()

    def get_supercell(self, n1: int, n2: int, n3: int) -> "MolecularCrystal":
        """
        Create a supercell of the crystal.

        Parameters
        ----------
        n1, n2, n3 : int
            Supercell dimensions along each lattice vector.

        Returns
        -------
        MolecularCrystal
            New crystal representing the supercell.  The raw CIF
            `formula_moiety` metadata is not propagated because the repeated
            cell no longer has the same asymmetric-unit formula context.
            A chain, layer or framework keeps every contact in its bond
            records, and replicas that a contact joins become one molecule,
            so the molecule count can be less than ``n1 * n2 * n3`` times the
            original.
            Finite chemical graphs are copied with remapped atom IDs and
            embeddings when their bond-image geometry can be verified. Graphs
            that cannot be transferred without guessing are removed and
            recorded in ``metadata['molcrys_supercell_chemistry']``.
        """

        # Create new lattice vectors
        new_lattice = np.array(
            [self.lattice[0] * n1, self.lattice[1] * n2, self.lattice[2] * n3]
        )

        # Generate new molecules by replicating in all directions
        from .molecule import _strip_stale_frac_arrays
        from ._supercell_periodic import (
            attach_contacts,
            copy_for_replica,
            join_replicas,
            periodic_contacts,
        )
        from ..constants.config import KEY_IMAGE_SHIFT

        inverse_new_lattice = np.linalg.inv(new_lattice)
        periodic = np.asarray(self.pbc, dtype=bool)

        cells = np.array(
            list(itertools.product(range(n1), range(n2), range(n3))), dtype=int
        ).reshape(-1, 3)
        # Chains, layers and frameworks keep their contacts, which can join
        # replicas into one molecule. Finite molecules are copied one by one.
        joined = {
            index: join_replicas(
                len(self.molecules[index]), contacts, cells, (n1, n2, n3)
            )
            for index, contacts in periodic_contacts(self).items()
        }

        new_molecules = []
        chemistry_copies = []
        offset = 0
        for cell_index, cell in enumerate(cells):
            # Translation vector for this cell
            translation = np.array(cell, dtype=float)

            # Copy all molecules and translate them
            for molecule_index, molecule in enumerate(self.molecules):
                if molecule_index not in joined:
                    parts = [(None, None)]
                else:
                    # A joined molecule appears at its first replica.
                    parts = [
                        (members, bonds)
                        for members, bonds in joined[molecule_index]
                        if members[0][0] == cell_index
                    ]
                for members, bonds in parts:
                    copy_translation = np.dot(translation, self.lattice)
                    if members is None:
                        # Create a copy of the ASE Atoms object
                        new_atoms = copy_for_replica(molecule)
                        displacement = copy_translation
                    else:
                        new_atoms = CrystalMolecule(
                            molecule[[atom for _, atom in members]], check_pbc=False
                        )
                        displacement = (
                            cells[[index for index, _ in members]] @ self.lattice
                        )
                        # Only a lone, whole replica can keep its chemistry.
                        if members != [(cell_index, i) for i in range(len(molecule))]:
                            copy_translation = None
                    new_atoms.info.pop("atom_indices", None)
                    new_atoms.info.pop("bond_records", None)
                    new_atoms.info.pop("bond_pairs", None)
                    # Apply translation
                    new_atoms.positions += displacement
                    new_atoms.set_cell(new_lattice, scale_atoms=False)
                    supercell_fractional = new_atoms.positions @ inverse_new_lattice
                    image_shifts = np.zeros((len(new_atoms), 3), dtype=int)
                    image_shifts[:, periodic] = np.floor(
                        supercell_fractional[:, periodic] + 1e-10
                    ).astype(int)
                    new_atoms.set_array(KEY_IMAGE_SHIFT, image_shifts)
                    # Supercell lattice differs from the original; frac coords
                    # are stale.
                    _strip_stale_frac_arrays(new_atoms)
                    if members is not None:
                        attach_contacts(
                            new_atoms, molecule, members, bonds, image_shifts, offset
                        )
                    offset += len(new_atoms)
                    new_molecules.append(new_atoms)
                    chemistry_copies.append((molecule_index, copy_translation))

        result = MolecularCrystal(new_lattice, new_molecules, self.pbc)
        from ._supercell_chemistry import attach_supercell_chemistry

        attach_supercell_chemistry(self, result, chemistry_copies, (n1, n2, n3))
        return result

    def fractional_to_cartesian(self, coords: np.ndarray) -> np.ndarray:
        """
        Convert fractional coordinates to cartesian coordinates.

        Parameters
        ----------
        coords : np.ndarray
            Fractional coordinates.

        Returns
        -------
        np.ndarray
            Cartesian coordinates.
        """
        return np.dot(coords, self.lattice)

    def cartesian_to_fractional(self, coords: np.ndarray) -> np.ndarray:
        """
        Convert cartesian coordinates to fractional coordinates.

        Parameters
        ----------
        coords : np.ndarray
            Cartesian coordinates.

        Returns
        -------
        np.ndarray
            Fractional coordinates.
        """
        return np.dot(coords, np.linalg.inv(self.lattice))

    def transform_cell(
        self,
        new_lattice: np.ndarray | None = None,
        *,
        matrix: np.ndarray | None = None,
        position_mode: str = "rigid_molecule",
        wrap_mode: str = "centroid",
    ) -> "MolecularCrystal":
        """Return a copy with a transformed periodic cell.

        Parameters
        ----------
        new_lattice:
            Target lattice vectors as a ``(3, 3)`` row-vector matrix.
        matrix:
            Optional row-basis transform.  ``new_lattice = matrix @ lattice``;
            pass either this or ``new_lattice``, but not both.
        position_mode:
            ``"rigid_molecule"`` keeps each molecule's Cartesian positions;
            molecular centres do not follow the lattice (only whole-molecule
            wrapping can translate them).  ``"affine"`` maps every atom through
            the new lattice and is an explicit homogeneous-strain mode.
            ``"rigid_fractional_com"`` keeps each finite molecule's internal
            Cartesian vectors (geometry and orientation) and keeps its
            mass-weighted fractional centre of mass, so the centre moves
            affinely with the lattice.  Molecules are first made contiguous
            from their stored bond records.  It requires an ordered structure
            made of finite molecules and ions, uses ``get_masses()``, and does
            not accept ``wrap_mode="atom"``.  Contacts created by the new
            packing are reported by ``check_cell_integrity``, never repaired.
        wrap_mode:
            ``"centroid"`` (the safe default) wraps a whole molecule by one
            lattice translation along periodic axes, ``"atom"`` wraps atoms
            independently, and ``"none"`` leaves the chosen coordinates
            unwrapped.

        Stored periodic images follow the cell: a change of basis renumbers the
        image shifts of atoms and bonds (``SiteRecord``, ``BondRecord`` and
        attached chemistry) and the translation generators, a deformation
        keeps them, and embeddings are moved with their atoms into the new
        cell.

        The source crystal is never mutated.  Molecule partitioning, graph
        topology, and all per-atom arrays are copied.  A serialisable
        ``metadata["cell_transform"]`` record stores the input/output hashes
        and the requested transform for reproducibility.
        """
        if (new_lattice is None) == (matrix is None):
            raise ValueError("Provide exactly one of new_lattice or matrix.")
        if position_mode not in {"rigid_molecule", "affine", "rigid_fractional_com"}:
            raise ValueError(
                "position_mode must be 'rigid_molecule', 'affine', or "
                "'rigid_fractional_com'."
            )
        if wrap_mode not in {"centroid", "atom", "none"}:
            raise ValueError("wrap_mode must be 'centroid', 'atom', or 'none'.")
        if wrap_mode == "atom" and any(
            molecule.graph.number_of_edges() for molecule in self.molecules
        ):
            raise ValueError(
                "wrap_mode='atom' is unsafe for bonded molecules; use 'centroid' or 'none'."
            )

        old_lattice = np.asarray(self.lattice, dtype=float)
        if old_lattice.shape != (3, 3) or not np.all(np.isfinite(old_lattice)):
            raise ValueError("The source lattice must be a finite 3x3 matrix.")
        old_det = float(np.linalg.det(old_lattice))
        if abs(old_det) <= 1e-10:
            raise ValueError("The source lattice is singular.")

        if matrix is not None:
            basis_matrix = np.asarray(matrix, dtype=float)
            if basis_matrix.shape != (3, 3) or not np.all(np.isfinite(basis_matrix)):
                raise ValueError("matrix must be a finite 3x3 matrix.")
            if abs(float(np.linalg.det(basis_matrix))) <= 1e-10:
                raise ValueError("matrix must be non-singular.")
            target_lattice = basis_matrix @ old_lattice
        else:
            target_lattice = np.asarray(new_lattice, dtype=float)
            if target_lattice.shape != (3, 3) or not np.all(np.isfinite(target_lattice)):
                raise ValueError("new_lattice must be a finite 3x3 matrix.")
            if abs(float(np.linalg.det(target_lattice))) <= 1e-10:
                raise ValueError("new_lattice must be non-singular.")
            basis_matrix = target_lattice @ np.linalg.inv(old_lattice)

        target_det = float(np.linalg.det(target_lattice))
        if target_det <= 0:
            raise ValueError("The target lattice must be right-handed (positive determinant).")

        from ..constants.config import CIF_SYMMETRY_TOLERANCE, KEY_IMAGE_SHIFT
        from .molecule import _strip_stale_frac_arrays

        rigid_com = position_mode == "rigid_fractional_com"
        if rigid_com:
            from . import _rigid_com

            if wrap_mode == "atom":
                raise ValueError(
                    "wrap_mode='atom' breaks rigid molecules; with "
                    "position_mode='rigid_fractional_com' use 'centroid' or 'none'."
                )
            _rigid_com.require_ordered_sites(self)

        source_hash = _structure_hash(self)
        inverse_old = np.linalg.inv(old_lattice)
        # A rigid-molecule change of basis leaves every bond's lattice
        # translation where it is; any other cell change maps it with the cell.
        same_lattice = (
            position_mode == "rigid_molecule"
            and np.allclose(
                basis_matrix,
                np.rint(basis_matrix),
                atol=CIF_SYMMETRY_TOLERANCE,
                rtol=0,
            )
            and abs(abs(np.linalg.det(basis_matrix)) - 1.0) <= CIF_SYMMETRY_TOLERANCE
        )
        flags = np.asarray(self.pbc, dtype=bool)
        # The same lattice in another basis keeps its periodicity only if each
        # periodic vector is still built from periodic ones.
        if same_lattice and np.any(np.rint(basis_matrix)[np.ix_(flags, ~flags)]):
            raise ValueError(
                "This change of basis builds a periodic lattice vector from a "
                "non-periodic one, which would change the periodicity of the "
                "structure. Keep the periodic axes spanning the same vectors."
            )
        translation_map = np.eye(3) if same_lattice else inverse_old @ target_lattice
        # Attached chemistry counts translations in lattice vectors, so only a
        # change of basis renumbers them.
        renumber = (
            np.rint(np.linalg.inv(np.rint(basis_matrix)))
            if same_lattice
            else np.eye(3)
        )
        position_map = (
            inverse_old @ target_lattice if position_mode == "affine" else np.eye(3)
        )
        inverse_new = np.linalg.inv(target_lattice)
        # Recovers a translation's integer coefficients in the source cell from
        # its Cartesian form after the change.
        source_count_basis = inverse_old if same_lattice else inverse_new
        periodic = np.asarray(self.pbc, dtype=bool)
        result = self.copy()
        # Positions and cell change, so cached energies/forces/stress no
        # longer describe the returned structure.
        result._calc_results = None
        result.lattice = target_lattice.copy()

        for molecule in result.molecules:
            original = np.asarray(molecule.get_positions(), dtype=float)
            stored_image_shifts = molecule.arrays.get(KEY_IMAGE_SHIFT)
            if stored_image_shifts is None:
                source_fractional = original @ inverse_old
                original_image_shifts = np.zeros((len(molecule), 3), dtype=int)
                original_image_shifts[:, periodic] = np.floor(
                    source_fractional[:, periodic] + 1e-12
                ).astype(int)
            else:
                original_image_shifts = np.asarray(stored_image_shifts, dtype=int)
                if original_image_shifts.shape != (len(molecule), 3):
                    original_image_shifts = np.zeros((len(molecule), 3), dtype=int)
            if position_mode == "affine":
                fractional = original @ inverse_old
                transformed = fractional @ target_lattice
            elif rigid_com:
                intact, bonds = _rigid_com.finite_embedding(
                    molecule, old_lattice, periodic
                )
                transformed = _rigid_com.translate_to_fractional_com(
                    molecule, intact, inverse_old, target_lattice
                )
            else:
                transformed = original.copy()
            wrap_shifts = np.zeros((len(molecule), 3), dtype=int)

            if wrap_mode == "centroid" and len(transformed):
                center_frac = transformed.mean(axis=0) @ inverse_new
                shifts = np.zeros(3, dtype=int)
                shifts[periodic] = np.floor(center_frac[periodic] + 1e-12).astype(int)
                transformed -= shifts @ target_lattice
                wrap_shifts[:] = shifts
            elif wrap_mode == "atom" and len(transformed):
                fractional = transformed @ inverse_new
                shifts = np.zeros_like(fractional, dtype=int)
                shifts[:, periodic] = np.floor(
                    fractional[:, periodic] + 1e-12
                ).astype(int)
                transformed -= shifts @ target_lattice
                wrap_shifts = shifts

            molecule.set_positions(transformed)
            molecule.set_cell(target_lattice)
            molecule.set_pbc(self.pbc)
            _strip_stale_frac_arrays(molecule)

            # Preserve the source image assignment and apply only the explicit
            # wrapping translation.  Inferring images by flooring Cartesian
            # coordinates in a sheared target cell can assign neighbouring
            # atoms to different images even for ``wrap_mode='none'``.
            # The source images count the old vectors, the wraps the new ones.
            image_shifts = (
                np.rint(original_image_shifts @ renumber).astype(int) - wrap_shifts
            )
            image_shifts[:, ~periodic] = 0
            if rigid_com:
                # Molecules cross faces as a whole, so source images no longer
                # describe the atoms: derive them from the new coordinates.
                image_shifts = np.zeros((len(molecule), 3), dtype=int)
                image_shifts[:, periodic] = np.floor(
                    (transformed @ inverse_new)[:, periodic] + 1e-12
                ).astype(int)
            molecule.set_array(KEY_IMAGE_SHIFT, image_shifts)

            if rigid_com:
                # set_positions honours ASE constraints, which would distort a
                # rigid body; assign the coordinates directly.
                molecule.positions = transformed
                _rigid_com.refresh_rigid_geometry(
                    molecule, transformed, image_shifts, bonds
                )
                # The body is contiguous, so no contact keeps a lattice
                # translation: the zero map leaves the new separations.
                _refresh_legacy_bond_records(molecule, original, np.zeros((3, 3)))
                molecule.chemical_entity = _rigid_com.reembed_chemical_entity(
                    molecule, target_lattice
                )
                continue

            # Refresh legacy records before graph geometry so a graph edge can
            # reuse the authoritative per-contact vector.  A graph is simple
            # and may contain only one of several periodic contacts, while
            # ``bond_records`` retains each image-specific contact.
            _refresh_legacy_bond_records(molecule, original, translation_map, renumber)
            molecule.chemical_entity = _entity_in_new_cell(
                molecule.chemical_entity,
                molecule.arrays.get(KEY_ATOM_ID, ()),
                wrap_shifts,
                renumber,
                position_map,
                target_lattice,
            )

            # Refresh cached graph geometry while retaining graph topology.
            if getattr(molecule, "_graph", None) is not None:
                global_indices = molecule.info.get("atom_indices")
                if global_indices is None:
                    global_indices = list(range(len(molecule)))
                global_indices = np.asarray(global_indices).tolist()
                global_to_local = {
                    int(global_index): local_index
                    for local_index, global_index in enumerate(global_indices)
                }

                # Match a graph edge to the legacy record of the same contact
                # when available.  This keeps the two public geometry views in
                # agreement even when the cached graph vector was stale.  An
                # edge's ``image_shift`` counts translations from the stored
                # coordinates, while ``right_image_shift`` counts them from the
                # producer's atom images, so records are keyed the edge's way.
                record_vectors = {}
                for raw in molecule.info.get("bond_records", ()):
                    try:
                        raw_left = int(raw["left"])
                        raw_right = int(raw["right"])
                        raw_vector = np.asarray(raw["vector"], dtype=float)
                        if raw_vector.shape != (3,):
                            continue
                        raw_left_local = global_to_local[raw_left]
                        raw_right_local = global_to_local[raw_right]
                    except (KeyError, TypeError, ValueError, IndexError):
                        continue
                    translation = raw_vector - (
                        transformed[raw_right_local] - transformed[raw_left_local]
                    )
                    raw_shift = np.rint(translation @ source_count_basis).astype(int)
                    if raw_left_local <= raw_right_local:
                        key = (
                            raw_left_local,
                            raw_right_local,
                            tuple(int(value) for value in raw_shift),
                        )
                        record_vectors[key] = raw_vector
                    else:
                        key = (
                            raw_right_local,
                            raw_left_local,
                            tuple(int(value) for value in -raw_shift),
                        )
                        record_vectors[key] = -raw_vector

                for first, second, edge_data in molecule._graph.edges(data=True):
                    # A cached vector and shift run from the lower local index
                    # to the higher one, however the edge is iterated.
                    left, right = sorted((int(first), int(second)))
                    edge_shift = np.asarray(
                        edge_data.get("image_shift", np.zeros(3, dtype=int)),
                        dtype=int,
                    )
                    if edge_shift.shape != (3,):
                        edge_shift = np.zeros(3, dtype=int)
                    # An edge's own translation follows the cell as a record's
                    # does, and its integer shift is rewritten in the new basis.
                    translation = edge_shift @ old_lattice @ translation_map
                    vector = record_vectors.get(
                        (left, right, tuple(int(value) for value in edge_shift))
                    )
                    if vector is None:
                        vector = transformed[right] - transformed[left] + translation
                    edge_data["vector"] = np.asarray(vector, dtype=float).copy()
                    edge_data["distance"] = float(np.linalg.norm(vector))
                    if "image_shift" in edge_data:
                        edge_data["image_shift"] = np.rint(
                            translation @ inverse_new
                        ).astype(int)

        _adopt_molecule_entities(result)

        result.metadata["cell_transform"] = {
            "source_hash": source_hash,
            "output_hash": _structure_hash(result),
            "matrix": basis_matrix.tolist(),
            "new_lattice": target_lattice.tolist(),
            "position_mode": position_mode,
            "wrap_mode": wrap_mode,
        }
        return result

    def get_lattice_vectors(self) -> np.ndarray:
        """
        Get the lattice vectors of the crystal.

        Returns
        -------
        np.ndarray
            3x3 array representing the lattice vectors as rows.
        """
        return self.lattice.copy()

    def get_lattice_parameters(self) -> Tuple[float, float, float, float, float, float]:
        """
        Calculate the lattice parameters (a, b, c, alpha, beta, gamma) of the crystal.

        Returns
        -------
        Tuple[float, float, float, float, float, float]
            Lattice parameters (a, b, c, alpha, beta, gamma) where:
            - a, b, c are the lengths of the lattice vectors in Angstroms
            - alpha, beta, gamma are the angles between the lattice vectors in degrees
        """
        # Get lattice vectors
        a_vec, b_vec, c_vec = self.lattice

        # Calculate lengths of lattice vectors
        a = np.linalg.norm(a_vec)
        b = np.linalg.norm(b_vec)
        c = np.linalg.norm(c_vec)

        # Calculate angles between lattice vectors
        alpha = np.arccos(np.dot(b_vec, c_vec) / (b * c))
        beta = np.arccos(np.dot(a_vec, c_vec) / (a * c))
        gamma = np.arccos(np.dot(a_vec, b_vec) / (a * b))

        # Convert angles from radians to degrees
        alpha_deg = np.degrees(alpha)
        beta_deg = np.degrees(beta)
        gamma_deg = np.degrees(gamma)

        return (a, b, c, alpha_deg, beta_deg, gamma_deg)

    def get_total_nodes(self) -> int:
        """
        Get the total number of atoms (nodes) across all molecules in the crystal.

        Returns
        -------
        int
            Total atom count.
        """
        return sum(len(mol) for mol in self.molecules)

    def get_total_edges(self) -> int:
        """
        Get the total number of bonds (edges) across all molecules in the crystal.
        Triggers graph construction for each molecule if not already built.

        Returns
        -------
        int
            Total edge count.
        """
        # Accessing .graph triggers _build_graph() if self._graph is None
        return sum(mol.graph.number_of_edges() for mol in self.molecules)

    def copy(self) -> "MolecularCrystal":
        """Return an independent crystal copy with all public metadata.

        Per-atom arrays (including crystallographic provenance and ADPs),
        molecule graphs, lattice data, calculator results, frame metadata, and
        extra ExtXYZ arrays are copied rather than shared.
        """
        import copy

        copied = MolecularCrystal(
            lattice=np.asarray(self.lattice, dtype=float).copy(),
            molecules=[molecule.copy() for molecule in self.molecules],
            pbc=tuple(bool(value) for value in self.pbc),
            formula_moiety=self.formula_moiety,
            disorder_provenance=copy.deepcopy(self.disorder_provenance),
            calc_results=copy.deepcopy(self._calc_results),
            metadata=copy.deepcopy(self.metadata),
            extra_arrays={
                key: np.asarray(value).copy()
                for key, value in self.extra_arrays.items()
            },
        )
        copied._set_chemistry(self._chemistry)
        return copied

    @property
    def chemistry(self):
        """Attached immutable :class:`CrystalChemistry`, when analysed."""
        return self._chemistry

    def _set_chemistry(self, chemistry) -> None:
        """Attach an immutable chemistry snapshot through the owning class."""
        self._chemistry = chemistry

    def _molecule_global_indices(self) -> List[List[int]]:
        """Return each molecule's indices in :meth:`to_ase` ordering."""
        n_total = self.get_total_nodes()
        saved = [molecule.info.get("atom_indices") for molecule in self.molecules]
        flat = [int(index) for indices in saved if indices is not None for index in indices]
        if (
            all(indices is not None for indices in saved)
            and len(flat) == n_total
            and set(flat) == set(range(n_total))
        ):
            return [[int(index) for index in indices] for indices in saved]

        result = []
        offset = 0
        for molecule in self.molecules:
            result.append(list(range(offset, offset + len(molecule))))
            offset += len(molecule)
        return result

    def get_site_records(self) -> List[SiteRecord]:
        """Return immutable, serialisable records for every crystal site.

        The result is sorted by ``global_index`` and is the supported public
        alternative to reading molecule ``arrays`` or ``info`` dictionaries.
        Missing displacement parameters are represented by ``None``.

        ``position - image_shift @ lattice`` is the source site from which the
        ``right_image_shift`` of :meth:`get_bond_records` counts. Bond records
        fix relative images only. Each connected component keeps the stored
        or inferred image of its first atom as its reference. Raises
        ``ValueError`` for malformed records, forbidden axes or conflicting
        image constraints. A vector from stale coordinates cannot constrain
        the images and is reported with a ``UserWarning``.
        """
        from ..constants.config import (
            KEY_ASSEMBLY,
            KEY_ATOM_ID,
            KEY_ASYM_ID,
            KEY_DISORDER_GROUP,
            KEY_FRAC_X,
            KEY_FRAC_Y,
            KEY_FRAC_Z,
            KEY_FORMAL_CHARGE,
            KEY_FORMAL_CHARGE_KNOWN,
            KEY_IMAGE_SHIFT,
            KEY_ISOTOPE,
            KEY_LABEL,
            KEY_OCCUPANCY,
            KEY_SITE_SYMMETRY_ORDER,
            KEY_SYM_OP_INDEX,
            KEY_U_CART,
            KEY_UISO,
        )

        records = []
        global_indices = self._molecule_global_indices()
        inv_lattice = np.linalg.pinv(np.asarray(self.lattice, dtype=float))
        periodic_axes = np.asarray(self.pbc, dtype=bool)

        for molecule_index, (molecule, molecule_globals) in enumerate(
            zip(self.molecules, global_indices)
        ):
            symbols = molecule.get_chemical_symbols()
            positions = np.asarray(molecule.get_positions(), dtype=float)
            arrays = molecule.arrays
            for local_index, global_index in enumerate(molecule_globals):
                def _array_value(key, default):
                    array = arrays.get(key)
                    return default if array is None else array[local_index]

                asym_value = int(_array_value(KEY_ASYM_ID, -1))
                sym_op_value = int(_array_value(KEY_SYM_OP_INDEX, -1))
                uiso_value = float(_array_value(KEY_UISO, np.nan))
                uiso = uiso_value if np.isfinite(uiso_value) else None

                raw_u_cart = np.asarray(
                    _array_value(KEY_U_CART, np.full(9, np.nan)), dtype=float
                )
                if raw_u_cart.size == 9 and np.all(np.isfinite(raw_u_cart)):
                    matrix = raw_u_cart.reshape(3, 3)
                    u_cart = tuple(
                        tuple(float(value) for value in row) for row in matrix
                    )
                else:
                    u_cart = None

                position = positions[local_index]
                fractional = position @ inv_lattice
                image_array = arrays.get(KEY_IMAGE_SHIFT)
                if image_array is not None:
                    raw_image = _checked_image_shift(
                        image_array[local_index], periodic_axes, f"Site {global_index}"
                    )
                elif all(key in arrays for key in (KEY_FRAC_X, KEY_FRAC_Y, KEY_FRAC_Z)):
                    source_fractional = np.array(
                        [
                            arrays[KEY_FRAC_X][local_index],
                            arrays[KEY_FRAC_Y][local_index],
                            arrays[KEY_FRAC_Z][local_index],
                        ],
                        dtype=float,
                    )
                    raw_image = np.rint(fractional - source_fractional).astype(int)
                    raw_image[~periodic_axes] = 0
                else:
                    raw_image = np.array(
                        [
                            int(np.floor(value + 1e-10)) if periodic else 0
                            for value, periodic in zip(fractional, self.pbc)
                        ],
                        dtype=int,
                    )
                label = str(_array_value(KEY_LABEL, symbols[local_index]))
                assembly = str(_array_value(KEY_ASSEMBLY, "")).strip()
                if assembly in {"", ".", "?"}:
                    assembly = None

                records.append(
                    SiteRecord(
                        site_id=str(_array_value(KEY_ATOM_ID, f"g{global_index}")),
                        global_index=int(global_index),
                        molecule_index=molecule_index,
                        local_index=local_index,
                        symbol=str(symbols[local_index]),
                        label=label,
                        isotope=(
                            None
                            if int(_array_value(KEY_ISOTOPE, 0)) <= 0
                            else int(_array_value(KEY_ISOTOPE, 0))
                        ),
                        formal_charge=(
                            None
                            if KEY_FORMAL_CHARGE not in arrays
                            or not bool(_array_value(KEY_FORMAL_CHARGE_KNOWN, True))
                            else int(_array_value(KEY_FORMAL_CHARGE, 0))
                        ),
                        cartesian_position_A=tuple(float(v) for v in position),
                        fractional_position=tuple(float(v) for v in fractional),
                        occupancy=float(_array_value(KEY_OCCUPANCY, 1.0)),
                        disorder_group=int(_array_value(KEY_DISORDER_GROUP, 0)),
                        disorder_assembly=assembly,
                        asym_index=None if asym_value < 0 else asym_value,
                        sym_op_index=None if sym_op_value < 0 else sym_op_value,
                        site_symmetry_order=int(
                            _array_value(KEY_SITE_SYMMETRY_ORDER, 1)
                        ),
                        image_shift=tuple(int(v) for v in raw_image),
                        uiso_A2=uiso,
                        u_cart_A2=u_cart,
                    )
                )

            if molecule.info.get("bond_records"):
                first = len(records) - len(molecule)
                guessed = np.array([record.image_shift for record in records[first:]])
                matched = _images_matching_records(
                    molecule,
                    molecule_globals,
                    guessed,
                    np.asarray(self.lattice, dtype=float),
                    self.pbc,
                )
                for index, image in enumerate(matched):
                    records[first + index] = replace(
                        records[first + index],
                        image_shift=tuple(int(value) for value in image),
                    )

        return sorted(records, key=lambda record: record.global_index)

    def get_bond_records(self) -> List[BondRecord]:
        """Return canonical intramolecular bonds with PBC provenance.

        This method is the supported public replacement for the historical
        ``molecule.info['bond_records']`` payload.  It also reconstructs the
        same contract after ASE/ExtXYZ round-trips where molecule ``info`` is
        intentionally not serialised.

        Every returned record has ``role`` set to ``"covalent"`` or
        ``"coordination"``.  A role stored with the neighbor-list edge is
        kept; otherwise the role is classified from the endpoint elements
        and the contact distance.
        """
        from .connectivity import resolve_bond_role

        site_records = {
            (record.molecule_index, record.local_index): record
            for record in self.get_site_records()
        }
        global_indices = self._molecule_global_indices()
        result = []

        for molecule_index, (molecule, molecule_globals) in enumerate(
            zip(self.molecules, global_indices)
        ):
            global_to_local = {
                int(global_index): local_index
                for local_index, global_index in enumerate(molecule_globals)
            }
            legacy_records = []
            legacy_pairs = set()
            seen_legacy = set()
            # Endpoint order defines the shift direction for non-self pairs.
            # Do not fold ``shift`` and ``-shift`` together: they can be
            # distinct contacts to different periodic images.
            for raw in molecule.info.get("bond_records", ()):
                try:
                    raw_left = int(raw["left"])
                    raw_right = int(raw["right"])
                    raw_shift = np.asarray(raw["right_image_shift"], dtype=int)
                    raw_vector = np.asarray(raw["vector"], dtype=float)
                    raw_role = raw["role"] if "role" in raw else None
                except (KeyError, TypeError, ValueError):
                    continue
                pair = frozenset((raw_left, raw_right))
                if pair.issubset(global_to_local):
                    left_global, right_global = sorted((raw_left, raw_right))
                    if raw_left != left_global:
                        raw_shift = -raw_shift
                        raw_vector = -raw_vector
                    key = (
                        left_global,
                        right_global,
                        tuple(int(value) for value in raw_shift),
                    )
                    if key in seen_legacy:
                        continue
                    seen_legacy.add(key)
                    legacy_pairs.add(pair)
                    legacy_records.append(
                        (left_global, right_global, raw_shift, raw_vector, raw_role)
                    )

            graph_pairs = {
                frozenset(
                    (
                        int(molecule_globals[int(first_local)]),
                        int(molecule_globals[int(second_local)]),
                    )
                )
                for first_local, second_local in molecule.graph.edges()
            }

            for left_global, right_global, right_shift, vector, raw_role in sorted(
                legacy_records,
                key=lambda item: (
                    item[0],
                    item[1],
                    tuple(int(value) for value in item[2]),
                ),
            ):
                left_local = global_to_local[left_global]
                right_local = global_to_local[right_global]
                left_site = site_records[(molecule_index, left_local)]
                right_site = site_records[(molecule_index, right_local)]
                distance_A = float(np.linalg.norm(vector))
                result.append(
                    BondRecord(
                        molecule_index=molecule_index,
                        left_local_index=left_local,
                        right_local_index=right_local,
                        left_global_index=left_global,
                        right_global_index=right_global,
                        left_asym_index=left_site.asym_index,
                        right_asym_index=right_site.asym_index,
                        right_image_shift=tuple(int(v) for v in right_shift),
                        vector_A=tuple(float(v) for v in vector),
                        distance_A=distance_A,
                        role=resolve_bond_role(
                            raw_role,
                            left_site.symbol,
                            right_site.symbol,
                            distance_A,
                        ),
                    )
                )

            # A finite unwrapped embedding cannot represent every edge in a
            # periodic network cycle simultaneously.  Retain the exact
            # neighbor-list edges stored by identify_molecules instead of
            # silently dropping those absent from CrystalMolecule.graph.
            for pair in sorted(
                graph_pairs - legacy_pairs,
                key=lambda item: tuple(sorted(item)),
            ):
                first_global, second_global = sorted(pair)
                first_local = global_to_local[first_global]
                second_local = global_to_local[second_global]
                if first_global <= second_global:
                    left_local, right_local = first_local, second_local
                    left_global, right_global = first_global, second_global
                else:
                    left_local, right_local = second_local, first_local
                    left_global, right_global = second_global, first_global

                left_site = site_records[(molecule_index, left_local)]
                right_site = site_records[(molecule_index, right_local)]
                # An edge's ``image_shift`` names the bonded image of the stored
                # atom, counted from the lower local index to the higher one.
                edge = molecule.graph[left_local][right_local]
                edge_shift = _checked_image_shift(
                    edge.get("image_shift", (0, 0, 0)),
                    np.asarray(self.pbc, dtype=bool),
                    f"Graph edge {left_global}-{right_global}",
                )
                if left_local > right_local:
                    edge_shift = -edge_shift
                right_shift = (
                    np.asarray(right_site.image_shift, dtype=int)
                    - np.asarray(left_site.image_shift, dtype=int)
                    + edge_shift
                )
                vector = (
                    np.asarray(molecule.positions[right_local], dtype=float)
                    - np.asarray(molecule.positions[left_local], dtype=float)
                    + edge_shift @ np.asarray(self.lattice, dtype=float)
                )
                distance_A = float(np.linalg.norm(vector))

                result.append(
                    BondRecord(
                        molecule_index=molecule_index,
                        left_local_index=left_local,
                        right_local_index=right_local,
                        left_global_index=left_global,
                        right_global_index=right_global,
                        left_asym_index=left_site.asym_index,
                        right_asym_index=right_site.asym_index,
                        right_image_shift=tuple(int(v) for v in right_shift),
                        vector_A=tuple(float(v) for v in vector),
                        distance_A=distance_A,
                        role=resolve_bond_role(
                            edge.get("role"),
                            left_site.symbol,
                            right_site.symbol,
                            distance_A,
                        ),
                    )
                )

        return sorted(
            result,
            key=lambda record: (
                record.molecule_index,
                record.left_global_index,
                record.right_global_index,
                record.right_image_shift,
            ),
        )

    def get_connectivity_report(self):
        """Return whether this crystal's bond graph is molecular or extended.

        The result is the translational rank of the signed neighbor-list
        graph, including coordination contacts.  ``regime`` is
        ``"molecular"`` when every component has rank 0 and ``"extended"``
        when any component has rank 1, 2, or 3 (chain, layer, or framework).
        A bond that only crosses a cell face to unwrap one finite molecule
        stays molecular.  Element symbols are not consulted.

        Renderers use ``regime`` for lattice versus molecular presentation
        and :attr:`BondRecord.role` for which edges to draw as sticks.
        """
        from .connectivity import build_connectivity_report

        return build_connectivity_report(
            self.get_bond_records(),
            len(self.molecules),
            tuple(bool(flag) for flag in self.pbc),
        )

    def summary(self) -> str:
        """
        Generate a summary of the crystal.

        Returns
        -------
        str
            Summary string describing the crystal.
        """
        summary_str = "MolecularCrystal:\n"
        summary_str += "  Lattice vectors:\n"
        for i, vec in enumerate(self.lattice):
            summary_str += f"    a{i+1}: [{vec[0]:.4f}, {vec[1]:.4f}, {vec[2]:.4f}]\n"
        summary_str += f"  Number of molecules: {len(self.molecules)}\n"
        summary_str += f"  PBC: {self.pbc}\n"

        total_atoms = sum(len(atoms) for atoms in self.molecules)
        summary_str += f"  Total atoms: {total_atoms}\n"

        return summary_str

    def get_unwrapped_molecules(self, max_atoms=None) -> List[CrystalMolecule]:
        """
        Reconstruct whole molecules across periodic boundaries to form continuous molecules.

        Uses robust bonding thresholds instead of hardcoded cutoffs to ensure consistency
        with molecule identification logic.

        Per-atom metadata arrays (occupancy, disorder_group, assembly, label,
        sym_op_index, asym_id, etc.) are preserved on the returned molecules.
        Stale CIF fractional-coordinate arrays (frac_x/y/z) are stripped
        because the unwrapped Cartesian positions no longer correspond to
        the original CIF fractional coordinates.
        """
        from ..analysis.interactions.bonding import get_bonding_threshold
        from .molecule import _strip_stale_frac_arrays
        from ..constants.config import KEY_IMAGE_SHIFT

        unwrapped_molecules = []

        for molecule in self.molecules:
            # 1. Build a lightweight bare Atoms for neighbor_list only.
            #    Using molecule.to_ase() would drop per-atom metadata; instead
            #    we create a minimal object with the crystal's lattice/PBC.
            bare = Atoms(
                symbols=molecule.get_chemical_symbols(),
                positions=molecule.get_positions(),
                cell=self.lattice,
                pbc=self.pbc,
            )

            symbols = bare.get_chemical_symbols()

            # 2. Use neighbor_list('D') to get exact vectors
            # Use a slightly larger cutoff to catch all potential bonds
            i_list, j_list, d_list, D_vectors = neighbor_list(
                "ijdD", bare, cutoff=DEFAULT_NEIGHBOR_CUTOFF
            )

            # 3. Build a temporary graph to traverse
            g = nx.Graph()
            g.add_nodes_from(range(len(bare)))

            # Add edges based on robust bonding threshold
            for k, (u, v, d_vec, dist) in enumerate(
                zip(i_list, j_list, D_vectors, d_list)
            ):
                if u < v:
                    # Calculate threshold dynamically
                    rad_u = (
                        get_atomic_radius(symbols[u])
                        if has_atomic_radius(symbols[u])
                        else 0.5
                    )
                    rad_v = (
                        get_atomic_radius(symbols[v])
                        if has_atomic_radius(symbols[v])
                        else 0.5
                    )
                    metal_u = is_metal_element(symbols[u])
                    metal_v = is_metal_element(symbols[v])

                    thresh = get_bonding_threshold(rad_u, rad_v, metal_u, metal_v)

                    # Use robust threshold check instead of hardcoded 2.5
                    if dist < thresh:
                        g.add_edge(u, v, vector=d_vec)

            # 4. BFS Traversal to unwrap
            positions, completed = unwrap_positions_along_bonds(
                g,
                range(len(bare)),
                bare.get_positions(),
                max_atoms=max_atoms,
            )

            # 5. Create new CrystalMolecule from a COPY of the original
            #    molecule (preserving all per-atom arrays), then overwrite
            #    positions with the unwrapped result.
            new_mol = molecule.copy()
            new_mol.set_positions(positions)
            new_mol.info["unwrap_completed"] = completed
            previous_positions = np.asarray(molecule.get_positions(), dtype=float)
            added_shifts = np.rint(
                (positions - previous_positions)
                @ np.linalg.inv(np.asarray(self.lattice, dtype=float))
            ).astype(int)
            if KEY_IMAGE_SHIFT in new_mol.arrays:
                new_mol.arrays[KEY_IMAGE_SHIFT] = (
                    np.asarray(new_mol.arrays[KEY_IMAGE_SHIFT], dtype=int)
                    + added_shifts
                )
            else:
                new_mol.set_array(KEY_IMAGE_SHIFT, added_shifts)

            # Strip stale CIF fractional coordinates — the unwrapped
            # Cartesian positions are no longer consistent with them.
            _strip_stale_frac_arrays(new_mol)

            unwrapped_molecule = CrystalMolecule(new_mol, self, check_pbc=False)
            unwrapped_molecules.append(unwrapped_molecule)

        return unwrapped_molecules

    def to_ase(self) -> Atoms:
        """
        Convert the MolecularCrystal to an ASE Atoms object.

        This method combines all molecules in the crystal into a single ASE Atoms object,
        preserving their positions and the crystal lattice.  A ``molecule_index``
        per-atom array is stored so that :meth:`from_ase_atoms` can reconstruct
        the original molecule partitioning exactly.

        All standard disorder metadata arrays (``occupancy``, ``disorder_group``,
        ``assembly``, ``label``) are propagated to the flat Atoms.
        Fully annotated finite chemical graphs are stored as versioned
        MCK-LN1 metadata. This preserves atom and bond identities, bond orders
        and stereo labels, but not source evidence, warnings, alternatives or
        coordinate embeddings. Unsupported or partial chemistry is marked so
        that :meth:`from_ase_atoms` refuses a misleading round trip.

        Returns
        -------
        Atoms
            An ASE Atoms object representing the entire crystal structure.
        """
        from ..constants.config import (
            KEY_ASSEMBLY, KEY_LABEL, KEY_U_CART, KEY_UISO,
        )

        n_total = sum(len(molecule) for molecule in self.molecules)
        indices_lists = [
            molecule.info.get("atom_indices")
            for molecule in self.molecules
        ]
        flat_indices = [
            int(index)
            for indices in indices_lists
            if indices is not None
            for index in indices
        ]
        can_restore_order = (
            n_total > 0
            and all(indices is not None for indices in indices_lists)
            and len(flat_indices) == n_total
            and set(flat_indices) == set(range(n_total))
        )

        # --- per-frame / per-atom arrays to propagate ---
        # All disorder metadata arrays are propagated to ensure extxyz
        # round-trip preserves the information needed for disorder resolution
        # without re-reading the original CIF file.
        # molecule_index is derived from the current molecule partition.
        # Never propagate a stale index carried by replicated source molecules.
        base_keys = {"numbers", "positions", "molecule_index"}
        string_disorder_keys = {KEY_ASSEMBLY, KEY_LABEL}
        all_custom_keys = sorted(
            {
                key
                for molecule in self.molecules
                for key in molecule.arrays.keys()
            }
            - base_keys
        )

        # Collect ALL per-atom arrays (string and numeric) in one pass.
        def _collect_arrays(key_list):
            """Return {key: values_list} for the given keys."""
            arrays = {k: ([None] * n_total if can_restore_order else [])
                      for k in key_list}
            return arrays

        all_arrays = _collect_arrays(all_custom_keys)

        if can_restore_order:
            symbols = [None] * n_total
            positions = np.zeros((n_total, 3), dtype=float)
            mol_idx = np.empty(n_total, dtype=int)
            for i_mol, (molecule, indices) in enumerate(zip(self.molecules, indices_lists)):
                molecule_symbols = molecule.get_chemical_symbols()
                molecule_positions = molecule.get_positions()
                for local_index, global_index in enumerate(indices):
                    global_index = int(global_index)
                    symbols[global_index] = molecule_symbols[local_index]
                    positions[global_index] = molecule_positions[local_index]
                    mol_idx[global_index] = i_mol
                for k in all_custom_keys:
                    arr = molecule.arrays.get(k)
                    if arr is not None:
                        for local_index, global_index in enumerate(indices):
                            all_arrays[k][int(global_index)] = arr[local_index]
        else:
            symbols = []
            positions = []
            mol_idx = np.empty(n_total, dtype=int)
            offset = 0
            for i_mol, molecule in enumerate(self.molecules):
                symbols.extend(molecule.get_chemical_symbols())
                positions.extend(molecule.get_positions())
                n = len(molecule)
                mol_idx[offset:offset + n] = i_mol
                for k in all_custom_keys:
                    arr = molecule.arrays.get(k)
                    if arr is not None:
                        all_arrays[k].extend(arr)
                    else:
                        all_arrays[k].extend([None] * n)
                offset += n

        atoms = Atoms(
            symbols=symbols, positions=positions, cell=self.lattice, pbc=self.pbc,
        )
        atoms.set_array("molecule_index", mol_idx)

        for key, values in self.extra_arrays.items():
            arr = np.asarray(values)
            if len(arr) != len(atoms):
                raise ValueError(
                    f"Extra array {key!r} has length {len(arr)}; "
                    f"expected {len(atoms)}."
                )
            atoms.set_array(key, arr.copy())

        # --- propagate per-atom arrays ---
        for k in all_custom_keys:
            vals = all_arrays[k]
            if k in {KEY_UISO, KEY_U_CART}:
                sample = next(value for value in vals if value is not None)
                missing = np.full(np.asarray(sample).shape, np.nan, dtype=float)
                vals = [
                    missing.copy() if value is None else np.asarray(value, dtype=float)
                    for value in vals
                ]
            elif not all(v is not None for v in vals):
                continue
            if k in string_disorder_keys:
                # Replace empty strings with "." to prevent ASE extxyz
                # column collapse (whitespace-split format cannot represent
                # empty string tokens).
                sanitised = [v if v else "." for v in vals]
                atoms.set_array(k, np.array(sanitised))
            else:
                arr = np.array(vals)
                atoms.set_array(k, arr.astype(arr.dtype))

        # --- crystal-level info ---
        atoms.info.update(self.metadata)
        from ._chemistry_metadata import CHEMISTRY_INFO_KEY, encode_finite_chemistry

        if CHEMISTRY_INFO_KEY in atoms.info:
            raise ValueError(f"reserved chemistry metadata key {CHEMISTRY_INFO_KEY!r}")
        chemistry_payload = encode_finite_chemistry(self, atoms)
        if chemistry_payload is not None:
            atoms.info[CHEMISTRY_INFO_KEY] = chemistry_payload
        if self.formula_moiety is not None:
            atoms.info["formula_moiety"] = self.formula_moiety
        if self.disorder_provenance is not None:
            import dataclasses
            if hasattr(self.disorder_provenance, "to_dict"):
                atoms.info["disorder_provenance"] = self.disorder_provenance.to_dict()
            elif dataclasses.is_dataclass(self.disorder_provenance):
                atoms.info["disorder_provenance"] = dataclasses.asdict(self.disorder_provenance)
            elif isinstance(self.disorder_provenance, dict):
                atoms.info["disorder_provenance"] = self.disorder_provenance
            else:
                atoms.info["disorder_provenance"] = str(self.disorder_provenance)

        # Ordinary simple graphs are reconstructed on import. Preserve full
        # provenance only when geometry cannot express every contact: it also
        # cannot tell the alternatives of a disordered site apart. Annotated
        # structures keep it too, so that bonds and records stay in step when
        # atoms are moved by lattice vectors.
        from ._supercell_periodic import crossing_contacts, has_disorder

        has_non_simple_bonds = False
        for molecule in self.molecules:
            seen_pairs = set()
            for raw in molecule.info.get("bond_records", ()):
                try:
                    left = int(raw["left"])
                    right = int(raw["right"])
                except (KeyError, TypeError, ValueError):
                    continue
                pair = (min(left, right), max(left, right))
                if left == right or pair in seen_pairs:
                    has_non_simple_bonds = True
                    break
                seen_pairs.add(pair)
            if has_non_simple_bonds:
                break
        # A contact across a cell boundary is not a short distance either.
        if (
            has_non_simple_bonds
            or any(map(has_disorder, self.molecules))
            or chemistry_payload is not None
            or crossing_contacts(self)
        ):
            bond_records = self.get_bond_records()
            if bond_records:
                atoms.info[KEY_BOND_CELL_INFO] = {
                    "cell": np.asarray(self.lattice).tolist(),
                    "pbc": np.asarray(self.pbc, dtype=bool).tolist(),
                }
            # The stable IDs find the atoms again after a reorder or deletion.
            atom_ids = atoms.arrays.get(KEY_ATOM_ID)
            atoms.info[KEY_BOND_RECORDS_INFO] = [
                {
                    "molecule_index": record.molecule_index,
                    "left": record.left_global_index,
                    "right": record.right_global_index,
                    "right_image_shift": list(record.right_image_shift),
                    "vector": list(record.vector_A),
                    "role": record.role,
                    **(
                        {}
                        if atom_ids is None
                        else {
                            "left_atom_id": str(atom_ids[record.left_global_index]),
                            "right_atom_id": str(atom_ids[record.right_global_index]),
                        }
                    ),
                }
                for record in bond_records
            ]

        # --- propagate calculator if attached ---
        if self._calc_results is not None:
            from ase.calculators.singlepoint import SinglePointCalculator
            atoms.calc = SinglePointCalculator(atoms, **self._calc_results)

        return atoms

    @classmethod
    def from_ase_atoms(cls, atoms: Atoms, bond_scale: float = 1.0) -> "MolecularCrystal":
        """
        Reconstruct a MolecularCrystal from a flat ASE Atoms object
        that was produced by :meth:`to_ase`.

        Requires a ``molecule_index`` per-atom array (int).  Falls back to
        :meth:`from_ase` (graph-based molecule identification) if the array
        is missing.

        A molecule without stored bond records, or whose atoms have left them,
        is bonded by distance. If a cell face splits it, as after
        ``atoms.wrap()``, the bonds across the face are kept as molecule graph
        edges with a lattice image shift. The coordinates are not changed.
        A contact that would close a period is omitted with a UserWarning.
        Keep the bond records from :meth:`to_ase` to preserve such contacts.

        Versioned finite-graph metadata from :meth:`to_ase` is validated
        against stable IDs, elements and the molecule partition before it is
        attached. Malformed, unsupported or inconsistent chemistry raises a
        ``ValueError``. The input ASE object is not modified.

        Parameters
        ----------
        atoms : Atoms
            ASE Atoms object, typically from :meth:`to_ase` or an extxyz frame.
        bond_scale : float, optional
            Multiplier for the element-pair distance thresholds of both direct
            and cross-boundary bonds. Stored contacts take precedence.

        Returns
        -------
        MolecularCrystal
        """
        from ._chemistry_metadata import (
            CHEMISTRY_INFO_KEY,
            attach_finite_chemistry,
            count_images_from_atoms,
            decode_finite_chemistry,
        )

        chemistry_payload = atoms.info.get(CHEMISTRY_INFO_KEY)
        decoded_chemistry = None
        if CHEMISTRY_INFO_KEY in atoms.info:
            decoded_chemistry = count_images_from_atoms(
                atoms,
                chemistry_payload,
                decode_finite_chemistry(atoms, chemistry_payload),
            )

        mol_idx = atoms.arrays.get("molecule_index")
        if mol_idx is None:
            return cls.from_ase(atoms, bond_scale=bond_scale)

        from ..constants.config import (
            KEY_OCCUPANCY, KEY_DISORDER_GROUP, KEY_ASSEMBLY,
            KEY_FRAC_X, KEY_FRAC_Y, KEY_FRAC_Z, KEY_IMAGE_SHIFT,
        )

        info = dict(atoms.info)
        serialized_bonds = info.pop(KEY_BOND_RECORDS_INFO, ())
        basis = info.pop(KEY_BOND_CELL_INFO, None)
        periodic = np.asarray(atoms.get_pbc(), dtype=bool)
        renumber = None
        if basis is not None and len(serialized_bonds):
            if not isinstance(basis, dict):
                raise ValueError("Invalid cell for serialized bond records.")
            source_cell = np.asarray(basis.get("cell"), dtype=float)
            source_periodic = np.asarray(basis.get("pbc"))
            if (
                source_cell.shape != (3, 3) or not np.isfinite(source_cell).all()
                or source_periodic.shape != (3,) or source_periodic.dtype != bool
            ):
                raise ValueError("Invalid cell or PBC for serialized bond records.")
            renumber = _bond_basis_change(
                source_cell, source_periodic, atoms.get_cell().array, periodic
            )
        calc = getattr(atoms, "calc", None)
        if renumber is not None:
            # The same cells have different integer labels in the new basis.
            # Work on a copy so even the caller's per-atom arrays stay intact.
            atoms = atoms.copy()
            if KEY_IMAGE_SHIFT in atoms.arrays:
                atoms.arrays[KEY_IMAGE_SHIFT] = atoms.arrays[KEY_IMAGE_SHIFT] @ renumber
            keys = (KEY_FRAC_X, KEY_FRAC_Y, KEY_FRAC_Z)
            if all(key in atoms.arrays for key in keys):
                fractional = np.column_stack([atoms.arrays[key] for key in keys])
                cartesian = fractional @ source_cell
                shifted = cartesian @ np.linalg.pinv(atoms.get_cell().array)
                atoms.arrays.update(zip(keys, shifted.T))

        n_mol = int(mol_idx.max()) + 1
        base_keys = {"numbers", "positions"}
        preserved_array_keys = [
            key
            for key in atoms.arrays.keys()
            if key not in base_keys
        ]
        molecules = []
        for i in range(n_mol):
            mask = mol_idx == i
            indices = np.where(mask)[0]
            sub_atoms = atoms[indices]
            # Normalize only the private slice: callers may reuse the source
            # ASE object for a subsequent ExtXYZ write.
            asm_arr = sub_atoms.arrays.get(KEY_ASSEMBLY)
            if asm_arr is not None:
                sub_atoms.set_array(
                    KEY_ASSEMBLY,
                    np.array([("" if value == "." else value) for value in asm_arr]),
                )
            mol = CrystalMolecule(sub_atoms, crystal=None, check_pbc=False)
            mol.info["atom_indices"] = indices.tolist()
            molecules.append(mol)

        info.pop(CHEMISTRY_INFO_KEY, None)
        valid_globals = [
            set(int(index) for index in molecule.info["atom_indices"])
            for molecule in molecules
        ]
        records_by_molecule = [[] for _ in molecules]
        ids = [str(value) for value in atoms.arrays.get(KEY_ATOM_ID, ())]
        index_of_id = (
            {value: index for index, value in enumerate(ids)}
            if len(set(ids)) == len(ids)
            else {}
        )
        for number, raw in enumerate(serialized_bonds):
            try:
                molecule_index = int(raw["molecule_index"])
                left = int(raw["left"])
                right = int(raw["right"])
                raw_shift = raw["right_image_shift"]
                vector = np.asarray(raw["vector"], dtype=float)
                raw_role = raw.get("role")
                if index_of_id and "left_atom_id" in raw:
                    left = index_of_id.get(str(raw["left_atom_id"]))
                    right = index_of_id.get(str(raw["right_atom_id"]))
                    if left is None or right is None:
                        continue  # An endpoint was deleted.
                    molecule_index = int(mol_idx[left])
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Malformed serialized bond record {number}.") from exc
            if not 0 <= molecule_index < len(molecules):
                continue
            if not {left, right}.issubset(valid_globals[molecule_index]):
                continue
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError(f"Malformed vector in serialized bond record {number}.")
            shift = _checked_image_shift(
                raw_shift, source_periodic if renumber is not None else periodic,
                f"Bond record {number}",
            )
            if renumber is not None:
                shift = shift @ renumber
            if left > right:
                left, right, shift, vector = right, left, -shift, -vector
            restored = {
                "left": left,
                "right": right,
                "right_image_shift": shift.tolist(),
                "vector": vector.tolist(),
            }
            if isinstance(raw_role, str) and raw_role in BOND_ROLES:
                restored["role"] = raw_role
            records_by_molecule[molecule_index].append(restored)
        from ._supercell_periodic import link_split_molecules, restore_contacts

        outcomes = []
        # Molecules whose bonds are perceived from their distances.
        perceived = []
        for index, (molecule, records) in enumerate(zip(molecules, records_by_molecule)):
            if not records:
                perceived.append(index)
                continue
            records.sort(
                key=lambda record: (
                    record["left"],
                    record["right"],
                    tuple(record["right_image_shift"]),
                )
            )
            outcomes.append(
                restore_contacts(
                    molecule,
                    records,
                    atoms.get_cell().array,
                    atoms.get_pbc(),
                    annotated=decoded_chemistry is not None,
                )
            )
            if outcomes[-1] == "geometry":
                perceived.append(index)
        link_split_molecules(atoms, mol_idx, molecules, perceived, bond_scale)
        for outcome, consequence in (
            ("followed", "their periodic contacts moved with the atoms"),
            ("geometry", "their bonds are perceived from geometry"),
        ):
            if outcomes.count(outcome):
                warnings.warn(
                    f"Stored bond records of {outcomes.count(outcome)} molecule(s) "
                    f"no longer match the coordinates; {consequence}.",
                    UserWarning,
                    stacklevel=2,
                )
        formula_moiety = info.pop("formula_moiety", None)
        disorder_provenance = info.pop("disorder_provenance", None)

        # --- extract calculator results ---
        calc_results = None
        if calc is not None and hasattr(calc, "results"):
            calc_results = dict(calc.results)

        crystal = cls(
            lattice=atoms.get_cell().array if np.array(atoms.get_cell()).ndim == 2
                     else atoms.get_cell().array,
            molecules=molecules,
            pbc=tuple(atoms.get_pbc()),
            formula_moiety=formula_moiety,
            disorder_provenance=disorder_provenance,
            calc_results=calc_results,
            metadata=info,
            extra_arrays={
                key: (
                    np.array([("" if value == "." else value) for value in atoms.arrays[key]])
                    if key == KEY_ASSEMBLY
                    else np.asarray(atoms.arrays[key]).copy()
                )
                for key in preserved_array_keys
                if key not in {"molecule_index", KEY_OCCUPANCY, KEY_DISORDER_GROUP}
            },
        )
        if decoded_chemistry is not None:
            attach_finite_chemistry(crystal, decoded_chemistry)
        return crystal
