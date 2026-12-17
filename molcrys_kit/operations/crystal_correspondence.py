"""Bounded variable-cell correspondence between two molecular crystals.

:func:`enumerate_crystal_correspondences` relates a source and a target crystal
whose cells may differ in setting and in shape. It answers four questions, one
per level, and keeps the alternatives at every level instead of choosing one:

1. **Cell.** Which integer change of basis ``B`` (``det B = +1``) makes
   ``B @ L_target`` close to ``L_source`` up to a rigid rotation? The entries of
   the enumerated changes are bounded between the Minkowski-reduced settings of
   the two cells, so writing either cell in another basis does not hide a match.
   Each candidate reports its Hencky strain, the rotation that aligns it with the
   source frame and the volume ratio.
2. **Molecule.** For one cell, which one-to-one assignment of source to target
   molecules is best, second best, and so on? The assignment is global, with the
   cost the fixed-cell planner uses, enumerated by Murty's partitioning.
3. **Atom.** For one molecule pair, which element-graph isomorphisms fit as well
   as the best one (to within a stated RMSD)? Symmetric molecules have several.
4. **Periodic image.** For one molecule pair, which lattice translations of the
   target molecule are about as close to the source as the nearest one?

The fixed-cell machinery of :mod:`molcrys_kit.operations.symmetry_path` is the
same code: the molecule fit, the lifting of bonded pieces, the assignment cost
and the correspondence types come from there. With equal cells and the identity
basis the first candidate is the correspondence that
:func:`~molcrys_kit.operations.symmetry_path.build_symmetry_path_plan` builds.

Nothing here selects a physical path. Candidates come in a deterministic order
(cell strain, then assignment cost) that is not a recommendation; every candidate
carries the diagnostics needed to rank them differently. Every bound is a
configuration value, and a search that reaches one reports it in
:class:`CorrespondenceSearchReport` rather than dropping candidates silently.
Unlike the fixed-cell planner this module never refuses a pair for failing the
rigid-reachability tolerance: it reports ``rigid_reachable`` and the errors.

Limits. Both crystals must be periodic along all three axes and contain the same
number of molecules (supercell relations are not searched). A molecule joined to
its own images by periodic contacts (a chain, layer or framework) is fitted only
in a cell that equals the source cell up to a rigid rotation, because its
contacts fix the period.
Molecules are compared by element and bond graph; stereochemistry is not
checked beyond the proper-rotation fit. ``MoleculeAlternatives.uniqueness``
is ``unknown`` when the atom-mapping search did not finish: a single
discovered solution is not a proof that it is the only one. This module is
not a complete crystal-correspondence solver.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import product
from typing import Sequence

import numpy as np

from ..constants.cell_correspondence import (
    CELL_CORRESPONDENCE_BASIS_ENTRY_LIMIT,
    CELL_CORRESPONDENCE_CONTACT_LATTICE_TOLERANCE_A,
    CELL_CORRESPONDENCE_IMAGE_WINDOW_A,
    CELL_CORRESPONDENCE_MAPPING_DEGENERACY_RMSD_A,
    CELL_CORRESPONDENCE_MAX_ASSIGNMENTS,
    CELL_CORRESPONDENCE_MAX_ATOM_MAPPINGS,
    CELL_CORRESPONDENCE_MAX_BASIS_COMBINATIONS,
    CELL_CORRESPONDENCE_MAX_BASIS_ENTRY,
    CELL_CORRESPONDENCE_MAX_CANDIDATES,
    CELL_CORRESPONDENCE_MAX_CELLS,
    CELL_CORRESPONDENCE_MAX_IMAGES,
    CELL_CORRESPONDENCE_MAX_ISOMORPHISMS,
    CELL_CORRESPONDENCE_MAX_STRAIN,
    CELL_CORRESPONDENCE_ORDER_DECIMALS,
)
from ..constants.symmetry_path import (
    AFFINE_METRIC_TOLERANCE,
    ASSIGNMENT_INFEASIBLE_COST,
    CORRESPONDENCE_DISTANCE_TOLERANCE_ANGSTROM,
)
from ..structures.crystal import MolecularCrystal
from ..structures.symmetry import LatticeBasisChange
from ..utils.lattice_mic import translations_within_cartesian
from ._correspondence_core import (
    PairFit,
    fit_molecule_pair,
    k_best_assignments,
    pair_cost,
    require_resolved_occupancy,
    rigid_geometry,
)
from ._path_core import minimum_image_displacement
from .interpolation import _iter_isomorphism_mappings, _iter_isomorphism_rmsds
from .symmetry_path import (
    AtomCorrespondence,
    CrystalCorrespondence,
    RigidReachabilityTolerance,
    SymmetryMoleculeMatch,
)

__all__ = [
    "CellBasisCandidate",
    "CellCorrespondenceConfig",
    "CellRejection",
    "CorrespondenceSearchReport",
    "CrystalCorrespondenceCandidate",
    "CrystalCorrespondenceSet",
    "MoleculeAlternatives",
    "apply_cell_basis",
    "enumerate_crystal_correspondences",
]

_ALL_PERIODIC = (True, True, True)
_ELEMENT_ORDER_IDENTITY = "element_order_identity"
_GRAPH_ISOMORPHISM = "element_graph_isomorphism"


def _is_real_scalar(value) -> bool:
    """A real number, not a boolean, a string or ``None``."""
    return np.ndim(value) == 0 and np.asarray(value).dtype.kind in "iuf"


def _positive_integer(value, name: str) -> int:
    if (
        not _is_real_scalar(value)
        or not np.isfinite(value)
        or int(value) != value
        or value < 1
    ):
        raise ValueError(f"{name} must be an integer >= 1")
    return int(value)


def _non_negative(value, name: str) -> float:
    if not _is_real_scalar(value) or not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return float(value)


def _basis_matrix(value) -> tuple[tuple[int, int, int], ...]:
    array = np.asarray(value, dtype=float)
    if array.shape != (3, 3) or not np.all(np.isfinite(array)):
        raise ValueError("a basis matrix must be a finite 3x3 matrix")
    rounded = np.rint(array)
    if not np.array_equal(array, rounded):
        raise ValueError("a basis matrix must be integer-valued")
    matrix = rounded.astype(int)
    if int(np.rint(np.linalg.det(matrix))) != 1:
        raise ValueError("a basis matrix must have determinant +1")
    return tuple(tuple(int(entry) for entry in row) for row in matrix)


@dataclass(frozen=True)
class CellCorrespondenceConfig:
    """Bounds and tolerances of the variable-cell correspondence search.

    ``max_basis_entry`` bounds the entries of an enumerated basis change between
    the Minkowski-reduced settings of the two cells (the reported ``basis``
    refers to the given settings and may have larger entries) and
    ``max_cell_strain`` the Hencky strain it may imply; ``max_cell_candidates``
    keeps the best cells. ``basis_matrices`` replaces the enumeration with an
    explicit list (each ``det = +1``); such cells are reported with their
    strain but are not filtered by it. ``max_assignments_per_cell`` bounds the
    molecule assignments kept per cell and ``max_candidates`` the candidates
    returned. ``max_atom_mappings`` and ``max_image_alternatives`` bound the
    alternatives reported for each matched molecule pair, and
    ``mapping_degeneracy_rmsd_angstrom`` and ``image_window_angstrom`` decide
    which count as equally good.
    """

    max_basis_entry: int = CELL_CORRESPONDENCE_MAX_BASIS_ENTRY
    max_cell_strain: float = CELL_CORRESPONDENCE_MAX_STRAIN
    max_cell_candidates: int = CELL_CORRESPONDENCE_MAX_CELLS
    basis_matrices: Sequence | None = None
    max_assignments_per_cell: int = CELL_CORRESPONDENCE_MAX_ASSIGNMENTS
    max_candidates: int = CELL_CORRESPONDENCE_MAX_CANDIDATES
    max_isomorphisms: int = CELL_CORRESPONDENCE_MAX_ISOMORPHISMS
    max_atom_mappings: int = CELL_CORRESPONDENCE_MAX_ATOM_MAPPINGS
    mapping_degeneracy_rmsd_angstrom: float = (
        CELL_CORRESPONDENCE_MAPPING_DEGENERACY_RMSD_A
    )
    max_image_alternatives: int = CELL_CORRESPONDENCE_MAX_IMAGES
    image_window_angstrom: float = CELL_CORRESPONDENCE_IMAGE_WINDOW_A
    correspondence_tolerance_angstrom: float = (
        CORRESPONDENCE_DISTANCE_TOLERANCE_ANGSTROM
    )
    tolerance: RigidReachabilityTolerance = field(
        default_factory=RigidReachabilityTolerance
    )
    allow_partial_occupancy: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.allow_partial_occupancy, (bool, np.bool_)):
            raise ValueError("allow_partial_occupancy must be True or False")
        entry = _positive_integer(self.max_basis_entry, "max_basis_entry")
        if entry > CELL_CORRESPONDENCE_BASIS_ENTRY_LIMIT:
            raise ValueError(
                "max_basis_entry must not exceed "
                f"{CELL_CORRESPONDENCE_BASIS_ENTRY_LIMIT}"
            )
        object.__setattr__(self, "max_basis_entry", entry)
        for name in (
            "max_cell_candidates",
            "max_assignments_per_cell",
            "max_candidates",
            "max_isomorphisms",
            "max_atom_mappings",
            "max_image_alternatives",
        ):
            object.__setattr__(self, name, _positive_integer(getattr(self, name), name))
        for name in (
            "max_cell_strain",
            "mapping_degeneracy_rmsd_angstrom",
            "image_window_angstrom",
            "correspondence_tolerance_angstrom",
        ):
            object.__setattr__(self, name, _non_negative(getattr(self, name), name))
        if self.basis_matrices is not None:
            matrices = tuple(_basis_matrix(item) for item in self.basis_matrices)
            if not matrices:
                raise ValueError("basis_matrices must not be empty")
            object.__setattr__(self, "basis_matrices", matrices)

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["basis_matrices"] = (
            None
            if self.basis_matrices is None
            else [[list(row) for row in matrix] for matrix in self.basis_matrices]
        )
        return payload


@dataclass(frozen=True)
class CellBasisCandidate:
    """One candidate setting of the target cell.

    ``basis`` is the integer change of basis, ``L_candidate = B @ L_target``.
    ``lattice_rotation`` is the proper rotation ``Q`` for which
    ``aligned_lattice = L_candidate @ Q.T`` is the candidate cell expressed in
    the source Cartesian frame; a target position ``x`` becomes ``x @ Q.T``
    there. ``principal_strains`` are the ascending logarithms of the singular
    values of the deformation gradient, and ``strain_norm`` is their Euclidean
    norm (the Hencky strain, invariant under rotation of either cell).
    ``within_strain_tolerance`` is false only for an explicitly supplied basis.
    """

    rank: int
    basis: LatticeBasisChange
    aligned_lattice: np.ndarray
    lattice_rotation: np.ndarray
    principal_strains: np.ndarray
    strain_norm: float
    volume_ratio: float
    within_strain_tolerance: bool = True

    def __post_init__(self) -> None:
        for name, shape in (
            ("aligned_lattice", (3, 3)),
            ("lattice_rotation", (3, 3)),
            ("principal_strains", (3,)),
        ):
            value = np.asarray(getattr(self, name), dtype=float).copy()
            if value.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @property
    def matrix(self) -> np.ndarray:
        return self.basis.matrix

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "basis_matrix": np.rint(self.basis.matrix).astype(int).tolist(),
            "aligned_lattice": self.aligned_lattice.tolist(),
            "lattice_rotation": self.lattice_rotation.tolist(),
            "principal_strains": self.principal_strains.tolist(),
            "strain_norm": self.strain_norm,
            "volume_ratio": self.volume_ratio,
            "within_strain_tolerance": self.within_strain_tolerance,
        }


@dataclass(frozen=True)
class MoleculeAlternatives:
    """Atom-mapping and periodic-image alternatives of one matched molecule pair.

    ``atom_mappings`` lists the element-graph isomorphisms whose centred RMSD is
    within the degeneracy bound of the best one, the mapping chosen in the
    match first, at most ``max_atom_mappings`` of them. ``atom_mapping_count``
    is how many such mappings were discovered. It is the total only when
    ``atom_mapping_count_complete`` is true; a search that stopped at
    ``max_isomorphisms`` leaves a prefix, not a total.
    ``atom_mappings_truncated`` is true when ``atom_mappings`` is not that
    discovered set: the isomorphism search stopped at ``max_isomorphisms``,
    or ``max_atom_mappings`` omitted mappings that were found.
    ``atom_mapping_search_truncated`` is only the first of those.
    A molecule joined by periodic contacts is fitted under those contacts and
    its other graph isomorphisms are not listed
    (``atom_mappings_enumerated`` is false). ``image_shifts`` are the integer
    translations of the target molecule, in the candidate basis, whose
    centre-of-mass displacement from the source exceeds the shortest by at most
    the window, the shortest first, with their displacement lengths.

    ``uniqueness`` is ``unique`` only when that mapping search finished and
    exactly one legal mapping and one image were found, ``ambiguous`` when
    more than one was found, and ``unknown`` when the search did not finish.
    ``is_unique`` is true only for ``unique``.
    """

    source_molecule_index: int
    target_molecule_index: int
    atom_mappings: tuple[AtomCorrespondence, ...]
    atom_mapping_count: int
    atom_mappings_truncated: bool
    atom_mappings_enumerated: bool
    atom_mapping_search_truncated: bool
    image_shifts: tuple[tuple[int, int, int], ...]
    image_displacements_angstrom: tuple[float, ...]
    image_count: int
    images_truncated: bool

    @property
    def atom_mapping_count_complete(self) -> bool:
        """True when ``atom_mapping_count`` is the total, not a discovered prefix."""
        return self.atom_mappings_enumerated and not self.atom_mapping_search_truncated

    @property
    def uniqueness(self) -> str:
        """``unique``, ``ambiguous``, or ``unknown``.

        Finding more than one legal mapping or image is enough to call the
        pair ambiguous. A single discovered solution is unique only when the
        atom-mapping search finished. An unfinished search with one solution
        is unknown: not having listed another solution is not a proof that
        none exists.

        When the isomorphism search stopped at ``max_isomorphisms``,
        ``ambiguous`` means more than one mapping in that prefix lies within
        the degeneracy window of the best RMSD seen so far. An unseen
        isomorphism can fit better and leave those mappings outside the window
        of the true optimum. It does not certify that the global optimum is
        degenerate. See :attr:`ambiguity_evidence`.
        """
        if self.atom_mapping_count > 1 or self.image_count > 1:
            return "ambiguous"
        if self.atom_mapping_count_complete and self.image_count == 1:
            return "unique"
        return "unknown"

    @property
    def is_unique(self) -> bool:
        """True only after a finished search with one legal mapping and one image."""
        return self.uniqueness == "unique"

    @property
    def ambiguity_evidence(self) -> str:
        """Scope of an ``ambiguous`` result.

        ``complete_search``: the atom-mapping search finished, so more than
        one legal mapping or image was established.
        ``discovered_prefix``: the search stopped at ``max_isomorphisms`` and
        more than one mapping in that prefix is near the best RMSD seen so
        far. That is not evidence that the global optimum is degenerate.
        ``not_ambiguous``: the pair is unique or unknown.
        """
        if self.uniqueness != "ambiguous":
            return "not_ambiguous"
        if self.atom_mapping_search_truncated:
            return "discovered_prefix"
        return "complete_search"

    def to_dict(self) -> dict:
        return {
            "source_molecule_index": self.source_molecule_index,
            "target_molecule_index": self.target_molecule_index,
            "atom_mappings": [
                {
                    "source_to_target": item.source_to_target.tolist(),
                    "method": item.method,
                    "proper_fit_rmsd_angstrom": item.proper_fit_rmsd_angstrom,
                }
                for item in self.atom_mappings
            ],
            "atom_mapping_count": self.atom_mapping_count,
            "atom_mappings_truncated": self.atom_mappings_truncated,
            "atom_mappings_enumerated": self.atom_mappings_enumerated,
            "atom_mapping_search_truncated": self.atom_mapping_search_truncated,
            "atom_mapping_count_complete": self.atom_mapping_count_complete,
            "uniqueness": self.uniqueness,
            "is_unique": self.is_unique,
            "ambiguity_evidence": self.ambiguity_evidence,
            "image_shifts": [list(shift) for shift in self.image_shifts],
            "image_displacements_angstrom": list(self.image_displacements_angstrom),
            "image_count": self.image_count,
            "images_truncated": self.images_truncated,
        }


@dataclass(frozen=True)
class CrystalCorrespondenceCandidate:
    """One cell, one molecule assignment, and the diagnostics that qualify it.

    ``correspondence`` is the type the fixed-cell planner produces. Its
    ``proper_rotation`` is the rotation of the source molecule relative to the
    cell (the cell's own alignment ``Q`` is applied), ``com_translation_cartesian``
    is measured in the mean of the source lattice and the aligned candidate
    lattice, and ``target_image_shift_fractional`` counts translations in the
    candidate basis. ``assignment_cost_gap`` is the cost above the best
    assignment of the same cell. ``rigid_reachable`` states whether every pair
    meets the rigid tolerance; the candidate is reported either way.
    """

    rank: int
    cell: CellBasisCandidate
    assignment_rank: int
    assignment_cost: float
    assignment_cost_gap: float
    correspondence: CrystalCorrespondence
    alternatives: tuple[MoleculeAlternatives, ...]
    rigid_reachable: bool
    max_mass_weighted_rmsd_angstrom: float
    max_bond_relative_error: float
    max_com_displacement_angstrom: float

    @property
    def ambiguous_molecules(self) -> tuple[int, ...]:
        """Source molecules with more than one legal mapping or image."""
        return tuple(
            item.source_molecule_index
            for item in self.alternatives
            if item.uniqueness == "ambiguous"
        )

    @property
    def unresolved_molecules(self) -> tuple[int, ...]:
        """Source molecules whose search did not establish uniqueness."""
        return tuple(
            item.source_molecule_index
            for item in self.alternatives
            if item.uniqueness == "unknown"
        )

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "cell": self.cell.to_dict(),
            "assignment_rank": self.assignment_rank,
            "assignment_cost": self.assignment_cost,
            "assignment_cost_gap": self.assignment_cost_gap,
            "rigid_reachable": self.rigid_reachable,
            "max_mass_weighted_rmsd_angstrom": self.max_mass_weighted_rmsd_angstrom,
            "max_bond_relative_error": self.max_bond_relative_error,
            "max_com_displacement_angstrom": self.max_com_displacement_angstrom,
            "molecule_matches": [
                {
                    "source_molecule_index": match.source_molecule_index,
                    "target_molecule_index": match.target_molecule_index,
                    "source_to_target": match.atom_correspondence.source_to_target.tolist(),
                    "mapping_method": match.atom_correspondence.method,
                    "proper_fit_rmsd_angstrom": (
                        match.atom_correspondence.proper_fit_rmsd_angstrom
                    ),
                    "target_image_shift": match.target_image_shift_fractional.tolist(),
                    "proper_rotation": match.proper_rotation.tolist(),
                    "com_translation_cartesian": match.com_translation_cartesian.tolist(),
                    "mass_weighted_rmsd_angstrom": match.mass_weighted_rmsd_angstrom,
                    "max_bond_relative_error": match.max_bond_relative_error,
                }
                for match in self.correspondence.molecule_matches
            ],
            "alternatives": [item.to_dict() for item in self.alternatives],
        }


@dataclass(frozen=True)
class CellRejection:
    """A candidate cell that produced no molecule assignment, and why."""

    cell_rank: int
    reason: str


@dataclass(frozen=True)
class CorrespondenceSearchReport:
    """What the search examined, and where a bound ended it.

    ``cells_within_strain_tolerance`` counts cells whose Hencky strain is
    within ``max_cell_strain``. An explicit basis that exceeds the bound is
    still evaluated, and is not included in this count.
    ``cells_truncated`` is true when more cells met the strain bound than
    ``max_cell_candidates`` allowed; ``assignments_truncated_cells`` lists the
    cell ranks that had more feasible assignments than
    ``max_assignments_per_cell``; ``candidates_truncated`` is true when more
    candidates were found than ``max_candidates`` returned. Any of the three
    means the candidate list is not the whole family.
    """

    basis_combinations_examined: int
    cells_within_strain_tolerance: int
    cells_evaluated: int
    cells_truncated: bool
    cell_rejections: tuple[CellRejection, ...]
    assignments_truncated_cells: tuple[int, ...]
    candidates_found: int
    candidates_returned: int
    candidates_truncated: bool

    @property
    def truncated(self) -> bool:
        return (
            self.cells_truncated
            or bool(self.assignments_truncated_cells)
            or self.candidates_truncated
        )

    def to_dict(self) -> dict:
        return {
            "basis_combinations_examined": self.basis_combinations_examined,
            "cells_within_strain_tolerance": self.cells_within_strain_tolerance,
            "cells_evaluated": self.cells_evaluated,
            "cells_truncated": self.cells_truncated,
            "cell_rejections": [
                {"cell_rank": item.cell_rank, "reason": item.reason}
                for item in self.cell_rejections
            ],
            "assignments_truncated_cells": list(self.assignments_truncated_cells),
            "candidates_found": self.candidates_found,
            "candidates_returned": self.candidates_returned,
            "candidates_truncated": self.candidates_truncated,
            "truncated": self.truncated,
        }


@dataclass(frozen=True)
class CrystalCorrespondenceSet:
    """Bounded, ordered candidates with the report of the search that found them.

    The order is deterministic (cell strain, then assignment cost; cells passed
    in ``basis_matrices`` keep the caller's order) and is not a recommendation;
    ``candidates`` may be empty.
    """

    candidates: tuple[CrystalCorrespondenceCandidate, ...]
    report: CorrespondenceSearchReport
    config: CellCorrespondenceConfig
    source_lattice: np.ndarray
    target_lattice: np.ndarray

    def __post_init__(self) -> None:
        for name in ("source_lattice", "target_lattice"):
            value = np.asarray(getattr(self, name), dtype=float).copy()
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict:
        return {
            "config": self.config.to_dict(),
            "source_lattice": self.source_lattice.tolist(),
            "target_lattice": self.target_lattice.tolist(),
            "report": self.report.to_dict(),
            "candidates": [item.to_dict() for item in self.candidates],
        }


def apply_cell_basis(
    crystal: MolecularCrystal, cell: CellBasisCandidate | LatticeBasisChange | Sequence
) -> MolecularCrystal:
    """Return ``crystal`` described in the candidate basis, atoms unmoved.

    This is :meth:`MolecularCrystal.transform_cell` with ``wrap_mode="none"``:
    Cartesian positions stay where they are, and the image shifts of sites,
    bonds and chemistry are renumbered in the new basis. The identity basis
    returns a copy.
    """
    if isinstance(cell, CellBasisCandidate):
        matrix = cell.basis.matrix
    elif isinstance(cell, LatticeBasisChange):
        matrix = cell.matrix
    else:
        matrix = cell
    integer = np.array(_basis_matrix(matrix), dtype=float)
    if np.array_equal(integer, np.eye(3)):
        return crystal.copy()
    return crystal.transform_cell(matrix=integer, wrap_mode="none")


def _cell_geometry(
    source_lattice: np.ndarray, target_lattice: np.ndarray, matrix: np.ndarray
):
    """Return the aligned lattice, rotation, principal strains and volume ratio."""
    lattice = matrix @ target_lattice
    deformation = np.linalg.solve(source_lattice, lattice)
    left, singular, right = np.linalg.svd(deformation)
    rotation = left @ right
    if np.linalg.det(rotation) < 0:
        raise ValueError("cell candidate reverses handedness")
    return (
        lattice @ rotation.T,
        rotation,
        np.log(np.sort(singular)),
        float(np.linalg.det(lattice) / np.linalg.det(source_lattice)),
    )


def _identity_distance(matrix: np.ndarray) -> int:
    return int(np.abs(matrix - np.eye(3, dtype=int)).sum())


def _reduced_setting(lattice: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Minkowski-reduced rows and the ``U`` with ``det U = +1`` and ``rows = U @ lattice``."""
    from ase.geometry import minkowski_reduce

    _, operation = minkowski_reduce(lattice, pbc=True)
    operation = np.rint(operation).astype(int)
    if np.linalg.det(operation) < 0:
        operation = -operation
    return operation @ lattice, operation


def _enumerate_bases(
    source_lattice: np.ndarray,
    target_lattice: np.ndarray,
    config: CellCorrespondenceConfig,
):
    """List ``(matrix, strain)`` pairs of the bases within the strain bound.

    The search runs between the Minkowski-reduced settings of the two cells, so
    its result does not depend on the bases they were written in. Each row of the
    reduced change is an integer vector with bounded entries whose length in the
    reduced target lattice is within ``exp(max_cell_strain)`` of the matching
    reduced source vector: no deformation with a Hencky strain below the bound
    changes a vector by more. Triples of such rows with ``det = +1`` are compared
    by the full strain, the generalized eigenvalues of the two metric tensors,
    and are then expressed in the given settings.
    """
    source_lattice, source_operation = _reduced_setting(source_lattice)
    target_lattice, target_operation = _reduced_setting(target_lattice)
    back = np.rint(np.linalg.inv(source_operation)).astype(int)
    bound = config.max_basis_entry
    vectors = np.array(list(product(range(-bound, bound + 1), repeat=3)), dtype=int)
    vectors = vectors[np.any(vectors != 0, axis=1)]
    lengths = np.linalg.norm(vectors @ target_lattice, axis=1)
    limit = float(np.exp(config.max_cell_strain))
    choices = []
    for reference in np.linalg.norm(source_lattice, axis=1):
        choices.append(
            np.flatnonzero(
                (lengths <= reference * limit) & (lengths >= reference / limit)
            )
        )
    combinations = int(np.prod([len(item) for item in choices], dtype=float))
    if combinations > CELL_CORRESPONDENCE_MAX_BASIS_COMBINATIONS:
        raise ValueError(
            f"the cell search would examine {combinations} basis combinations, more "
            f"than {CELL_CORRESPONDENCE_MAX_BASIS_COMBINATIONS}; lower "
            "max_basis_entry or max_cell_strain, or pass basis_matrices"
        )
    if combinations == 0:
        return [], 0
    grids = [grid.ravel() for grid in np.meshgrid(*choices, indexing="ij")]
    matrices = np.stack([vectors[grid] for grid in grids], axis=1)
    matrices = matrices[np.rint(np.linalg.det(matrices)).astype(int) == 1]
    if not len(matrices):
        return [], combinations
    lattices = matrices @ target_lattice
    source_metric = source_lattice @ source_lattice.T
    factor_inverse = np.linalg.inv(np.linalg.cholesky(source_metric))
    reduced = (
        factor_inverse @ (lattices @ lattices.transpose(0, 2, 1)) @ factor_inverse.T
    )
    strain = 0.5 * np.log(np.linalg.eigvalsh(reduced))
    norms = np.sqrt(np.sum(strain**2, axis=1))
    found = [
        (back @ matrices[index] @ target_operation, float(norms[index]))
        for index in np.flatnonzero(norms <= config.max_cell_strain)
    ]
    return found, combinations


def _candidate_cells(source_lattice, target_lattice, config):
    """Ordered cell candidates, the count within tolerance, the work done."""
    if config.basis_matrices is not None:
        explicit = [np.array(matrix, dtype=int) for matrix in config.basis_matrices]
        cells = []
        for rank, matrix in enumerate(explicit):
            aligned, rotation, strains, volume = _cell_geometry(
                source_lattice, target_lattice, matrix
            )
            norm = float(np.linalg.norm(strains))
            cells.append(
                CellBasisCandidate(
                    rank,
                    LatticeBasisChange(matrix),
                    aligned,
                    rotation,
                    strains,
                    norm,
                    volume,
                    within_strain_tolerance=norm <= config.max_cell_strain,
                )
            )
        within = sum(bool(cell.within_strain_tolerance) for cell in cells)
        return cells, within, len(cells)
    found, examined = _enumerate_bases(source_lattice, target_lattice, config)
    found.sort(
        key=lambda item: (
            round(item[1], CELL_CORRESPONDENCE_ORDER_DECIMALS),
            _identity_distance(item[0]),
            tuple(int(value) for value in item[0].ravel()),
        )
    )
    cells = []
    for rank, (matrix, _) in enumerate(found[: config.max_cell_candidates]):
        aligned, rotation, strains, volume = _cell_geometry(
            source_lattice, target_lattice, matrix
        )
        cells.append(
            CellBasisCandidate(
                rank,
                LatticeBasisChange(matrix),
                aligned,
                rotation,
                strains,
                float(np.linalg.norm(strains)),
                volume,
            )
        )
    return cells, len(found), examined


def _validate_endpoints(source, target, config) -> None:
    if not source.molecules or len(source.molecules) != len(target.molecules):
        raise ValueError(
            "source and target must contain the same, nonzero number of molecules"
        )
    for label, crystal in (("source", source), ("target", target)):
        if tuple(bool(flag) for flag in crystal.pbc) != _ALL_PERIODIC:
            raise ValueError(
                f"variable-cell correspondence needs a {label} that is periodic "
                "along all three axes; use build_symmetry_path_plan for open axes"
            )
        lattice = np.asarray(crystal.lattice, dtype=float)
        if lattice.shape != (3, 3) or not np.all(np.isfinite(lattice)):
            raise ValueError(f"{label} lattice must be a finite 3 by 3 matrix")
        if np.linalg.det(lattice) <= 0:
            raise ValueError(f"{label} lattice must be right-handed and nonsingular")
        require_resolved_occupancy(crystal, config.allow_partial_occupancy, label)
        if not all(np.isfinite(item.positions).all() for item in crystal.molecules):
            raise ValueError(f"{label} atom positions must be finite")


def _mean_lattice_displacement(
    source_com, target_com, source_inverse, target_inverse, mean_lattice
):
    """Minimum-image COM displacement and shift, measured in the mean lattice."""
    fractional = target_com @ target_inverse - source_com @ source_inverse
    delta = fractional @ mean_lattice
    vector, shift = minimum_image_displacement(delta, mean_lattice, _ALL_PERIODIC)
    return delta, np.asarray(vector, dtype=float), shift


def _atom_alternatives(source, target, fit: PairFit, has_contacts, config):
    """Mappings as good as the chosen one, and whether the search was cut short."""
    primary = AtomCorrespondence(fit.mapping, _GRAPH_ISOMORPHISM, fit.unweighted_rmsd)
    cap = config.max_isomorphisms
    if has_contacts:
        probe = 0
        for _ in _iter_isomorphism_mappings(source.get_graph(), target.get_graph()):
            probe += 1
            if probe > cap:
                break
        search_truncated = probe > cap
        return (primary,), 1, search_truncated, False, search_truncated
    ranked = list(_iter_isomorphism_rmsds(source, target, max_isomorphisms=cap + 1))
    truncated = len(ranked) > cap
    ranked = ranked[:cap]
    if not ranked:
        identity = AtomCorrespondence(
            fit.mapping, _ELEMENT_ORDER_IDENTITY, fit.unweighted_rmsd
        )
        return (identity,), 1, False, True, False
    best = min(rmsd for _, rmsd in ranked)
    close = [
        (order, rmsd)
        for order, rmsd in ranked
        if rmsd <= best + config.mapping_degeneracy_rmsd_angstrom
        and not np.array_equal(order, fit.mapping)
    ]
    close.sort(key=lambda item: (round(item[1], 12), tuple(item[0].tolist())))
    others = [
        AtomCorrespondence(order, _GRAPH_ISOMORPHISM, float(rmsd))
        for order, rmsd in close
    ]
    count = 1 + len(others)
    returned = (primary, *others[: config.max_atom_mappings - 1])
    # ``truncated`` here is the isomorphism-search cap. A shorter returned
    # tuple is a separate cut: the count can still be the total.
    list_truncated = truncated or len(returned) < count
    return returned, count, list_truncated, True, truncated


def _image_alternatives(delta, mean_lattice, vector, shift, config):
    """Translations whose displacement is within the window of the shortest."""
    radius = float(np.linalg.norm(vector)) + config.image_window_angstrom
    found = {
        tuple(int(v) for v in item)
        for item in translations_within_cartesian(
            delta, mean_lattice, _ALL_PERIODIC, radius + AFFINE_METRIC_TOLERANCE
        )
    }
    primary = tuple(int(v) for v in shift)
    found.add(primary)

    def length(image):
        return float(np.linalg.norm(delta + np.asarray(image) @ mean_lattice))

    others = sorted(
        (item for item in found if item != primary),
        key=lambda item: (round(length(item), 9), item),
    )
    ordered = [primary, *others]
    kept = ordered[: config.max_image_alternatives]
    return (
        tuple(kept),
        tuple(length(item) for item in kept),
        len(ordered),
        len(ordered) > config.max_image_alternatives,
    )


@dataclass
class _PairEvaluation:
    fit: PairFit
    delta: np.ndarray
    vector: np.ndarray
    shift: tuple[int, int, int]
    has_contacts: bool


@dataclass
class _CellTarget:
    """The target molecules and contacts as seen in one candidate basis."""

    geometry: MolecularCrystal
    contacts: dict
    lattice: np.ndarray
    #: Rotation still to be applied to a fitted rotation to express it in the
    #: source frame; the identity when ``geometry`` is already in that frame.
    rotation: np.ndarray
    #: False when ``geometry`` was turned for this cell, so fits are not reused.
    reusable: bool = True
    reason: str | None = None


def _cell_target(
    cell: CellBasisCandidate,
    source,
    target,
    target_fit,
    target_contacts,
    has_contacts: bool,
) -> _CellTarget:
    """Describe the target in a candidate basis, or say why it cannot be used.

    Without periodic contacts the lifted molecules do not depend on the basis,
    only the lattice does. Molecules joined by periodic contacts keep their
    period only in a cell equal to the source cell up to a rigid rotation. They
    are read from the crystal transformed into that basis and, when the target
    frame is rotated, turned into the source frame, where the periods are fitted.
    """
    matrix = np.rint(cell.basis.matrix)
    lattice = matrix @ np.asarray(target.lattice, dtype=float)
    turn = cell.lattice_rotation
    if not has_contacts:
        return _CellTarget(target_fit, target_contacts, lattice, turn)

    def is_source_cell(candidate) -> bool:
        return np.allclose(
            candidate,
            source.lattice,
            rtol=0.0,
            atol=CELL_CORRESPONDENCE_CONTACT_LATTICE_TOLERANCE_A,
        )

    if not is_source_cell(cell.aligned_lattice):
        return _CellTarget(
            target_fit,
            target_contacts,
            lattice,
            turn,
            reason="molecules joined by periodic contacts need a candidate cell "
            "equal to the source cell",
        )
    same_frame = is_source_cell(lattice)
    if same_frame and np.array_equal(matrix, np.eye(3)):
        return _CellTarget(target_fit, target_contacts, lattice, turn)
    geometry, contacts = rigid_geometry(apply_cell_basis(target, cell))
    if same_frame:
        return _CellTarget(geometry, contacts, lattice, turn)
    for molecule in geometry.molecules:
        molecule.positions[:] = molecule.positions @ turn.T
    return _CellTarget(
        geometry, contacts, cell.aligned_lattice, np.eye(3), reusable=False
    )


def _evaluate_cell(
    cell: CellBasisCandidate,
    source,
    source_fit,
    source_contacts,
    view: _CellTarget,
    fit_cache: dict,
    config: CellCorrespondenceConfig,
):
    """Score every molecule pair in one cell.

    Returns the cost matrix (the infeasible sentinel marks a pair that cannot be
    matched), the evaluated pairs and the mean lattice in which displacements
    are measured.
    """
    source_lattice = np.asarray(source.lattice, dtype=float)
    mean_lattice = 0.5 * (source_lattice + cell.aligned_lattice)
    source_inverse = np.linalg.inv(source_lattice)
    candidate_inverse = np.linalg.inv(view.lattice)
    count = len(source_fit.molecules)
    costs = np.full((count, count), ASSIGNMENT_INFEASIBLE_COST, dtype=float)
    pairs: dict[tuple[int, int], _PairEvaluation] = {}
    for i, first in enumerate(source_fit.molecules):
        for j, second in enumerate(view.geometry.molecules):
            contacts = (source_contacts.get(i), view.contacts.get(j))
            cacheable = view.reusable and not any(contacts)
            if cacheable and (i, j) in fit_cache:
                fit = fit_cache[i, j]
            else:
                try:
                    fit = fit_molecule_pair(
                        first,
                        second,
                        contacts[0],
                        contacts[1],
                        source_lattice,
                        _ALL_PERIODIC,
                        max_isomorphisms=config.max_isomorphisms,
                        tolerance=config.correspondence_tolerance_angstrom,
                        preferred_rotation=np.eye(3),
                    )
                except ValueError:
                    fit = None
                if cacheable:
                    fit_cache[i, j] = fit
            if fit is None:
                continue
            delta, vector, shift = _mean_lattice_displacement(
                np.asarray(first.get_center_of_mass(), dtype=float),
                np.asarray(fit.target_com, dtype=float),
                source_inverse,
                candidate_inverse,
                mean_lattice,
            )
            costs[i, j] = pair_cost(fit.unweighted_rmsd, float(np.linalg.norm(vector)))
            pairs[i, j] = _PairEvaluation(fit, delta, vector, shift, any(contacts))
    return costs, pairs, mean_lattice


def _assemble(
    rank: int,
    cell: CellBasisCandidate,
    assignment_rank: int,
    total: float,
    best_total: float,
    assignment,
    source_fit,
    view: _CellTarget,
    pairs,
    mean_lattice,
    config,
) -> CrystalCorrespondenceCandidate:
    matches, alternatives = [], []
    for i, j in assignment:
        item = pairs[i, j]
        fit = item.fit
        atoms = _atom_alternatives(
            source_fit.molecules[i],
            view.geometry.molecules[j],
            fit,
            item.has_contacts,
            config,
        )
        images = _image_alternatives(
            item.delta, mean_lattice, item.vector, item.shift, config
        )
        matches.append(
            SymmetryMoleculeMatch(
                source_molecule_index=int(i),
                target_molecule_index=int(j),
                atom_correspondence=atoms[0][0],
                target_image_shift_fractional=np.asarray(item.shift, dtype=float),
                proper_rotation=view.rotation @ fit.rotation,
                com_translation_cartesian=item.vector,
                mass_weighted_rmsd_angstrom=fit.weighted_rmsd,
                max_bond_relative_error=fit.bond_error,
            )
        )
        alternatives.append(
            MoleculeAlternatives(
                source_molecule_index=int(i),
                target_molecule_index=int(j),
                atom_mappings=atoms[0],
                atom_mapping_count=atoms[1],
                atom_mappings_truncated=atoms[2],
                atom_mappings_enumerated=atoms[3],
                atom_mapping_search_truncated=atoms[4],
                image_shifts=images[0],
                image_displacements_angstrom=images[1],
                image_count=images[2],
                images_truncated=images[3],
            )
        )
    reachable = all(
        match.mass_weighted_rmsd_angstrom
        <= config.tolerance.mass_weighted_rmsd_angstrom
        and match.max_bond_relative_error <= config.tolerance.max_bond_relative_error
        for match in matches
    )
    return CrystalCorrespondenceCandidate(
        rank=rank,
        cell=cell,
        assignment_rank=assignment_rank,
        assignment_cost=float(total),
        assignment_cost_gap=float(total - best_total),
        correspondence=CrystalCorrespondence(tuple(matches)),
        alternatives=tuple(alternatives),
        rigid_reachable=bool(reachable),
        max_mass_weighted_rmsd_angstrom=max(
            match.mass_weighted_rmsd_angstrom for match in matches
        ),
        max_bond_relative_error=max(match.max_bond_relative_error for match in matches),
        max_com_displacement_angstrom=max(
            float(np.linalg.norm(match.com_translation_cartesian)) for match in matches
        ),
    )


def enumerate_crystal_correspondences(
    source: MolecularCrystal,
    target: MolecularCrystal,
    *,
    config: CellCorrespondenceConfig | None = None,
) -> CrystalCorrespondenceSet:
    """Enumerate bounded cell, molecule, atom and image correspondences.

    Raises ``ValueError`` for input that no search can use: different molecule
    counts, an axis that is not periodic, a left-handed or singular lattice,
    unresolved partial occupancy, or an enumeration that exceeds its work bound.
    A search that finds nothing returns an empty set; its report names the
    cells that were tried and why they failed.
    """
    config = config or CellCorrespondenceConfig()
    _validate_endpoints(source, target, config)
    source_lattice = np.asarray(source.lattice, dtype=float)
    target_lattice = np.asarray(target.lattice, dtype=float)
    cells, within_tolerance, examined = _candidate_cells(
        source_lattice, target_lattice, config
    )
    source_fit, source_contacts = rigid_geometry(source)
    target_fit, target_contacts = rigid_geometry(target)
    has_contacts = bool(source_contacts or target_contacts)
    fit_cache: dict = {}
    found: list[CrystalCorrespondenceCandidate] = []
    rejections: list[CellRejection] = []
    truncated_cells: list[int] = []
    for cell in cells:
        view = _cell_target(
            cell, source, target, target_fit, target_contacts, has_contacts
        )
        if view.reason is not None:
            rejections.append(CellRejection(cell.rank, view.reason))
            continue
        costs, pairs, mean_lattice = _evaluate_cell(
            cell, source, source_fit, source_contacts, view, fit_cache, config
        )
        assignments = k_best_assignments(costs, config.max_assignments_per_cell + 1)
        if not assignments:
            rejections.append(
                CellRejection(cell.rank, "no feasible one-to-one molecule assignment")
            )
            continue
        if len(assignments) > config.max_assignments_per_cell:
            truncated_cells.append(cell.rank)
            assignments = assignments[: config.max_assignments_per_cell]
        best_total = assignments[0][0]
        for assignment_rank, (total, assignment) in enumerate(assignments):
            found.append(
                _assemble(
                    len(found),
                    cell,
                    assignment_rank,
                    total,
                    best_total,
                    assignment,
                    source_fit,
                    view,
                    pairs,
                    mean_lattice,
                    config,
                )
            )
    candidates = tuple(found[: config.max_candidates])
    report = CorrespondenceSearchReport(
        basis_combinations_examined=examined,
        cells_within_strain_tolerance=within_tolerance,
        cells_evaluated=len(cells),
        cells_truncated=config.basis_matrices is None
        and within_tolerance > config.max_cell_candidates,
        cell_rejections=tuple(rejections),
        assignments_truncated_cells=tuple(truncated_cells),
        candidates_found=len(found),
        candidates_returned=len(candidates),
        candidates_truncated=len(found) > len(candidates),
    )
    return CrystalCorrespondenceSet(
        candidates, report, config, source_lattice, target_lattice
    )
