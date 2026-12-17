"""
Interpolation paths between molecular crystal replicas.

This module constructs rigid-body paths between two molecular crystal replicas,
with molecule-wise correspondence.  The primary mode is an SE(3) geodesic / screw
motion interpolation, with SO(3)+COM and quaternion SLERP baselines for workflow
compatibility and comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List, Mapping, Optional, Sequence

import networkx as nx
import numpy as np

from ..structures.crystal import MolecularCrystal
from ..structures.molecule import CrystalMolecule, _set_positions_carrying_bonds
from ..utils.geometry import (
    cart_to_frac,
    frac_to_cart,
    kabsch_align,
    lattice_at_lambda,
    lattice_deformation_logm,
    minimum_image_fractional,
    minimum_image_vector,
    quaternion_slerp,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_quaternion,
    rotation_to_axis_angle,
)
from ._path_core import (
    InterpolationMethod,
    coerce_interpolation_method,
    copy_crystal_with_molecule_positions,
    interpolate_rigid_positions,
    minimum_image_displacement,
    path_lambda_values,
)


# COM-centred molecular coordinates in the replica-A frame as a function of the
# path parameter. Used by the private frame builders shared with CoFrame.
InternalShape = Callable[[float], np.ndarray]


@dataclass(frozen=True)
class InterpolationConfig:
    """Configuration for crystal replica interpolation."""

    method: InterpolationMethod | str = InterpolationMethod.SE3_SCREW
    n_images: int = 11
    include_endpoints: bool = True


@dataclass(frozen=True)
class MoleculeMatch:
    """Rigid-body correspondence between one molecule in replica A and B."""

    idx_a: int
    idx_b: int
    atom_mapping: np.ndarray
    com_a: np.ndarray
    com_b: np.ndarray
    com_b_unwrapped: np.ndarray
    com_translation: np.ndarray
    rotation_matrix: np.ndarray
    axis: np.ndarray
    angle_rad: float
    fit_rmsd: float
    pose_rmsd: float

    @property
    def angle_deg(self) -> float:
        """Rotation angle in degrees."""
        return float(np.degrees(self.angle_rad))

    @property
    def com_dist(self) -> float:
        """Minimum-image COM displacement length in Angstrom."""
        return float(np.linalg.norm(self.com_translation))


def _molecule_node_match(attrs_a: dict, attrs_b: dict) -> bool:
    return attrs_a.get("symbol") == attrs_b.get("symbol")


def _iter_isomorphism_mappings(
    graph_a: nx.Graph, graph_b: nx.Graph
) -> Iterable[dict[int, int]]:
    matcher = nx.algorithms.isomorphism.GraphMatcher(
        graph_a,
        graph_b,
        node_match=_molecule_node_match,
    )
    return matcher.isomorphisms_iter()


def _validate_mapping_molecules(mol_a: CrystalMolecule, mol_b: CrystalMolecule) -> None:
    if len(mol_a) != len(mol_b):
        raise ValueError("Cannot map molecules with different atom counts")
    if mol_a.get_chemical_formula() != mol_b.get_chemical_formula():
        raise ValueError(
            "Cannot map molecules with different formulas: "
            f"{mol_a.get_chemical_formula()} vs {mol_b.get_chemical_formula()}"
        )


def _require_equal_molecule_count(
    crystal_a: MolecularCrystal,
    crystal_b: MolecularCrystal,
    *,
    context: str,
) -> None:
    if len(crystal_a.molecules) != len(crystal_b.molecules):
        raise ValueError(
            f"{context} requires the same number of molecules; "
            f"got {len(crystal_a.molecules)} and {len(crystal_b.molecules)}"
        )


def _unused_molecule_candidates(
    crystal_b: MolecularCrystal,
    mol_a: CrystalMolecule,
    used_b: set[int],
) -> List[int]:
    formula = mol_a.get_chemical_formula()
    n_atoms = len(mol_a)
    return [
        idx_b
        for idx_b, mol_b in enumerate(crystal_b.molecules)
        if idx_b not in used_b
        and len(mol_b) == n_atoms
        and mol_b.get_chemical_formula() == formula
    ]


def _iter_isomorphism_rmsds(
    mol_a: CrystalMolecule,
    mol_b: CrystalMolecule,
    *,
    max_isomorphisms: int,
) -> Iterable[tuple[np.ndarray, float]]:
    """Yield ``(order_b, rmsd)`` for element-aware isomorphisms in search order.

    At most ``max_isomorphisms`` candidates are produced. This is the single
    enumeration used by :func:`best_atom_mapping`, the molecule matchers, and
    the CoFrame correspondence checks.
    """
    graph_a = mol_a.get_graph()
    graph_b = mol_b.get_graph()
    pos_a = np.asarray(mol_a.get_positions(), dtype=float)
    com_a = np.asarray(mol_a.get_center_of_mass(), dtype=float)
    centered_a = pos_a - com_a
    pos_b_full = np.asarray(mol_b.get_positions(), dtype=float)
    com_b = np.asarray(mol_b.get_center_of_mass(), dtype=float)

    count = 0
    for mapping in _iter_isomorphism_mappings(graph_a, graph_b):
        order_b = np.array([mapping[i] for i in range(len(mol_a))], dtype=int)
        centered_b = pos_b_full[order_b] - com_b
        _, rmsd = kabsch_align(centered_a, centered_b)
        yield order_b, rmsd
        count += 1
        if count >= max_isomorphisms:
            break


def _best_isomorphism_order(
    mol_a: CrystalMolecule,
    mol_b: CrystalMolecule,
    *,
    max_isomorphisms: int,
) -> np.ndarray:
    """Pick the element-graph isomorphism with lowest centered Kabsch RMSD."""
    best_order = None
    best_rmsd = np.inf
    for order_b, rmsd in _iter_isomorphism_rmsds(
        mol_a, mol_b, max_isomorphisms=max_isomorphisms
    ):
        if rmsd < best_rmsd:
            best_order = order_b
            best_rmsd = rmsd

    if best_order is None:
        symbols_a = mol_a.get_chemical_symbols()
        symbols_b = mol_b.get_chemical_symbols()
        if symbols_a == symbols_b:
            return np.arange(len(mol_a), dtype=int)
        raise ValueError(
            "Could not find an element-aware graph isomorphism between molecules"
        )
    return best_order


def best_atom_mapping(
    mol_a: CrystalMolecule,
    mol_b: CrystalMolecule,
    *,
    max_isomorphisms: int = 256,
) -> np.ndarray:
    """Return the atom order in ``mol_b`` that best corresponds to ``mol_a``.

    The mapping is an integer array ``order_b`` such that
    ``mol_b.get_positions()[order_b]`` is atom-by-atom comparable to
    ``mol_a.get_positions()``. Candidate graph isomorphisms are element-aware;
    if a molecule has multiple symmetrically equivalent atom mappings, the one
    with the lowest Kabsch RMSD is selected. Search stops after
    ``max_isomorphisms`` candidates (the first candidates are not guaranteed to
    be optimal).
    """
    _validate_mapping_molecules(mol_a, mol_b)
    if len(mol_a) == 0:
        return np.array([], dtype=int)
    return _best_isomorphism_order(mol_a, mol_b, max_isomorphisms=max_isomorphisms)


def _minimum_image_translation(
    point_a: np.ndarray,
    point_b: np.ndarray,
    lattice: np.ndarray,
    pbc: Sequence[bool],
) -> tuple[np.ndarray, tuple[int, int, int]]:
    return minimum_image_displacement(point_b - point_a, lattice, pbc)


def match_molecules(
    crystal_a: MolecularCrystal,
    crystal_b: MolecularCrystal,
    *,
    max_isomorphisms: int = 256,
) -> List[MoleculeMatch]:
    """Match molecules between two crystal replicas and decompose their poses.

    Molecules are matched by formula and atom count, with closest minimum-image
    COM distance as the final assignment criterion.  Each match stores the
    Kabsch-derived relative rotation and the minimum-image COM translation from
    replica A to B.
    """
    _require_equal_molecule_count(
        crystal_a, crystal_b, context="Replica interpolation"
    )

    lattice_a = np.asarray(crystal_a.lattice, dtype=float)
    lattice_b = np.asarray(crystal_b.lattice, dtype=float)
    if not np.allclose(lattice_a, lattice_b, atol=1e-6):
        raise ValueError("Replica interpolation currently requires identical lattices")

    used_b: set[int] = set()
    matches: List[MoleculeMatch] = []

    for idx_a, mol_a in enumerate(crystal_a.molecules):
        formula = mol_a.get_chemical_formula()
        candidates = _unused_molecule_candidates(crystal_b, mol_a, used_b)
        if not candidates:
            raise ValueError(
                f"No unmatched molecule in replica B matches molecule {idx_a} "
                f"({formula}, {len(mol_a)} atoms)"
            )

        com_a = np.asarray(mol_a.get_center_of_mass(), dtype=float)
        best_idx_b = min(
            candidates,
            key=lambda idx_b: np.linalg.norm(
                _minimum_image_translation(
                    com_a,
                    np.asarray(crystal_b.molecules[idx_b].get_center_of_mass(), dtype=float),
                    lattice_a,
                    crystal_a.pbc,
                )[0]
            ),
        )
        used_b.add(best_idx_b)
        matches.append(
            _build_molecule_match(
                crystal_a,
                crystal_b,
                idx_a,
                best_idx_b,
                max_isomorphisms=max_isomorphisms,
            )
        )

    return matches


def _build_molecule_match(
    crystal_a: MolecularCrystal,
    crystal_b: MolecularCrystal,
    idx_a: int,
    idx_b: int,
    *,
    max_isomorphisms: int,
    atom_mapping: Optional[np.ndarray] = None,
) -> MoleculeMatch:
    """Decompose the fixed-cell pose of one molecule pair.

    The minimum-image COM translation fixes the periodic image of replica B.
    ``atom_mapping`` replaces the graph-isomorphism search with a caller
    supplied atom order; it is used as given.
    """
    lattice_a = np.asarray(crystal_a.lattice, dtype=float)
    mol_a = crystal_a.molecules[idx_a]
    mol_b = crystal_b.molecules[idx_b]
    com_a = np.asarray(mol_a.get_center_of_mass(), dtype=float)
    com_b = np.asarray(mol_b.get_center_of_mass(), dtype=float)
    com_translation, image_shift = _minimum_image_translation(
        com_a, com_b, lattice_a, crystal_a.pbc
    )
    image_shift_cart = frac_to_cart(np.asarray(image_shift), lattice_a)
    com_b_unwrapped = com_b + image_shift_cart

    if atom_mapping is None:
        order_b = _best_isomorphism_order(mol_a, mol_b, max_isomorphisms=max_isomorphisms)
    else:
        order_b = np.asarray(atom_mapping, dtype=int)
    pos_a = np.asarray(mol_a.get_positions(), dtype=float)
    pos_b = np.asarray(mol_b.get_positions(), dtype=float)[order_b] + image_shift_cart
    centered_a = pos_a - com_a
    centered_b = pos_b - com_b_unwrapped
    rotation, fit_rmsd = kabsch_align(centered_a, centered_b)
    axis, angle = rotation_to_axis_angle(rotation)
    pose_rmsd = float(
        np.sqrt(
            np.mean(
                np.sum(
                    (centered_a @ rotation.T + com_a + com_translation - pos_b) ** 2,
                    axis=1,
                )
            )
        )
    )

    return MoleculeMatch(
        idx_a=idx_a,
        idx_b=idx_b,
        atom_mapping=order_b,
        com_a=com_a,
        com_b=com_b,
        com_b_unwrapped=com_b_unwrapped,
        com_translation=com_translation,
        rotation_matrix=rotation,
        axis=axis,
        angle_rad=float(angle),
        fit_rmsd=float(fit_rmsd),
        pose_rmsd=pose_rmsd,
    )


def interpolate_pose(
    mol_a: CrystalMolecule,
    match: MoleculeMatch,
    lam: float,
    method: InterpolationMethod | str = InterpolationMethod.SE3_SCREW,
) -> np.ndarray:
    """Interpolate a matched molecule pose at interpolation parameter ``lam``.

    .. warning::

       The ``COM_SO3`` method uses axis-angle scaling for rotation, which is
       degenerate at exactly 180°.  For near-180° rotations, prefer
       ``SE3_SCREW`` or ``SLERP``.
    """
    lam = float(lam)
    return interpolate_rigid_positions(
        np.asarray(mol_a.get_positions(), dtype=float),
        center=match.com_a,
        rotation=match.rotation_matrix,
        translation=match.com_translation,
        lam=lam,
        method=method,
    )


def interpolate_crystal(
    crystal_a: MolecularCrystal,
    crystal_b: MolecularCrystal,
    *,
    method: InterpolationMethod | str = InterpolationMethod.SE3_SCREW,
    n_images: int = 11,
    include_endpoints: bool = True,
    molecule_indices: Optional[Sequence[int]] = None,
    matches: Optional[Sequence[MoleculeMatch]] = None,
) -> List[MolecularCrystal]:
    """Generate interpolated crystal images between two replicas.

    Parameters
    ----------
    crystal_a, crystal_b : MolecularCrystal
        Start and end replicas with matching molecular composition and lattice.
    method : InterpolationMethod or str
        ``"se3_screw"`` for SE(3) geodesic screw motion, ``"com_so3"`` for
        COM-linear plus axis-angle rotation, or ``"slerp"`` for COM-linear plus
        quaternion SLERP.
    n_images : int
        Number of frames returned. Includes endpoints by default.
    include_endpoints : bool
        If False, return only interior frames.
    molecule_indices : sequence of int, optional
        If provided, only these molecules move; all other molecules remain at
        their replica-A positions. This is the rigid-body "partial flip" mode.
    matches : sequence of MoleculeMatch, optional
        Precomputed molecule matches from :func:`match_molecules`.
    """
    return _interpolate_crystal_frames(
        crystal_a,
        crystal_b,
        method=method,
        n_images=n_images,
        include_endpoints=include_endpoints,
        molecule_indices=molecule_indices,
        matches=matches,
    )


def _interpolate_crystal_frames(
    crystal_a: MolecularCrystal,
    crystal_b: MolecularCrystal,
    *,
    method: InterpolationMethod | str,
    n_images: int,
    include_endpoints: bool,
    molecule_indices: Optional[Sequence[int]],
    matches: Optional[Sequence[MoleculeMatch]],
    internal_shapes: Optional[Mapping[int, InternalShape]] = None,
) -> List[MolecularCrystal]:
    """Assemble fixed-cell frames; the body of :func:`interpolate_crystal`.

    ``internal_shapes`` maps a replica-A molecule index to a function of the
    path parameter that returns COM-centred coordinates in the replica-A
    molecular frame. A molecule without an entry carries its replica-A
    geometry rigidly, which is the public rigid contract.
    """
    method = coerce_interpolation_method(method)
    if matches is None:
        matches = match_molecules(crystal_a, crystal_b)
    match_by_idx = {match.idx_a: match for match in matches}
    if molecule_indices is None:
        selected = set(match_by_idx)
    else:
        selected = {int(index) for index in molecule_indices}
        missing = selected - set(match_by_idx)
        if missing:
            raise ValueError(f"Unknown molecule indices requested: {sorted(missing)}")

    frames: List[MolecularCrystal] = []
    for lam in path_lambda_values(n_images, include_endpoints):
        positions = {}
        for idx in selected:
            match = match_by_idx[idx]
            shape = None if internal_shapes is None else internal_shapes.get(idx)
            if shape is None:
                positions[idx] = interpolate_pose(
                    crystal_a.molecules[idx],
                    match,
                    float(lam),
                    method=method,
                )
            else:
                positions[idx] = interpolate_rigid_positions(
                    np.asarray(shape(float(lam)), dtype=float) + match.com_a,
                    center=match.com_a,
                    rotation=match.rotation_matrix,
                    translation=match.com_translation,
                    lam=float(lam),
                    method=method,
                )
        frames.append(copy_crystal_with_molecule_positions(crystal_a, positions))
    return frames


def interpolate_molecule(
    crystal_a: MolecularCrystal,
    crystal_b: MolecularCrystal,
    molecule_index: int,
    *,
    method: InterpolationMethod | str = InterpolationMethod.SE3_SCREW,
    n_images: int = 11,
    include_endpoints: bool = True,
) -> List[MolecularCrystal]:
    """Generate a partial-flip path for one molecule only."""
    return interpolate_crystal(
        crystal_a,
        crystal_b,
        method=method,
        n_images=n_images,
        include_endpoints=include_endpoints,
        molecule_indices=[molecule_index],
    )


def find_flipping_molecules(
    crystal_a: MolecularCrystal,
    crystal_b: MolecularCrystal,
    *,
    rmsd_threshold: float = 0.5,
    angle_threshold: float = 5.0,
    com_threshold: Optional[float] = None,
) -> List[int]:
    """Return molecule indices whose poses differ significantly between replicas."""
    matches = match_molecules(crystal_a, crystal_b)
    selected = []
    for match in matches:
        angle_hit = abs(match.angle_deg) > float(angle_threshold)
        rmsd_hit = match.pose_rmsd > float(rmsd_threshold)
        com_hit = False
        if com_threshold is not None:
            com_hit = match.com_dist > float(com_threshold)
        elif rmsd_threshold is not None:
            com_hit = match.com_dist > float(rmsd_threshold)
        if rmsd_hit or angle_hit or com_hit:
            selected.append(match.idx_a)
    return selected


# ─────────────────────────────────────────────────────────────────────
# Variable-cell interpolation
# ─────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class VCMoleculeMatch:
    """Molecule match for variable-cell interpolation.

    Stores fractional-coordinate COM positions and the Kabsch rotation
    computed on centered (internal) coordinates.
    """

    idx_a: int
    idx_b: int
    atom_mapping: np.ndarray
    frac_com_a: np.ndarray
    frac_com_b: np.ndarray
    rotation_matrix: np.ndarray
    axis: np.ndarray
    angle_rad: float
    fit_rmsd: float

    @property
    def angle_deg(self) -> float:
        return float(np.degrees(self.angle_rad))


def match_molecules_vc(
    crystal_a: MolecularCrystal,
    crystal_b: MolecularCrystal,
    *,
    max_isomorphisms: int = 256,
) -> List[VCMoleculeMatch]:
    """Match molecules between two replicas with *different* lattices.

    Unlike :func:`match_molecules`, this function does not require identical
    lattices. Molecule matching uses COM distance in Cartesian space (with
    the mean lattice for minimum-image convention). Rotations are decomposed
    from centered (internal) coordinates via Kabsch alignment.

    Parameters
    ----------
    crystal_a, crystal_b : MolecularCrystal
        Start and end crystal structures.  Must have the same number of
        molecules and matching molecular compositions.
    max_isomorphisms : int
        Maximum graph isomorphisms to explore for atom mapping.

    Returns
    -------
    list of VCMoleculeMatch
    """
    _require_equal_molecule_count(
        crystal_a, crystal_b, context="Variable-cell interpolation"
    )

    lattice_a = np.asarray(crystal_a.lattice, dtype=float)
    lattice_b = np.asarray(crystal_b.lattice, dtype=float)
    # Use mean lattice for COM distance comparison
    lattice_mean = 0.5 * (lattice_a + lattice_b)

    used_b: set[int] = set()
    matches: List[VCMoleculeMatch] = []

    for idx_a, mol_a in enumerate(crystal_a.molecules):
        formula = mol_a.get_chemical_formula()
        candidates = _unused_molecule_candidates(crystal_b, mol_a, used_b)
        if not candidates:
            raise ValueError(
                f"No unmatched molecule in replica B matches molecule {idx_a} "
                f"({formula}, {len(mol_a)} atoms)"
            )

        com_a_cart = np.asarray(mol_a.get_center_of_mass(), dtype=float)
        frac_com_a = cart_to_frac(com_a_cart, lattice_a)

        # Find closest match using mean-lattice Cartesian distance
        def _distance(idx_b: int) -> float:
            com_b_cart = np.asarray(
                crystal_b.molecules[idx_b].get_center_of_mass(), dtype=float
            )
            frac_com_b = cart_to_frac(com_b_cart, lattice_b)
            # MIC in mean lattice
            frac_delta = frac_com_b - frac_com_a
            cart_delta = minimum_image_vector(frac_delta, lattice_mean, crystal_a.pbc)
            return float(np.linalg.norm(cart_delta))

        best_idx_b = min(candidates, key=_distance)
        used_b.add(best_idx_b)
        matches.append(
            _build_vc_molecule_match(
                crystal_a,
                crystal_b,
                idx_a,
                best_idx_b,
                max_isomorphisms=max_isomorphisms,
            )
        )

    return matches


def _build_vc_molecule_match(
    crystal_a: MolecularCrystal,
    crystal_b: MolecularCrystal,
    idx_a: int,
    idx_b: int,
    *,
    max_isomorphisms: int,
    atom_mapping: Optional[np.ndarray] = None,
) -> VCMoleculeMatch:
    """Decompose the variable-cell pose of one molecule pair.

    ``atom_mapping`` replaces the graph-isomorphism search with a caller
    supplied atom order; it is used as given.
    """
    lattice_a = np.asarray(crystal_a.lattice, dtype=float)
    lattice_b = np.asarray(crystal_b.lattice, dtype=float)
    mol_a = crystal_a.molecules[idx_a]
    mol_b = crystal_b.molecules[idx_b]
    com_a_cart = np.asarray(mol_a.get_center_of_mass(), dtype=float)
    frac_com_a = cart_to_frac(com_a_cart, lattice_a)
    com_b_cart = np.asarray(mol_b.get_center_of_mass(), dtype=float)
    frac_com_b = cart_to_frac(com_b_cart, lattice_b)

    # Atom mapping and Kabsch on centered coords
    if atom_mapping is None:
        order_b = _best_isomorphism_order(mol_a, mol_b, max_isomorphisms=max_isomorphisms)
    else:
        order_b = np.asarray(atom_mapping, dtype=int)
    pos_a = np.asarray(mol_a.get_positions(), dtype=float)
    pos_b = np.asarray(mol_b.get_positions(), dtype=float)[order_b]
    centered_a = pos_a - com_a_cart
    centered_b = pos_b - com_b_cart
    rotation, fit_rmsd = kabsch_align(centered_a, centered_b)
    axis, angle = rotation_to_axis_angle(rotation)

    return VCMoleculeMatch(
        idx_a=idx_a,
        idx_b=idx_b,
        atom_mapping=order_b,
        frac_com_a=frac_com_a,
        frac_com_b=frac_com_b,
        rotation_matrix=rotation,
        axis=axis,
        angle_rad=float(angle),
        fit_rmsd=float(fit_rmsd),
    )


def interpolate_crystal_vc(
    crystal_a: MolecularCrystal,
    crystal_b: MolecularCrystal,
    *,
    n_images: int = 11,
    include_endpoints: bool = True,
    molecule_indices: Optional[Sequence[int]] = None,
    matches: Optional[Sequence[VCMoleculeMatch]] = None,
) -> List[MolecularCrystal]:
    """Variable-cell interpolation between two crystal replicas.

    Generates a path of crystal images where both the lattice and molecular
    poses change smoothly from ``crystal_a`` to ``crystal_b``.

    Lattice interpolation uses the GL⁺(3) geodesic (matrix log/exp of the
    deformation gradient).  Molecular COMs are linearly interpolated in
    fractional coordinates.  Molecular orientations are interpolated via
    quaternion SLERP on the Kabsch-derived rotation relative to the identity.

    **Endpoint geometry (current contract).** With ``include_endpoints=True``,
    the first image matches ``crystal_a`` and the final image lattice matches
    ``crystal_b``. Molecular positions at :math:`\\lambda=1` follow the *rigid*
    model (replica-A internal coordinates carried by the Kabsch rotation), not a
    full conformational relaxation onto replica-B internal coordinates. When
    replica B differs by internal deformation, the last molecular positions
    can differ from ``crystal_b`` even though lattice endpoints are exact.

    The output images are suitable as initial guesses for variable-cell NEB
    calculations.

    Parameters
    ----------
    crystal_a, crystal_b : MolecularCrystal
        Start and end crystal structures with matching molecular composition.
    n_images : int
        Number of frames returned (including endpoints by default).
    include_endpoints : bool
        If False, return only interior frames.
    molecule_indices : sequence of int, optional
        If provided, only these molecules are interpolated; others stay at
        their ``crystal_a`` fractional positions (mapped to each image's
        lattice).
    matches : sequence of VCMoleculeMatch, optional
        Precomputed matches from :func:`match_molecules_vc`.

    Returns
    -------
    list of MolecularCrystal
        Interpolated crystal images.
    """
    return _interpolate_crystal_vc_frames(
        crystal_a,
        crystal_b,
        n_images=n_images,
        include_endpoints=include_endpoints,
        molecule_indices=molecule_indices,
        matches=matches,
    )


def _interpolate_crystal_vc_frames(
    crystal_a: MolecularCrystal,
    crystal_b: MolecularCrystal,
    *,
    n_images: int,
    include_endpoints: bool,
    molecule_indices: Optional[Sequence[int]],
    matches: Optional[Sequence[VCMoleculeMatch]],
    internal_shapes: Optional[Mapping[int, InternalShape]] = None,
) -> List[MolecularCrystal]:
    """Assemble variable-cell frames; the body of :func:`interpolate_crystal_vc`.

    ``internal_shapes`` has the meaning documented on
    :func:`_interpolate_crystal_frames`. A molecule without an entry carries
    its replica-A geometry rigidly, which is the public rigid contract.
    """
    lattice_a = np.asarray(crystal_a.lattice, dtype=float)
    lattice_b = np.asarray(crystal_b.lattice, dtype=float)
    # Same metric the molecule match uses, so the path unwraps that image.
    lattice_mean = 0.5 * (lattice_a + lattice_b)
    log_F = lattice_deformation_logm(lattice_a, lattice_b)

    if matches is None:
        matches = match_molecules_vc(crystal_a, crystal_b)
    match_by_idx = {m.idx_a: m for m in matches}

    if molecule_indices is None:
        selected = set(match_by_idx)
    else:
        selected = {int(i) for i in molecule_indices}
        missing = selected - set(match_by_idx)
        if missing:
            raise ValueError(f"Unknown molecule indices: {sorted(missing)}")

    # Precompute fractional COMs for non-selected molecules (stay at A position)
    static_frac_coms: dict[int, np.ndarray] = {}
    static_centered: dict[int, np.ndarray] = {}
    for idx, mol in enumerate(crystal_a.molecules):
        if idx not in selected:
            com_cart = np.asarray(mol.get_center_of_mass(), dtype=float)
            static_frac_coms[idx] = cart_to_frac(com_cart, lattice_a)
            static_centered[idx] = (
                np.asarray(mol.get_positions(), dtype=float) - com_cart
            )

    frames: List[MolecularCrystal] = []
    for lam in path_lambda_values(n_images, include_endpoints):
        lat_i = lattice_at_lambda(lattice_a, log_F, lam)

        molecules = []
        for idx, mol in enumerate(crystal_a.molecules):
            copied = mol.copy()

            if idx in selected:
                match = match_by_idx[idx]
                # Fractional COM interpolation on the mean-lattice minimum image.
                frac_delta = match.frac_com_b - match.frac_com_a
                frac_com_b_unwrapped = match.frac_com_a + minimum_image_fractional(
                    frac_delta, lattice_mean, crystal_a.pbc
                )
                frac_com_i = (1.0 - lam) * match.frac_com_a + lam * frac_com_b_unwrapped
                cart_com_i = frac_to_cart(frac_com_i, lat_i)
                # Orientation: quaternion SLERP
                q0 = np.array([1.0, 0.0, 0.0, 0.0])
                q1 = rotation_matrix_to_quaternion(match.rotation_matrix)
                R_i = quaternion_to_rotation_matrix(quaternion_slerp(q0, q1, lam))
                # Assemble positions
                shape = None if internal_shapes is None else internal_shapes.get(idx)
                if shape is None:
                    pos_a = np.asarray(mol.get_positions(), dtype=float)
                    com_a_cart = np.asarray(mol.get_center_of_mass(), dtype=float)
                    centered_a = pos_a - com_a_cart
                else:
                    centered_a = np.asarray(shape(float(lam)), dtype=float)
                new_pos = centered_a @ R_i.T + cart_com_i
            else:
                # Static molecule: keep fractional position, map to new lattice
                frac_com = static_frac_coms[idx]
                cart_com_i = frac_to_cart(frac_com, lat_i)
                new_pos = static_centered[idx] + cart_com_i

            _set_positions_carrying_bonds(copied, new_pos, new_cell=lat_i)
            molecules.append(copied)

        frames.append(
            MolecularCrystal(
                lat_i.copy(),
                molecules,
                crystal_a.pbc,
                formula_moiety=crystal_a.formula_moiety,
                disorder_provenance=crystal_a.disorder_provenance,
            )
        )

    return frames
