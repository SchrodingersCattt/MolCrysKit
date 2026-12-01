"""Composite rigid-body and internal-coordinate molecular interpolation."""

from __future__ import annotations

from math import pi
from numbers import Integral
from typing import Sequence

import networkx as nx
import numpy as np

from ..analysis.ring_conformation import (
    find_ring_systems,
    puckering_coordinates,
    reconstruct_z_from_modes,
)
from ..constants.config import BOND_ROTATION_AXIS_TOLERANCE
from ..structures.molecule import (
    CrystalMolecule,
    _embedded_image_shifts,
    _refresh_contiguous_bond_geometry,
    _strip_stale_frac_arrays,
)
from ..utils.geometry import dihedral_angle, kabsch_align
from ._path_core import (
    coerce_interpolation_method,
    interpolate_rigid_positions,
    path_lambda_values,
)

__all__ = ["interpolate_molecule_with_internal_dofs"]


def _wrap_angle(angle: float) -> float:
    """Wrap an angle in radians to the shortest signed interval."""
    return (float(angle) + pi) % (2.0 * pi) - pi


def _torsion_descriptor(
    molecule: CrystalMolecule,
    positions_a: np.ndarray,
    positions_b_in_a: np.ndarray,
    bond: tuple[int, int],
) -> tuple[int, int, int, int, float] | None:
    """Return a bridge bond and its shortest endpoint torsion change."""
    from .bond_rotation import partition_at_bond

    atom_i, atom_j = (int(bond[0]), int(bond[1]))
    partition = partition_at_bond(molecule, atom_i, atom_j)
    if partition.is_ring_bond:
        return None
    graph = molecule.graph
    left_neighbors = sorted(
        int(index) for index in graph.neighbors(atom_i) if index != atom_j
    )
    right_neighbors = sorted(
        int(index) for index in graph.neighbors(atom_j) if index != atom_i
    )
    if not left_neighbors or not right_neighbors:
        return None
    atom_k, atom_l = left_neighbors[0], right_neighbors[0]
    normal_a = np.cross(
        positions_a[atom_i] - positions_a[atom_k],
        positions_a[atom_j] - positions_a[atom_i],
    )
    normal_b = np.cross(
        positions_b_in_a[atom_i] - positions_b_in_a[atom_k],
        positions_b_in_a[atom_j] - positions_b_in_a[atom_i],
    )
    if (
        np.linalg.norm(normal_a) <= BOND_ROTATION_AXIS_TOLERANCE
        or np.linalg.norm(normal_b) <= BOND_ROTATION_AXIS_TOLERANCE
    ):
        raise ValueError(
            f"Cannot interpolate torsion {atom_k}-{atom_i}-{atom_j}-{atom_l}: "
            "endpoint geometry is collinear"
        )
    angle_a = dihedral_angle(
        positions_a[atom_k],
        positions_a[atom_i],
        positions_a[atom_j],
        positions_a[atom_l],
    )
    angle_b = dihedral_angle(
        positions_b_in_a[atom_k],
        positions_b_in_a[atom_i],
        positions_b_in_a[atom_j],
        positions_b_in_a[atom_l],
    )
    return atom_k, atom_i, atom_j, atom_l, _wrap_angle(angle_b - angle_a)


def _auto_torsion_bonds(molecule: CrystalMolecule) -> list[tuple[int, int]]:
    """Return deterministic acyclic bridge bonds with two torsion neighbours."""
    bonds = []
    positions = molecule.get_positions()
    for atom_i, atom_j in sorted(nx.bridges(molecule.graph)):
        try:
            descriptor = _torsion_descriptor(
                molecule, positions, positions, (atom_i, atom_j)
            )
        except ValueError:
            # A collinear bridge cannot define a torsion; leave it to the
            # residual Cartesian interpolation instead of inventing an angle.
            continue
        if descriptor is not None:
            bonds.append((int(atom_i), int(atom_j)))
    return bonds


def _interpolate_ring_positions(
    molecule_a: CrystalMolecule,
    base_positions: np.ndarray,
    positions_b_in_a: np.ndarray,
    ring_atoms: Sequence[int],
    lam: float,
) -> np.ndarray:
    """Interpolate ring shape in a local frame and carry it with ``base``.

    ``base_positions`` already contains any bridge-bond fragment rotations.  A
    ring attached to that fragment therefore has a different rigid pose at
    every image.  Replacing its coordinates with an interpolation of the
    absolute A/B ring coordinates would discard that pose (and can severely
    distort an otherwise rigid ring).  We remove the endpoint rigid pose,
    interpolate the CP shape in A's local frame, then transport that shape
    onto the current ``base`` ring with a rigid Kabsch transform.
    """
    ring = tuple(int(index) for index in ring_atoms)
    positions_a = np.asarray(molecule_a.get_positions(), dtype=float)
    positions_b = np.asarray(positions_b_in_a, dtype=float)
    base = np.asarray(base_positions, dtype=float)

    ring_a = positions_a[list(ring)]
    ring_b = positions_b[list(ring)]
    center_a = ring_a.mean(axis=0)
    center_b = ring_b.mean(axis=0)

    # ``kabsch_align`` returns R such that mobile @ R.T ~= target.  Applying
    # its transpose here maps the endpoint B ring back into A's local frame.
    endpoint_rotation, _ = kabsch_align(
        ring_a - center_a,
        ring_b - center_b,
    )
    ring_b_local = (ring_b - center_b) @ endpoint_rotation + center_a
    b_local_positions = positions_b.copy()
    b_local_positions[list(ring)] = ring_b_local
    b_molecule = molecule_a.copy()
    b_molecule.set_positions(b_local_positions)
    cp_a = puckering_coordinates(molecule_a, ring)
    cp_b = puckering_coordinates(b_molecule, ring)
    amplitudes = (1.0 - lam) * cp_a.amplitudes + lam * cp_b.amplitudes
    phases = cp_a.phases.copy()
    paired = np.isfinite(cp_a.phases) & np.isfinite(cp_b.phases)
    phases[paired] = cp_a.phases[paired] + lam * np.array(
        [_wrap_angle(b - a) for a, b in zip(cp_a.phases[paired], cp_b.phases[paired])]
    )
    z = reconstruct_z_from_modes(len(ring), amplitudes, phases)
    normal = cp_a.mean_plane_normal
    center = cp_a.mean_plane_center
    ring_a_in_plane = ring_a - ((ring_a - center) @ normal)[:, None] * normal
    ring_b_in_plane = (
        ring_b_local - ((ring_b_local - center) @ normal)[:, None] * normal
    )
    ring_in_plane = (1.0 - lam) * ring_a_in_plane + lam * ring_b_in_plane
    local_result = ring_in_plane + z[:, None] * normal

    # The CP basis is defined by ``cp_a`` while ``cp_b`` is measured in the
    # endpoint ring's own best-fit plane.  For a changing endpoint plane, the
    # reconstructed B modes can therefore differ from the aligned endpoint by
    # a residual component outside the interpolated CP modes.  Carry that
    # component through the same local path so the ring reaches
    # ``ring_b_local`` at ``lam == 1`` instead of relying on endpoint snapping.
    endpoint_z = reconstruct_z_from_modes(len(ring), cp_b.amplitudes, cp_b.phases)
    endpoint_in_plane = (
        ring_b_local - ((ring_b_local - center) @ normal)[:, None] * normal
    )
    endpoint_shape = endpoint_in_plane + endpoint_z[:, None] * normal
    local_result += float(lam) * (ring_b_local - endpoint_shape)

    # Carry the interpolated local shape with the already rotated/deformed
    # ring in ``base``.  For a pure bridge torsion, this is an exact rigid
    # transport and all ring distances remain unchanged at every lambda.
    base_ring = base[list(ring)]
    base_center = base_ring.mean(axis=0)
    base_rotation, _ = kabsch_align(
        ring_a - center_a,
        base_ring - base_center,
    )
    result = (local_result - center_a) @ base_rotation.T + base_center
    positions = base.copy()
    positions[list(ring)] = result
    return positions


def _center_positions(
    positions: np.ndarray,
    molecule: CrystalMolecule,
    center: np.ndarray,
) -> np.ndarray:
    """Translate coordinates so their mass centre is ``center``."""
    coords = np.asarray(positions, dtype=float)
    masses = np.asarray(molecule.get_masses(), dtype=float)
    current = np.average(coords, axis=0, weights=masses)
    return coords - current + np.asarray(center, dtype=float)


def _interpolate_constrained_ring(
    mol_a: CrystalMolecule,
    mol_b: CrystalMolecule,
    n_images: int,
    *,
    method,
    ring_atoms: Sequence[int] | None,
    torsion_bonds: Sequence[tuple[int, int]] | None,
    ring_policy,
) -> list[CrystalMolecule]:
    """Route an isolated ring through constrained IK and compose its rigid pose."""
    from ..constants.config import KEY_ATOM_ID, KINEMATICS_FIT_POSITION_TOL_A
    from ..kinematics.decomposition import structure_view
    from ..kinematics.errors import KinematicError, UnsupportedStructureError
    from ..kinematics.ring import RingPolicy, build_ring_model
    from .interpolation import best_atom_mapping
    from .kinematic_bridge import _refresh_atom_entity
    from .ring_conformation import (
        RingConformationSolveError,
        interpolate_ring_conformation,
    )

    if int(n_images) < 2:
        raise UnsupportedStructureError(
            "constrained ring interpolation requires at least two endpoint images"
        )
    if np.any(mol_a.pbc) or np.any(mol_b.pbc):
        raise UnsupportedStructureError(
            "the constrained legacy ring adapter supports isolated molecules; "
            "use the kinematic crystal path interface for periodic structures"
        )
    if torsion_bonds is not None and len(torsion_bonds):
        raise UnsupportedStructureError(
            "the constrained legacy ring adapter does not schedule independent "
            "bridge torsions"
        )
    source_view = structure_view(mol_a)
    if ring_policy is not None and not isinstance(ring_policy, RingPolicy):
        raise KinematicError("ring_policy must be a RingPolicy for the selected ring")

    def policy_index(value):
        if isinstance(value, str):
            try:
                return source_view.index_of[value]
            except KeyError as exc:
                raise KinematicError(f"unknown ring atom id {value!r}") from exc
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
            raise KinematicError("ring atom indices must be integers")
        return int(value)

    if ring_atoms is None and ring_policy is not None:
        ring_atoms = tuple(policy_index(value) for value in ring_policy.atom_ids)
    elif ring_atoms is None:
        simple = [system for system in find_ring_systems(mol_a) if system.is_simple]
        if not simple:
            raise UnsupportedStructureError(
                "constrained ring interpolation requires a supported simple ring"
            )
        ring_atoms = simple[0].ring_atoms
    if any(
        isinstance(index, (bool, np.bool_)) or not isinstance(index, Integral)
        for index in ring_atoms
    ):
        raise KinematicError("ring atom indices must be integers")
    ring = tuple(int(index) for index in ring_atoms)
    # Reuse the existing public validation of cyclic order and atom indices.
    puckering_coordinates(mol_a, ring)
    policy = RingPolicy(ring) if ring_policy is None else ring_policy
    if tuple(policy_index(value) for value in policy.atom_ids) != ring:
        raise KinematicError("ring_policy must be a RingPolicy for the selected ring")

    target_view = structure_view(mol_b)
    source_ids = mol_a.arrays.get(KEY_ATOM_ID)
    target_ids = mol_b.arrays.get(KEY_ATOM_ID)
    if source_ids is not None and target_ids is not None:
        lookup = {str(atom_id): index for index, atom_id in enumerate(target_ids)}
        if len(lookup) != len(mol_b) or set(map(str, source_ids)) != set(lookup):
            raise KinematicError(
                "endpoint stable atom ids must form a complete bijection"
            )
        order_b = np.asarray(
            [lookup[str(atom_id)] for atom_id in source_ids], dtype=int
        )
    else:
        order_b = np.asarray(best_atom_mapping(mol_a, mol_b), dtype=int)
    if order_b.shape != (len(mol_a),) or set(order_b.tolist()) != set(
        range(len(mol_b))
    ):
        raise KinematicError("endpoint atom mapping must be a complete bijection")
    if tuple(mol_a.get_chemical_symbols()) != tuple(
        mol_b.get_chemical_symbols()[int(index)] for index in order_b
    ):
        raise KinematicError("endpoint atom mapping contains an element mismatch")
    mapping = {
        source_view.atom_ids[index]: target_view.atom_ids[int(target)]
        for index, target in enumerate(order_b)
    }

    positions_a = np.asarray(mol_a.get_positions(), dtype=float)
    positions_b = np.asarray(mol_b.get_positions(), dtype=float)[order_b]
    center_a = positions_a[list(ring)].mean(axis=0)
    center_b = positions_b[list(ring)].mean(axis=0)
    rotation, _ = kabsch_align(
        positions_a[list(ring)] - center_a,
        positions_b[list(ring)] - center_b,
    )
    # Fit the ring in A's frame. The explicit atom mapping remains in B order.
    aligned = (positions_b - center_b) @ rotation + center_a
    native = np.empty_like(aligned)
    native[order_b] = aligned
    target = mol_b.copy()
    target_images = _embedded_image_shifts(target)
    target.set_positions(native)
    _strip_stale_frac_arrays(target)
    target._calc_results = None
    target.calc = None
    _refresh_contiguous_bond_geometry(target, image_shifts=target_images)
    _refresh_atom_entity(target, None, target_view.atom_ids)

    ring_model = build_ring_model(mol_a, policy)
    outcome = interpolate_ring_conformation(
        mol_a,
        target,
        policy.atom_ids,
        n_images=int(n_images),
        mapping=mapping,
        policy=policy,
        active_dofs=ring_model.active_dofs(),
        return_result=True,
    )
    if not outcome.accepted:
        raise RingConformationSolveError(
            f"constrained ring interpolation not accepted: {outcome.message}", outcome
        )

    frames = []
    for fraction, local_frame in zip(outcome.path.lambdas, outcome.frames):
        frame = local_frame.copy()
        image_shifts = _embedded_image_shifts(frame)
        positions = interpolate_rigid_positions(
            frame.positions,
            center=center_a,
            rotation=rotation,
            translation=center_b - center_a,
            lam=float(fraction),
            method=method,
        )
        frame.set_positions(positions)
        _strip_stale_frac_arrays(frame)
        frame._calc_results = None
        frame.calc = None
        _refresh_contiguous_bond_geometry(frame, image_shifts=image_shifts)
        _refresh_atom_entity(frame, None, source_view.atom_ids)
        frame.info["kinematic_legacy_ring_method"] = "constrained"
        frame.info["kinematic_rigid_method"] = method.value
        frames.append(frame)
    for label, frame, target_positions in (
        ("initial", frames[0], positions_a),
        ("final", frames[-1], positions_b),
    ):
        error = float(
            np.max(np.linalg.norm(frame.positions - target_positions, axis=1))
        )
        if not np.isfinite(error) or error > KINEMATICS_FIT_POSITION_TOL_A:
            raise RingConformationSolveError(
                f"{label} mapped endpoint exceeds its positional tolerance", outcome
            )
    return frames


def interpolate_molecule_with_internal_dofs(
    mol_a: CrystalMolecule,
    mol_b: CrystalMolecule,
    n_images: int = 11,
    *,
    rigid_method: str = "se3_screw",
    ring_atoms: Sequence[int] | None = None,
    torsion_bonds: Sequence[tuple[int, int]] | None = None,
    ring_method: str = "legacy",
    ring_policy=None,
) -> list[CrystalMolecule]:
    """Interpolate two conformers using rigid and internal coordinates.

    The endpoints are atom-mapped with the existing graph-aware matcher.  The
    rigid component follows the selected SE(3)/SO(3)/SLERP path, while bridge
    bonds use shortest signed dihedral changes.  When ``ring_atoms`` is given,
    its Cremer-Pople amplitudes and phases are interpolated for the ring
    coordinates.  If omitted, the first simple ring is used when one exists.

    ``ring_method="legacy"`` preserves the existing coordinate interpolation.
    ``"constrained"`` uses the shared kinematic ring solver for an isolated
    simple ring, transports its branches, and composes the selected rigid pose.
    Independent bridge-torsion schedules and periodic structures are not yet
    supported by that adapter and are explicitly refused. A ``ring_policy``
    can only be supplied for the constrained backend. Frame validity is
    independently checked at the sampled images, not between them.
    """
    if not isinstance(mol_a, CrystalMolecule) or not isinstance(mol_b, CrystalMolecule):
        raise TypeError("mol_a and mol_b must be CrystalMolecule instances.")
    method = coerce_interpolation_method(rigid_method)
    if isinstance(n_images, bool) or int(n_images) != n_images or n_images < 1:
        raise ValueError("n_images must be an integer >= 1")
    if ring_method not in {"legacy", "constrained"}:
        raise ValueError("ring_method must be 'legacy' or 'constrained'")
    if ring_method == "constrained":
        return _interpolate_constrained_ring(
            mol_a,
            mol_b,
            n_images,
            method=method,
            ring_atoms=ring_atoms,
            torsion_bonds=torsion_bonds,
            ring_policy=ring_policy,
        )
    if ring_policy is not None:
        raise ValueError("ring_policy requires ring_method='constrained'")

    from .interpolation import best_atom_mapping

    order_b = best_atom_mapping(mol_a, mol_b)
    positions_a = np.asarray(mol_a.get_positions(), dtype=float)
    positions_b = np.asarray(mol_b.get_positions(), dtype=float)[order_b]
    com_a = np.asarray(mol_a.get_center_of_mass(), dtype=float)
    com_b = np.asarray(mol_b.get_center_of_mass(), dtype=float)
    centered_a = positions_a - com_a
    centered_b = positions_b - com_b
    # This provisional alignment is used only to express ring-plane coordinates
    # in A's frame.  The actual rigid pose is fitted *after* internal motion is
    # constructed below; fitting the complete A→B pair first double-counts
    # internal torsions.
    provisional_rotation, _ = kabsch_align(centered_a, centered_b)
    positions_b_in_a = centered_b @ provisional_rotation + com_a

    if torsion_bonds is None:
        torsion_bonds = _auto_torsion_bonds(mol_a)
    torsion_descriptors = []
    for bond in torsion_bonds:
        # Dihedrals are invariant under the endpoint's rigid pose, so compare
        # directly with mapped B coordinates.  This keeps the internal path
        # independent of the provisional Kabsch orientation.
        descriptor = _torsion_descriptor(mol_a, positions_a, positions_b, bond)
        if descriptor is not None:
            torsion_descriptors.append(
                (tuple(int(value) for value in bond), descriptor[-1])
            )

    if ring_atoms is None:
        ring_systems = find_ring_systems(mol_a)
        simple = [system for system in ring_systems if system.is_simple]
        ring_atoms = simple[0].ring_atoms if simple else None
    if ring_atoms is not None:
        ring_atoms = tuple(int(index) for index in ring_atoms)
        puckering_coordinates(mol_a, ring_atoms)

    def _internal_without_rigid(fraction: float) -> np.ndarray:
        """Build internal coordinates in the A reference frame.

        Bridge torsions and ring modes provide the requested internal path;
        any remaining endpoint displacement is added as a residual below.
        Evaluating this function at one is intentional: it gives the residual
        endpoint of the selected internal-coordinate model without snapping.
        """
        if fraction <= 0.0:
            return positions_a.copy()

        if torsion_descriptors:
            working = mol_a.copy()
            from .bond_rotation import rotate_fragment_about_bond

            for (atom_i, atom_j), delta in torsion_descriptors:
                working = rotate_fragment_about_bond(
                    working,
                    atom_i,
                    atom_j,
                    np.degrees(fraction * delta),
                )
            raw = np.asarray(working.get_positions(), dtype=float)
        else:
            raw = (1.0 - fraction) * positions_a + fraction * positions_b_in_a

        if ring_atoms is not None and fraction <= 1.0:
            # Replace only the selected ring indices; preserve side-chain and
            # other internal motion already present in ``raw``.
            raw = _interpolate_ring_positions(
                mol_a, raw, positions_b_in_a, ring_atoms, fraction
            )
        return _center_positions(raw, mol_a, com_a)

    # A torsion/ring path can leave residual bond-length or bond-angle changes
    # at B.  Carry that residual continuously instead of forcing B only on the
    # final frame (which creates an endpoint jump).
    internal_endpoint = _internal_without_rigid(1.0)
    internal_center = com_a
    centered_internal_endpoint = internal_endpoint - internal_center
    residual_rotation, _ = kabsch_align(centered_internal_endpoint, centered_b)
    residual_translation = com_b - internal_center
    # Express B in the endpoint of the internal path's frame.  The difference
    # is the residual bond-length/angle (or ring) motion to add continuously.
    positions_b_in_internal = centered_b @ residual_rotation + internal_center
    internal_residual = positions_b_in_internal - internal_endpoint

    frames: list[CrystalMolecule] = []
    for lam in path_lambda_values(int(n_images), True):
        fraction = float(lam)
        if fraction >= 1.0:
            # Use the residual-frame target so the endpoint is reached through
            # the same decomposition as interior frames; no final-frame snap
            # is needed to hide a discontinuity.
            internal = positions_b_in_internal.copy()
        else:
            internal = _internal_without_rigid(fraction) + fraction * internal_residual
            internal = _center_positions(internal, mol_a, com_a)

        internal_com = np.average(internal, axis=0, weights=mol_a.get_masses())
        internal_centered = internal - internal_com + com_a
        pose = interpolate_rigid_positions(
            internal_centered,
            center=internal_center,
            rotation=residual_rotation,
            translation=residual_translation,
            lam=fraction,
            method=method,
        )
        # Keep the public endpoint bit-for-bit identical to mapped B.  The
        # residual-frame construction above already makes this a continuous
        # limit; this assignment only removes floating-point Kabsch noise.
        if fraction >= 1.0:
            pose = positions_b.copy()
        elif fraction <= 0.0:
            pose = positions_a.copy()
        frame = mol_a.copy()
        # Freeze the source embedding's lattice images before replacing
        # coordinates. An interpolated pose can cross a cell face without
        # changing which image an explicit periodic contact refers to.
        image_shifts = _embedded_image_shifts(frame)
        frame.set_positions(pose)
        _strip_stale_frac_arrays(frame)
        frame._calc_results = None
        # ``CrystalMolecule.copy()`` also copies a materialized graph.  Updating
        # coordinates alone therefore leaves cached edge vectors/distances at
        # the source geometry; refresh the cache for every emitted frame.
        _refresh_contiguous_bond_geometry(frame, image_shifts=image_shifts)
        frames.append(frame)
    return frames
