"""
Rotation operations for molecular crystals.

This module provides functions for rotating molecules and crystals.
"""

import numpy as np
from ..structures._rigid_com import _stored_bonds
from ..structures._supercell_periodic import _record_offset, unwrap_contact_images
from ..constants.config import KEY_IMAGE_SHIFT
from ..structures.molecule import (
    CrystalMolecule,
    _embedded_image_shifts,
    _set_positions_carrying_bonds,
)
from ..utils.geometry import get_rotation_matrix


def _rotation_offsets(molecule, positions):
    """Lift a wrapped finite molecule without changing its stored images."""
    pbc = np.asarray(molecule.get_pbc(), dtype=bool)
    if not pbc.any() or (
        molecule._graph is None and not molecule.info.get("bond_records")
    ):
        return np.zeros_like(positions)

    cell = np.asarray(molecule.get_cell(), dtype=float)
    inverse = np.linalg.pinv(cell)
    contacts = []
    for left, right, vector, _, record in _stored_bonds(
        molecule, positions, cell, "molecule"
    ):
        shift = _record_offset(positions, left, right, vector, cell, inverse, pbc)
        if shift is None:
            raise ValueError("Bond vector is inconsistent with the stored positions.")
        contacts.append((left, right, shift, record))

    if not any(any(shift) for _, _, shift, _ in contacts):
        return np.zeros_like(positions)
    images = unwrap_contact_images(len(molecule), contacts)
    if any(
        not np.array_equal(images[right] - images[left], shift)
        for left, right, shift, _ in contacts
    ):
        # A periodic network has no finite lift. Preserve the existing fixed-cell
        # edit, rotating the stored positions and keeping all lattice offsets.
        return np.zeros_like(positions)
    return images @ cell


def _rotated_positions(molecule, axis, angle, center):
    """Rotate about the intact molecule's pivot, then restore its storage images."""
    if center not in ("com", "centroid"):
        raise ValueError(f"Unknown center mode '{center}'. Use 'com' or 'centroid'.")
    positions = molecule.get_positions()
    offsets = _rotation_offsets(molecule, positions)
    whole = positions + offsets
    masses = molecule.get_masses() if center == "com" else None
    pivot = np.average(whole, axis=0, weights=masses)
    matrix = get_rotation_matrix(axis, np.radians(angle))
    rotated = (whole - pivot) @ matrix.T + pivot
    return rotated - offsets


def _rotate_about_center(molecule, axis, angle, center):
    """Keep an in-place graph-only edit independent of crystal-wide numbering."""
    positions = _rotated_positions(molecule, axis, angle, center)
    if molecule._graph is not None and not molecule.info.get("bond_records"):
        # Keep the reference images before moving atoms through a cell face or
        # dropping CIF fractions. The graph still owns its contact offsets.
        molecule.set_array(KEY_IMAGE_SHIFT, _embedded_image_shifts(molecule))
    _set_positions_carrying_bonds(molecule, positions)


def rotate_molecule_at_center(
    molecule: CrystalMolecule, axis: np.ndarray, angle: float
) -> None:
    """
    Rotate a molecule around its centroid by a specified angle around a given axis.

    Parameters
    ----------
    molecule : CrystalMolecule
        The molecule to rotate.
    axis : np.ndarray
        The rotation axis as a 3D vector.
    angle : float
        The rotation angle in degrees.
    """
    _rotate_about_center(molecule, axis, angle, "centroid")


def rotate_molecule_at_com(
    molecule: CrystalMolecule, axis: np.ndarray, angle: float
) -> None:
    """
    Rotate a molecule around its center of mass by a specified angle around a given axis.

    Parameters
    ----------
    molecule : CrystalMolecule
        The molecule to rotate.
    axis : np.ndarray
        The rotation axis as a 3D vector.
    angle : float
        The rotation angle in degrees.
    """
    _rotate_about_center(molecule, axis, angle, "com")
