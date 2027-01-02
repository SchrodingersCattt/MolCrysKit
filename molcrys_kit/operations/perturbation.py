"""
Operations for applying perturbations to molecular crystals.

This module provides functions for applying various types of displacements
and perturbations to molecular crystals and individual molecules.
"""

import numpy as np
from ..constants.config import KEY_ATOM_ID
from ..structures.crystal import _adopt_molecule_entities
from ..structures.molecule import CrystalMolecule, _set_positions_carrying_bonds
from .rotation import rotate_molecule_at_center


def apply_gaussian_displacement_molecule(
    molecule: CrystalMolecule, sigma: float
) -> None:
    """
    Apply random Gaussian displacement to a molecule.

    Parameters
    ----------
    molecule : Molecule
        The molecule to perturb.
    sigma : float
        Standard deviation of the Gaussian distribution (in fractional coordinates).
    """
    _gaussian_displacement(molecule, sigma)


def _gaussian_displacement(molecule: CrystalMolecule, sigma: float):
    """Perturb ``molecule`` and return the motion of its chemical entities."""
    # Get current positions
    positions = molecule.get_positions()

    # Generate random displacements
    displacements = np.random.normal(0, sigma, positions.shape)

    # Apply displacements
    new_positions = positions + displacements
    return _set_positions_carrying_bonds(molecule, new_positions)


def apply_gaussian_displacement_crystal(crystal, sigma: float) -> None:
    """
    Apply random Gaussian displacement to all molecules in a crystal.

    Parameters
    ----------
    crystal : MolecularCrystal
        The crystal to perturb.
    sigma : float
        Standard deviation of the Gaussian displacement (in Angstroms).
    """
    motions = {}
    for index, molecule in enumerate(crystal.molecules):
        motion = _gaussian_displacement(molecule, sigma)
        if KEY_ATOM_ID in molecule.arrays:
            motions[index] = motion
    _adopt_molecule_entities(crystal, motions)


def apply_directional_displacement(
    molecule: CrystalMolecule, direction: np.ndarray, magnitude: float
) -> None:
    """
    Apply directed displacement to a molecule.

    Parameters
    ----------
    molecule : Molecule
        The molecule to displace.
    direction : np.ndarray
        Direction vector for displacement.
    magnitude : float
        Magnitude of displacement (in fractional coordinates).
    """
    # Normalize direction vector
    direction = np.array(direction)
    direction = direction / np.linalg.norm(direction)

    # Calculate displacement vector
    displacement = direction * magnitude

    # Get current positions
    positions = molecule.get_positions()

    # Apply displacement
    new_positions = positions + displacement
    _set_positions_carrying_bonds(molecule, new_positions)


def apply_random_rotation(molecule: CrystalMolecule, max_angle: float = 10.0) -> None:
    """
    Apply a random rotation to a molecule.

    Parameters
    ----------
    molecule : CrystalMolecule
        The molecule to rotate.
    max_angle : float, default=10.0
        Maximum rotation angle in degrees.
    """
    # Generate random rotation axis
    axis = np.random.randn(3)
    axis = axis / np.linalg.norm(axis)

    # Generate random rotation angle
    angle = np.random.uniform(0, max_angle)

    rotate_molecule_at_center(molecule, axis, angle)
