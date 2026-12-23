"""A slab written to CIF and read back keeps the handedness of the crystal.

Oracle: exact. A CIF stores cell parameters and fractional coordinates, so the
reader rebuilds a right-handed cell. A left-handed slab cell therefore comes
back as the mirror image, which turns a chiral molecule into its enantiomer.
"""

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.io.cif import read_mol_crystal
from molcrys_kit.io.output import write_cif
from molcrys_kit.operations.surface import generate_topological_slab
from molcrys_kit.structures.crystal import MolecularCrystal

# Unequal axes and angles, so that no plane has a special in-plane basis.
LATTICE = np.array([[8.0, 0.0, 0.0], [1.0, 9.0, 0.0], [0.7, 1.3, 10.0]])
SUBSTITUENTS = {"H": 1.09, "F": 1.36, "Cl": 1.77, "Br": 1.94}
PLANES = [
    (h, k, l)
    for h in range(-1, 2)
    for k in range(-1, 2)
    for l in range(-1, 2)
    if (h, k, l) != (0, 0, 0)
]


def _chiral_crystal():
    """One CHFClBr molecule per cell, in P1."""
    directions = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
    centre = np.array([4.0, 4.5, 5.0])
    positions = [centre] + [
        centre + length * d for length, d in zip(SUBSTITUENTS.values(), directions)
    ]
    return MolecularCrystal(LATTICE, [Atoms(["C", *SUBSTITUENTS], positions=positions)])


def _chirality(crystal):
    """Sign of the substituent triple product, one entry per molecule."""
    signs = set()
    for molecule in crystal.get_unwrapped_molecules():
        symbols, positions = molecule.get_chemical_symbols(), molecule.get_positions()
        h, f, cl, br = (positions[symbols.index(symbol)] for symbol in SUBSTITUENTS)
        signs.add(int(np.sign(np.dot(f - h, np.cross(cl - h, br - h)))))
    return signs


@pytest.mark.parametrize("plane", PLANES)
def test_chirality_survives_a_cif_round_trip(plane, tmp_path):
    crystal = _chiral_crystal()
    slab = generate_topological_slab(crystal, miller_indices=plane, layers=2, vacuum=20.0)
    assert np.linalg.det(slab.lattice) > 0
    path = tmp_path / "slab.cif"
    write_cif(slab, str(path))
    assert _chirality(read_mol_crystal(str(path))) == _chirality(crystal)
