"""A left-handed cell written to CIF comes back as the same crystal, not its mirror image.

Oracle: exact. A CIF stores no handedness, so the reader always builds a right-handed cell.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.io.cif import read_mol_crystal
from molcrys_kit.io.output import write_cif
from molcrys_kit.structures.crystal import MolecularCrystal

RIGHT = np.array([[8.0, 0.0, 0.0], [1.0, 9.0, 0.0], [0.7, 1.3, 10.0]])
CELLS = {"right": RIGHT, "swapped": RIGHT[[1, 0, 2]], "reversed": RIGHT * [[1], [1], [-1]]}
LENGTHS = {"H": 1.09, "F": 1.36, "Cl": 1.77, "Br": 1.94}
DIRECTIONS = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)


def _crystal(lattice, centre=(0.1, 0.2, 9.8), **arrays):
    """CHFClBr near a corner, so that the molecule crosses cell boundaries."""
    centre = np.array(centre)
    positions = [centre] + [centre + r * d for r, d in zip(LENGTHS.values(), DIRECTIONS)]
    molecule = Atoms(["C", *LENGTHS], positions=positions)
    for name, values in arrays.items():
        molecule.set_array(name, np.asarray(values))
    return MolecularCrystal(lattice, [molecule])


def _chirality(crystal):
    molecule = crystal.get_unwrapped_molecules()[0]
    symbols, xyz = molecule.get_chemical_symbols(), molecule.get_positions()
    h, f, cl, br = (xyz[symbols.index(s)] for s in LENGTHS)
    return int(np.sign(np.dot(f - h, np.cross(cl - h, br - h))))


@pytest.mark.parametrize("name", CELLS)
def test_round_trip_keeps_the_enantiomer(name, tmp_path):
    crystal = _crystal(CELLS[name])
    path = tmp_path / "x.cif"
    write_cif(crystal, str(path))
    back = read_mol_crystal(str(path))
    assert np.linalg.det(back.lattice) > 0
    assert _chirality(back) == _chirality(crystal)
    assert np.allclose(back.get_lattice_parameters(), crystal.get_lattice_parameters(), atol=1e-5)
    # every distance, across cells too
    kept = np.sort(crystal.to_ase().get_all_distances(mic=True).ravel())
    assert np.allclose(np.sort(back.to_ase().get_all_distances(mic=True).ravel()), kept, atol=1e-4)


def test_symmetry_cif_of_a_left_handed_cell_is_refused():
    context = SimpleNamespace(lattice=CELLS["swapped"], operations=())
    with pytest.raises(ValueError, match="left-handed"):
        write_cif(_crystal(CELLS["swapped"]), representation="asu", symmetry=context)
