"""Atoms wrapped into the cell between ``to_ase`` and ``from_ase_atoms``."""

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.chemistry.annotation import annotate_chemistry
from molcrys_kit.constants.config import KEY_ATOM_ID, KEY_BOND_RECORDS_INFO
from molcrys_kit.structures import MolecularCrystal

CELLS = {
    "cubic": np.diag([10.0, 10.0, 10.0]),
    "triclinic": np.array([[9.0, 0.0, 0.0], [3.0, 10.0, 0.0], [-2.0, 2.5, 11.0]]),
}
# A water whose bonds have components along all three axes, of both signs.
WATER = np.array([[0.0, 0.0, 0.0], [0.8, -0.3, 0.3], [-0.5, 0.6, -0.5]])


def _crystal(*origins, cell=CELLS["cubic"], **arrays):
    positions = np.vstack([WATER + origin for origin in origins])
    atoms = Atoms("OHH" * len(origins), positions=positions, cell=cell, pbc=True)
    for key, values in arrays.items():
        atoms.set_array(key, np.asarray(values))
    return MolecularCrystal.from_ase(atoms)


def _bonds(crystal):
    return [
        (
            record.left_global_index,
            record.right_global_index,
            record.right_image_shift,
            tuple(np.round(record.vector_A, 6) + 0.0),
        )
        for record in crystal.get_bond_records()
    ]


def _vectors(crystal):
    return [(left, right, vector) for left, right, _, vector in _bonds(crystal)]


def _wrapped(crystal, shift=(0.0, 0.0, 0.0)):
    atoms = crystal.to_ase()
    atoms.positions += shift
    atoms.wrap()
    return atoms


def test_water_wrapped_across_a_face_keeps_both_bonds():
    crystal = MolecularCrystal.from_ase(
        Atoms(
            "OHH",
            positions=[[4, 5, 5], [4.8, 5.3, 5], [3.5, 5.8, 5]],
            cell=np.diag([10, 10, 10]),
            pbc=True,
        )
    )
    atoms = _wrapped(crystal, (-3.9, 0.0, 0.0))
    given = atoms.positions.copy()

    restored = MolecularCrystal.from_ase_atoms(atoms)

    assert _vectors(restored) == _vectors(crystal)
    assert _vectors(restored) == _vectors(MolecularCrystal.from_ase(atoms))
    # The coordinates are as given, and the input is left alone.
    np.testing.assert_array_equal(restored.molecules[0].positions, given)
    np.testing.assert_array_equal(atoms.positions, given)
    # The bond across the face survives a second round trip and a supercell.
    again = MolecularCrystal.from_ase_atoms(restored.to_ase())
    assert _bonds(again) == _bonds(restored)
    supercell = restored.get_supercell(2, 1, 1)
    assert [m.get_chemical_formula() for m in supercell.molecules] == ["H2O"] * 2
    assert len(supercell.get_bond_records()) == 4


@pytest.mark.parametrize("cell", CELLS.values(), ids=CELLS.keys())
@pytest.mark.parametrize(
    "corner",
    [(0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0), (0, 0, 0)],
    ids=["a-face", "b-face", "c-face", "corner"],
)
def test_water_wrapped_across_any_face_keeps_both_bonds(cell, corner):
    crystal = _crystal(np.array([0.4, 0.4, 0.4]) @ cell, cell=cell)
    atoms = _wrapped(crystal, (np.asarray(corner) - 0.4) @ cell + 0.05)

    restored = MolecularCrystal.from_ase_atoms(atoms)

    assert _vectors(restored) == _vectors(crystal)
    assert _vectors(restored) == _vectors(MolecularCrystal.from_ase(atoms))


def test_every_bond_across_a_face_is_kept_in_a_ring():
    ring = [[9.5, 5.0, 5.0], [11.0, 5.0, 5.0], [11.0, 6.5, 5.0], [9.5, 6.5, 5.0]]
    crystal = MolecularCrystal.from_ase(
        Atoms("C4", positions=ring, cell=np.diag([10.0] * 3), pbc=True)
    )
    assert len(crystal.get_bond_records()) == 4

    restored = MolecularCrystal.from_ase_atoms(_wrapped(crystal))

    assert _vectors(restored) == _vectors(crystal)


def test_coordinates_are_kept_whatever_the_molecules_do():
    crystal = _crystal([4.0, 5.0, 5.0], [8.0, 2.0, 2.0])
    atoms = _wrapped(crystal, (-3.9, 0.0, 0.0))

    restored = MolecularCrystal.from_ase_atoms(atoms)

    np.testing.assert_array_equal(
        np.vstack([m.positions for m in restored.molecules]), atoms.positions
    )
    assert _vectors(restored) == _vectors(crystal)


def test_molecule_stored_outside_the_cell_needs_no_crossing_bond():
    atoms = _crystal([0.1, 5.0, 5.0]).to_ase()
    assert atoms.get_scaled_positions(wrap=False).min() < 0

    restored = MolecularCrystal.from_ase_atoms(atoms)

    assert len(restored.get_bond_records()) == 2
    assert KEY_BOND_RECORDS_INFO not in restored.to_ase().info


def test_contact_that_closes_a_period_is_not_added_without_records():
    """Deleting the records still gives up the contacts that wind round a period."""
    atoms = MolecularCrystal.from_ase(
        Atoms(
            "CCC",
            positions=[[0.0, 5.0, 5.0], [1.3, 5.8, 5.0], [2.6, 5.0, 5.0]],
            cell=np.diag([3.9, 10, 10]),
            pbc=True,
        )
    ).to_ase()
    del atoms.info[KEY_BOND_RECORDS_INFO]

    restored = MolecularCrystal.from_ase_atoms(atoms)

    assert len(restored.get_bond_records()) == 2
    assert KEY_BOND_RECORDS_INFO not in restored.to_ase().info


def test_wrapped_atoms_that_left_their_records_keep_their_bonds():
    """Geometry takes over from stale records, across the face too."""
    crystal = _crystal([4.0, 5.0, 5.0], disorder_group=[1, 1, 1])
    atoms = crystal.to_ase()
    assert KEY_BOND_RECORDS_INFO in atoms.info
    atoms.rotate(90, "z", center=atoms.positions[0])
    atoms.positions -= [3.9, 0.0, 0.0]
    atoms.wrap()

    with pytest.warns(UserWarning, match="perceived from geometry"):
        restored = MolecularCrystal.from_ase_atoms(atoms)

    assert len(restored.get_bond_records()) == 2


def test_wrapped_chemistry_without_records_counts_images_from_the_atoms():
    crystal = _crystal([4.0, 5.0, 5.0])
    annotate_chemistry(crystal)
    atoms = crystal.to_ase()
    del atoms.info[KEY_BOND_RECORDS_INFO]
    atoms.positions -= [3.9, 0.0, 0.0]
    atoms.wrap()

    restored = MolecularCrystal.from_ase_atoms(atoms)

    (molecule,) = restored.molecules
    ids = [str(value) for value in molecule.arrays[KEY_ATOM_ID]]
    assert len(molecule.chemical_entity.bonds) == 2
    for bond in molecule.chemical_entity.bonds:
        vector = (
            molecule.positions[ids.index(bond.atom2_id)]
            - molecule.positions[ids.index(bond.atom1_id)]
            + np.asarray(bond.atom2_image_shift) @ restored.lattice
        )
        assert np.linalg.norm(vector) < 1.0
    assert len(restored.get_bond_records()) == 2
