"""``get_supercell`` of chains, layers and frameworks keeps every contact."""

from collections import Counter

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.chemistry.annotation import annotate_chemistry
from molcrys_kit.constants.config import KEY_ATOM_ID, KEY_LABEL
from molcrys_kit.io.cif import read_mol_crystal
from molcrys_kit.io.output import write_cif
from molcrys_kit.operations.hydrogen_completion import add_hydrogens
from molcrys_kit.structures import MolecularCrystal

# symbols, fractional coordinates and cell of one repeat unit
NETS = {
    "chain": ("CC", [[0.0, 0.5, 0.5], [0.5, 0.58, 0.5]], np.diag([2.55, 10, 10])),
    "layer": (
        "CC",
        [[1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]],
        [[2.46, 0, 0], [-1.23, 2.1304, 0], [0, 0, 10]],
    ),
    "square_net": ("C", [[0.2, 0.3, 0.5]], np.diag([1.5, 1.5, 10])),
}


def _build(symbols, fractional, cell, repeats=(1, 1, 1)):
    """A crystal written directly in a cell ``repeats`` times the repeat unit."""
    cell = np.asarray(cell, dtype=float)
    shifts = list(np.ndindex(*repeats))
    positions = np.vstack([(np.asarray(fractional) + s) @ cell for s in shifts])
    atoms = Atoms(
        list(symbols) * len(shifts),
        positions=positions,
        cell=cell * np.asarray(repeats)[:, None],
        pbc=True,
    )
    return MolecularCrystal.from_ase(atoms)


def _contacts(crystal, decimals=4):
    """Orientation-free multiset of (wrapped endpoints, vector)."""
    inverse = np.linalg.inv(crystal.lattice)
    sites = {site.global_index: site for site in crystal.get_site_records()}

    def wrapped(index):
        fractional = np.asarray(sites[index].cartesian_position_A) @ inverse
        return tuple(np.round(np.round(fractional, decimals) % 1.0, decimals) + 0.0)

    rows = Counter()
    for record in crystal.get_bond_records():
        a = wrapped(record.left_global_index)
        b = wrapped(record.right_global_index)
        vector = np.round(record.vector_A, decimals)
        rows[min((a, b, tuple(vector + 0.0)), (b, a, tuple(0.0 - vector)))] += 1
    return rows


def _assert_records_match_atoms(crystal):
    """``vector_A`` and ``right_image_shift`` describe the same image."""
    sites = {site.global_index: site for site in crystal.get_site_records()}
    for record in crystal.get_bond_records():
        left = sites[record.left_global_index]
        right = sites[record.right_global_index]
        translation = np.asarray(record.right_image_shift) - np.subtract(
            right.image_shift, left.image_shift
        )
        np.testing.assert_allclose(
            np.subtract(right.cartesian_position_A, left.cartesian_position_A)
            + translation @ crystal.lattice,
            record.vector_A,
            atol=1e-8,
        )


@pytest.mark.parametrize(
    "repeats", [(1, 1, 1), (3, 1, 1), (1, 3, 1), (2, 2, 1), (3, 2, 2)]
)
@pytest.mark.parametrize("net", NETS)
def test_supercell_equals_the_cell_written_directly(net, repeats):
    supercell = _build(*NETS[net]).get_supercell(*repeats)
    direct = _build(*NETS[net], repeats=repeats)

    assert _contacts(supercell) == _contacts(direct)
    assert sorted(map(len, supercell.molecules)) == sorted(map(len, direct.molecules))
    _assert_records_match_atoms(supercell)
    for molecule, global_indices in zip(
        supercell.molecules, supercell._molecule_global_indices()
    ):
        local = {value: i for i, value in enumerate(global_indices)}
        for left, right in molecule.info["bond_pairs"]:
            assert molecule.graph.has_edge(local[left], local[right])


@pytest.mark.parametrize("grow", [True, False], ids=["supercell", "direct"])
@pytest.mark.parametrize("net", NETS)
def test_cif_round_trip_keeps_the_periodic_contacts(net, grow, tmp_path):
    """A bond row names the bonded image, not the atom stored in the molecule."""
    if grow:
        crystal = _build(*NETS[net]).get_supercell(3, 2, 1)
    else:
        crystal = _build(*NETS[net], repeats=(3, 2, 1))
    path = str(tmp_path / "round.cif")

    write_cif(crystal, path)

    assert _contacts(read_mol_crystal(path), 3) == _contacts(crystal, 3)


def test_supercell_of_a_supercell_matches_one_step():
    unit = _build(*NETS["chain"])

    twice = unit.get_supercell(2, 1, 1).get_supercell(3, 1, 1)

    assert _contacts(twice) == _contacts(unit.get_supercell(6, 1, 1))


def test_add_hydrogens_on_a_supercell_counts_the_joined_contacts():
    supercell = _build(*NETS["chain"]).get_supercell(3, 1, 1)

    (chain,) = add_hydrogens(supercell).molecules

    assert Counter(chain.get_chemical_symbols()) == Counter({"C": 6, "H": 12})


def test_finite_guests_are_still_copied_one_by_one():
    cell = np.diag([2.55, 10.0, 10.0])
    atoms = Atoms(
        "CCOHH",
        positions=[
            [0.0, 5.0, 5.0],
            [1.275, 5.8, 5.0],
            [0.5, 1.0, 1.0],
            [1.46, 1.0, 1.0],
            [0.26, 1.93, 1.0],
        ],
        cell=cell,
        pbc=True,
    )
    crystal = MolecularCrystal.from_ase(atoms)
    # ``set_array`` would truncate to the width of the default labels.
    del crystal.molecules[1].arrays[KEY_LABEL]
    crystal.molecules[1].set_array(KEY_LABEL, np.array(["Ow", "Hw1", "Hw2"]))

    supercell = crystal.get_supercell(2, 1, 1)

    chain, *waters = supercell.molecules
    assert chain.get_chemical_formula() == "C4"
    assert [water.get_chemical_formula() for water in waters] == ["H2O", "H2O"]
    assert all("bond_records" not in water.info for water in waters)
    np.testing.assert_allclose(waters[1].positions - waters[0].positions, [cell[0]] * 3)
    assert list(waters[1].arrays[KEY_LABEL]) == ["Ow", "Hw1", "Hw2"]
    ids = [str(i) for m in supercell.molecules for i in m.arrays[KEY_ATOM_ID]]
    assert len(set(ids)) == len(ids) == 10
    _assert_records_match_atoms(supercell)


def test_finite_molecule_stored_across_a_face_is_not_joined():
    crystal = MolecularCrystal.from_ase(
        Atoms(
            "CO",
            positions=[[9.6, 5.0, 5.0], [10.7, 5.0, 5.0]],
            cell=np.diag([10.0, 10.0, 10.0]),
            pbc=True,
        )
    )
    # Wrap one atom: the stored record now reaches across the face.
    molecule = crystal.molecules[0]
    positions = molecule.get_positions()
    positions[:, 0] %= 10.0
    molecule.set_positions(positions)

    supercell = crystal.get_supercell(2, 1, 1)

    assert [len(m) for m in supercell.molecules] == [2, 2]
    assert all("bond_records" not in m.info for m in supercell.molecules)


def test_periodic_chemistry_is_reported_as_unavailable():
    crystal = _build(*NETS["chain"])
    annotate_chemistry(crystal)

    supercell = crystal.get_supercell(2, 1, 1)

    report = supercell.metadata["molcrys_supercell_chemistry"]
    assert report["finite_graphs"] == "partial"
    assert supercell.chemistry is None
    assert [m.chemical_entity for m in supercell.molecules] == [None]


def test_records_that_miss_the_coordinates_are_not_carried():
    crystal = _build(*NETS["chain"])
    crystal.molecules[0].positions[1, 1] += 0.1

    with pytest.warns(UserWarning, match="do not match its coordinates"):
        supercell = crystal.get_supercell(2, 1, 1)

    assert all("bond_records" not in m.info for m in supercell.molecules)
