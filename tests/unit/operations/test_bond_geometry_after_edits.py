"""``get_bond_records`` follows the atoms through in-place coordinate edits."""

import networkx as nx
import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.chemistry.annotation import annotate_chemistry
from molcrys_kit.operations.bond_rotation import rotate_fragment_in_crystal
from molcrys_kit.operations.hydrogen_completion import (
    HydrogenCompleter,
    add_hydrogens,
)
from molcrys_kit.operations.interpolation import (
    interpolate_crystal,
    interpolate_crystal_vc,
)
from molcrys_kit.operations.molecule_manipulation import MoleculeManipulator
from molcrys_kit.operations.perturbation import (
    apply_directional_displacement,
    apply_gaussian_displacement_molecule,
    apply_random_rotation,
)
from molcrys_kit.operations.reorientation import reorient_crystal
from molcrys_kit.operations.rotation import (
    rotate_molecule_at_center,
    rotate_molecule_at_com,
)
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.structures.molecule import CrystalMolecule

Z_AXIS = np.array([0.0, 0.0, 1.0])

EDITS = {
    "rotate-at-com": lambda molecule: rotate_molecule_at_com(molecule, Z_AXIS, 180.0),
    "rotate-at-center": lambda molecule: rotate_molecule_at_center(
        molecule, Z_AXIS, 90.0
    ),
    "random-rotation": lambda molecule: apply_random_rotation(molecule, 90.0),
    "gaussian": lambda molecule: apply_gaussian_displacement_molecule(molecule, 0.05),
    "directional": lambda molecule: apply_directional_displacement(
        molecule, np.array([1.0, 1.0, 0.0]), 0.5
    ),
}

PLACEMENTS = {
    "inside-cell": [[4.0, 5, 5], [5.1, 5, 5]],
    "face-crossing": [[9.6, 5, 5], [0.7, 5, 5]],
    "source-outside-cell": [[9.6, 5, 5], [10.7, 5, 5]],
    "negative-source": [[-0.4, 5, 5], [0.7, 5, 5]],
}


def _crystal(symbols, positions, cell=(10.0, 10.0, 10.0)) -> MolecularCrystal:
    return MolecularCrystal.from_ase(
        Atoms(symbols, positions=positions, cell=np.diag(cell), pbc=True)
    )


def _separation(crystal, record) -> np.ndarray:
    positions = crystal.molecules[record.molecule_index].get_positions()
    return positions[record.right_local_index] - positions[record.left_local_index]


def _assert_records_match_atoms(crystal) -> None:
    """In a finite molecule each record is the separation of its two atoms."""
    records = crystal.get_bond_records()
    assert records
    for record in records:
        expected = _separation(crystal, record)
        np.testing.assert_allclose(record.vector_A, expected, atol=1e-8)
        assert record.distance_A == pytest.approx(np.linalg.norm(expected))


def _lattice_parts(crystal) -> dict:
    """Return the part of each contact vector that comes from the lattice."""
    return {
        record.right_image_shift: np.asarray(record.vector_A)
        - _separation(crystal, record)
        for record in crystal.get_bond_records()
    }


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("edit", EDITS)
def test_edit_moves_bond_geometry_with_the_atoms(edit, placement):
    np.random.seed(0)
    crystal = _crystal("CO", PLACEMENTS[placement])
    molecule = crystal.molecules[0]
    before = crystal.get_bond_records()[0]

    EDITS[edit](molecule)

    _assert_records_match_atoms(crystal)
    after = crystal.get_bond_records()[0]
    assert after.right_image_shift == before.right_image_shift
    assert after.role == before.role
    ((_, _, edge),) = molecule.graph.edges(data=True)
    assert edge["distance"] == pytest.approx(after.distance_A)


def test_rotation_keeps_periodic_contacts_on_their_images():
    crystal = _crystal("CO", [[0, 5, 5], [1.4, 5, 5]], cell=(2.8, 10, 10))
    before = _lattice_parts(crystal)
    assert len(before) == 2

    rotate_molecule_at_com(crystal.molecules[0], Z_AXIS, 20.0)

    after = _lattice_parts(crystal)
    assert after.keys() == before.keys()
    for shift, lattice_part in before.items():
        np.testing.assert_allclose(after[shift], lattice_part, atol=1e-8)
    assert crystal.get_connectivity_report().max_rank == 1


@pytest.mark.parametrize(
    "interpolate,end_cell",
    [(interpolate_crystal, 10.0), (interpolate_crystal_vc, 11.0)],
)
def test_interpolation_frames_carry_bond_geometry(interpolate, end_cell):
    start = _crystal("CO", PLACEMENTS["face-crossing"])
    end = _crystal("CO", [[5, 5, 5], [5, 6.1, 5]], cell=(end_cell,) * 3)
    source = start.get_bond_records()

    frames = interpolate(start, end, n_images=3)

    for frame in frames:
        _assert_records_match_atoms(frame)
    assert start.get_bond_records() == source


def test_variable_cell_frames_use_their_own_lattice_for_periodic_contacts():
    start = _crystal("CO", [[0, 5, 5], [1.4, 5, 5]], cell=(2.8, 10, 10))
    end = _crystal("CO", [[0, 5, 5], [1.4, 5, 5]], cell=(3.0, 10, 10))

    for frame in interpolate_crystal_vc(start, end, n_images=3):
        length = frame.lattice[0, 0]
        distances = sorted(record.distance_A for record in frame.get_bond_records())
        assert distances == pytest.approx(sorted([1.4, length - 1.4]))
        assert frame.get_connectivity_report().max_rank == 1


def test_replacement_rotated_out_of_a_clash_carries_bond_geometry():
    host = MolecularCrystal.from_ase(
        Atoms(
            "COHe",
            positions=[[5, 5, 5], [6.1, 5, 5], [7.6, 5, 5]],
            cell=np.diag([20.0] * 3),
            pbc=True,
        )
    )
    index = next(i for i, item in enumerate(host.molecules) if len(item) == 2)
    guest = host.molecules[index].copy()
    np.random.seed(1)

    result = MoleculeManipulator(host).replace_molecule(
        index, guest, clash_threshold=1.8
    )

    assert not np.allclose(result.molecules[index].positions, guest.positions)
    _assert_records_match_atoms(result)


def test_hydrogen_conformer_rotation_carries_bond_geometry():
    crystal = _crystal(
        "COH4",
        [
            [5.00, 5.00, 5.00],
            [6.43, 5.00, 5.00],
            [6.75, 5.90, 5.00],
            [4.64, 6.03, 5.00],
            [4.64, 4.49, 5.89],
            [4.64, 4.49, 4.11],
        ],
    )
    (molecule,) = crystal.molecules
    symbols = molecule.get_chemical_symbols()
    before = molecule.get_positions()

    HydrogenCompleter(crystal)._rotate_hydrogens_around_bond(
        molecule, symbols.index("C"), symbols.index("O"), 60.0
    )

    assert not np.allclose(molecule.get_positions(), before)
    _assert_records_match_atoms(crystal)


COPIES = {
    "translate-molecule": lambda crystal: MoleculeManipulator(
        crystal
    ).translate_molecule(0, np.array([3.0, 1.0, 0.5])),
    "translate-atom": lambda crystal: MoleculeManipulator(crystal).translate_atom(
        0, 1, np.array([0.1, 0.0, 0.0])
    ),
    "manipulator-rotate": lambda crystal: MoleculeManipulator(crystal).rotate_molecule(
        0, Z_AXIS, 90.0
    ),
    "reorient": lambda crystal: reorient_crystal(crystal, (1, 1, 0))[0],
    "cell-identity": lambda crystal: crystal.transform_cell(matrix=np.eye(3)),
    "cell-swap": lambda crystal: crystal.transform_cell(
        matrix=np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    ),
    "cell-shear": lambda crystal: crystal.transform_cell(
        matrix=np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]])
    ),
    "cell-strain": lambda crystal: crystal.transform_cell(
        new_lattice=1.02 * crystal.lattice
    ),
}


def _assert_annotates(crystal) -> None:
    (entity,) = annotate_chemistry(crystal).components
    for record, bond in zip(crystal.get_bond_records(), entity.bonds):
        np.testing.assert_allclose(
            entity.embedding.vector(
                bond.atom1_id, bond.atom2_id, bond.atom2_image_shift
            ),
            record.vector_A,
            atol=1e-8,
            rtol=0,
        )


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("operation", COPIES)
def test_edited_copy_keeps_records_on_the_atoms(operation, placement):
    crystal = _crystal("CO", PLACEMENTS[placement])

    edited = COPIES[operation](crystal)

    _assert_records_match_atoms(edited)
    _assert_annotates(edited)


@pytest.mark.parametrize("offset", [0.0, -6.0, 12.0])
def test_bond_rotation_keeps_records_on_the_atoms(offset):
    positions = np.array(
        [[5.0, 5.0, 5.0], [6.45, 5.0, 5.0], [4.7, 5.9, 5.0], [6.75, 5.0, 5.9]]
    )
    crystal = _crystal("O2H2", positions + [offset, 0.0, 0.0])
    assert len(crystal.molecules) == 1

    edited = rotate_fragment_in_crystal(crystal, 0, 0, 1, 90.0)

    _assert_records_match_atoms(edited)
    _assert_annotates(edited)


@pytest.mark.parametrize("operation", ["cell-identity", "cell-swap", "cell-strain"])
def test_cell_change_keeps_each_periodic_contact(operation):
    crystal = _crystal("CO", [[0, 5, 5], [1.4, 5, 5]], cell=(2.8, 10, 10))

    edited = COPIES[operation](crystal)

    scale = 1.02 if operation == "cell-strain" else 1.0
    assert sorted(
        record.distance_A for record in edited.get_bond_records()
    ) == pytest.approx([1.4, 2.8 * scale - 1.4])
    assert edited.get_connectivity_report().max_rank == 1
    _assert_annotates(edited)


@pytest.mark.parametrize("second_x", [1.0, -1.0, 3.0])
@pytest.mark.parametrize("operation", ["cell-identity", "cell-swap"])
def test_cell_change_keeps_a_graph_edge_on_its_own_contact(operation, second_x):
    """Record labels and edge shifts count from different atom images."""
    crystal = _crystal("CC", [[0, 5, 5], [second_x, 5, 5]], cell=(2.0, 10, 10))
    (molecule,) = crystal.molecules
    source = np.array(molecule.graph.edges[0, 1]["vector"])

    (edited,) = COPIES[operation](crystal).molecules

    np.testing.assert_allclose(
        edited.graph.edges[0, 1]["vector"], source, atol=1e-8, rtol=0
    )


def test_cell_change_keeps_vectors_of_edges_iterated_backwards():
    crystal = _crystal("CO", [[5, 5, 5], [6.1, 5, 5]])
    (molecule,) = crystal.molecules
    molecule._graph = nx.Graph()
    molecule._graph.add_nodes_from([1, 0])
    molecule._graph.add_edge(1, 0, vector=molecule.positions[1] - molecule.positions[0])
    source = molecule._graph.edges[0, 1]["vector"].copy()

    (edited,) = crystal.transform_cell(matrix=np.eye(3)).molecules

    np.testing.assert_allclose(edited.graph.edges[0, 1]["vector"], source, atol=1e-8)


def test_change_of_basis_rewrites_a_graph_only_edge_shift():
    lattice = np.diag([2.0, 10.0, 11.0])
    molecule = CrystalMolecule(
        Atoms("CC", positions=[[0, 0, 0], [0.5, 0, 0]], cell=lattice, pbc=True),
        check_pbc=False,
    )
    molecule._graph = nx.Graph()
    molecule._graph.add_edge(
        0, 1, vector=np.array([-1.5, 0, 0]), image_shift=np.array([-1, 0, 0])
    )
    crystal = MolecularCrystal(lattice, [molecule])

    (edited,) = crystal.transform_cell(
        matrix=np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    ).molecules

    edge = edited.graph.edges[0, 1]
    np.testing.assert_allclose(edge["vector"], [-1.5, 0, 0], atol=1e-8)
    assert edge["image_shift"].tolist() == [0, 0, -1]


def _interleaved_pairs() -> MolecularCrystal:
    """Two C2 molecules whose atoms alternate in the flat ordering."""
    crystal = _crystal(
        "CCCC", [[2, 2, 2], [7, 7, 7], [3.5, 2, 2], [7, 8.5, 7]]
    )
    assert [m.info["atom_indices"] for m in crystal.molecules] == [[0, 2], [1, 3]]
    return crystal


def test_adding_hydrogens_keeps_records_on_their_atoms():
    result = add_hydrogens(_interleaved_pairs())

    assert sum(len(molecule) for molecule in result.molecules) > 4
    _assert_records_match_atoms(result)
    records = result.get_bond_records()
    for index, molecule in enumerate(result.molecules):
        assert {
            (record.left_local_index, record.right_local_index)
            for record in records
            if record.molecule_index == index
        } == {tuple(sorted(edge)) for edge in molecule.graph.edges()}
    annotate_chemistry(result)


def test_dropping_a_molecule_keeps_the_contacts_of_the_others():
    crystal = _crystal(
        "HeCC", [[1, 1, 1], [2.1, 5, 5], [0.7, 5, 5]], cell=(2.8, 10, 10)
    )
    chain = next(molecule for molecule in crystal.molecules if len(molecule) == 2)

    alone = MolecularCrystal(crystal.lattice, [chain], pbc=crystal.pbc)

    records = alone.get_bond_records()
    assert [record.distance_A for record in records] == pytest.approx([1.4, 1.4])
    assert alone.molecules[0].info["atom_indices"] == [0, 1]
    assert chain.info["atom_indices"] == [1, 2]  # the source is not modified
    annotate_chemistry(alone)


def test_records_made_from_a_graph_name_crystal_atoms():
    crystal = MolecularCrystal.from_ase_atoms(_interleaved_pairs().to_ase())
    crystal.molecules[1].get_graph()

    moved = MoleculeManipulator(crystal).translate_molecule(1, np.array([0.5, 0, 0]))

    (record,) = moved.molecules[1].info["bond_records"]
    assert (record["left"], record["right"]) == (1, 3)
    _assert_records_match_atoms(moved)


@pytest.mark.parametrize("saved_pairs", [False, True])
def test_detaching_a_graph_only_molecule_rebases_its_saved_indices(saved_pairs):
    atoms = Atoms(
        "HeOH", positions=[[5, 5, 5], [0.1, 5, 5], [1, 5, 5]], cell=[10] * 3, pbc=True
    )
    atoms.set_array("molecule_index", np.array([0, 1, 1]))
    source = MolecularCrystal.from_ase_atoms(atoms)
    pair = source.molecules[1]
    assert pair.info["atom_indices"] == [1, 2]
    assert "bond_records" not in pair.info
    if saved_pairs:
        pair.info["bond_pairs"] = [(1, 2)]

    alone = MolecularCrystal(source.lattice, [pair])
    (molecule,) = alone.molecules
    assert molecule.info["atom_indices"] == [0, 1]
    if saved_pairs:
        assert molecule.info["bond_pairs"] == [(0, 1)]
    molecule.get_graph()
    rotate_molecule_at_com(molecule, Z_AXIS, 90)
    assert "bond_records" not in molecule.info
    (bond,) = alone.get_bond_records()
    assert (bond.left_global_index, bond.right_global_index) == (0, 1)
    np.testing.assert_allclose(bond.vector_A, [0, 0.9, 0], atol=1e-8)
    assert pair.info["atom_indices"] == [1, 2]
