"""``transform_cell(position_mode="rigid_fractional_com")``."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis import check_cell_integrity
from molcrys_kit.constants.config import KEY_ATOM_ID
from molcrys_kit.io import read_mol_crystal, write_cif, write_extxyz
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.structures.molecule import CrystalMolecule

MODE = "rigid_fractional_com"
CUBIC = np.diag([10.0, 10.0, 10.0])
TRICLINIC = np.array([[9.0, 0.0, 0.0], [2.1, 8.4, 0.0], [-1.3, 1.7, 7.9]])
SHEAR = np.array([[1.08, 0.17, 0.0], [-0.05, 0.96, 0.09], [0.11, 0.0, 1.03]])


def _crystal(lattice, *groups, pbc=(True, True, True)):
    """Build a crystal from contiguous ``(symbols, positions)`` groups."""
    symbols, positions, owners = [], [], []
    for index, (group_symbols, group_positions) in enumerate(groups):
        atoms = Atoms(group_symbols, positions=group_positions)
        symbols += atoms.get_chemical_symbols()
        positions += list(atoms.positions)
        owners += [index] * len(atoms)
    atoms = Atoms(symbols, positions=positions, cell=lattice, pbc=pbc)
    atoms.set_array("molecule_index", np.array(owners))
    return MolecularCrystal.from_ase_atoms(atoms)


CO = ("CO", [[2.0, 3.0, 4.0], [3.1, 3.2, 4.1]])
WATER = ("OH2", [[7.0, 6.5, 2.0], [7.96, 6.5, 2.0], [6.76, 7.43, 2.0]])


def _com(molecule, positions=None):
    masses = molecule.get_masses()
    points = molecule.positions if positions is None else positions
    return masses @ points / masses.sum()


def _pairs(positions):
    return positions[:, None, :] - positions[None, :, :]


def _assert_rigid_transport(source, target, *, wrapped):
    periodic = np.asarray(source.pbc, dtype=bool)
    for before, after in zip(source.molecules, target.molecules):
        np.testing.assert_allclose(
            _pairs(after.positions), _pairs(before.positions), atol=1e-9
        )
        delta = _com(after) @ np.linalg.inv(target.lattice) - _com(
            before
        ) @ np.linalg.inv(source.lattice)
        if wrapped:
            delta[periodic] -= np.rint(delta[periodic])
        np.testing.assert_allclose(delta, 0.0, atol=1e-10)


def _assert_bond_contract(crystal):
    """Records, atom images and coordinates describe one embedding."""
    positions = crystal.to_ase().positions
    images = np.array(
        [record.image_shift for record in crystal.get_site_records()], dtype=int
    )
    wrapped = positions - images @ crystal.lattice
    for bond in crystal.get_bond_records():
        left, right = bond.left_global_index, bond.right_global_index
        np.testing.assert_allclose(
            bond.vector_A, positions[right] - positions[left], atol=1e-9
        )
        np.testing.assert_allclose(
            bond.vector_A,
            wrapped[right]
            + np.asarray(bond.right_image_shift) @ crystal.lattice
            - wrapped[left],
            atol=1e-9,
        )


@pytest.mark.parametrize("scale", [1.0, 0.93, 1.2])
@pytest.mark.parametrize("wrap_mode", ["none", "centroid"])
def test_uniform_scale_matches_hand_computed_formula(scale, wrap_mode):
    source = _crystal(CUBIC, CO, WATER)
    original = [molecule.positions.copy() for molecule in source.molecules]
    # The mass-weighted centre must not coincide with the geometric centroid.
    assert not np.allclose(_com(source.molecules[1]), source.molecules[1].get_centroid())

    target = source.transform_cell(
        matrix=scale * np.eye(3), position_mode=MODE, wrap_mode=wrap_mode
    )

    np.testing.assert_allclose(target.lattice, scale * CUBIC)
    for before, molecule in zip(original, target.molecules):
        masses = molecule.get_masses()
        com = masses @ before / masses.sum()
        fractional = com @ np.linalg.inv(CUBIC)
        expected = (before - com) + fractional @ (scale * CUBIC)
        np.testing.assert_allclose(molecule.positions, expected, atol=1e-10)
    _assert_rigid_transport(source, target, wrapped=False)
    _assert_bond_contract(target)
    for before, molecule in zip(original, source.molecules):
        np.testing.assert_array_equal(molecule.positions, before)
    np.testing.assert_array_equal(source.lattice, CUBIC)


@pytest.mark.parametrize("wrap_mode", ["none", "centroid"])
def test_triclinic_shear_matrix_and_lattice_inputs_round_trip(wrap_mode):
    source = _crystal(TRICLINIC, CO, WATER)
    by_matrix = source.transform_cell(
        matrix=SHEAR, position_mode=MODE, wrap_mode=wrap_mode
    )
    by_lattice = source.transform_cell(
        SHEAR @ TRICLINIC, position_mode=MODE, wrap_mode=wrap_mode
    )

    np.testing.assert_allclose(by_matrix.lattice, SHEAR @ TRICLINIC)
    for left, right in zip(by_matrix.molecules, by_lattice.molecules):
        np.testing.assert_allclose(left.positions, right.positions, atol=1e-10)
    _assert_rigid_transport(source, by_matrix, wrapped=wrap_mode != "none")
    _assert_bond_contract(by_matrix)

    restored = by_matrix.transform_cell(
        TRICLINIC, position_mode=MODE, wrap_mode=wrap_mode
    )
    for before, after in zip(source.molecules, restored.molecules):
        shift = (after.positions - before.positions) @ np.linalg.inv(TRICLINIC)
        np.testing.assert_allclose(shift, np.rint(shift), atol=1e-9)
        np.testing.assert_allclose(shift - shift[0], 0.0, atol=1e-9)
        np.testing.assert_array_equal(
            after.arrays[KEY_ATOM_ID], before.arrays[KEY_ATOM_ID]
        )


@pytest.mark.parametrize("wrap_mode", ["none", "centroid"])
def test_molecule_across_several_faces_stays_whole(wrap_mode):
    # Atomwise-wrapped input: the C-O pair crosses all three faces.
    atoms = Atoms(
        "CO", positions=[[9.7, 9.8, 9.75], [0.3, 0.35, 0.3]], cell=CUBIC, pbc=True
    )
    source = MolecularCrystal.from_ase(atoms)
    assert len(source.molecules) == 1
    bond = source.get_bond_records()[0]

    target = source.transform_cell(
        matrix=1.15 * np.eye(3), position_mode=MODE, wrap_mode=wrap_mode
    )

    _assert_rigid_transport(source, target, wrapped=wrap_mode != "none")
    _assert_bond_contract(target)
    (moved,) = target.get_bond_records()
    np.testing.assert_allclose(moved.vector_A, bond.vector_A, atol=1e-10)
    assert moved.role == bond.role
    if wrap_mode == "centroid":
        centre = target.molecules[0].get_centroid() @ np.linalg.inv(target.lattice)
        assert np.all((centre >= -1e-9) & (centre < 1.0))
    assert check_cell_integrity(target, reference=source).passed


def test_split_coordinates_are_made_contiguous_from_bond_records():
    molecule = CrystalMolecule(
        Atoms("CO", positions=[[9.6, 5.0, 5.0], [0.7, 5.0, 5.0]], cell=CUBIC, pbc=True),
        check_pbc=False,
    )
    molecule.info["bond_records"] = [
        {
            "left": 0,
            "right": 1,
            "right_image_shift": [1, 0, 0],
            "vector": [1.1, 0.0, 0.0],
            "role": "covalent",
        }
    ]
    source = MolecularCrystal(CUBIC, [molecule])

    target = source.transform_cell(
        matrix=1.2 * np.eye(3), position_mode=MODE, wrap_mode="none"
    )

    moved = target.molecules[0]
    np.testing.assert_allclose(moved.positions[1] - moved.positions[0], [1.1, 0, 0])
    masses = moved.get_masses()
    intact = np.array([[9.6, 5.0, 5.0], [10.7, 5.0, 5.0]])
    np.testing.assert_allclose(_com(moved), 1.2 * (masses @ intact) / masses.sum())
    _assert_bond_contract(target)
    assert target.molecules[0].graph.number_of_edges() == 1


def test_nonperiodic_axis_is_never_wrapped():
    source = _crystal(
        CUBIC,
        ("CO", [[9.0, 5.0, 12.0], [10.1, 5.0, 12.0]]),
        pbc=(True, True, False),
    )
    target = source.transform_cell(matrix=1.1 * np.eye(3), position_mode=MODE)

    _assert_rigid_transport(source, target, wrapped=True)
    fractional = target.molecules[0].get_centroid() @ np.linalg.inv(target.lattice)
    assert fractional[2] > 1.0
    np.testing.assert_array_equal(
        target.molecules[0].arrays["image_shift"][:, 2], [0, 0]
    )


def test_salt_with_monatomic_ion_keeps_identity_masses_and_metadata():
    source = _crystal(
        CUBIC,
        ("Na", [[9.5, 9.5, 9.5]]),
        ("NO3", [[4.0, 4.0, 4.0], [5.25, 4.0, 4.0], [3.4, 5.08, 4.0], [3.4, 2.92, 4.0]]),
        WATER,
    )
    water = source.molecules[2]
    water.set_masses([15.999, 2.014, 2.014])
    water.set_array("phase", np.array([3, 4, 5]))
    source._calc_results = {"energy": -1.0}

    target = source.transform_cell(
        matrix=1.07 * np.eye(3), position_mode=MODE, wrap_mode="none"
    )

    _assert_rigid_transport(source, target, wrapped=False)
    moved = target.molecules[2]
    np.testing.assert_allclose(moved.get_masses(), [15.999, 2.014, 2.014])
    np.testing.assert_array_equal(moved.arrays["phase"], [3, 4, 5])
    assert target._calc_results is None
    assert source._calc_results == {"energy": -1.0}
    assert target.metadata["cell_transform"]["position_mode"] == MODE
    assert check_cell_integrity(target, reference=source).passed


def test_chemical_entity_embedding_follows_the_atoms():
    from molcrys_kit.chemistry import annotate_chemistry

    source = _crystal(CUBIC, CO, WATER)
    annotate_chemistry(source)

    target = source.transform_cell(matrix=1.1 * np.eye(3), position_mode=MODE)

    for molecule, component in zip(target.molecules, target.chemistry.components):
        assert component is molecule.chemical_entity
        for atom_id, position in zip(molecule.arrays[KEY_ATOM_ID], molecule.positions):
            np.testing.assert_allclose(
                component.embedding.position(str(atom_id)), position
            )
        np.testing.assert_allclose(component.embedding.cell_A, target.lattice)


@pytest.mark.parametrize(
    "lengths, rank",
    [((1.5, 8.0, 8.0), 1), ((1.5, 1.5, 8.0), 2), ((1.5, 1.5, 1.5), 3)],
)
def test_periodic_network_is_refused(lengths, rank):
    source = MolecularCrystal.from_ase(
        Atoms("C", positions=[[0.2, 0.2, 0.2]], cell=np.diag(lengths), pbc=True)
    )
    with pytest.raises(ValueError, match=rf"periodic \(rank {rank}\)"):
        source.transform_cell(matrix=1.1 * np.eye(3), position_mode=MODE)


def test_unresolved_disorder_is_refused_but_a_resolved_replica_is_not():
    source = _crystal(CUBIC, CO)
    source.molecules[0].set_array("occupancy", np.array([1.0, 0.5]))
    with pytest.raises(ValueError, match="ordered"):
        source.transform_cell(matrix=np.eye(3), position_mode=MODE)

    source.disorder_provenance = {"method": "optimal"}
    source.transform_cell(matrix=np.eye(3), position_mode=MODE)


def test_invalid_requests_and_unrecoverable_molecules_are_refused():
    source = _crystal(CUBIC, CO)
    with pytest.raises(ValueError, match="right-handed"):
        source.transform_cell(np.diag([-10.0, 10.0, 10.0]), position_mode=MODE)
    with pytest.raises(ValueError, match="non-singular"):
        source.transform_cell(matrix=np.zeros((3, 3)), position_mode=MODE)
    with pytest.raises(ValueError, match="wrap_mode='atom'"):
        _crystal(CUBIC, ("Na", [[1.0, 1.0, 1.0]])).transform_cell(
            matrix=np.eye(3), position_mode=MODE, wrap_mode="atom"
        )

    scattered = _crystal(CUBIC, ("Na2", [[1.0, 1.0, 1.0], [6.0, 6.0, 6.0]]))
    with pytest.raises(ValueError, match="not all connected"):
        scattered.transform_cell(matrix=np.eye(3), position_mode=MODE)

    source.molecules[0].info["bond_records"] = [
        {"left": 0, "right": 1, "right_image_shift": [0, 0, 0], "vector": [0.4, 0, 0]}
    ]
    with pytest.raises(ValueError, match="inconsistent"):
        source.transform_cell(matrix=np.eye(3), position_mode=MODE)


def test_contacts_are_reported_without_repairing_the_packing():
    source = _crystal(CUBIC, CO, ("CO", [[7.0, 3.0, 4.0], [8.1, 3.2, 4.1]]))
    clean = check_cell_integrity(
        source.transform_cell(matrix=np.eye(3), position_mode=MODE), reference=source
    )
    assert clean.details["contacts"]["count"] == 0

    squeezed = source.transform_cell(
        matrix=np.diag([0.27, 1.0, 1.0]), position_mode=MODE
    )
    report = check_cell_integrity(squeezed, reference=source)

    assert report.passed
    assert report.details["contacts"]["count"] > 0
    assert any(
        any(pair["image_shift"]) for pair in report.details["contacts"]["pairs"]
    )
    _assert_rigid_transport(source, squeezed, wrapped=True)


@pytest.mark.parametrize(
    "displacement, failed",
    [
        ([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0]], "intramolecular_vectors"),
        ([[0.3, 0.0, 0.0], [0.3, 0.0, 0.0]], "fractional_com"),
    ],
)
def test_integrity_audit_measures_geometry_not_only_topology(displacement, failed):
    source = _crystal(CUBIC, CO)
    target = source.transform_cell(matrix=1.1 * np.eye(3), position_mode=MODE)
    target.molecules[0].positions += np.array(displacement)

    report = check_cell_integrity(target, reference=source)

    assert report.checks["topology"]
    assert not report.checks[failed]
    assert not report.passed


def test_rigid_molecule_mode_still_keeps_cartesian_positions():
    source = _crystal(CUBIC, CO, WATER)
    target = source.transform_cell(matrix=1.1 * np.eye(3), wrap_mode="none")
    for before, after in zip(source.molecules, target.molecules):
        np.testing.assert_array_equal(after.positions, before.positions)


@pytest.mark.parametrize("suffix", [".cif", ".extxyz"])
def test_written_structure_keeps_geometry_and_fractional_com(tmp_path, suffix):
    source = _crystal(CUBIC, CO, WATER)
    target = source.transform_cell(matrix=1.1 * np.eye(3), position_mode=MODE)
    path = tmp_path / f"target{suffix}"
    if suffix == ".cif":
        write_cif(target, str(path))
        loaded = read_mol_crystal(str(path))
    else:
        from ase.io import read

        write_extxyz(target, str(path))
        loaded = MolecularCrystal.from_ase_atoms(read(path, index=0))

    np.testing.assert_allclose(loaded.lattice, 1.1 * CUBIC, atol=1e-4)
    originals = {m.get_chemical_formula(): m for m in source.molecules}
    assert {m.get_chemical_formula() for m in loaded.molecules} == set(originals)
    for molecule in loaded.molecules:
        before = originals[molecule.get_chemical_formula()]
        delta = _com(molecule) @ np.linalg.inv(loaded.lattice) - _com(
            before
        ) @ np.linalg.inv(CUBIC)
        np.testing.assert_allclose(delta - np.rint(delta), 0.0, atol=1e-4)
        np.testing.assert_allclose(
            np.sort(np.linalg.norm(_pairs(molecule.positions), axis=2), axis=None),
            np.sort(np.linalg.norm(_pairs(before.positions), axis=2), axis=None),
            atol=1e-4,
        )
