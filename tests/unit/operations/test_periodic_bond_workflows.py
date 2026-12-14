"""Cross-operation regressions for structures that have passed through ASE."""

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit import MolecularCrystal, operations as ops
from molcrys_kit.chemistry import (
    analyze_periodic_topology,
    annotate_chemistry,
    infer_chemistry,
)
from molcrys_kit.constants.config import (
    BONDING_THRESHOLDS,
    KEY_ATOM_ID,
    KEY_BOND_RECORDS_INFO,
    KEY_IMAGE_SHIFT,
)
from molcrys_kit.structures.symmetry import FractionalAffineOperation


def _check_water(crystal, expected):
    (molecule,) = crystal.molecules
    assert molecule.get_chemical_formula() == "H2O"
    sites = {s.global_index: s for s in crystal.get_site_records()}
    bonds = crystal.get_bond_records()
    assert len(bonds) == 2
    assert molecule.graph.number_of_edges() == 2
    actual = {}
    for bond in bonds:
        left = sites[bond.left_global_index]
        right = sites[bond.right_global_index]
        offset = (
            np.subtract(bond.right_image_shift, right.image_shift) + left.image_shift
        )
        vector = (
            np.subtract(right.cartesian_position_A, left.cartesian_position_A)
            + offset @ crystal.lattice
        )
        np.testing.assert_allclose(vector, bond.vector_A, atol=1e-8)
        edge = molecule.graph[left.local_index][right.local_index]
        np.testing.assert_allclose(edge["vector"], vector, atol=1e-8)
        np.testing.assert_array_equal(edge["image_shift"], offset)
        actual[left.site_id, right.site_id] = np.linalg.norm(vector)
    assert actual == pytest.approx(expected, abs=1e-8)


def test_wrapped_water_site_images_and_rigid_path():
    original = MolecularCrystal.from_ase(
        Atoms(
            "OHH",
            positions=[[4, 5, 5], [4.8, 5.3, 5], [3.5, 5.8, 5]],
            cell=[10, 10, 10],
            pbc=True,
        )
    )
    ids = [s.site_id for s in original.get_site_records()]
    lengths = {
        (ids[0], ids[1]): np.hypot(0.8, 0.3),
        (ids[0], ids[2]): np.hypot(0.5, 0.8),
    }
    atoms = original.to_ase()
    assert KEY_BOND_RECORDS_INFO not in atoms.info
    atoms.positions[:, 0] -= 3.9
    atoms.wrap()
    split = MolecularCrystal.from_ase_atoms(atoms)
    np.testing.assert_array_equal(split.molecules[0].positions, atoms.positions)
    _check_water(split, lengths)

    # After a second change of representative the saved bonds, rather than
    # the stale site images, must determine the relative images.
    saved = split.to_ase()
    assert saved.info[KEY_BOND_RECORDS_INFO]
    saved.positions[2] += saved.cell[0]
    saved.set_array(KEY_IMAGE_SHIFT, np.zeros((3, 3), dtype=int))
    restored = MolecularCrystal.from_ase_atoms(saved)
    np.testing.assert_array_equal(restored.molecules[0].positions, saved.positions)
    assert restored.get_site_records()[2].image_shift == (1, 0, 0)
    _check_water(restored, lengths)
    annotate_chemistry(restored)
    entity = restored.molecules[0].chemical_entity
    assert analyze_periodic_topology(tuple(ids), entity.bonds).rank == 0

    turn = FractionalAffineOperation(np.diag([-1, -1, 1]), np.zeros(3))
    plan = ops.build_symmetry_path_plan(restored, turn)
    frames = ops.interpolate_symmetry_path(plan, n_images=5)
    assert len(frames) == 5
    np.testing.assert_allclose(frames[0].molecules[0].positions, saved.positions)
    for frame in frames:
        _check_water(frame, lengths)
        _check_water(MolecularCrystal.from_ase_atoms(frame.to_ase()), lengths)
    target = ops.transform_crystal_fractional(restored, turn)
    delta = frames[-1].molecules[0].positions - target.molecules[0].positions
    frac = delta @ np.linalg.inv(restored.lattice)
    np.testing.assert_allclose(frac, np.rint(frac), atol=1e-8)


def test_slab_uses_recorded_contact_for_wrapped_finite_molecule():
    bulk = MolecularCrystal.from_ase(
        Atoms(
            "OH", positions=[[0.1, 4.5, 2], [8.8, 4.5, 2]], cell=[10, 10, 10], pbc=True
        ),
        bond_scale=1.5,
    )
    annotate_chemistry(bulk)
    atoms = bulk.to_ase()
    atoms.wrap()
    wrapped = MolecularCrystal.from_ase_atoms(atoms)
    with pytest.warns(UserWarning, match="chemistry"):
        slab = ops.generate_topological_slab(wrapped, (1, 0, 0), layers=1, vacuum=5)
    assert slab.chemistry is None
    assert slab.metadata.get("slab_dangling_bonds", 0) == 0
    (molecule,) = slab.molecules
    assert molecule.chemical_entity is None
    assert molecule.get_chemical_formula() == "HO"
    np.testing.assert_allclose(molecule.cell.array, slab.lattice)
    np.testing.assert_array_equal(molecule.pbc, slab.pbc)
    (bond,) = slab.get_bond_records()
    assert bond.distance_A == pytest.approx(1.3)
    assert bond.right_image_shift[2] == 0


def test_replica_ids_after_ase_read_are_not_truncated():
    unit = MolecularCrystal.from_ase(
        Atoms("OH", positions=[[4.1, 4.5, 2], [5, 4.5, 2]], cell=[10] * 3, pbc=True)
    )
    annotate_chemistry(unit)
    unit = MolecularCrystal.from_ase_atoms(unit.to_ase())
    copies = ops.assemble_replica_supercell([unit], (2, 1, 1), [0, 0])
    ids = [s.site_id for s in copies.get_site_records()]
    assert len(set(ids)) == 4
    flat = copies.to_ase()
    assert list(flat.arrays[KEY_ATOM_ID]) == ids
    restored = MolecularCrystal.from_ase_atoms(flat)
    assert [s.site_id for s in restored.get_site_records()] == ids
    assert len(restored.get_bond_records()) == 2
    for molecule in copies.molecules:
        np.testing.assert_allclose(molecule.cell.array, copies.lattice)


def test_symmetry_updates_alternative_chemical_embeddings():
    crystal = MolecularCrystal.from_ase(
        Atoms(
            "OOO",
            positions=[[2 + 1.25 * i, 2, 3] for i in range(3)],
            cell=[10] * 3,
            pbc=True,
        )
    )
    infer_chemistry(crystal)
    alternatives = crystal.chemistry.alternatives
    assert any(alternatives)
    operation = FractionalAffineOperation.from_xyz("x,y,z+1/4")
    moved = ops.transform_crystal_fractional(crystal, operation)
    expected = {s.site_id: s.cartesian_position_A for s in moved.get_site_records()}
    assert len(moved.chemistry.alternatives) == len(alternatives)
    for option in moved.chemistry.alternatives:
        for entity in option:
            for atom_id, position in entity.embedding.coordinates_A:
                np.testing.assert_allclose(position, expected[atom_id])


@pytest.mark.parametrize("x", [2.2, 8.0], ids=["direct", "wrapped"])
@pytest.mark.parametrize("records", [True, False])
def test_surface_operations_keep_ase_bond_scale(x, records):
    atoms = Atoms("CC", positions=[[0.1, 5, 5], [x, 5, 5]], cell=[10] * 3, pbc=True)
    atoms.set_array("molecule_index", np.zeros(2, dtype=int))
    build = MolecularCrystal.from_ase if records else MolecularCrystal.from_ase_atoms
    crystal = build(atoms, bond_scale=1.2)
    rotated, _ = ops.reorient_crystal(crystal, (1, 1, 1))
    slab = ops.generate_topological_slab(crystal, (1, 0, 0), layers=1)
    for result in (crystal, rotated, slab):
        (bond,) = result.get_bond_records()
        assert bond.distance_A == pytest.approx(2.1)
        (molecule,) = result.molecules
        np.testing.assert_allclose(
            molecule.graph[0][1]["vector"], bond.vector_A, atol=1e-8
        )


@pytest.mark.parametrize("scale", [(1, 1, 1), (1, 2, 1), (2, 1, 1)])
def test_replica_chemistry_depends_on_which_copies_are_joined(scale):
    atoms = Atoms(
        "OHH",
        positions=[[0.1, 5, 5], [0.9, 5.3, 5], [9.6, 5.8, 5]],
        cell=[10, 10, 10],
        pbc=True,
    )
    atoms.set_array("molecule_index", np.zeros(3, dtype=int))
    crystal = MolecularCrystal.from_ase_atoms(atoms)
    annotate_chemistry(crystal)
    count = int(np.prod(scale))
    replicas = ops.assemble_replica_supercell([crystal], scale, [0] * count)
    expected = crystal.get_supercell(*scale)
    key = "molcrys_supercell_chemistry"
    assert (
        replicas.metadata[key]["finite_graphs"]
        == expected.metadata[key]["finite_graphs"]
    )
    assert len(replicas.get_bond_records()) == 2 * count
    for molecule in replicas.molecules:
        assert (molecule.chemical_entity is not None) == (scale[0] == 1)
    assert (replicas.chemistry is not None) == (scale[0] == 1)
    if scale[0] == 1:
        restored = MolecularCrystal.from_ase_atoms(replicas.to_ase())
        assert len(restored.get_bond_records()) == 2 * count


@pytest.mark.parametrize("x", [1.8, 8.4])
def test_empty_ase_graph_stays_empty_across_surface_operations(x):
    atoms = Atoms("CC", positions=[[0.1, 5, 5], [x, 5, 5]], cell=[10] * 3, pbc=True)
    atoms.set_array("molecule_index", np.zeros(2, dtype=int))
    crystal = MolecularCrystal.from_ase_atoms(atoms, bond_scale=0.7)
    rotated, _ = ops.reorient_crystal(crystal, (1, 0, 0))
    slab = ops.generate_topological_slab(crystal, (1, 0, 0), layers=1)
    for result in (crystal, rotated, slab):
        assert not result.get_bond_records()
        assert not result.molecules[0].graph.edges


def test_declared_role_survives_rotation_and_replication():
    crystal = MolecularCrystal.from_ase(
        Atoms("NaO", positions=[[2, 5, 5], [4.5, 5, 5]], cell=[10] * 3, pbc=True)
    )
    # Moving the atoms through a classification threshold must not change
    # the stored bond role during subsequent rigid or replica operations.
    moved = ops.translate_atom(crystal, 0, 1, np.array([-0.8, 0, 0]))
    for result in (
        moved,
        MolecularCrystal.from_ase_atoms(moved.to_ase()),
        ops.generate_topological_slab(moved, (1, 0, 1), layers=2),
        moved.get_supercell(2, 1, 1),
        ops.assemble_replica_supercell([moved], (2, 1, 1), [0, 0]),
    ):
        assert [r.role for r in result.get_bond_records()] == ["coordination"] * len(
            result.molecules
        )
        for molecule in result.molecules:
            assert molecule.graph[0][1]["role"] == "coordination"


@pytest.mark.parametrize("scale", [1.0, 1.1])
def test_replication_preserves_inferred_role_at_cutoff(scale):
    # The Zn-N distance sits exactly on the covalent/coordination cutoff, so
    # which role the source infers is a floating-point tie.  The property under
    # test is that copies keep the source's role, not which side of the tie the
    # source lands on: translation by 10 A can round a recomputed distance
    # across the cutoff, so a copy that re-infers the role may disagree.
    cutoff = BONDING_THRESHOLDS["METAL_NONMETAL_COVALENT_MAX"]
    atoms = Atoms("ZnN", positions=[[0, 5, 5], [cutoff, 5, 5]], cell=[10] * 3, pbc=True)
    atoms.set_array("molecule_index", np.zeros(2, dtype=int))
    crystal = MolecularCrystal.from_ase_atoms(atoms, bond_scale=scale)
    copies = (
        crystal.get_supercell(2, 1, 1),
        ops.assemble_replica_supercell([crystal], (2, 1, 1), [0, 0]),
    )
    source_roles = [r.role for r in crystal.get_bond_records()]
    assert len(source_roles) == 1
    assert set(source_roles) <= {"covalent", "coordination"}
    for result in copies:
        assert [r.role for r in result.get_bond_records()] == source_roles * 2
        restored = MolecularCrystal.from_ase_atoms(result.to_ase())
        assert [r.role for r in restored.get_bond_records()] == source_roles * 2


def test_parallel_roles_follow_the_contact_in_each_copy():
    crystal = MolecularCrystal.from_ase(
        Atoms("NaCl", positions=[[0.1, 5, 5], [2, 5, 5]], cell=[4.1, 10, 10], pbc=True),
        bond_scale=1.2,
    )
    for result in (
        ops.generate_topological_slab(crystal, (1, 0, 0), layers=2),
        crystal.get_supercell(2, 1, 1),
        ops.assemble_replica_supercell([crystal], (2, 1, 1), [0, 0]),
    ):
        records = result.get_bond_records()
        assert {r.role for r in records} == {"covalent", "coordination"}
        for record in records:
            graph = result.molecules[record.molecule_index].graph
            edge = graph[record.left_local_index][record.right_local_index]
            assert edge["role"] == record.role
