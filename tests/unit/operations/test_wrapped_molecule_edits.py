"""Fixed-cell edits use the same finite molecule before and after ASE wrapping."""

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit import operations as ops
from molcrys_kit.structures import MolecularCrystal


_WATER = np.array([[0.1, 5, 5], [0.9, 5.3, 5], [-0.4, 5.8, 5]])
_STORED = np.array([[0, 0, 0], [0, 0, 0], [10, 0, 0]])
_Z = np.array([0.0, 0.0, 1.0])


@pytest.fixture(params=[False, True], ids=["graph", "records"])
def wrapped(request):
    source = MolecularCrystal.from_ase(
        Atoms("OHH", positions=_WATER, cell=np.eye(3) * 10, pbc=True)
    )
    atoms = source.to_ase()
    atoms.wrap()
    crystal = MolecularCrystal.from_ase_atoms(atoms)
    if request.param:
        crystal = MolecularCrystal.from_ase_atoms(crystal.to_ase())
    assert bool(crystal.molecules[0].info.get("bond_records")) == request.param
    return crystal


def _assert_water(crystal, lifted):
    (molecule,) = crystal.molecules
    np.testing.assert_allclose(molecule.positions, lifted + _STORED, atol=1e-9)
    bonds = crystal.get_bond_records()
    assert [(b.left_local_index, b.right_local_index) for b in bonds] == [
        (0, 1),
        (0, 2),
    ]
    assert [b.right_image_shift for b in bonds] == [(0, 0, 0), (-1, 0, 0)]
    for bond in bonds:
        j = bond.right_local_index
        vector = lifted[j] - lifted[0]
        edge = molecule.graph[0][j]
        np.testing.assert_allclose(bond.vector_A, vector, atol=1e-9)
        np.testing.assert_allclose(edge["vector"], vector, atol=1e-9)
        np.testing.assert_array_equal(edge["image_shift"], bond.right_image_shift)
        assert edge["distance"] == pytest.approx(np.linalg.norm(vector))
    assert crystal.get_connectivity_report().max_rank == 0


@pytest.mark.parametrize("whole", [False, True], ids=["atom", "molecule"])
def test_translations_preserve_wrapped_bonds(wrapped, whole):
    displacement = np.array([0.5, 0.1, -0.05])
    expected = _WATER.copy()
    if whole:
        result = ops.translate_molecule(wrapped, 0, displacement)
        expected += displacement
    else:
        result = ops.translate_atom(wrapped, 0, 2, displacement)
        expected[2] += displacement
    _assert_water(result, expected)
    _assert_water(wrapped, _WATER)


@pytest.mark.parametrize(
    "operation", ["com", "centroid", "at_com", "at_center", "random"]
)
def test_rotation_uses_the_intact_pivot_and_preserves_stored_images(
    wrapped, operation, monkeypatch
):
    (molecule,) = wrapped.molecules
    weights = molecule.get_masses() if operation in {"com", "at_com"} else None
    pivot = np.average(_WATER, axis=0, weights=weights)
    delta = _WATER - pivot
    rotated = pivot + np.column_stack((-delta[:, 1], delta[:, 0], delta[:, 2]))

    if operation in {"com", "centroid"}:
        result = ops.rotate_molecule(wrapped, 0, _Z, 90.0, center=operation)
        _assert_water(wrapped, _WATER)
    else:
        result = wrapped
        if operation == "at_com":
            ops.rotate_molecule_at_com(molecule, _Z, 90.0)
        elif operation == "at_center":
            ops.rotate_molecule_at_center(molecule, _Z, 90.0)
        else:
            monkeypatch.setattr(np.random, "randn", lambda n: _Z.copy())
            monkeypatch.setattr(np.random, "uniform", lambda low, high: high)
            ops.apply_random_rotation(molecule, max_angle=90.0)
    _assert_water(result, rotated)


def test_coframe_translation_keeps_the_crossing_graph_edge(wrapped):
    end = ops.translate_molecule(wrapped, 0, [0, 0, 0.2])
    frames = ops.interpolate_coframe(wrapped, end, n_images=3)
    assert len(frames) == 3
    for frame, z in zip(frames, [0, 0.1, 0.2]):
        _assert_water(frame, _WATER + [0, 0, z])


def test_edit_keeps_the_stored_role_of_a_crossing_contact(wrapped):
    (molecule,) = wrapped.molecules
    molecule.graph[0][2]["role"] = "coordination"
    for record in molecule.info.get("bond_records", ()):
        if record["right"] == 2:
            record["role"] = "coordination"

    result = ops.translate_atom(wrapped, 0, 2, [0.1, 0, 0])
    assert [bond.role for bond in result.get_bond_records()] == [
        "covalent",
        "coordination",
    ]


@pytest.mark.parametrize("copies", ["supercell", "slab", "replicas"])
def test_in_place_rotation_of_later_copies_keeps_global_endpoints(copies):
    unit = MolecularCrystal.from_ase(
        Atoms("OH", positions=[[0.1, 5, 5], [1, 5, 5]], cell=[10] * 3, pbc=True)
    )
    if copies == "supercell":
        crystal = unit.get_supercell(2, 1, 1)
    elif copies == "slab":
        crystal = ops.generate_topological_slab(unit, (0, 0, 1), layers=2, vacuum=5.0)
    else:
        crystal = ops.assemble_replica_supercell([unit, unit], (2, 1, 1), [0, 1])

    ops.rotate_molecule_at_com(crystal.molecules[1], _Z, 30)

    first, second = crystal.get_bond_records()
    assert (first.left_global_index, first.right_global_index) == (0, 1)
    assert (second.left_global_index, second.right_global_index) == (2, 3)
    mol = crystal.molecules[1]
    np.testing.assert_allclose(second.vector_A, mol.positions[1] - mol.positions[0])
    np.testing.assert_allclose(mol.graph[0][1]["vector"], second.vector_A)


@pytest.mark.parametrize("in_place", [True, False])
def test_rotation_uses_the_lattice_of_the_owning_crystal(in_place):
    crystal = MolecularCrystal(
        np.diag([10.0] * 3), [Atoms("CO", positions=[[0, 5, 5], [8.7, 5, 5]])]
    )
    crystal.molecules[0].graph.add_edge(0, 1, image_shift=[-1, 0, 0])
    if in_place:
        ops.rotate_molecule_at_com(crystal.molecules[0], _Z, 90)
    else:
        crystal = ops.rotate_molecule(crystal, 0, _Z, 90)
    (bond,) = crystal.get_bond_records()
    np.testing.assert_allclose(bond.vector_A, [0, -1.3, 0], atol=1e-8)
    edge = crystal.molecules[0].graph[0][1]
    np.testing.assert_allclose(edge["vector"], bond.vector_A, atol=1e-8)
    assert edge["distance"] == pytest.approx(1.3)


def test_wrapped_molecule_extracted_from_larger_crystal_uses_its_new_indices():
    atoms = Atoms(
        "HeOH",
        positions=[[5, 5, 5], [0.1, 5, 5], [9.35, 5, 5]],
        cell=[10] * 3,
        pbc=True,
    )
    atoms.set_array("molecule_index", np.array([0, 1, 1]))
    original = MolecularCrystal.from_ase_atoms(atoms)
    subset = MolecularCrystal(original.lattice, [original.molecules[1]])

    ops.rotate_molecule_at_com(subset.molecules[0], _Z, 90)

    (rotated,) = subset.get_bond_records()
    assert (rotated.left_global_index, rotated.right_global_index) == (0, 1)
    np.testing.assert_allclose(rotated.vector_A, [0, -0.75, 0], atol=1e-8)
    (source,) = original.get_bond_records()
    assert (source.left_global_index, source.right_global_index) == (1, 2)
    np.testing.assert_allclose(source.vector_A, [-0.75, 0, 0], atol=1e-8)


@pytest.mark.parametrize("vacuum", [0.0, 10.0])
@pytest.mark.parametrize("source_fractions", [False, True])
def test_graph_edit_uses_the_original_site_convention(vacuum, source_fractions):
    atoms = Atoms(
        "OH",
        positions=[[0.1, 5, 5], [19.6, 5.8, 5]],
        cell=[10, 10, vacuum],
        pbc=[True, True, False],
    )
    atoms.set_array("molecule_index", np.zeros(2, dtype=int))
    if source_fractions:
        # Coordinates are already in the source images, including H outside
        # the home cell. Cell floors alone label the second atom differently.
        atoms.set_array("frac_x", np.array([0.01, 1.96]))
        atoms.set_array("frac_y", np.array([0.5, 0.58]))
        atoms.set_array("frac_z", np.array([0.5, 0.5]))
    crystal = MolecularCrystal.from_ase_atoms(atoms)
    (before,) = crystal.get_bond_records()
    assert before.right_image_shift == ((-2, 0, 0) if source_fractions else (-1, 0, 0))

    translated = ops.translate_molecule(crystal, 0, [0, 0, 0.2])
    (after,) = translated.get_bond_records()
    assert after.right_image_shift == before.right_image_shift
    np.testing.assert_allclose(after.vector_A, before.vector_A)
    np.testing.assert_allclose(
        translated.molecules[0].positions, atoms.positions + [0, 0, 0.2]
    )
