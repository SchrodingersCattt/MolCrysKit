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
