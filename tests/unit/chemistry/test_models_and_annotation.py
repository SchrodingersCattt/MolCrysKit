"""Chemistry-domain model and stable crystal mapping tests."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.chemistry import (
    ChemicalAtom,
    ChemistryIndeterminateError,
    InferenceStatus,
    annotate_chemistry,
)
from molcrys_kit.structures import MolecularCrystal

_CUBIC = np.diag([10.0, 10.0, 10.0])
_TRICLINIC = np.array([[10.0, 0.0, 0.0], [3.0, 9.0, 0.0], [2.0, 1.5, 8.0]])


def _co(first, second, cell=_CUBIC, pbc=True):
    """C and O at fractional coordinates ``first`` and ``second``."""
    return Atoms("CO", scaled_positions=[first, second], cell=cell, pbc=pbc)


@pytest.mark.parametrize(
    "atoms, rank",
    [
        pytest.param(
            _co([0.96, 0.5, 0.5], [0.07, 0.5, 0.5]), 0, id="finite-face-crossing"
        ),
        pytest.param(
            _co([0.96, 0.5, 0.5], [1.07, 0.5, 0.5]), 0, id="finite-source-outside-cell"
        ),
        pytest.param(
            _co([-0.04, 0.5, 0.5], [0.07, 0.5, 0.5]), 0, id="finite-negative-source"
        ),
        pytest.param(
            _co([0.97, 0.98, 0.99], [0.03, 0.04, 0.02], cell=_TRICLINIC),
            0,
            id="finite-triclinic-corner",
        ),
        pytest.param(
            _co(
                [0.96, 0.5, 0.5],
                [0.07, 0.5, 0.5],
                pbc=(True, False, False),
            ),
            0,
            id="finite-one-periodic-axis",
        ),
        pytest.param(
            Atoms(
                "C2",
                positions=[[0.2, 5.0, 5.0], [1.6, 5.0, 5.0]],
                cell=[2.8, 10.0, 10.0],
                pbc=True,
            ),
            1,
            id="chain-two-atoms",
        ),
        pytest.param(
            Atoms("C", positions=[[0.0, 5.0, 5.0]], cell=[1.45, 10.0, 10.0], pbc=True),
            1,
            id="chain-self-image",
        ),
        pytest.param(
            Atoms(
                "C4",
                scaled_positions=[
                    [0.875, 0.5, 0.5],
                    [0.125, 0.5, 0.5],
                    [0.375, 0.5, 0.5],
                    [0.625, 0.5, 0.5],
                ],
                cell=[5.6, 10.0, 10.0],
                pbc=True,
            ),
            1,
            id="chain-face-crossing",
        ),
    ],
)
def test_annotated_bond_images_reproduce_record_vectors(atoms, rank) -> None:
    crystal = MolecularCrystal.from_ase(atoms)
    (entity,) = annotate_chemistry(crystal).components
    records = crystal.get_bond_records()
    site_ids = {s.global_index: s.site_id for s in crystal.get_site_records()}

    assert entity.dimension == rank
    assert crystal.get_connectivity_report().max_rank == rank
    assert records and len(entity.bonds) == len(records)
    for record, bond in zip(records, entity.bonds):
        assert (bond.atom1_id, bond.atom2_id) == (
            site_ids[record.left_global_index],
            site_ids[record.right_global_index],
        )
        np.testing.assert_allclose(
            entity.embedding.vector(
                bond.atom1_id, bond.atom2_id, bond.atom2_image_shift
            ),
            record.vector_A,
            atol=1e-8,
            rtol=0,
        )
        if rank == 0:
            assert bond.atom2_image_shift == (0, 0, 0)


def test_chemical_atom_is_immutable() -> None:
    atom = ChemicalAtom(atom_id="m0:a0", element="C")
    with pytest.raises(FrozenInstanceError):
        atom.element = "N"  # type: ignore[misc]


def test_annotation_uses_stable_site_ids_and_preserves_copy(crystal_single_water) -> None:
    result = annotate_chemistry(crystal_single_water)

    assert result.status is InferenceStatus.PROVISIONAL
    assert result.atom_ids_by_global_index == tuple(
        record.site_id for record in crystal_single_water.get_site_records()
    )
    assert len(result.components) == 1
    entity = result.components[0]
    assert [atom.element for atom in entity.atoms] == ["O", "H", "H"]
    assert len(entity.bonds) == 2
    assert all(bond.order is None for bond in entity.bonds)
    assert crystal_single_water.molecules[0].chemical_entity is entity

    copied = crystal_single_water.copy()
    assert copied.chemistry is result
    assert copied.molecules[0].chemical_entity is entity
    assert [record.site_id for record in copied.get_site_records()] == [
        record.site_id for record in crystal_single_water.get_site_records()
    ]


def test_strict_annotation_rejects_unresolved_connectivity(crystal_single_water) -> None:
    with pytest.raises(ChemistryIndeterminateError, match="Bond orders"):
        annotate_chemistry(crystal_single_water, strict=True)
    assert crystal_single_water.chemistry is None


def test_repeated_input_atom_ids_are_disambiguated(cubic_lattice_10) -> None:
    from molcrys_kit.constants.config import KEY_ATOM_ID
    from molcrys_kit.structures import CrystalMolecule

    first = CrystalMolecule(Atoms("H", positions=[[0.0, 0.0, 0.0]]), check_pbc=False)
    second = CrystalMolecule(Atoms("H", positions=[[2.0, 0.0, 0.0]]), check_pbc=False)
    first.set_array(KEY_ATOM_ID, np.asarray(["shared"]))
    second.set_array(KEY_ATOM_ID, np.asarray(["shared"]))

    crystal = MolecularCrystal(cubic_lattice_10, [first, second])
    ids = [record.site_id for record in crystal.get_site_records()]
    assert ids[0] == "shared"
    assert ids[1].startswith("shared~m1:a0")
    assert len(ids) == len(set(ids))
