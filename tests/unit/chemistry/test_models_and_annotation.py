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


def test_annotation_rejects_stale_records_without_partial_attachment() -> None:
    crystal = MolecularCrystal.from_ase(
        Atoms(
            "COCO",
            positions=[[1, 1, 1], [2.1, 1, 1], [5, 5, 5], [6.1, 5, 5]],
            cell=_CUBIC,
            pbc=True,
        )
    )
    crystal.molecules[1].positions[1, 0] += 0.2  # direct edit: the record stays

    with pytest.raises(ValueError, match="does not match the current coordinates"):
        annotate_chemistry(crystal)

    assert crystal.chemistry is None
    assert all(molecule.chemical_entity is None for molecule in crystal.molecules)


def test_annotation_rejects_a_translation_along_a_non_periodic_axis() -> None:
    crystal = MolecularCrystal.from_ase(
        Atoms(
            "CO",
            positions=[[5, 5, 5], [5, 5, 6.1]],
            cell=_CUBIC,
            pbc=(True, True, False),
        )
    )
    (record,) = crystal.molecules[0].info["bond_records"]
    record["vector"] = [0.0, 0.0, 1.1 - 10.0]

    with pytest.raises(ValueError, match="does not match the current coordinates"):
        annotate_chemistry(crystal)


def _contact_network(contacts):
    """Two atoms per cell, bonded through each of the listed periodic images."""
    crystal = MolecularCrystal.from_ase(
        Atoms("CC", positions=[[4, 5, 5], [5.2, 5, 5]], cell=_TRICLINIC, pbc=True)
    )
    molecule = crystal.molecules[0]
    left, right = molecule.info["atom_indices"]
    separation = molecule.positions[1] - molecule.positions[0]
    molecule.info["bond_records"] = [
        {
            "left": left,
            "right": right,
            "right_image_shift": list(image),
            "vector": (separation + np.array(image) @ _TRICLINIC).tolist(),
        }
        for image in contacts
    ]
    return crystal


def _cycle_translations(entity):
    """Generators of the translation lattice: every contact against the first."""
    first, *others = [np.array(bond.atom2_image_shift) for bond in entity.bonds]
    return [tuple(int(value) for value in other - first) for other in others]


@pytest.mark.parametrize(
    "contacts, rank, generators",
    [
        pytest.param(
            [(-1, 0, 0), (1, 0, 0)], 1, [(2, 0, 0)], id="rank1-non-primitive"
        ),
        pytest.param(
            [(0, 0, 0), (0, 1, 0), (1, 0, 0)],
            2,
            [(0, 1, 0), (1, 0, 0)],
            id="rank2",
        ),
        pytest.param(
            [(0, 0, 0), (1, -1, 0), (1, 1, 0)],
            2,
            [(1, -1, 0), (1, 1, 0)],
            id="rank2-non-primitive",
        ),
        pytest.param(
            [(0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0)],
            3,
            [(0, 0, 1), (0, 1, 0), (1, 0, 0)],
            id="rank3",
        ),
    ],
)
@pytest.mark.parametrize("seed", range(5))
def test_per_atom_lattice_translations_only_relabel_images(
    contacts, rank, generators, seed
) -> None:
    crystal = _contact_network(contacts)
    images = np.random.default_rng(seed).integers(-2, 3, size=(2, 3))
    crystal.molecules[0].positions += images @ _TRICLINIC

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
    assert entity.periodic_rank == rank
    assert _cycle_translations(entity) == generators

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
