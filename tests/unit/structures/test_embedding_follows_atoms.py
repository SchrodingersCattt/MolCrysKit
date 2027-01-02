"""The shared position setter moves embedded coordinates with their atoms."""

import numpy as np
from ase import Atoms

from molcrys_kit.chemistry.models import (
    ChemicalAtom,
    ChemicalBond,
    Embedding,
    FiniteChemicalEntity,
    MulticomponentEntity,
)
from molcrys_kit.constants.config import KEY_ATOM_ID
from molcrys_kit.structures.molecule import (
    CrystalMolecule,
    _set_positions_carrying_bonds,
)

CELL = np.diag([5.0, 6.0, 7.0])


def _rows(values):
    return tuple(tuple(float(x) for x in row) for row in values)


def _molecule():
    """Stored atoms wrapped across a face; the embedding keeps them contiguous."""
    molecule = CrystalMolecule(
        Atoms("H2", positions=[[4.8, 1, 1], [0.4, 1, 1]], cell=CELL, pbc=True),
        check_pbc=False,
    )
    molecule.set_array(KEY_ATOM_ID, np.array(["a", "b"]))
    molecule.chemical_entity = FiniteChemicalEntity(
        entity_id="h2",
        atoms=(ChemicalAtom("a", "H"), ChemicalAtom("b", "H")),
        bonds=(ChemicalBond("a", "b"),),
        embedding=Embedding(
            coordinates_A=(("b", (5.4, 1.0, 1.0)), ("a", (4.8, 1.0, 1.0))),
            cell_A=_rows(CELL),
        ),
    )
    return molecule


def test_embedding_follows_translation_without_touching_shared_copies():
    source = _molecule()
    original = source.chemical_entity
    moved = source.copy()
    _set_positions_carrying_bonds(moved, moved.positions + [0.5, 0.25, 0.0])

    embedding = moved.chemical_entity.embedding
    np.testing.assert_allclose(embedding.position("a"), [5.3, 1.25, 1.0])
    np.testing.assert_allclose(embedding.position("b"), [5.9, 1.25, 1.0])
    assert embedding.cell_A == _rows(CELL)
    assert moved.chemical_entity.bonds == original.bonds
    assert source.chemical_entity is original
    np.testing.assert_allclose(original.embedding.position("a"), [4.8, 1.0, 1.0])


def test_embedding_lattice_translate_is_counted_in_the_new_cell():
    molecule = _molecule()
    cell = np.diag([5.5, 6.0, 7.0])
    positions = molecule.positions + [0.1, 0.0, 0.0]
    _set_positions_carrying_bonds(molecule, positions, new_cell=cell)

    embedding = molecule.chemical_entity.embedding
    np.testing.assert_allclose(embedding.position("a"), positions[0])
    np.testing.assert_allclose(embedding.position("b"), positions[1] + cell[0])
    assert embedding.cell_A == _rows(cell)


def test_embedding_is_dropped_when_atoms_cannot_be_matched():
    molecule = _molecule()
    del molecule.arrays[KEY_ATOM_ID]
    _set_positions_carrying_bonds(molecule, molecule.positions + 0.1)
    assert molecule.chemical_entity.embedding is None
    assert molecule.chemical_entity.bonds


def test_multicomponent_parts_move():
    molecule = _molecule()
    molecule.chemical_entity = MulticomponentEntity(
        entity_id="pair", components=((molecule.chemical_entity, 1),)
    )
    _set_positions_carrying_bonds(molecule, molecule.positions + 1.0)
    ((part, count),) = molecule.chemical_entity.components
    assert count == 1
    np.testing.assert_allclose(part.embedding.position("a"), molecule.positions[0])
