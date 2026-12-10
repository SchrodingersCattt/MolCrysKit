"""Hydrogens placed by ``add_hydrogens`` are part of the molecular topology."""

import os
from collections import Counter

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.chemistry.annotation import annotate_chemistry
from molcrys_kit.io.cif import read_mol_crystal
from molcrys_kit.operations.hydrogen_completion import add_hydrogens
from molcrys_kit.structures.crystal import MolecularCrystal

CIF_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "cif")


def _read(name: str) -> MolecularCrystal:
    return read_mol_crystal(os.path.join(CIF_DIR, name))


def _without_records() -> MolecularCrystal:
    """Methanol and a lone water oxygen that carry no ``bond_records``."""
    return MolecularCrystal(
        np.eye(3) * 10.0,
        [
            Atoms("CO", positions=[[2.0, 5.0, 5.0], [3.43, 5.0, 5.0]]),
            Atoms("O", positions=[[7.0, 5.0, 5.0]]),
        ],
    )


def _contacts(crystal, originals):
    """Bond records between atoms that were already in ``originals``."""
    return sorted(
        (
            r.molecule_index,
            r.left_local_index,
            r.right_local_index,
            r.right_image_shift,
            tuple(np.round(r.vector_A, 6)),
        )
        for r in crystal.get_bond_records()
        if r.right_local_index < len(originals.molecules[r.molecule_index])
    )


def _assert_added_hydrogens_bonded(source, result):
    records = result.get_bond_records()
    added = 0
    for index, (before, after) in enumerate(zip(source.molecules, result.molecules)):
        positions = after.get_positions()
        own = [record for record in records if record.molecule_index == index]
        pairs = {(r.left_local_index, r.right_local_index) for r in own}
        assert pairs == {tuple(sorted(edge)) for edge in after.graph.edges()}
        for hydrogen in range(len(before), len(after)):
            added += 1
            (parent,) = after.graph.neighbors(hydrogen)
            assert parent < len(before)
            (record,) = [
                r
                for r in own
                if hydrogen in (r.left_local_index, r.right_local_index)
            ]
            assert {record.left_local_index, record.right_local_index} == {
                parent,
                hydrogen,
            }
            np.testing.assert_allclose(
                record.vector_A, positions[hydrogen] - positions[parent], atol=1e-8
            )
            assert record.right_image_shift == (0, 0, 0)
    assert added > 0
    return added


@pytest.mark.parametrize("optimize_torsion", [False, True])
@pytest.mark.parametrize(
    "make",
    [
        lambda: _read("ISATIN.cif"),
        lambda: _read("synthetic_face_crossing_methanol.cif"),
        _without_records,
    ],
    ids=["periodic-molecular-crystal", "face-crossing", "no-bond-records"],
)
def test_every_added_hydrogen_has_one_bond(make, optimize_torsion):
    source = make()

    result = add_hydrogens(source, optimize_torsion=optimize_torsion)

    _assert_added_hydrogens_bonded(source, result)
    assert _contacts(result, source) == _contacts(source, source)


def test_periodic_components_keep_their_contacts():
    """Contacts are not perceived again from the unwrapped coordinates."""
    source = _read("DAI-X1.cif")

    result = add_hydrogens(source)

    assert _contacts(result, source) == _contacts(source, source)
    for before, after in zip(source.molecules, result.molecules):
        assert {tuple(sorted(e)) for e in before.graph.edges()} == {
            tuple(sorted(e)) for e in after.graph.edges() if max(e) < len(before)
        }

def test_annotation_sees_the_added_bonds():
    result = add_hydrogens(_read("synthetic_face_crossing_methanol.cif"))

    annotate_chemistry(result)

    entity = result.molecules[0].chemical_entity
    symbols = {atom.atom_id: atom.element for atom in entity.atoms}
    assert Counter(
        "".join(sorted((symbols[bond.atom1_id], symbols[bond.atom2_id])))
        for bond in entity.bonds
    ) == Counter({"CH": 3, "CO": 1, "HO": 1})


def test_a_second_call_adds_nothing():
    once = add_hydrogens(_without_records())
    twice = add_hydrogens(once)

    assert [len(m) for m in twice.molecules] == [len(m) for m in once.molecules]
    assert len(twice.get_bond_records()) == len(once.get_bond_records())
