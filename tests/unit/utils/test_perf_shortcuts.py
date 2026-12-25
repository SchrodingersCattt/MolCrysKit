"""Shortcuts taken for speed give what the long way gives."""

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list

from molcrys_kit.geometry.neighbors import iter_neighbor_images
from molcrys_kit.io.cif import _build_molecule_graph, _periodic_contacts


def _atoms():
    rng = np.random.default_rng(3)
    cell = [[5.0, 0, 0], [-2.4, 4.3, 0], [1.1, 0.4, 3.0]]
    return Atoms("C10O10", scaled_positions=rng.random((20, 3)), cell=cell, pbc=True)


def test_contacts_only_lists_the_bond_records():
    atoms = _atoms()
    records = _build_molecule_graph(atoms).graph["bond_records"]
    assert _build_molecule_graph(atoms, contacts_only=True) == [
        (r["left"], r["right"], tuple(r["right_image_shift"])) for r in records
    ]


def test_involving_keeps_the_pairs_with_a_flagged_point():
    atoms = _atoms()
    marked = np.arange(len(atoms)) < 4
    args = (atoms.positions, atoms.cell.array, atoms.pbc, 3.0)
    assert list(iter_neighbor_images(*args, involving=marked)) == [
        image
        for image in iter_neighbor_images(*args)
        if marked[image.first] or marked[image.second]
    ]


def test_periodic_contacts_are_those_of_ase():
    atoms = _atoms()
    atoms.pbc = (True, True, False)

    def rows(i, j, d, shift):
        return sorted(zip(i.tolist(), j.tolist(), d.tolist(), shift.tolist()))

    expected = neighbor_list("ijdS", atoms, cutoff=3.0)
    assert rows(*_periodic_contacts(atoms, 3.0)) == rows(*expected)


def test_involving_in_a_large_cell():
    rng = np.random.default_rng(5)
    cell = np.array([[11.0, 0, 0], [-4.4, 10.3, 0], [2.1, 1.4, 9.0]])
    positions = rng.random((300, 3)) @ cell
    marked = np.arange(300) % 17 == 0
    args = (positions, cell, (True, True, False), 3.2)
    assert list(iter_neighbor_images(*args, involving=marked)) == [
        image
        for image in iter_neighbor_images(*args)
        if marked[image.first] or marked[image.second]
    ]
