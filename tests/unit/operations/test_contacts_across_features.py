"""Graph, records, chemistry and files must describe the same contacts.

Every contact is ``v_ij = r_j - r_i + n_ij A``. Each representation stores it
in its own way; what it decodes to has to agree after one feature's output is
handed to the next.
"""

from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.chemistry.annotation import annotate_chemistry
from molcrys_kit.io.cif import read_mol_crystal
from molcrys_kit.io.output import write_cif
from molcrys_kit.operations import assemble_replica_supercell
from molcrys_kit.operations.hydrogen_completion import add_hydrogens
from molcrys_kit.operations.molecule_manipulation import translate_molecule
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.structures.molecule import CrystalMolecule

CIF_DIR = Path(__file__).parents[2] / "data" / "cif"


def _chain(symbols, x, a):
    positions = [[value, 5, 5] for value in x]
    return MolecularCrystal.from_ase(
        Atoms(symbols, positions=positions, cell=np.diag([a, 10, 10]), pbc=True)
    )


def _periodic_chains():
    """One carbon bonded to its own images, and two carbons with two contacts."""
    return {"self": _chain("C", [0.2], 1.4), "parallel": _chain("CC", [0.1, 1.35], 2.55)}


def _vectors(crystal):
    """Orientation-free multiset of contact vectors."""
    rows = Counter()
    for record in crystal.get_bond_records():
        vector = np.round(record.vector_A, 3) + 0.0
        rows[max(tuple(vector), tuple(0.0 - vector))] += 1
    return rows


def _chemical_vectors(crystal):
    """The same multiset decoded from the annotated chemical graphs."""
    rows = Counter()
    lattice = np.asarray(crystal.lattice, dtype=float)
    for entity in annotate_chemistry(crystal).components:
        positions = {
            atom_id: np.asarray(value)
            for atom_id, value in entity.embedding.coordinates_A
        }
        for bond in entity.bonds:
            vector = (
                positions[bond.atom2_id]
                - positions[bond.atom1_id]
                + np.asarray(bond.atom2_image_shift) @ lattice
            )
            vector = np.round(vector, 3) + 0.0
            rows[max(tuple(vector), tuple(0.0 - vector))] += 1
    return rows


def test_graph_only_edge_shift_reaches_records_and_chemistry():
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

    (record,) = crystal.get_bond_records()

    np.testing.assert_allclose(record.vector_A, [-1.5, 0, 0], atol=1e-8)
    assert record.right_image_shift == (-1, 0, 0)
    assert _chemical_vectors(crystal) == Counter({(1.5, 0.0, 0.0): 1})


def test_translated_molecule_is_annotated_with_its_contacts():
    crystal = _chain("CC", [0.1, 1.35], 2.55)

    moved = translate_molecule(crystal, 0, [1.9, 0.3, 0.0])

    assert _vectors(moved) == _vectors(crystal)
    assert _chemical_vectors(moved) == _vectors(crystal)


@pytest.mark.parametrize("chain", ["self", "parallel"])
def test_stretched_chain_keeps_its_contacts_through_annotation_and_cif(chain, tmp_path):
    """Stretched past any bonding distance, only the explicit topology is left."""
    crystal = _periodic_chains()[chain]
    a = crystal.lattice[0, 0]
    stretched = crystal.transform_cell(
        new_lattice=np.diag([2 * a, 10, 10]), position_mode="affine"
    )
    assert _chemical_vectors(stretched) == _vectors(stretched)
    assert stretched.chemistry.components[0].periodic_rank == 1
    path = str(tmp_path / "chain.cif")

    write_cif(stretched, path)
    restored = read_mol_crystal(path)

    assert _vectors(restored) == _vectors(stretched)
    assert annotate_chemistry(restored).components[0].periodic_rank == 1


def test_change_of_basis_cannot_move_periodicity_to_another_axis():
    crystal = _chain("C", [0.2], 1.4)
    crystal.pbc = (True, False, False)

    with pytest.raises(ValueError, match="periodicity"):
        crystal.transform_cell(matrix=np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]))
    # Skewing a non-periodic vector by the periodic one keeps the chain.
    skewed = crystal.transform_cell(matrix=np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]]))
    assert _vectors(skewed) == _vectors(crystal)


def test_rigid_molecules_survive_a_following_cell_change():
    crystal = _chain("CO", [2.0, 3.2], 10.0)
    packed = crystal.transform_cell(
        new_lattice=np.diag([8.0, 9, 9]), position_mode="rigid_fractional_com"
    )

    result = packed.transform_cell(new_lattice=np.diag([6.0, 9, 9]))

    assert _vectors(result) == _vectors(crystal)
    assert _chemical_vectors(result) == _vectors(crystal)


def test_added_hydrogens_leave_the_periodic_contacts_in_place():
    # A zigzag, whose carbons lack two hydrogens each.
    crystal = MolecularCrystal.from_ase(
        Atoms(
            "CC",
            positions=[[0, 5, 5], [1.275, 5.8, 5]],
            cell=np.diag([2.55, 10, 10]),
            pbc=True,
        )
    )
    before = _vectors(crystal)

    completed = add_hydrogens(crystal)

    after = _vectors(completed)
    assert before <= after
    assert sum(after.values()) > sum(before.values())
    assert _chemical_vectors(completed) == after


@pytest.mark.parametrize(
    "name",
    ["synthetic_two_assemblies", "synthetic_water_orientation", "overlap_ag_n"],
)
def test_ase_round_trip_does_not_bond_disorder_alternatives(name):
    crystal = read_mol_crystal(str(CIF_DIR / f"{name}.cif"))

    restored = MolecularCrystal.from_ase_atoms(crystal.to_ase())

    assert len(restored.get_bond_records()) == len(crystal.get_bond_records())
    assert _vectors(restored) == _vectors(crystal)


def test_replicas_stored_a_cell_apart_do_not_overlap():
    lattice = np.diag([6.0, 8.0, 8.0])

    def replica(x):
        molecule = CrystalMolecule(
            Atoms("CO", positions=[[x, 4, 4], [x + 1.1, 4, 4]], cell=lattice, pbc=True),
            check_pbc=False,
        )
        return MolecularCrystal(lattice, [molecule])

    assembled = assemble_replica_supercell(
        [replica(5.4), replica(-0.6)], (2, 1, 1), [0, 1]
    )

    first, second = (m.positions[0, 0] for m in assembled.molecules)
    assert (second - first) % 12.0 == pytest.approx(6.0)
