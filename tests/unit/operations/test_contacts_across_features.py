"""Graph, records, chemistry and files must describe the same contacts.

Every contact is ``v_ij = r_j - r_i + n_ij A``. Each representation stores it
in its own way; what it decodes to has to agree after one feature's output is
handed to the next.
"""

import warnings
from io import StringIO
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

from molcrys_kit.chemistry.annotation import annotate_chemistry
from molcrys_kit.chemistry.topology import (
    analyze_periodic_topology,
    integer_translation_basis,
)
from molcrys_kit.constants.config import KEY_ATOM_ID, KEY_BOND_RECORDS_INFO
from molcrys_kit.io.cif import read_mol_crystal
from molcrys_kit.io.output import write_cif
from molcrys_kit.operations import assemble_replica_supercell
from molcrys_kit.operations.hydrogen_completion import add_hydrogens
from molcrys_kit.operations.molecule_manipulation import translate_molecule
from molcrys_kit.structures._chemistry_metadata import CHEMISTRY_INFO_KEY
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


# Two descriptions of one contact (bond record and attached chemistry, or one
# crystal and its transformed copy) add the same positions and lattice rows in
# a different order, so their vectors differ by a few ulp of ~10 A
# coordinates (~1e-14 A).  1e-8 A is far above that round-off and far below
# any physical change tested here (the smallest is a 0.05 A move), so a wrong
# image or a moved atom still fails.  Contacts are matched by identity, never
# by rounded coordinates: rounding to a grid makes a vector on a rounding tie
# (2.55 * 1.05 - 1.3 = 1.3775 A) depend on the last bit.
CONTACT_ATOL_A = 1e-8
# write_cif keeps 6 decimals of fractional coordinates and cell lengths, so a
# written position moves by up to 5e-7 * 11 A per axis in these <= 11 A cells
# and a contact vector by about 1.2e-5 A.  A CIF read is compared at 2e-5 A,
# still far below any physical change.
CIF_ATOL_A = 2e-5


def _contact(left, right, shift, role, vector):
    """One contact ``left -> right + shift``, oriented canonically.

    ``(left, right, n)`` and ``(right, left, -n)`` are the same contact; the
    smaller of the two integer/id tuples is kept and the vector follows it.
    """
    shift = tuple(int(value) for value in shift)
    vector = np.asarray(vector, dtype=float)
    reverse = tuple(-value for value in shift)
    if (str(right), str(left), reverse) < (str(left), str(right), shift):
        left, right, shift, vector = right, left, reverse, -vector
    return (left, right, shift, role, vector)


def _literal(*vector):
    """A contact known only by its vector (no identity, no image, no role)."""
    return (None, None, None, None, np.asarray(vector, dtype=float))


def _ids(molecule):
    return [str(value) for value in molecule.arrays[KEY_ATOM_ID]]


def _record_contacts(crystal):
    """Bond records as contacts between stored atom ids.

    The image shift is re-expressed relative to the stored positions (the
    frame the attached chemistry uses): ``n + s_left - s_right``.
    """
    sites = {site.global_index: site for site in crystal.get_site_records()}
    contacts = []
    for record in crystal.get_bond_records():
        ids = _ids(crystal.molecules[record.molecule_index])
        left = sites[record.left_global_index]
        right = sites[record.right_global_index]
        shift = (
            np.asarray(record.right_image_shift)
            + np.asarray(left.image_shift)
            - np.asarray(right.image_shift)
        )
        contacts.append(
            _contact(
                ids[record.left_local_index],
                ids[record.right_local_index],
                shift,
                record.role,
                record.vector_A,
            )
        )
    return contacts


def _bond_contacts(bonds, positions, lattice):
    contacts = []
    for bond in bonds:
        vector = (
            positions[bond.atom2_id]
            - positions[bond.atom1_id]
            + np.asarray(bond.atom2_image_shift) @ lattice
        )
        contacts.append(
            _contact(bond.atom1_id, bond.atom2_id, bond.atom2_image_shift, None, vector)
        )
    return contacts


def _assert_same_contacts(
    actual,
    expected,
    *,
    ids=True,
    frame=True,
    allow_extra=False,
    atol=CONTACT_ATOL_A,
):
    """Match every expected contact to exactly one actual contact.

    The key is the identity the comparison may rely on: endpoint atom ids
    (``ids``), the image shift relative to the stored positions (``frame``;
    only meaningful inside one crystal or a copy with the same positions),
    and the role when both sides carry one.  Within a key the vectors must
    agree to ``atol``.  Without ids or frame the orientation of a
    contact is not fixed by identity, so ``v`` and ``-v`` both match.
    Returns the unmatched actual contacts (empty unless ``allow_extra``).
    """
    roles = all(c[3] is not None for c in [*actual, *expected])

    def key(contact):
        left, right, shift, role, _ = contact
        return (
            (left, right) if ids else None,
            shift if frame else None,
            role if roles else None,
        )

    pool = {}
    for contact in actual:
        pool.setdefault(key(contact), []).append(contact)
    for contact in expected:
        left, right = contact[:2]
        either_sign = not ids or (not frame and left == right)
        candidates = pool.get(key(contact), [])
        for index, candidate in enumerate(candidates):
            difference = np.abs(candidate[4] - contact[4]).max()
            if either_sign:
                difference = min(difference, np.abs(candidate[4] + contact[4]).max())
            if difference <= atol:
                del candidates[index]
                break
        else:
            raise AssertionError(
                f"no contact matches {contact} among {candidates} (key {key(contact)})"
            )
    extra = [contact for group in pool.values() for contact in group]
    if not allow_extra:
        assert not extra, f"unexpected contacts {extra}"
    return extra


def _source_sites(crystal):
    """Each atom's position before the translation that made it contiguous."""
    lattice = np.asarray(crystal.lattice, dtype=float)
    return np.array(
        [
            np.asarray(site.cartesian_position_A)
            - np.asarray(site.image_shift) @ lattice
            for site in crystal.get_site_records()
        ]
    )


def _assert_records_rebuild_bonds(crystal):
    """Public site records, bond images and the lattice give every bond vector."""
    sites = _source_sites(crystal)
    for record in crystal.get_bond_records():
        rebuilt = (
            sites[record.right_global_index]
            + np.asarray(record.right_image_shift) @ crystal.lattice
            - sites[record.left_global_index]
        )
        np.testing.assert_allclose(rebuilt, record.vector_A, atol=1e-8)


def _chemical_contacts(crystal):
    """The same contacts decoded from the annotated chemical graphs."""
    contacts = []
    lattice = np.asarray(crystal.lattice, dtype=float)
    for entity in annotate_chemistry(crystal).components:
        positions = {
            atom_id: np.asarray(value)
            for atom_id, value in entity.embedding.coordinates_A
        }
        contacts += _bond_contacts(entity.bonds, positions, lattice)
    return contacts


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
    chemistry = _chemical_contacts(crystal)
    _assert_same_contacts(chemistry, _record_contacts(crystal))
    _assert_same_contacts(chemistry, [_literal(1.5, 0, 0)], ids=False, frame=False)


def test_translated_molecule_is_annotated_with_its_contacts():
    crystal = _chain("CC", [0.1, 1.35], 2.55)

    moved = translate_molecule(crystal, 0, [1.9, 0.3, 0.0])

    # The molecule moved, so image shifts may be renumbered; ids and vectors stay.
    _assert_same_contacts(_record_contacts(moved), _record_contacts(crystal), frame=False)
    _assert_same_contacts(_chemical_contacts(moved), _record_contacts(moved))


@pytest.mark.parametrize("chain", ["self", "parallel"])
def test_stretched_chain_keeps_its_contacts_through_annotation_and_cif(chain, tmp_path):
    """Stretched past any bonding distance, only the explicit topology is left."""
    crystal = _periodic_chains()[chain]
    a = crystal.lattice[0, 0]
    stretched = crystal.transform_cell(
        new_lattice=np.diag([2 * a, 10, 10]), position_mode="affine"
    )
    _assert_same_contacts(_chemical_contacts(stretched), _record_contacts(stretched))
    assert stretched.chemistry.components[0].periodic_rank == 1
    path = str(tmp_path / "chain.cif")

    write_cif(stretched, path)
    restored = read_mol_crystal(path)

    # A CIF read assigns its own atom ids and wrapping.
    _assert_same_contacts(
        _record_contacts(restored),
        _record_contacts(stretched),
        ids=False,
        frame=False,
        atol=CIF_ATOL_A,
    )
    assert annotate_chemistry(restored).components[0].periodic_rank == 1


def test_change_of_basis_cannot_move_periodicity_to_another_axis():
    crystal = _chain("C", [0.2], 1.4)
    crystal.pbc = (True, False, False)

    with pytest.raises(ValueError, match="periodicity"):
        crystal.transform_cell(matrix=np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]))
    # Skewing a non-periodic vector by the periodic one keeps the chain.
    skewed = crystal.transform_cell(matrix=np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]]))
    _assert_same_contacts(_record_contacts(skewed), _record_contacts(crystal), frame=False)


def test_rigid_molecules_survive_a_following_cell_change():
    crystal = _chain("CO", [2.0, 3.2], 10.0)
    packed = crystal.transform_cell(
        new_lattice=np.diag([8.0, 9, 9]), position_mode="rigid_fractional_com"
    )

    result = packed.transform_cell(new_lattice=np.diag([6.0, 9, 9]))

    _assert_same_contacts(_record_contacts(result), _record_contacts(crystal), frame=False)
    _assert_same_contacts(_chemical_contacts(result), _record_contacts(result))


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
    before = _record_contacts(crystal)

    completed = add_hydrogens(crystal)

    after = _record_contacts(completed)
    added = _assert_same_contacts(after, before, frame=False, allow_extra=True)
    assert added
    _assert_same_contacts(_chemical_contacts(completed), after)


@pytest.mark.parametrize(
    "name",
    ["synthetic_two_assemblies", "synthetic_water_orientation", "overlap_ag_n"],
)
def test_ase_round_trip_does_not_bond_disorder_alternatives(name):
    crystal = read_mol_crystal(str(CIF_DIR / f"{name}.cif"))

    restored = MolecularCrystal.from_ase_atoms(crystal.to_ase())

    assert len(restored.get_bond_records()) == len(crystal.get_bond_records())
    _assert_same_contacts(_record_contacts(restored), _record_contacts(crystal))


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


def _shifted_edge_crystal(x, a):
    """Two carbons bonded across the cell face, said by the graph edge alone."""
    lattice = np.diag([a, 10.0, 11.0])
    molecule = CrystalMolecule(
        Atoms("CC", positions=[[0, 0, 0], [x, 0, 0]], cell=lattice, pbc=True),
        check_pbc=False,
    )
    molecule._graph = nx.Graph()
    molecule._graph.add_edge(
        0, 1, vector=np.array([x - a, 0, 0]), image_shift=np.array([-1, 0, 0])
    )
    return MolecularCrystal(lattice, [molecule])


@pytest.mark.parametrize("x, a", [(0.5, 2.0), (2.5, 4.0)])
def test_graph_only_contact_survives_supercell_and_ase(x, a):
    crystal = _shifted_edge_crystal(x, a)
    expected = _record_contacts(crystal)

    supercell = _shifted_edge_crystal(x, a).get_supercell(2, 1, 1)
    restored = MolecularCrystal.from_ase_atoms(crystal.to_ase())

    # Supercell copies get new atom ids; each copy carries the source contact.
    _assert_same_contacts(
        _record_contacts(supercell), expected + expected, ids=False, frame=False
    )
    _assert_same_contacts(_record_contacts(restored), expected)


def test_graph_only_contact_survives_cif(tmp_path):
    # The stored atoms are 2.5 A apart, so only the written image bonds them.
    crystal = _shifted_edge_crystal(2.5, 4.0)
    path = str(tmp_path / "edge.cif")

    write_cif(crystal, path)

    _assert_same_contacts(
        _record_contacts(read_mol_crystal(path)),
        _record_contacts(crystal),
        ids=False,
        frame=False,
        atol=CIF_ATOL_A,
    )


def _stored_chemical_contacts(crystal):
    """The contacts of the chemistry as it is attached, without annotating again."""
    contacts = []
    lattice = np.asarray(crystal.lattice, dtype=float)
    for molecule in crystal.molecules:
        positions = dict(zip(_ids(molecule), molecule.positions))
        contacts += _bond_contacts(
            molecule.chemical_entity.bonds, positions, lattice
        )
    return contacts


def _annotated(name):
    crystals = {
        "finite": lambda: _chain("CO", [2.0, 3.1], 10.0),
        "zigzag": lambda: MolecularCrystal.from_ase(
            Atoms(
                "CC",
                positions=[[0, 5, 5], [1.275, 5.8, 5]],
                cell=np.diag([2.55, 10, 10]),
                pbc=True,
            )
        ),
        **{key: (lambda key=key: _periodic_chains()[key]) for key in ("self", "parallel")},
    }
    crystal = crystals[name]()
    annotate_chemistry(crystal)
    return crystal


def _extxyz(atoms):
    stream = StringIO()
    write(stream, atoms, format="extxyz")
    stream.seek(0)
    return read(stream, format="extxyz")


@pytest.mark.parametrize("via_extxyz", [False, True])
@pytest.mark.parametrize("name", ["finite", "self", "parallel", "zigzag"])
def test_chemistry_is_recounted_after_an_atom_moved_by_a_lattice_vector(
    name, via_extxyz
):
    crystal = _annotated(name)
    atoms = crystal.to_ase()
    atoms.positions[-1] += atoms.cell[0]
    if via_extxyz:
        atoms = _extxyz(atoms)

    restored = MolecularCrystal.from_ase_atoms(atoms)

    # One atom moved by a lattice vector: same ids and vectors, new image shifts.
    _assert_same_contacts(_record_contacts(restored), _record_contacts(crystal), frame=False)
    _assert_same_contacts(_stored_chemical_contacts(restored), _record_contacts(restored))


@pytest.mark.parametrize("a", [4.0, 10.0])
def test_chemistry_follows_a_molecule_turned_and_wrapped_after_export(a):
    crystal = _chain("CO", [2.0, 3.1], a)
    annotate_chemistry(crystal)
    atoms = crystal.to_ase()
    # Turn the molecule end over end and put it across a cell face.
    atoms.positions[:] = [[0.4, 5, 5], [a - 0.7, 5, 5]]

    with pytest.warns(UserWarning, match="moved with the atoms"):
        restored = MolecularCrystal.from_ase_atoms(atoms)

    expected = [_literal(1.1, 0, 0)]
    _assert_same_contacts(_record_contacts(restored), expected, ids=False, frame=False)
    _assert_same_contacts(_stored_chemical_contacts(restored), _record_contacts(restored))


def test_relaxed_annotated_molecule_keeps_its_bonds_without_a_warning():
    atoms = _annotated("finite").to_ase()
    atoms.positions[1, 0] += 0.05

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        restored = MolecularCrystal.from_ase_atoms(atoms)

    expected = [_literal(1.15, 0, 0)]
    _assert_same_contacts(_record_contacts(restored), expected, ids=False, frame=False)
    _assert_same_contacts(_stored_chemical_contacts(restored), _record_contacts(restored))


@pytest.mark.parametrize(
    "matrix",
    [
        [[0, 1, 0], [0, 0, 1], [1, 0, 0]],  # b, c, a
        [[1, 1, 0], [0, 1, 0], [0, 0, 1]],  # a + b, b, c
    ],
)
@pytest.mark.parametrize("name", ["finite", "self", "parallel", "zigzag"])
def test_chemistry_follows_a_change_of_cell_basis(name, matrix):
    crystal = _annotated(name)
    atoms = crystal.to_ase()
    atoms.set_cell(np.asarray(matrix) @ atoms.cell.array, scale_atoms=False)

    restored = MolecularCrystal.from_ase_atoms(atoms)

    # A new cell basis renumbers image shifts; ids and Cartesian vectors stay.
    _assert_same_contacts(_record_contacts(restored), _record_contacts(crystal), frame=False)
    _assert_same_contacts(_stored_chemical_contacts(restored), _record_contacts(restored))
    if name != "finite":
        (molecule,) = restored.molecules
        entity = molecule.chemical_entity
        witnesses = analyze_periodic_topology(
            tuple(atom.atom_id for atom in entity.atoms), entity.bonds
        ).translation_generators
        assert integer_translation_basis(
            entity.translation_generators
        ) == integer_translation_basis(witnesses)


def test_self_contact_is_refused_in_a_much_larger_cell():
    # The only image shorter than half the new period is the atom itself.
    atoms = _annotated("self").to_ase()
    atoms.set_cell(atoms.cell.array * [[3.0], [1.0], [1.0]], scale_atoms=False)

    with pytest.raises(ValueError, match="which periodic contact"):
        MolecularCrystal.from_ase_atoms(atoms)


def test_chemistry_is_refused_when_a_bond_was_stretched_across_the_cell():
    atoms = _annotated("finite").to_ase()
    # 5.1 A apart in a 10 A cell: the nearest image is 4.9 A the other way.
    atoms.positions[1, 0] += 4.0

    with pytest.raises(ValueError, match="which periodic contact"):
        MolecularCrystal.from_ase_atoms(atoms)


def test_atoms_wrapped_after_annotation_export_the_annotated_contact():
    crystal = _annotated("finite")
    crystal.molecules[0].positions[1] += crystal.lattice[0]

    restored = MolecularCrystal.from_ase_atoms(crystal.to_ase())

    _assert_same_contacts(
        _stored_chemical_contacts(restored), [_literal(1.1, 0, 0)], ids=False, frame=False
    )
    _assert_same_contacts(_stored_chemical_contacts(restored), _record_contacts(restored))


def test_chemistry_is_refused_when_a_contact_has_no_clear_image():
    # A 1.5 A bond in a 2.55 A period: after a 1 A move two images are close.
    atoms = _annotated("zigzag").to_ase()
    atoms.positions[1, 0] += 1.0

    with pytest.raises(ValueError, match="which periodic contact"):
        MolecularCrystal.from_ase_atoms(atoms)
    del atoms.info[CHEMISTRY_INFO_KEY], atoms.info[KEY_BOND_RECORDS_INFO]
    assert MolecularCrystal.from_ase_atoms(atoms).chemistry is None


@pytest.mark.parametrize("position_mode", ["rigid_molecule", "affine"])
@pytest.mark.parametrize(
    "matrix",
    [
        [[0, 1, 0], [0, 0, 1], [1, 0, 0]],  # b, c, a
        [[1, 1, 0], [0, 1, 0], [0, 0, 1]],  # a + b, b, c
        [[1.05, 0, 0], [0, 1, 0], [0, 0, 1]],  # strain along a
    ],
)
@pytest.mark.parametrize("name", ["finite", "self", "parallel", "zigzag"])
def test_attached_chemistry_follows_transform_cell(name, matrix, position_mode):
    crystal = _annotated(name)

    source = _record_contacts(crystal)

    result = crystal.transform_cell(matrix=matrix, position_mode=position_mode)

    records = _record_contacts(result)
    assert len(records) == len(source)
    _assert_same_contacts(_stored_chemical_contacts(result), records)
    for molecule, component in zip(result.molecules, result.chemistry.components):
        entity = molecule.chemical_entity
        assert component.bonds == entity.bonds
        np.testing.assert_allclose(entity.embedding.cell_A, result.lattice)
        for atom_id, position in zip(molecule.arrays[KEY_ATOM_ID], molecule.positions):
            np.testing.assert_allclose(
                entity.embedding.position(str(atom_id)), position, atol=1e-8
            )
        if name != "finite":
            witnesses = analyze_periodic_topology(
                tuple(atom.atom_id for atom in entity.atoms), entity.bonds
            ).translation_generators
            assert integer_translation_basis(
                entity.translation_generators
            ) == integer_translation_basis(witnesses)
    restored = MolecularCrystal.from_ase_atoms(result.to_ase())
    # The ASE round trip keeps ids, positions, image shifts and roles.
    _assert_same_contacts(_record_contacts(restored), records)
    _assert_same_contacts(_stored_chemical_contacts(restored), records)
    # The source crystal keeps its own cell and shifts.
    _assert_same_contacts(_record_contacts(crystal), source)
    _assert_same_contacts(_stored_chemical_contacts(crystal), source)


def test_split_molecule_keeps_its_bond_through_a_change_of_basis():
    crystal = MolecularCrystal.from_ase(
        Atoms(
            "CO",
            positions=[[9.6, 5, 5], [10.7, 5, 5]],
            cell=np.diag([10.0, 10.0, 11.0]),
            pbc=True,
        )
    )
    positions = crystal.molecules[0].get_positions()
    positions[:, 0] %= 10.0
    crystal.molecules[0].set_positions(positions)
    annotate_chemistry(crystal)

    result = crystal.transform_cell(matrix=[[0, 1, 0], [0, 0, 1], [1, 0, 0]])

    (bond,) = result.molecules[0].chemical_entity.bonds
    assert np.abs(bond.atom2_image_shift).tolist() == [0, 0, 1]
    _assert_same_contacts(_stored_chemical_contacts(result), _record_contacts(result))


@pytest.mark.parametrize(
    "matrix",
    [
        [[0, 1, 0], [0, 0, 1], [1, 0, 0]],  # b, c, a
        [[1, 1, 0], [0, 1, 0], [0, 0, 1]],  # a + b, b, c
        [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],  # -a, -b, c
    ],
)
@pytest.mark.parametrize("name", ["split", "self", "parallel", "zigzag"])
def test_change_of_basis_only_renumbers_periodic_images(name, matrix):
    # "split" is a finite molecule whose second atom was unwrapped across a face.
    crystal = (
        _chain("CO", [9.6, 0.7], 10.0) if name == "split" else _annotated(name)
    )
    _assert_records_rebuild_bonds(crystal)

    result = crystal.transform_cell(matrix=matrix)

    _assert_records_rebuild_bonds(result)
    np.testing.assert_allclose(
        _source_sites(result), _source_sites(crystal), atol=1e-8
    )
    _assert_records_rebuild_bonds(MolecularCrystal.from_ase_atoms(result.to_ase()))
    back = result.transform_cell(matrix=np.linalg.inv(matrix))
    assert [r.right_image_shift for r in back.get_bond_records()] == [
        r.right_image_shift for r in crystal.get_bond_records()
    ]
    # Wrapping may move a molecule by a lattice vector; its image moves with it.
    np.testing.assert_allclose(_source_sites(back), _source_sites(crystal), atol=1e-8)
