"""Finite typed-chemistry identity through ASE and ExtXYZ."""

from dataclasses import replace
from io import StringIO
import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

from molcrys_kit.chemistry.annotation import annotate_chemistry
from molcrys_kit.chemistry.models import (
    BondKind,
    ChemicalAtom,
    ChemicalBond,
    CrystalChemistry,
    Embedding,
    Evidence,
    EvidenceSource,
    FiniteChemicalEntity,
    InferenceStatus,
)
from molcrys_kit.constants.config import KEY_ASSEMBLY, KEY_ATOM_ID
from molcrys_kit.structures._chemistry_metadata import (
    CHEMISTRY_INFO_KEY,
    CHEMISTRY_RETENTION_KEY,
)
from molcrys_kit.structures.crystal import MolecularCrystal

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _typed_crystal(bond_stereo="Z", atom_stereo="R"):
    """Synthetic puckered ring with distinct F/H substituents and a spectator."""
    source = (
        Path(__file__).resolve().parents[2]
        / "data/cif/synthetic_substituted_heterocycle.cif"
    )
    atoms = read(source)
    oxygen = Atoms("O", positions=[[5.0, 5.0, 5.0]], cell=atoms.cell, pbc=atoms.pbc)
    crystal = MolecularCrystal(atoms.cell.array, [atoms, oxygen], pbc=tuple(atoms.pbc))
    evidence = Evidence(EvidenceSource.USER_CONFIRMED, "synthetic test graph")
    entities = []
    for index, molecule in enumerate(crystal.molecules):
        ids = tuple(map(str, molecule.arrays[KEY_ATOM_ID]))
        symbols = molecule.get_chemical_symbols()
        graph_atoms = tuple(
            ChemicalAtom(
                atom_id=atom_id,
                element=symbol,
                stereochemistry=atom_stereo if index == 0 and j == 0 else None,
                evidence=(evidence,),
            )
            for j, (atom_id, symbol) in enumerate(zip(ids, symbols))
        )
        graph_bonds = tuple(
            ChemicalBond(
                atom1_id=ids[int(left)],
                atom2_id=ids[int(right)],
                order=2.0 if {left, right} == {3, 4} else 1.0,
                kind=BondKind.COVALENT,
                stereochemistry=bond_stereo if {left, right} == {3, 4} else None,
                evidence=(evidence,),
            )
            for left, right in molecule.get_graph().edges()
        )
        embedding = Embedding(
            coordinates_A=tuple(
                (atom_id, tuple(map(float, row)))
                for atom_id, row in zip(ids, molecule.positions)
            ),
            cell_A=tuple(tuple(map(float, row)) for row in crystal.lattice),
            evidence=(evidence,),
        )
        entity = FiniteChemicalEntity(
            entity_id=f"synthetic:{index}",
            atoms=graph_atoms,
            bonds=graph_bonds,
            embedding=embedding,
            status=InferenceStatus.CONFIRMED,
            evidence=(evidence,),
            warnings=("source warning",),
        )
        molecule.chemical_entity = entity
        entities.append(entity)
    crystal._set_chemistry(
        CrystalChemistry(
            components=tuple(entities),
            atom_ids_by_global_index=tuple(
                str(atom_id)
                for molecule in crystal.molecules
                for atom_id in molecule.arrays[KEY_ATOM_ID]
            ),
            status=InferenceStatus.CONFIRMED,
            evidence=(evidence,),
            warnings=("source warning",),
            alternatives=(tuple(entities),),
        )
    )
    return crystal


def _extxyz(atoms):
    stream = StringIO()
    write(stream, atoms, format="extxyz")
    stream.seek(0)
    return read(stream, format="extxyz")


def _payload(atoms):
    return json.loads(atoms.info[CHEMISTRY_INFO_KEY])


def _store(atoms, payload):
    atoms.info[CHEMISTRY_INFO_KEY] = json.dumps(payload)


@pytest.mark.parametrize("via_extxyz", [False, True])
@pytest.mark.parametrize("bond_stereo", ["E", "Z"])
def test_finite_graph_identity_stereo_and_fidelity_round_trip(via_extxyz, bond_stereo):
    crystal = _typed_crystal(bond_stereo)
    flat = crystal.to_ase()
    if via_extxyz:
        flat = _extxyz(flat)
    restored = MolecularCrystal.from_ase_atoms(flat)
    assert restored.chemistry.status is InferenceStatus.CONFIRMED
    assert restored.chemistry.atom_ids_by_global_index == tuple(
        flat.arrays[KEY_ATOM_ID]
    )
    assert len(restored.chemistry.components) == len(restored.molecules) == 2
    for source, molecule, entity in zip(
        crystal.molecules, restored.molecules, restored.chemistry.components
    ):
        assert molecule.chemical_entity is entity
        assert tuple(a.atom_id for a in entity.atoms) == tuple(
            source.arrays[KEY_ATOM_ID]
        )
        assert tuple(a.element for a in entity.atoms) == tuple(
            source.get_chemical_symbols()
        )
        assert entity.status is InferenceStatus.CONFIRMED
        assert entity.embedding is None
        assert not any(a.evidence for a in entity.atoms)
        assert not any(b.evidence for b in entity.bonds)
        assert all(e.source is EvidenceSource.LINE_NOTATION for e in entity.evidence)
    ring = restored.molecules[0].chemical_entity
    assert ring.atoms[0].stereochemistry == "R"
    assert [(b.order, b.stereochemistry) for b in ring.bonds if b.order == 2] == [
        (2.0, bond_stereo)
    ]
    assert not restored.chemistry.alternatives
    assert "source evidence" in restored.chemistry.warnings[0]
    assert set(restored.metadata[CHEMISTRY_RETENTION_KEY]["not_preserved"]) == {
        "embedding",
        "source_evidence",
        "source_warnings",
        "crystal_alternatives",
    }


def test_direct_frame_from_path_keeps_topology_through_extxyz():
    from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
    from molcrys_kit.operations.kinematic_bridge import path_to_ase_images
    from molcrys_kit.operations.kinematic_path import interpolate_kinematic

    crystal = _typed_crystal(atom_stereo="S")
    ring = build_ring_model(crystal, RingPolicy(range(6), angle_policy="free"))
    model = ring.model
    state = model.reference_state()
    path = interpolate_kinematic(model, state, state, n_images=2)
    image = _extxyz(path_to_ase_images(path)[-1])
    restored = MolecularCrystal.from_ase_atoms(image)
    entity = restored.molecules[0].chemical_entity
    assert entity.atoms[0].stereochemistry == "S"
    assert [
        (bond.order, bond.stereochemistry) for bond in entity.bonds if bond.order == 2
    ] == [(2.0, "Z")]


def test_input_is_not_mutated_and_stays_extxyz_readable():
    flat = _typed_crystal().to_ase()
    flat.calc = SinglePointCalculator(flat, energy=1.25)
    before = {key: np.array(value, copy=True) for key, value in flat.arrays.items()}
    original_info = dict(flat.info)
    restored = MolecularCrystal.from_ase_atoms(flat)
    assert set(flat.arrays) == set(before)
    for key in before:
        np.testing.assert_array_equal(flat.arrays[key], before[key])
    assert flat.info == original_info
    assert set(flat.arrays[KEY_ASSEMBLY]) == {"."}
    assert _extxyz(flat).get_chemical_symbols() == flat.get_chemical_symbols()
    assert restored.to_ase().calc.results["energy"] == 1.25
    assert set(restored.molecules[0].arrays[KEY_ASSEMBLY]) == {""}


def test_reordered_atoms_keep_identity_and_update_global_order():
    atoms = _typed_crystal().to_ase()
    reordered = atoms[[8, 3, 2, 5, 4, 7, 6, 0, 1]]
    restored = MolecularCrystal.from_ase_atoms(reordered)
    assert restored.chemistry.atom_ids_by_global_index == tuple(
        reordered.arrays[KEY_ATOM_ID]
    )
    assert restored.molecules[0].chemical_entity.atoms[0].atom_id == "m0:a0"
    assert restored.molecules[1].chemical_entity.atoms[0].atom_id == "m1:a0"


def test_delimiter_in_stable_ids_round_trips_without_changing_identity():
    crystal = _typed_crystal()
    molecule = crystal.molecules[0]
    ids = list(map(str, molecule.arrays[KEY_ATOM_ID]))
    before, after = ids[0], "atom~m0:a0"
    ids[0] = after
    del molecule.arrays[KEY_ATOM_ID]
    molecule.set_array(KEY_ATOM_ID, np.asarray(ids))
    old_entity = molecule.chemical_entity
    entity = replace(
        old_entity,
        atoms=tuple(
            replace(atom, atom_id=after if atom.atom_id == before else atom.atom_id)
            for atom in old_entity.atoms
        ),
        bonds=tuple(
            replace(
                bond,
                atom1_id=after if bond.atom1_id == before else bond.atom1_id,
                atom2_id=after if bond.atom2_id == before else bond.atom2_id,
            )
            for bond in old_entity.bonds
        ),
    )
    molecule.chemical_entity = entity
    crystal._set_chemistry(
        replace(
            crystal.chemistry,
            components=(entity, crystal.chemistry.components[1]),
            atom_ids_by_global_index=tuple(ids)
            + tuple(crystal.molecules[1].arrays[KEY_ATOM_ID]),
        )
    )
    restored = MolecularCrystal.from_ase_atoms(_extxyz(crystal.to_ase()))
    assert restored.molecules[0].chemical_entity.atoms[0].atom_id == after
    assert any(
        after in (bond.atom1_id, bond.atom2_id)
        for bond in restored.molecules[0].chemical_entity.bonds
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_ids",
        "duplicate_ids",
        "empty_id",
        "unknown_id",
        "wrong_element",
        "missing_partition",
        "wrong_partition",
        "duplicate_component",
        "unknown_component",
        "missing_component",
        "empty_graph",
        "empty_payload",
        "bad_json",
        "missing_status",
        "bad_version",
        "missing_loss_declaration",
        "duplicate_json_key",
        "nonfinite_bond",
        "duplicate_graph_ids",
        "unknown_graph_id",
        "invalid_alias",
    ],
)
def test_inconsistent_or_missing_graph_metadata_is_rejected(mutation):
    atoms = _typed_crystal().to_ase()
    payload = _payload(atoms)
    if mutation == "missing_ids":
        del atoms.arrays[KEY_ATOM_ID]
    elif mutation == "duplicate_ids":
        atoms.arrays[KEY_ATOM_ID][1] = atoms.arrays[KEY_ATOM_ID][0]
    elif mutation == "empty_id":
        atoms.arrays[KEY_ATOM_ID][0] = ""
    elif mutation == "unknown_id":
        atoms.arrays[KEY_ATOM_ID][0] = "wrong"
    elif mutation == "wrong_element":
        atoms.numbers[0] = 8
    elif mutation == "missing_partition":
        del atoms.arrays["molecule_index"]
    elif mutation == "wrong_partition":
        atoms.arrays["molecule_index"][[0, 8]] = [1, 0]
    elif mutation == "duplicate_component":
        payload["components"][1]["molecule_index"] = 0
    elif mutation == "unknown_component":
        payload["components"][1]["molecule_index"] = 2
    elif mutation == "missing_component":
        payload["components"].pop()
    elif mutation == "empty_graph":
        payload["components"][0]["graph"] = ""
    elif mutation == "missing_status":
        del payload["crystal_status"]
    elif mutation == "bad_version":
        payload["version"] = 2
    elif mutation == "missing_loss_declaration":
        del payload["not_preserved"]
    elif mutation == "nonfinite_bond":
        payload["components"][0]["graph"] = payload["components"][0]["graph"].replace(
            "~2.0~", "~nan~"
        )
    elif mutation == "duplicate_graph_ids":
        payload["components"][0]["atom_ids"][1] = payload["components"][0]["atom_ids"][
            0
        ]
    elif mutation == "unknown_graph_id":
        payload["components"][0]["atom_ids"][0] = "unknown"
    elif mutation == "invalid_alias":
        payload["components"][0]["graph"] = payload["components"][0]["graph"].replace(
            "atoms=a0~", "atoms=wrong~"
        )
    if mutation == "empty_payload":
        atoms.info[CHEMISTRY_INFO_KEY] = ""
    elif mutation == "bad_json":
        atoms.info[CHEMISTRY_INFO_KEY] = "{"
    elif mutation == "duplicate_json_key":
        atoms.info[CHEMISTRY_INFO_KEY] = '{"version":1,"version":1}'
    else:
        _store(atoms, payload)
    with pytest.raises(ValueError, match="finite chemistry metadata"):
        MolecularCrystal.from_ase_atoms(atoms)


def test_partial_annotations_are_explicitly_unroundtrippable():
    crystal = _typed_crystal()
    crystal._set_chemistry(None)
    crystal.molecules[1].chemical_entity = None
    partial = crystal.to_ase()
    assert _payload(partial)["status"] == "unsupported"
    with pytest.raises(ValueError, match="cannot restore unsupported chemistry"):
        MolecularCrystal.from_ase_atoms(_extxyz(partial))


@pytest.mark.parametrize("repeats", [1, 3])
def test_periodic_graphs_round_trip(repeats):
    chain = MolecularCrystal.from_ase(
        Atoms(
            "CC",
            positions=[[0, 5, 5], [1.275, 5.8, 5]],
            cell=np.diag([2.55, 10, 10]),
            pbc=True,
        )
    ).get_supercell(repeats, 1, 1)
    expected = annotate_chemistry(chain).components

    flat = chain.to_ase()
    assert _payload(flat)["status"] == "complete_graphs"
    restored = MolecularCrystal.from_ase_atoms(_extxyz(flat))

    (entity,) = restored.chemistry.components
    assert restored.molecules[0].chemical_entity is entity
    assert entity.periodic_rank == 1
    assert entity.translation_generators == expected[0].translation_generators
    assert entity.bonds == tuple(replace(b, evidence=()) for b in expected[0].bonds)
    assert restored.metadata["molcrys_chemistry_retention"]["format"] == (
        "MCK-LN1 graphs"
    )


def test_molecule_and_crystal_graph_disagreement_is_rejected():
    crystal = _typed_crystal()
    molecule = crystal.molecules[0]
    entity = molecule.chemical_entity
    wrong_atom = replace(entity.atoms[0], stereochemistry="S")
    molecule.chemical_entity = replace(entity, atoms=(wrong_atom, *entity.atoms[1:]))
    with pytest.raises(ValueError, match="molecule and crystal chemistry disagree"):
        crystal.to_ase()


def _crossing_typed_crystal(*, source_records, image_shift=1, has_embedding=True):
    """One finite bond represented across a source-cell boundary."""
    from molcrys_kit.constants.config import KEY_FRAC_X, KEY_FRAC_Y, KEY_FRAC_Z
    from molcrys_kit.structures.molecule import CrystalMolecule

    lattice = np.eye(3) * 10.0
    left = np.array([9.25, 5.0, 5.0])
    if source_records:
        right = np.array([10.75, 5.0, 5.0])
    else:
        right = left + np.array([1.5 - 10.0 * image_shift, 0.0, 0.0])
    atoms = Atoms("CC", positions=[left, right], cell=lattice, pbc=True)
    molecule = CrystalMolecule(atoms, check_pbc=False)
    crystal = MolecularCrystal(lattice, [molecule])
    molecule = crystal.molecules[0]
    ids = tuple(map(str, molecule.arrays[KEY_ATOM_ID]))
    if source_records:
        molecule.set_array(KEY_FRAC_X, np.array([0.925, 0.075]))
        molecule.set_array(KEY_FRAC_Y, np.array([0.5, 0.5]))
        molecule.set_array(KEY_FRAC_Z, np.array([0.5, 0.5]))
        molecule.info["atom_indices"] = [0, 1]
        molecule.info["bond_records"] = [
            {
                "left": 0,
                "right": 1,
                "right_image_shift": [1, 0, 0],
                "vector": [1.5, 0.0, 0.0],
            }
        ]
    embedding = None
    if has_embedding:
        embedding = Embedding(
            coordinates_A=tuple(
                (atom_id, tuple(map(float, point)))
                for atom_id, point in zip(ids, molecule.positions)
            ),
            cell_A=tuple(tuple(map(float, row)) for row in lattice),
        )
    entity = FiniteChemicalEntity(
        entity_id="crossing",
        atoms=tuple(ChemicalAtom(atom_id=atom_id, element="C") for atom_id in ids),
        bonds=(
            ChemicalBond(
                ids[0],
                ids[1],
                order=1.0,
                kind=BondKind.COVALENT,
                atom2_image_shift=(image_shift, 0, 0),
            ),
        ),
        embedding=embedding,
        status=InferenceStatus.CONFIRMED,
    )
    molecule.chemical_entity = entity
    crystal._set_chemistry(
        CrystalChemistry(
            components=(entity,),
            atom_ids_by_global_index=ids,
            status=InferenceStatus.CONFIRMED,
        )
    )
    return crystal


def _one_bond_crystal(symbols, positions, cell, image_shift=None):
    """A bonded pair with a hand-attached finite graph naming one contact.

    ``image_shift=None`` copies the record's source-site label, which is what
    releases without a shift convention stored.
    """
    crystal = MolecularCrystal.from_ase(
        Atoms(symbols, positions=positions, cell=np.diag(cell), pbc=True)
    )
    molecule = crystal.molecules[0]
    ids = tuple(map(str, molecule.arrays[KEY_ATOM_ID]))
    if image_shift is None:
        (record,) = crystal.get_bond_records()
        image_shift = record.right_image_shift
    molecule.chemical_entity = FiniteChemicalEntity(
        entity_id="one-bond",
        atoms=tuple(
            ChemicalAtom(atom_id=atom_id, element=element)
            for atom_id, element in zip(ids, molecule.get_chemical_symbols())
        ),
        bonds=(
            ChemicalBond(
                ids[0],
                ids[1],
                order=1.0,
                kind=BondKind.COVALENT,
                atom2_image_shift=image_shift,
            ),
        ),
        status=InferenceStatus.CONFIRMED,
    )
    return crystal


def _parallel_contact_crystal(image_shift):
    """Two contacts, -1.4 A (record label 0) and +1.4 A (record label +1)."""
    return _one_bond_crystal(
        "CC", [[2.1, 5, 5], [0.7, 5, 5]], (2.8, 10, 10), image_shift
    )


def _without_convention(atoms):
    """The payload as releases without a convention wrote it.

    They stored bond records only for self or parallel contacts.
    """
    payload = _payload(atoms)
    del payload["image_shift_convention"]
    for component in payload["components"]:
        del component["contact_vectors_A"]
    _store(atoms, payload)
    pairs = [
        (record["molecule_index"], record["left"], record["right"])
        for record in atoms.info.get("_molcrys_bond_records", ())
    ]
    if len(set(pairs)) == len(pairs) and all(left != right for _, left, right in pairs):
        atoms.info.pop("_molcrys_bond_records", None)
    return atoms


def _restored_shift(atoms):
    entity = MolecularCrystal.from_ase_atoms(atoms).molecules[0].chemical_entity
    return entity.bonds[0].atom2_image_shift


def test_payload_records_the_image_shift_convention():
    atoms = _parallel_contact_crystal((-1, 0, 0)).to_ase()

    assert _payload(atoms)["image_shift_convention"] == "embedding"
    assert _restored_shift(_extxyz(atoms)) == (-1, 0, 0)


def test_payload_without_convention_is_recounted_from_coordinates():
    crystal = _one_bond_crystal("CO", [[9.6, 5, 5], [0.7, 5, 5]], (10, 10, 10))
    assert crystal.molecules[0].chemical_entity.bonds[0].atom2_image_shift == (1, 0, 0)

    atoms = _extxyz(_without_convention(crystal.to_ase()))

    assert _restored_shift(atoms) == (0, 0, 0)


def test_payload_without_convention_converts_a_uniquely_named_contact():
    atoms = _without_convention(_parallel_contact_crystal((1, 0, 0)).to_ase())

    assert _restored_shift(_extxyz(atoms)) == (0, 0, 0)


def test_payload_without_convention_rejects_an_ambiguous_contact():
    # Label 0 names the -1.4 A contact; counted from the atoms it is +1.4 A.
    atoms = _without_convention(_parallel_contact_crystal((0, 0, 0)).to_ase())

    with pytest.raises(ValueError, match="which periodic contact"):
        MolecularCrystal.from_ase_atoms(_extxyz(atoms))


def test_payload_without_convention_ignores_a_stale_record_of_a_single_bond():
    # A second, doubly bonded pair makes ``to_ase`` serialise every record.
    crystal = _one_bond_crystal("CO", [[9.6, 5, 5], [0.7, 5, 5]], (10, 10, 10))
    atoms = _without_convention(crystal.to_ase())
    atoms.info["_molcrys_bond_records"] = [
        {
            "molecule_index": 0,
            "left": 0,
            "right": 1,
            "right_image_shift": [1, 0, 0],
            "vector": [0.4, 0.9, 0.0],
            "role": "covalent",
        }
    ]

    entity = MolecularCrystal.from_ase_atoms(atoms).molecules[0].chemical_entity

    assert entity.bonds[0].atom2_image_shift == (0, 0, 0)


def test_payload_without_convention_keeps_a_bond_longer_than_half_the_cell():
    crystal = _one_bond_crystal("CO", [[1.0, 2, 2], [2.1, 2, 2]], (5, 5, 5))
    atoms = _without_convention(crystal.to_ase())
    atoms.positions[1, 0] = 4.0  # 3 A as written; its nearest image is -2 A.

    assert _restored_shift(atoms) == (0, 0, 0)


def test_payload_without_convention_refuses_a_shift_it_cannot_place():
    # The shift names a 6.1 A contact, neither the 1.1 A between the atoms.
    crystal = _one_bond_crystal("CO", [[1.0, 2, 2], [2.1, 2, 2]], (5, 5, 5), (1, 0, 0))

    with pytest.raises(ValueError, match="which periodic contact"):
        MolecularCrystal.from_ase_atoms(_without_convention(crystal.to_ase()))


def test_unknown_image_shift_convention_is_rejected():
    atoms = _parallel_contact_crystal((-1, 0, 0)).to_ase()
    payload = _payload(atoms)
    payload["image_shift_convention"] = "source"
    _store(atoms, payload)

    with pytest.raises(ValueError, match="unsupported image shift convention"):
        MolecularCrystal.from_ase_atoms(atoms)


@pytest.mark.parametrize(
    "image_shift, transferred", [((-1, 0, 0), True), ((0, 0, 0), False)]
)
def test_supercell_refuses_a_shift_that_names_two_contacts(image_shift, transferred):
    supercell = _parallel_contact_crystal(image_shift).get_supercell(1, 2, 1)

    entities = [molecule.chemical_entity for molecule in supercell.molecules]
    if transferred:
        assert [e.bonds[0].atom2_image_shift for e in entities] == [(-1, 0, 0)] * 2
    else:
        assert entities == [None, None]
        reasons = supercell.metadata["molcrys_supercell_chemistry"]["unavailable"]
        assert {item["reason"] for item in reasons} == {
            "bond image is ambiguous in source records"
        }

def test_typed_supercell_remaps_every_graph_and_rebuilds_embedding():
    crystal = _typed_crystal()
    supercell = crystal.get_supercell(2, 1, 1)
    assert (
        supercell.metadata["molcrys_supercell_chemistry"]["finite_graphs"] == "complete"
    )
    assert len(supercell.chemistry.components) == len(supercell.molecules) == 4
    all_ids = []
    for molecule, entity in zip(supercell.molecules, supercell.chemistry.components):
        assert molecule.chemical_entity is entity
        assert tuple(atom.atom_id for atom in entity.atoms) == tuple(
            molecule.arrays[KEY_ATOM_ID]
        )
        np.testing.assert_allclose(entity.embedding.cell_A, supercell.lattice)
        np.testing.assert_allclose(molecule.cell.array, supercell.lattice)
        for atom, position in zip(entity.atoms, molecule.positions):
            np.testing.assert_allclose(
                entity.embedding.position(atom.atom_id), position
            )
        all_ids.extend(atom.atom_id for atom in entity.atoms)
    assert len(set(all_ids)) == len(all_ids)
    restored = MolecularCrystal.from_ase_atoms(_extxyz(supercell.to_ase()))
    assert len(restored.chemistry.components) == 4
    for molecule in (restored.molecules[0], restored.molecules[2]):
        graph = molecule.chemical_entity
        assert graph.atoms[0].stereochemistry == "R"
        assert [
            (bond.order, bond.stereochemistry)
            for bond in graph.bonds
            if bond.order == 2
        ] == [(2.0, "Z")]


def test_supercell_rebases_wrapped_source_bond_images_using_provenance():
    crystal = _crossing_typed_crystal(source_records=True)
    original = crystal.molecules[0].chemical_entity
    assert np.linalg.norm(
        original.embedding.vector(
            original.atoms[0].atom_id,
            original.atoms[1].atom_id,
            original.bonds[0].atom2_image_shift,
        )
    ) == pytest.approx(11.5)
    supercell = crystal.get_supercell(2, 1, 1)
    assert (
        supercell.metadata["molcrys_supercell_chemistry"]["finite_graphs"] == "complete"
    )
    for molecule in supercell.molecules:
        entity = molecule.chemical_entity
        bond = entity.bonds[0]
        assert bond.atom2_image_shift == (0, 0, 0)
        assert np.linalg.norm(
            entity.embedding.vector(
                bond.atom1_id, bond.atom2_id, bond.atom2_image_shift
            )
        ) == pytest.approx(1.5)
    restored = MolecularCrystal.from_ase_atoms(_extxyz(supercell.to_ase()))
    assert all(
        m.chemical_entity.bonds[0].atom2_image_shift == (0, 0, 0)
        for m in restored.molecules
    )


@pytest.mark.parametrize("round_trip", [False, True], ids=["memory", "extxyz"])
def test_supercell_transfers_annotated_face_crossing_chemistry(round_trip):
    crystal = MolecularCrystal.from_ase(
        Atoms(
            "CO",
            positions=[[9.6, 5.0, 5.0], [0.7, 5.0, 5.0]],
            cell=np.diag([10.0, 10.0, 10.0]),
            pbc=True,
        )
    )
    annotate_chemistry(crystal)
    if round_trip:
        crystal = MolecularCrystal.from_ase_atoms(_extxyz(crystal.to_ase()))
    assert crystal.get_bond_records()[0].right_image_shift == (1, 0, 0)

    supercell = crystal.get_supercell(2, 1, 1)

    assert (
        supercell.metadata["molcrys_supercell_chemistry"]["finite_graphs"] == "complete"
    )
    for entity in supercell.chemistry.components:
        (bond,) = entity.bonds
        assert bond.atom2_image_shift == (0, 0, 0)
        assert np.linalg.norm(
            entity.embedding.vector(bond.atom1_id, bond.atom2_id)
        ) == pytest.approx(1.1)


def test_supercell_preserves_representable_nonzero_bond_image_vector():
    crystal = _crossing_typed_crystal(source_records=False, image_shift=2)
    source_entity = crystal.molecules[0].chemical_entity
    source_bond = source_entity.bonds[0]
    source_vector = source_entity.embedding.vector(
        source_bond.atom1_id, source_bond.atom2_id, source_bond.atom2_image_shift
    )
    supercell = crystal.get_supercell(2, 1, 1)
    for molecule in supercell.molecules:
        entity = molecule.chemical_entity
        bond = entity.bonds[0]
        assert bond.atom2_image_shift == (1, 0, 0)
        np.testing.assert_allclose(
            entity.embedding.vector(
                bond.atom1_id, bond.atom2_id, bond.atom2_image_shift
            ),
            source_vector,
        )


@pytest.mark.parametrize(
    "case",
    ["nondivisible", "missing_embedding", "bad_source_images", "bad_bond_vector"],
)
def test_supercell_records_unprovable_chemistry_instead_of_copying_it(case):
    crystal = _crossing_typed_crystal(
        source_records=case in {"bad_source_images", "bad_bond_vector"},
        image_shift=1,
        has_embedding=case != "missing_embedding",
    )
    if case == "bad_source_images":
        crystal.molecules[0].arrays["frac_x"][1] = 0.07
    if case == "bad_bond_vector":
        crystal.molecules[0].info["bond_records"][0]["vector"] = [2.5, 0.0, 0.0]
    supercell = crystal.get_supercell(2, 1, 1)
    retention = supercell.metadata["molcrys_supercell_chemistry"]
    assert retention["finite_graphs"] == "partial"
    assert len(retention["unavailable"]) == 2
    assert all(entry["reason"] for entry in retention["unavailable"])
    assert all(molecule.chemical_entity is None for molecule in supercell.molecules)
    assert supercell.chemistry is None
    restored = MolecularCrystal.from_ase_atoms(_extxyz(supercell.to_ase()))
    assert (
        restored.metadata["molcrys_supercell_chemistry"]["finite_graphs"] == "partial"
    )
    assert restored.chemistry is None


def test_disorder_cif_supercell_keeps_finite_typed_graphs_and_images():
    from molcrys_kit.io.cif import read_mol_crystal

    path = Path(__file__).resolve().parents[2] / "data/cif/DAP-4.cif"
    crystal = read_mol_crystal(str(path))
    # Molecules cross cell faces in the source, but their unwrapped chemical
    # graphs must not count those lattice vectors a second time.
    assert any(
        record.right_image_shift != (0, 0, 0) for record in crystal.get_bond_records()
    )
    supercell = crystal.get_supercell(2, 1, 1)
    assert (
        supercell.metadata["molcrys_supercell_chemistry"]["finite_graphs"] == "complete"
    )
    assert len(supercell.chemistry.components) == len(supercell.molecules)
    for source in (crystal, supercell):
        for molecule in source.molecules:
            entity = molecule.chemical_entity
            for bond in entity.bonds:
                assert bond.atom2_image_shift == (0, 0, 0)
                assert np.linalg.norm(
                    entity.embedding.vector(bond.atom1_id, bond.atom2_id)
                ) < 2.0
    rebuilt = MolecularCrystal.from_ase_atoms(_extxyz(supercell.to_ase()))
    assert len(rebuilt.chemistry.components) == len(supercell.molecules)


def test_supercell_does_not_claim_unmatched_crystal_components_were_preserved():
    crystal = _typed_crystal()
    extraneous = FiniteChemicalEntity(
        entity_id="unmatched",
        atoms=(ChemicalAtom("unknown", "C"),),
        bonds=(),
    )
    crystal._set_chemistry(
        replace(
            crystal.chemistry, components=(*crystal.chemistry.components, extraneous)
        )
    )
    supercell = crystal.get_supercell(2, 1, 1)
    report = supercell.metadata["molcrys_supercell_chemistry"]
    assert report["finite_graphs"] == "partial"
    assert all("partition" in entry["reason"] for entry in report["unavailable"])
    assert all(molecule.chemical_entity is None for molecule in supercell.molecules)
    assert supercell.chemistry is None


def test_supercell_checks_crystal_level_atom_order():
    crystal = _typed_crystal()
    crystal._set_chemistry(
        replace(
            crystal.chemistry,
            atom_ids_by_global_index=tuple(
                reversed(crystal.chemistry.atom_ids_by_global_index)
            ),
        )
    )
    supercell = crystal.get_supercell(2, 1, 1)
    assert (
        supercell.metadata["molcrys_supercell_chemistry"]["finite_graphs"] == "partial"
    )
    assert all(molecule.chemical_entity is None for molecule in supercell.molecules)
