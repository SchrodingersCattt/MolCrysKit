"""Direct ASE/ExtXYZ inputs retain declared finite chemical graphs."""

from dataclasses import replace
from io import StringIO
import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.chemistry.models import (
    BondKind,
    ChemicalAtom,
    ChemicalBond,
    FiniteChemicalEntity,
)
from molcrys_kit.kinematics.decomposition import structure_view
from molcrys_kit.kinematics.errors import KinematicError, UnsupportedStructureError
from molcrys_kit.kinematics.forward import tangent_slices
from molcrys_kit.kinematics.model import KinematicModel
from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
from molcrys_kit.operations.kinematic_bridge import path_to_ase_images
from molcrys_kit.operations.kinematic_path import interpolate_kinematic
from molcrys_kit.structures._chemistry_metadata import CHEMISTRY_INFO_KEY
from molcrys_kit.structures.crystal import MolecularCrystal


def typed_ring(*, branch=False, atom_stereo=False, bond_stereo=False):
    """Synthetic ring with an optional declared double-bond branch."""
    theta = np.arange(6) * 2 * np.pi / 6
    points = np.column_stack(
        [1.5 * np.cos(theta), 1.5 * np.sin(theta), 0.12 * np.cos(2 * theta)]
    )
    symbols = ["C", "N", "C", "C", "C", "C"]
    if branch:
        points = np.vstack(
            [
                points,
                points[0] + [1.3, 0, 0],
                points[0] + [2.05, 1.2, 0],
                points[0] + [2.05, -1.2, 0],
            ]
        )
        symbols.extend(["C", "C", "F"])
    crystal = MolecularCrystal(
        np.diag([20.0] * 3),
        [Atoms(symbols, positions=points)],
        pbc=(False, False, False),
    )
    molecule = crystal.molecules[0]
    ids = tuple(map(str, molecule.arrays["mck_atom_id"]))
    chemical_atoms = tuple(
        ChemicalAtom(
            atom_id, symbol, stereochemistry="R" if atom_stereo and i == 0 else None
        )
        for i, (atom_id, symbol) in enumerate(zip(ids, symbols))
    )
    edges = [(i, (i + 1) % 6, 2.0 if bond_stereo and i == 0 else 1.0) for i in range(6)]
    if branch:
        edges += [(0, 6, 2.0), (6, 7, 1.0), (6, 8, 1.0)]
    bonds = tuple(
        ChemicalBond(
            ids[a],
            ids[b],
            order=order,
            kind=BondKind.COVALENT,
            stereochemistry="Z" if bond_stereo and a == 0 and b == 1 else None,
        )
        for a, b, order in edges
    )
    molecule.chemical_entity = FiniteChemicalEntity("synthetic", chemical_atoms, bonds)
    return crystal


def _extxyz(atoms):
    stream = StringIO()
    write(stream, atoms, format="extxyz")
    stream.seek(0)
    return read(stream, format="extxyz")


def _metadata(atoms):
    return json.loads(atoms.info[CHEMISTRY_INFO_KEY])


def _store(atoms, payload):
    atoms.info[CHEMISTRY_INFO_KEY] = json.dumps(payload)


@pytest.mark.parametrize("via_extxyz", [False, True])
def test_declared_bond_stereo_and_joint_constraints_survive_direct_ase_input(
    via_extxyz,
):
    source = typed_ring(branch=True, atom_stereo=True, bond_stereo=True).to_ase()
    atoms = _extxyz(source) if via_extxyz else source
    before = {key: np.array(value, copy=True) for key, value in atoms.arrays.items()}
    ring = build_ring_model(
        atoms,
        RingPolicy(range(6), angle_policy="free", untyped_attachment_policy="allow"),
    )
    model = ring.model
    assert model.structure is atoms
    assert any(item.name.startswith("stereo_") for item in model.invariants)
    assert any(item.name.startswith("bond_stereo_") for item in model.invariants)
    assert any(item.name.startswith("fixed_") for item in model.invariants)
    joint = model.joints[0]
    assert tangent_slices(model)[
        f"joint:{joint.joint_id}"
    ].start not in ring.active_dofs(include_joints=True)
    state = model.reference_state()
    values = state.as_array()
    values[model.layout.slice_for(f"joint:{joint.joint_id}")] = np.pi
    report = validate_kinematic_path(
        interpolate_kinematic(model, state, model.state_from_array(values), n_images=2)
    )
    assert not report.accepted
    assert not report.check("constraint_satisfaction").passed
    for key in before:
        np.testing.assert_array_equal(atoms.arrays[key], before[key])


def test_direct_extxyz_input_checks_definite_rs_against_current_geometry():
    path = (
        Path(__file__).resolve().parents[2]
        / "data/cif/synthetic_substituted_heterocycle.cif"
    )
    source = read(path)
    crystal = MolecularCrystal(source.cell.array, [source], pbc=tuple(source.pbc))
    molecule = crystal.molecules[0]
    ids = tuple(map(str, molecule.arrays["mck_atom_id"]))
    chemical_atoms = tuple(
        ChemicalAtom(atom_id, symbol, stereochemistry="R" if index == 0 else None)
        for index, (atom_id, symbol) in enumerate(
            zip(ids, molecule.get_chemical_symbols())
        )
    )
    bonds = tuple(
        ChemicalBond(
            ids[int(i)],
            ids[int(j)],
            order=2.0 if {i, j} == {3, 4} else 1.0,
            kind=BondKind.COVALENT,
        )
        for i, j in molecule.get_graph().edges()
    )
    molecule.chemical_entity = FiniteChemicalEntity("synthetic", chemical_atoms, bonds)
    atoms = _extxyz(crystal.to_ase())
    with pytest.raises(
        KinematicError, match="declares R but reference geometry assigns S"
    ):
        build_ring_model(atoms, RingPolicy(range(6), angle_policy="free"))


def test_explicit_graph_is_not_replaced_by_a_distance_inferred_graph():
    atoms = typed_ring(branch=True, atom_stereo=True, bond_stereo=True).to_ase()
    atoms.positions[6] += [
        2.0,
        0.0,
        0.0,
    ]  # declared double bond now exceeds a bonding cutoff
    view = structure_view(atoms)
    graph = view.component_graph(0)
    assert not graph.graph.get("_molcrys_geometry_inferred", True)
    assert graph.has_edge(0, 6)
    assert not graph.has_edge(4, 6)
    ring = build_ring_model(
        atoms,
        RingPolicy(range(6), angle_policy="free", untyped_attachment_policy="allow"),
    )
    assert any(item.name.startswith("fixed_") for item in ring.model.invariants)


def test_missing_declared_ring_bond_is_not_reinferred_from_geometry():
    atoms = typed_ring().to_ase()
    payload = _metadata(atoms)
    record = payload["components"][0]
    fields = record["graph"].split("|")
    for i, field in enumerate(fields):
        if field.startswith("bonds="):
            rows = field[len("bonds=") :].split(";")
            rows = [row for row in rows if set(row.split("~")[:2]) != {"0", "1"}]
            fields[i] = "bonds=" + ";".join(rows)
    record["graph"] = "|".join(fields)
    _store(atoms, payload)
    with pytest.raises(KinematicError, match="bonded cyclic order"):
        build_ring_model(atoms, RingPolicy(range(6)))


def test_rank_zero_finite_periodic_images_work_in_generic_decomposition():
    crystal = typed_ring()
    molecule = crystal.molecules[0]
    entity = molecule.chemical_entity
    images = {atom.atom_id: np.zeros(3, dtype=int) for atom in entity.atoms}
    images[entity.atoms[1].atom_id] = np.array([1, 0, 0])
    molecule.chemical_entity = replace(
        entity,
        bonds=tuple(
            replace(
                bond,
                atom2_image_shift=tuple(images[bond.atom2_id] - images[bond.atom1_id]),
            )
            for bond in entity.bonds
        ),
    )
    crystal.pbc = (True, True, True)
    atoms = _extxyz(crystal.to_ase())
    model = KinematicModel.from_structure(atoms)
    assert model.structure is atoms
    assert model.view.components[0].finite_graph_rank == 0
    assert any(
        any(bond.atom2_image_shift)
        for bond in model.view.components[0].source.chemical_entity.bonds
    )
    # Reference reproduction to the same 1e-10 A bound as the sibling test
    # below; exact zeros in the fixture must not demand bit-exact FK output.
    np.testing.assert_allclose(
        model.forward(model.reference_state()), atoms.positions, atol=1e-10
    )


def test_interleaved_components_keep_ase_order_cell_pbc_and_spectator():
    original = typed_ring(branch=True, atom_stereo=True, bond_stereo=True)
    ring_molecule = original.molecules[0]
    spectator = Atoms("O", positions=[[8.0, 8.0, 8.0]], cell=original.lattice, pbc=True)
    crystal = MolecularCrystal(
        original.lattice, [ring_molecule, spectator], pbc=(True, True, True)
    )
    oxygen = crystal.molecules[1]
    oxygen_id = str(oxygen.arrays["mck_atom_id"][0])
    oxygen.chemical_entity = FiniteChemicalEntity(
        "spectator", (ChemicalAtom(oxygen_id, "O"),), ()
    )
    flat = crystal.to_ase()
    order = [0, len(flat) - 1, *range(1, len(flat) - 1)]
    atoms = _extxyz(flat[order])
    ring_ids = tuple(
        str(value) for value in crystal.molecules[0].arrays["mck_atom_id"][:6]
    )
    ring = build_ring_model(atoms, RingPolicy(ring_ids, angle_policy="free"))
    model = ring.model
    assert model.structure is atoms
    assert model.atom_ids == tuple(atoms.arrays["mck_atom_id"])
    assert len(model.view.components) == 2
    assert len(model.view.components[1].atom_ids) == 1
    state = model.reference_state()
    np.testing.assert_allclose(model.forward(state), atoms.positions, atol=1e-10)
    path = interpolate_kinematic(model, state, state, n_images=2)
    assert validate_kinematic_path(path).accepted
    spectator_index = model.view.index_of[oxygen_id]
    for frame in path_to_ase_images(path):
        assert type(frame) is Atoms
        assert tuple(frame.arrays["mck_atom_id"]) == model.atom_ids
        assert tuple(frame.pbc) == tuple(atoms.pbc)
        np.testing.assert_allclose(frame.cell.array, atoms.cell.array)
        np.testing.assert_allclose(
            frame.positions[spectator_index], atoms.positions[spectator_index]
        )


@pytest.mark.parametrize(
    "mutation",
    [
        "empty",
        "duplicate_id",
        "wrong_element",
        "missing_partition",
        "unsupported",
        "disconnected",
        "parallel",
        "nonperiodic_shift",
        "periodic_winding",
    ],
)
def test_invalid_or_unrepresentable_payload_never_falls_back_to_inference(mutation):
    atoms = typed_ring().to_ase()
    payload = _metadata(atoms)
    if mutation == "empty":
        atoms.info[CHEMISTRY_INFO_KEY] = ""
    elif mutation == "duplicate_id":
        atoms.arrays["mck_atom_id"][1] = atoms.arrays["mck_atom_id"][0]
    elif mutation == "wrong_element":
        atoms.numbers[0] = 8
    elif mutation == "missing_partition":
        del atoms.arrays["molecule_index"]
    elif mutation == "unsupported":
        atoms.info[CHEMISTRY_INFO_KEY] = json.dumps(
            {"version": 1, "status": "unsupported", "reason": "partial chemistry"}
        )
    else:
        fields = payload["components"][0]["graph"].split("|")
        index = next(i for i, field in enumerate(fields) if field.startswith("bonds="))
        rows = fields[index][len("bonds=") :].split(";")
        if mutation == "disconnected":
            rows = []
        elif mutation == "parallel":
            rows.append(rows[0])
        else:
            rows[0] = rows[0].replace("~0%2C0%2C0~", "~1%2C0%2C0~")
            if mutation == "periodic_winding":
                atoms.pbc = True
        fields[index] = "bonds=" + ";".join(rows)
        payload["components"][0]["graph"] = "|".join(fields)
        _store(atoms, payload)
    with pytest.raises((KinematicError, UnsupportedStructureError)):
        build_ring_model(atoms, RingPolicy(range(6)))
