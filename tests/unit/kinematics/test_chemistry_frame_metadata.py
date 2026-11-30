"""Exported typed chemistry never retains an old coordinate embedding."""

from pathlib import Path

import numpy as np
from ase.io import read

from molcrys_kit.chemistry.models import (
    BondKind,
    ChemicalAtom,
    ChemicalBond,
    CrystalChemistry,
    Embedding,
    FiniteChemicalEntity,
    InferenceStatus,
)
from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
from molcrys_kit.operations.kinematic_bridge import (
    crystal_frames_from_path,
    path_to_ase_images,
)
from molcrys_kit.operations.kinematic_path import interpolate_kinematic
from molcrys_kit.structures.crystal import MolecularCrystal


def typed_crystal():
    source = (
        Path(__file__).parents[2]
        / "data"
        / "cif"
        / "synthetic_substituted_heterocycle.cif"
    )
    atoms = read(str(source))
    crystal = MolecularCrystal(atoms.cell.array, [atoms], pbc=tuple(atoms.pbc))
    molecule = crystal.molecules[0]
    ids = tuple(map(str, molecule.arrays["mck_atom_id"]))
    symbols = molecule.get_chemical_symbols()
    chemical_atoms = tuple(
        ChemicalAtom(
            atom_id=atom_id, element=symbol, stereochemistry="R" if index == 0 else None
        )
        for index, (atom_id, symbol) in enumerate(zip(ids, symbols))
    )
    bonds = tuple(
        ChemicalBond(
            ids[int(i)],
            ids[int(j)],
            order=2.0 if {int(i), int(j)} == {0, 1} else 1.0,
            kind=BondKind.COVALENT,
            stereochemistry="Z" if {int(i), int(j)} == {0, 1} else None,
        )
        for i, j in molecule.get_graph().edges()
    )
    embedding = Embedding(
        coordinates_A=tuple(
            (atom_id, tuple(map(float, point)))
            for atom_id, point in zip(ids, molecule.positions)
        ),
        cell_A=tuple(tuple(map(float, row)) for row in crystal.lattice),
    )
    entity = FiniteChemicalEntity(
        "synthetic",
        chemical_atoms,
        bonds,
        embedding=embedding,
        status=InferenceStatus.INFERRED,
    )
    molecule.chemical_entity = entity
    crystal._set_chemistry(CrystalChemistry((entity,), ids, InferenceStatus.INFERRED))
    return crystal, entity


def test_crystal_frame_rebuilds_embedding_without_losing_typed_graph():
    crystal, original = typed_crystal()
    ring = build_ring_model(crystal, RingPolicy(range(6)))
    model = ring.model
    start = model.reference_state()
    values = start.as_array()
    root = model.layout.slice_for(f"root:{ring.body_id}")
    values[root.start + 4] += 0.05
    path = interpolate_kinematic(
        model, start, model.state_from_array(values), n_images=2
    )
    frame = crystal_frames_from_path(path)[-1]
    entity = frame.molecules[0].chemical_entity
    assert entity is not original
    assert entity.atoms == original.atoms and entity.bonds == original.bonds
    assert np.allclose(
        entity.embedding.position(model.atom_ids[0]), frame.molecules[0].positions[0]
    )
    assert np.allclose(
        frame.chemistry.components[0].embedding.position(model.atom_ids[0]),
        frame.molecules[0].positions[0],
    )
    assert not np.allclose(
        original.embedding.position(model.atom_ids[0]), frame.molecules[0].positions[0]
    )
    assert frame.metadata["kinematic_stereochemistry_verified"] is False


def test_molecule_frame_rebuilds_its_typed_embedding():
    crystal, original = typed_crystal()
    molecule = crystal.molecules[0]
    ring = build_ring_model(molecule, RingPolicy(range(6)))
    start = ring.model.reference_state()
    values = start.as_array()
    root = ring.model.layout.slice_for(f"root:{ring.body_id}")
    values[root.start + 4] += 1.0
    path = interpolate_kinematic(
        ring.model, start, ring.model.state_from_array(values), n_images=2
    )
    frame = path_to_ase_images(path)[-1]
    assert frame.chemical_entity.bonds == original.bonds
    assert np.allclose(
        frame.chemical_entity.embedding.position(ring.model.atom_ids[0]),
        frame.positions[0],
    )
    assert frame.info["kinematic_stereochemistry_verified"] is False
