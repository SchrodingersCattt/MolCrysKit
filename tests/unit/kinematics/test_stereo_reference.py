"""Reference R/S assertions are checked only when CIP geometry resolves."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from ase.io import read

from molcrys_kit.chemistry.models import (
    BondKind,
    ChemicalAtom,
    ChemicalBond,
    Embedding,
    FiniteChemicalEntity,
)
from molcrys_kit.chemistry.stereo import assign_stereochemistry
from molcrys_kit.kinematics.errors import KinematicError
from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
from molcrys_kit.structures.molecule import CrystalMolecule

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _labeled_ring(label, *, symmetric=False, stale_embedding=False):
    path = (
        Path(__file__).resolve().parents[2]
        / "data/cif/synthetic_substituted_heterocycle.cif"
    )
    raw = read(path)
    if symmetric:
        raw.numbers[2] = 6
    molecule = CrystalMolecule(raw, check_pbc=False)
    ids = tuple(f"m0:a{i}" for i in range(len(molecule)))
    atoms = tuple(
        ChemicalAtom(atom_id, element, stereochemistry=label if i == 0 else None)
        for i, (atom_id, element) in enumerate(
            zip(ids, molecule.get_chemical_symbols())
        )
    )
    bonds = tuple(
        ChemicalBond(
            ids[int(i)],
            ids[int(j)],
            order=2.0 if not symmetric and {i, j} == {3, 4} else 1.0,
            kind=BondKind.COVALENT,
        )
        for i, j in molecule.get_graph().edges()
    )
    points = molecule.positions.copy()
    if stale_embedding:
        points[:, 2] = -points[:, 2]
    embedding = Embedding(
        coordinates_A=tuple(
            (atom_id, tuple(float(value) for value in point))
            for atom_id, point in zip(ids, points)
        ),
        cell_A=tuple(
            tuple(float(value) for value in row) for row in molecule.cell.array
        ),
    )
    molecule.chemical_entity = FiniteChemicalEntity(
        "synthetic", atoms, bonds, embedding
    )
    return molecule


def test_reference_rejects_definite_rs_conflict():
    molecule = _labeled_ring("R")
    assigned = assign_stereochemistry(molecule.chemical_entity).for_atom("m0:a0")
    assert assigned.descriptor == "S"
    with pytest.raises(
        KinematicError, match="declares R but reference geometry assigns S"
    ):
        build_ring_model(molecule, RingPolicy(range(6), angle_policy="free"))


def test_reference_accepts_matching_rs_and_uses_current_not_stale_embedding():
    molecule = _labeled_ring("S", stale_embedding=True)
    stale = assign_stereochemistry(molecule.chemical_entity).for_atom("m0:a0")
    assert stale.descriptor == "R"
    ring = build_ring_model(molecule, RingPolicy(range(6), angle_policy="free"))
    check = ring.model.provenance["reference_atom_cip_checks"]["m0:a0"]
    assert check["declared"] == check["observed"] == "S"
    assert check["status"] == "matched"
    assert ring.model.provenance["stereochemistry_verified"] is False


def test_reference_records_cip_ties_as_indeterminate():
    molecule = _labeled_ring("R", symmetric=True)
    assert (
        assign_stereochemistry(molecule.chemical_entity).for_atom("m0:a0").descriptor
        is None
    )
    ring = build_ring_model(molecule, RingPolicy(range(6), angle_policy="free"))
    check = ring.model.provenance["reference_atom_cip_checks"]["m0:a0"]
    assert check["status"] == "indeterminate"
    assert check["observed"] is None
    assert ring.model.provenance["stereochemistry_verified"] is False


def test_reference_never_calls_a_mismatched_typed_graph_verified():
    molecule = _labeled_ring("R")
    entity = molecule.chemical_entity
    extra_bond = ChemicalBond("m0:a1", "m0:a4", order=1.0, kind=BondKind.COVALENT)
    molecule.chemical_entity = replace(entity, bonds=entity.bonds + (extra_bond,))
    ring = build_ring_model(molecule, RingPolicy(range(6), angle_policy="free"))
    check = ring.model.provenance["reference_atom_cip_checks"]["m0:a0"]
    assert check["status"] == "indeterminate"
    assert "graphs differ" in check["reason"]


def test_reference_refuses_contradictory_rs_declarations():
    molecule = _labeled_ring("S")
    molecule.set_array("cip_code", np.array(["R"] + [""] * (len(molecule) - 1)))
    with pytest.raises(KinematicError, match="conflicting R/S declarations"):
        build_ring_model(molecule, RingPolicy(range(6), angle_policy="free"))


def test_reference_with_only_array_label_is_indeterminate():
    molecule = _labeled_ring("S")
    molecule.chemical_entity = None
    molecule.set_array("stereochemistry", np.array([""] * len(molecule)))
    molecule.set_array("cip_code", np.array(["S"] + [""] * (len(molecule) - 1)))
    ring = build_ring_model(molecule, RingPolicy(range(6), angle_policy="free"))
    check = ring.model.provenance["reference_atom_cip_checks"]["m0:a0"]
    assert check["status"] == "indeterminate"
    assert check["observed"] is None
    assert any(item.name.startswith("stereo_m0:a0") for item in ring.model.invariants)
