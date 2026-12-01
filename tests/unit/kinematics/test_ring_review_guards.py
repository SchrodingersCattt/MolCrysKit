"""Adversarial tests of declared ring model and task contracts."""

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.chemistry.models import (
    BondKind,
    ChemicalAtom,
    ChemicalBond,
    FiniteChemicalEntity,
    InferenceStatus,
)
from molcrys_kit.kinematics import tangent_slices
from molcrys_kit.kinematics.errors import KinematicError, UnsupportedStructureError
from molcrys_kit.kinematics.observables import (
    AtomDistance,
    DihedralAngle,
    GeometrySnapshot,
)
from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
from molcrys_kit.kinematics.solver import IKProblem, IKStatus, solve_kinematic_ik
from molcrys_kit.kinematics.tasks import ObservableTarget
from molcrys_kit.operations.kinematic_path import (
    interpolate_kinematic,
    optimize_kinematic_path,
    resample_kinematic_path,
)
from molcrys_kit.structures.crystal import MolecularCrystal


def typed_ring(*, branch=False, atom_stereo=False, bond_stereo=False):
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
    atoms = tuple(
        ChemicalAtom(
            atom_id=atom_id,
            element=symbol,
            stereochemistry="R" if atom_stereo and index == 0 else None,
        )
        for index, (atom_id, symbol) in enumerate(zip(ids, symbols))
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
    molecule.chemical_entity = FiniteChemicalEntity(
        entity_id="synthetic", atoms=atoms, bonds=bonds, status=InferenceStatus.INFERRED
    )
    return crystal


def test_scheduled_ring_cannot_be_validated_or_solved_as_bounded_only():
    crystal = typed_ring()
    ring = build_ring_model(
        crystal,
        RingPolicy(
            range(6),
            bond_policy="scheduled",
            bond_bounds_A=[(1.2, 1.8)] * 6,
            angle_policy="free",
        ),
    )
    model = ring.model
    reference = model.reference_state()
    values = reference.as_array()
    values[model.layout.slice_for(f"mode:{ring.mode_id}")][0] = 0.05
    moved = model.state_from_array(values)
    path = interpolate_kinematic(model, reference, moved, n_images=2)
    report = validate_kinematic_path(path)
    assert not report.accepted
    assert not report.check("scheduled_targets").passed
    only_cp = ObservableTarget(
        ring.observable,
        ring.observable.value(GeometrySnapshot.from_state(model, reference)),
    )
    result = solve_kinematic_ik(
        IKProblem(model, reference, tasks=(only_cp,), active_dofs=ring.active_dofs())
    )
    assert result.status is IKStatus.UNSUPPORTED and not result.accepted
    with pytest.raises(KinematicError, match="per-bond schedule"):
        resample_kinematic_path(path, n_images=3)
    with pytest.raises(KinematicError, match="target schedule"):
        optimize_kinematic_path(path)


def test_typed_double_bond_cannot_be_rotated_by_an_active_joint():
    ring = build_ring_model(
        typed_ring(branch=True), RingPolicy(range(6), angle_policy="free")
    )
    model = ring.model
    joint = model.joints[0]
    assert tangent_slices(model)[
        f"joint:{joint.joint_id}"
    ].start not in ring.active_dofs(include_joints=True)
    reference = model.reference_state()
    values = reference.as_array()
    values[model.layout.slice_for(f"joint:{joint.joint_id}")] = np.pi
    path = interpolate_kinematic(
        model, reference, model.state_from_array(values), n_images=3
    )
    report = validate_kinematic_path(path)
    assert not report.accepted
    assert not report.check("constraint_satisfaction").passed


def test_typed_atom_stereochemistry_is_not_silently_discarded():
    crystal = typed_ring(branch=True, atom_stereo=True)
    ring = build_ring_model(crystal, RingPolicy(range(6)))
    marked = crystal.molecules[0].arrays["mck_atom_id"][0]
    assert str(marked) in ring.model.provenance["ring_stereo_centers"]
    assert any(item.name.startswith("stereo_") for item in ring.model.invariants)


def test_declared_bond_stereochemistry_is_an_independent_invariant():
    crystal = typed_ring(bond_stereo=True)
    ring = build_ring_model(crystal, RingPolicy(range(6), angle_policy="free"))
    model = ring.model
    assert any(item.name.startswith("bond_stereo_") for item in model.invariants)
    reference = model.reference_state()
    ids = ring.atom_ids
    observable = DihedralAngle(ids[5], ids[0], ids[1], ids[2])
    initial = observable.value(GeometrySnapshot.from_state(model, reference))
    target = (initial + 2 * np.pi) % (2 * np.pi) - np.pi
    without_stereo = replace(
        model,
        invariants=tuple(
            item
            for item in model.invariants
            if not item.name.startswith(("bond_stereo_", "ring_unsaturated_"))
        ),
    )
    task = ObservableTarget(observable, target, tolerance=1e-5)
    result = solve_kinematic_ik(
        IKProblem(
            without_stereo,
            reference,
            tasks=(task,),
            active_dofs=ring.active_dofs(),
            max_iterations=1000,
        )
    )
    assert result.accepted, result.message
    path = interpolate_kinematic(model, result.state, result.state, n_images=2)
    report = validate_kinematic_path(path)
    assert not report.accepted
    assert not report.check("constraint_satisfaction").passed


def test_severe_overlap_is_checked_even_for_graph_excluded_ring_pairs():
    ring = build_ring_model(typed_ring(), RingPolicy(range(6), angle_policy="free"))
    model = ring.model
    reference = model.reference_state()
    distance = AtomDistance(model.atom_ids[0], model.atom_ids[3])
    task = ObservableTarget(distance, [0.1], tolerance=1e-6)
    result = solve_kinematic_ik(
        IKProblem(
            model,
            reference,
            tasks=(task,),
            active_dofs=ring.active_dofs(),
            max_iterations=1000,
        )
    )
    assert result.accepted, result.message
    path = interpolate_kinematic(model, result.state, result.state, n_images=2)
    report = validate_kinematic_path(path)
    assert not report.accepted
    assert not report.check("severe_overlap").passed


def test_ring_policy_objectives_are_automatically_consumed():
    ring = build_ring_model(typed_ring(), RingPolicy(range(6), angle_weight=3.0))
    model = ring.model
    assert len(model.default_objectives) == 6
    assert all(task.weight == 3.0 for task in model.default_objectives)
    result = solve_kinematic_ik(
        IKProblem(model, model.reference_state(), active_dofs=ring.active_dofs())
    )
    assert result.accepted
    assert (
        len(
            [name for name in result.objective_values if name.startswith("ring_angle_")]
        )
        == 6
    )
    with pytest.raises(UnsupportedStructureError, match="reference_state"):
        build_ring_model(
            typed_ring(), RingPolicy(range(6)), reference_state=model.reference_state()
        )
