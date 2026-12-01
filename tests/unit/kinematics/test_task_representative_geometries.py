"""Known feasible geometric tasks independent of the kinematic solver."""

import numpy as np
import pytest
from ase import Atoms
from scipy.optimize import brentq

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.kinematics import (
    KinematicModel,
    apply_tangent,
    tangent_size,
    tangent_slices,
)
from molcrys_kit.kinematics.continuation import plan_kinematic_continuation
from molcrys_kit.kinematics.observables import DihedralAngle, GeometrySnapshot
from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
from molcrys_kit.kinematics.schedules import ObservableSchedule
from molcrys_kit.kinematics.solver import IKProblem, solve_kinematic_ik
from molcrys_kit.kinematics.tasks import ObservableTarget


def equilateral_ring(heights):
    """Construct an exact closed 1.5 A polygon for prescribed z coordinates."""
    z = np.asarray(heights, dtype=float)
    planar = np.sqrt(1.5**2 - np.diff(np.r_[z, z[0]]) ** 2)

    def closing_angle(radius):
        return np.sum(2 * np.arcsin(planar / (2 * radius))) - 2 * np.pi

    radius = brentq(closing_angle, max(planar) / 2 * (1 + 1e-12), 10.0)
    increments = 2 * np.arcsin(planar / (2 * radius))
    angles = np.r_[0.0, np.cumsum(increments)[:-1]]
    return np.column_stack((radius * np.cos(angles), radius * np.sin(angles), z))


def known_ring_case(name):
    if name == "five_envelope_twist":
        n = 5
        angle = 2 * np.pi * np.arange(n) / n
        return equilateral_ring(0.16 * np.cos(2 * angle)), equilateral_ring(
            0.16 * np.cos(2 * angle + np.pi / 10)
        )
    if name in {"six_chair_boat", "six_chair_twist_boat"}:
        n = 6
        angle = 2 * np.pi * np.arange(n) / n
        phase = 0.0 if name == "six_chair_boat" else np.pi / 6
        return equilateral_ring(0.2 * np.cos(3 * angle)), equilateral_ring(
            0.17 * np.cos(2 * angle + phase)
        )
    if name == "seven_coupled_modes":
        n = 7
        angle = 2 * np.pi * np.arange(n) / n
        return equilateral_ring(
            0.12 * np.cos(2 * angle) + 0.08 * np.sin(3 * angle)
        ), equilateral_ring(0.07 * np.sin(2 * angle) + 0.13 * np.cos(3 * angle))
    raise AssertionError(name)


@pytest.mark.parametrize(
    "name",
    [
        "five_envelope_twist",
        "six_chair_boat",
        "six_chair_twist_boat",
        "seven_coupled_modes",
    ],
)
def test_known_feasible_ring_modes_preserve_all_bonds_and_root_gauge(name):
    initial, target = known_ring_case(name)
    n = len(initial)
    np.testing.assert_allclose(
        np.linalg.norm(np.roll(target, -1, axis=0) - target, axis=1), 1.5, atol=1e-10
    )
    ring = build_ring_model(Atoms("C" * n, positions=initial), RingPolicy(range(n)))
    desired = ring.observable.value(GeometrySnapshot(ring.model.atom_ids, target))
    if n == 7:
        assert np.linalg.norm(desired[:2]) > 0.05
        assert np.linalg.norm(desired[2:]) > 0.05
    task = ObservableTarget(ring.observable, desired, tolerance=1e-6)
    result = solve_kinematic_ik(
        IKProblem(
            ring.model,
            ring.model.reference_state(),
            tasks=(task,),
            active_dofs=ring.active_dofs(),
            max_iterations=400,
        )
    )
    assert result.accepted, result.message
    positions = ring.model.forward(result.state)
    np.testing.assert_allclose(
        np.linalg.norm(np.roll(positions, -1, axis=0) - positions, axis=1),
        1.5,
        atol=1e-6,
    )
    np.testing.assert_allclose(positions.mean(axis=0), initial.mean(axis=0), atol=1e-10)
    np.testing.assert_allclose(
        ring.observable.value(GeometrySnapshot(ring.model.atom_ids, positions)),
        desired,
        atol=1e-6,
    )


def test_five_membered_pseudorotation_rechecks_every_feasible_waypoint():
    n = 5
    angle = 2 * np.pi * np.arange(n) / n
    shapes = [
        equilateral_ring(0.12 * np.cos(2 * angle + phase))
        for phase in np.linspace(0.0, 2 * np.pi, 5)
    ]
    ring = build_ring_model(Atoms("C5", positions=shapes[0]), RingPolicy(range(n)))
    targets = [
        ring.observable.value(GeometrySnapshot(ring.model.atom_ids, shape))
        for shape in shapes
    ]
    task = ObservableTarget(ring.observable, targets[0], tolerance=1e-6)
    problem = IKProblem(
        ring.model,
        ring.model.reference_state(),
        tasks=(task,),
        active_dofs=ring.active_dofs(),
        max_iterations=400,
    )
    schedule = ObservableSchedule(
        ring.observable, targets[0], targets[-1], waypoints=targets[1:-1]
    )
    result = plan_kinematic_continuation(problem, schedule, n_images=5)
    assert result.accepted, result.message
    assert validate_kinematic_path(result.path).accepted
    for state, target in zip(result.path.states, targets):
        positions = ring.model.forward(state)
        np.testing.assert_allclose(
            np.linalg.norm(np.roll(positions, -1, axis=0) - positions, axis=1),
            1.5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            ring.observable.value(GeometrySnapshot(ring.model.atom_ids, positions)),
            target,
            atol=1e-6,
        )


def test_nonring_dihedral_uses_same_solver_and_preserves_rigid_bodies():
    positions = np.array([[0, 0, 0], [1.22, 0.86, 0], [2.44, 0, 0], [3.66, 0.86, 0]])
    model = KinematicModel.from_structure(Atoms("C4", positions=positions))
    reference = model.reference_state()
    joint = tangent_slices(model)[f"joint:{model.joints[0].joint_id}"].start
    step = np.zeros(tangent_size(model))
    step[joint] = 0.55
    target = apply_tangent(model, reference, step)
    angle = DihedralAngle(*model.atom_ids)
    expected = angle.value(GeometrySnapshot.from_state(model, target))
    result = solve_kinematic_ik(
        IKProblem(
            model,
            reference,
            tasks=(ObservableTarget(angle, expected),),
            active_dofs=(joint,),
        )
    )
    assert result.accepted, result.message
    actual = model.forward(result.state)
    np.testing.assert_allclose(actual, model.forward(target), atol=1e-6)
    for body in model.bodies:
        indices = list(body.global_indices)
        before = positions[indices, None] - positions[None, indices]
        after = actual[indices, None] - actual[None, indices]
        np.testing.assert_allclose(
            np.linalg.norm(after, axis=-1), np.linalg.norm(before, axis=-1), atol=1e-10
        )
