"""Trajectory optimization must never discard scheduled ring-bond targets."""

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.kinematics.composite_observable import CompositeObservable
from molcrys_kit.kinematics.constraints import constraint_residuals
from molcrys_kit.kinematics.continuation import plan_kinematic_continuation
from molcrys_kit.kinematics.errors import KinematicError
from molcrys_kit.kinematics.observables import AtomDistance, GeometrySnapshot
from molcrys_kit.kinematics.optimize import (
    SolverStatus,
    TrajectoryObjective,
    optimize_kinematic_states,
)
from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
from molcrys_kit.kinematics.schedules import CompositeSchedule, ObservableSchedule
from molcrys_kit.kinematics.solver import IKProblem
from molcrys_kit.kinematics.tasks import ObservableTarget
from molcrys_kit.operations.kinematic_path import (
    interpolate_kinematic,
    optimize_kinematic_path,
)


def _chair():
    theta = np.arange(6) * (2 * np.pi / 6)
    radius = 1.5 / (2 * np.sin(np.pi / 6))
    return np.column_stack(
        [radius * np.cos(theta), radius * np.sin(theta), 0.2 * np.cos(3 * theta)]
    )


@pytest.fixture(scope="module")
def scheduled_path():
    start = _chair()
    middle = start * [1.04, 1.04, 1.0]
    initial_bonds = np.linalg.norm(np.roll(start, -1, axis=0) - start, axis=1)
    middle_bonds = np.linalg.norm(np.roll(middle, -1, axis=0) - middle, axis=1)
    ring = build_ring_model(
        Atoms("C6", positions=start),
        RingPolicy(
            range(6),
            bond_policy="scheduled",
            bond_bounds_A=[(1.35, 1.75)] * 6,
            angle_policy="free",
        ),
    )
    cp_initial = ring.observable.value(GeometrySnapshot(ring.model.atom_ids, start))
    cp_middle = ring.observable.value(GeometrySnapshot(ring.model.atom_ids, middle))
    distances = tuple(
        AtomDistance(ring.atom_ids[i], ring.atom_ids[(i + 1) % 6]) for i in range(6)
    )
    observable = CompositeObservable((ring.observable, *distances))
    schedule = CompositeSchedule(
        observable,
        (
            ObservableSchedule(
                ring.observable, cp_initial, cp_initial, waypoints=(cp_middle,)
            ),
            *(
                ObservableSchedule(distance, [a], [a], waypoints=([b],))
                for distance, a, b in zip(distances, initial_bonds, middle_bonds)
            ),
        ),
    )
    task = ObservableTarget(observable, schedule.value(0), mode="hard", tolerance=1e-6)
    problem = IKProblem(
        ring.model,
        ring.model.reference_state(),
        tasks=(task,),
        active_dofs=ring.active_dofs(),
        max_iterations=400,
    )
    result = plan_kinematic_continuation(problem, schedule, n_images=3)
    assert result.accepted, result.message
    assert result.path is not None
    assert validate_kinematic_path(result.path).accepted
    return ring, result.path, observable, schedule


@pytest.mark.parametrize("supply_invariants", [False, True])
def test_direct_optimizer_refuses_even_a_valid_scheduled_continuation(
    scheduled_path, supply_invariants
):
    ring, path, observable, schedule = scheduled_path
    target = schedule.value(0.5)
    actual = observable.value(GeometrySnapshot.from_state(ring.model, path.states[1]))
    assert np.max(np.abs(actual - target)) < 1e-6
    # A nontrivial waypoint satisfies the broad ring bounds but requires bond
    # lengths about 0.058 A longer than the two endpoint frames. Before this
    # guard the trajectory solver returned CONVERGED after smoothing those
    # lengths back to the endpoint value, violating every scheduled target.
    assert np.min(np.abs(target[-6:] - schedule.value(0)[-6:])) > 0.05
    assert all(
        not entry.violated()
        for state in path.states
        for entry in constraint_residuals(ring.model, state, ring.model.invariants)
    )
    supplied = ring.model.invariants if supply_invariants else ()
    result = optimize_kinematic_states(
        ring.model,
        path.states,
        lambdas=path.lambdas,
        constraints=supplied,
        objective=TrajectoryObjective(w_contact=0),
    )
    assert result.status is SolverStatus.UNSUPPORTED
    assert not result.converged
    assert result.contact_report["reason_code"] == "scheduled_bond_targets_unsupported"
    assert "per-frame hard targets" in result.message
    assert result.iterations == 0
    assert all(
        np.array_equal(a.values, b.values) for a, b in zip(result.states, path.states)
    )


def test_upper_optimizer_refuses_both_continuation_and_plain_scheduled_paths(
    scheduled_path,
):
    ring, path, _observable, _schedule = scheduled_path
    with pytest.raises(KinematicError, match="target schedule"):
        optimize_kinematic_path(path)
    plain = interpolate_kinematic(
        ring.model, path.states[0], path.states[-1], n_images=3
    )
    with pytest.raises(KinematicError, match="target schedule"):
        optimize_kinematic_path(plain)


@pytest.mark.parametrize("policy", ["fixed", "bounded"])
def test_non_scheduled_ring_optimization_is_unchanged(policy):
    bounds = {} if policy == "fixed" else {"bond_bounds_A": [(1.35, 1.75)] * 6}
    ring = build_ring_model(
        Atoms("C6", positions=_chair()),
        RingPolicy(range(6), bond_policy=policy, angle_policy="free", **bounds),
    )
    state = ring.model.reference_state()
    objective = TrajectoryObjective(w_contact=0)
    direct = optimize_kinematic_states(
        ring.model, (state, state, state), objective=objective
    )
    assert direct.status is SolverStatus.CONVERGED, direct.message
    path = interpolate_kinematic(ring.model, state, state, n_images=3)
    wrapped = optimize_kinematic_path(path, objective=objective)
    assert wrapped.solver.status is SolverStatus.CONVERGED, wrapped.solver.message
