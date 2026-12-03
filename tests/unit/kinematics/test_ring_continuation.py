"""A full ring continuation uses generic geometry, tasks and invariants."""

import numpy as np
from ase import Atoms

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.kinematics.constraints import constraint_residuals
from molcrys_kit.kinematics.composite_observable import CompositeObservable
from molcrys_kit.kinematics.continuation import plan_kinematic_continuation
from molcrys_kit.kinematics.observables import AtomDistance, GeometrySnapshot
from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
from molcrys_kit.kinematics.ring_system import RingSystemPolicy, build_ring_system_model
from .test_ring_systems import fused_naphthalene
from molcrys_kit.kinematics.schedules import CompositeSchedule, ObservableSchedule
from molcrys_kit.kinematics.solver import IKProblem
from molcrys_kit.kinematics.tasks import ObservableTarget
from molcrys_kit.operations.kinematic_bridge import path_to_ase_images
from molcrys_kit.operations.kinematic_path import resample_kinematic_path


def chair_problem():
    n = 6
    angles = np.arange(n) * 2.0 * np.pi / n
    radius = 1.5 / (2.0 * np.sin(np.pi / n))
    xyz = np.column_stack(
        [radius * np.cos(angles), radius * np.sin(angles), 0.2 * np.cos(3 * angles)]
    )
    ring = build_ring_model(Atoms("C6", positions=xyz), RingPolicy(range(n)))
    state = ring.model.reference_state()
    cp = ring.observable.value(GeometrySnapshot.from_state(ring.model, state))
    hard = ObservableTarget(ring.observable, cp, tolerance=1e-6, mode="hard")
    problem = IKProblem(
        ring.model,
        state,
        tasks=(hard,),
        active_dofs=ring.active_dofs(),
        max_iterations=400,
    )
    return ring, cp, problem


def test_chair_to_chair_observable_branches_preserve_every_ring_bond():
    ring, start, problem = chair_problem()
    branch_results = []
    for sign in (1.0, -1.0):
        middle = np.zeros_like(start)
        middle[0] = sign * np.linalg.norm(start)
        schedule = ObservableSchedule(
            ring.observable, start, -start, method="arc", waypoints=(middle,)
        )
        result = plan_kinematic_continuation(problem, schedule, n_images=5)
        assert result.accepted, result.message
        path = result.path
        assert path is not None and path.n_frames == 5
        assert path.provenance["endpoint_scope"] == "observable_targets"
        report = validate_kinematic_path(path)
        assert report.accepted, report.summary()
        assert report.provenance["endpoint_scope"] == "observable_targets"
        for state, progress in zip(path.states, path.lambdas):
            assert all(
                not entry.violated()
                for entry in constraint_residuals(
                    ring.model, state, ring.model.invariants
                )
            )
            observed = ring.observable.value(
                GeometrySnapshot.from_state(ring.model, state)
            )
            assert np.max(np.abs(observed - schedule.value(progress))) <= 1e-6
        branch_results.append(path)
    assert (
        ring.observable.value(
            GeometrySnapshot.from_state(ring.model, branch_results[0].states[2])
        )[0]
        > 0.0
    )
    assert (
        ring.observable.value(
            GeometrySnapshot.from_state(ring.model, branch_results[1].states[2])
        )[0]
        < 0.0
    )
    for frame in path_to_ase_images(branch_results[0]):
        assert frame.info["kinematic_endpoint_scope"] == "observable_targets"

    # The benchmark may request a new exact image count; added nodes are solved.
    sampled = resample_kinematic_path(
        branch_results[0], n_images=4, preserve_knots=False
    )
    assert sampled.n_frames == 4
    assert validate_kinematic_path(sampled).accepted
    for state in sampled.states:
        assert all(
            not entry.violated()
            for entry in constraint_residuals(ring.model, state, ring.model.invariants)
        )


def test_scheduled_bond_lengths_are_hard_targets_at_each_sample():
    n = 6
    theta = np.arange(n) * 2.0 * np.pi / n
    radius = 1.5 / (2.0 * np.sin(np.pi / n))
    start = np.column_stack(
        [radius * np.cos(theta), radius * np.sin(theta), 0.2 * np.cos(3 * theta)]
    )
    end = start * [1.02, 1.02, 1.0]
    start_bonds = np.linalg.norm(np.roll(start, -1, axis=0) - start, axis=1)
    end_bonds = np.linalg.norm(np.roll(end, -1, axis=0) - end, axis=1)
    bounds = tuple(
        (min(a, b) - 0.01, max(a, b) + 0.01) for a, b in zip(start_bonds, end_bonds)
    )
    ring = build_ring_model(
        Atoms("C6", positions=start),
        RingPolicy(range(n), bond_policy="scheduled", bond_bounds_A=bounds),
    )
    cp_start = ring.observable.value(GeometrySnapshot(ring.model.atom_ids, start))
    cp_end = ring.observable.value(GeometrySnapshot(ring.model.atom_ids, end))
    distances = tuple(
        AtomDistance(ring.atom_ids[i], ring.atom_ids[(i + 1) % n]) for i in range(n)
    )
    observable = CompositeObservable((ring.observable, *distances))
    schedule = CompositeSchedule(
        observable,
        (
            ObservableSchedule(ring.observable, cp_start, cp_end),
            *(
                ObservableSchedule(distance, [a], [b])
                for distance, a, b in zip(distances, start_bonds, end_bonds)
            ),
        ),
    )
    task = ObservableTarget(
        observable, schedule.value(0.0), mode="hard", tolerance=1e-6
    )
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
    for state, progress in zip(result.path.states, result.path.lambdas):
        measured = observable.value(GeometrySnapshot.from_state(ring.model, state))
        assert np.max(np.abs(measured - schedule.value(progress))) <= 1e-6


def test_scheduled_fused_system_meets_every_unique_bond_target():
    """A fused 6+6 bond schedule changes length and checks all eleven edges."""
    structure, rings = fused_naphthalene()
    probe = build_ring_system_model(
        structure,
        RingSystemPolicy((RingPolicy(rings[0]), RingPolicy(rings[1])), "fused"),
    )
    edges = tuple(tuple(pair) for pair in probe.model.provenance["ring_bond_edges"])
    assert len(edges) == 11
    positions = np.asarray(structure.positions, dtype=float)
    index = {
        atom_id: probe.model.view.index_of[atom_id] for atom_id in probe.model.atom_ids
    }
    start_lengths = np.array(
        [
            np.linalg.norm(positions[index[source]] - positions[index[target]])
            for source, target in edges
        ]
    )
    end_lengths = start_lengths * np.linspace(1.01, 1.03, len(edges))
    bounds = tuple(
        (float(min(start, end) - 0.02), float(max(start, end) + 0.02))
        for start, end in zip(start_lengths, end_lengths)
    )
    system = build_ring_system_model(
        structure,
        RingSystemPolicy(
            (
                RingPolicy(rings[0], bond_policy="scheduled", bond_bounds_A=bounds),
                RingPolicy(
                    rings[1],
                    bond_policy="scheduled",
                    bond_bounds_A=tuple((1.1, 1.9) for _ in range(6)),
                ),
            ),
            "fused",
        ),
    )
    distances = tuple(AtomDistance(source, target) for source, target in edges)
    observable = CompositeObservable(distances)
    schedule = CompositeSchedule(
        observable,
        tuple(
            ObservableSchedule(distance, [start], [end])
            for distance, start, end in zip(distances, start_lengths, end_lengths)
        ),
    )
    task = ObservableTarget(
        observable, schedule.value(0.0), mode="hard", tolerance=1e-5
    )
    problem = IKProblem(
        system.model,
        system.model.reference_state(),
        tasks=(task,),
        active_dofs=system.active_dofs(),
        max_iterations=80,
    )
    result = plan_kinematic_continuation(problem, schedule, n_images=3)
    assert result.accepted, result.message
    path = result.path
    assert path is not None
    assert validate_kinematic_path(path).accepted
    changed = False
    for state, progress in zip(path.states, path.lambdas):
        measured = observable.value(GeometrySnapshot.from_state(system.model, state))
        target = schedule.value(float(progress))
        assert np.max(np.abs(measured - target)) <= 1e-5
        if not np.allclose(measured, start_lengths, atol=1e-4):
            changed = True
    assert changed
