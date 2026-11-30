"""Full endpoint fits retain priority over ring default objectives and schedules."""

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import solver
from molcrys_kit.kinematics.constraints import constraint_residuals
from molcrys_kit.kinematics.inverse import (
    FitStatus,
    _scheduled_bond_contract,
    fit_state,
)
from molcrys_kit.kinematics.observables import AtomDistance, GeometrySnapshot
from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
from molcrys_kit.kinematics.solver import IKProblem, solve_kinematic_ik
from molcrys_kit.kinematics.tasks import ObservableTarget
from molcrys_kit.structures.crystal import MolecularCrystal


def synthetic_ring(n, *, bond_policy="scheduled", periodic=False):
    theta = np.arange(n) * 2 * np.pi / n
    radius = 1.5 / (2 * np.sin(np.pi / n))
    positions = np.column_stack(
        (radius * np.cos(theta), radius * np.sin(theta), 0.08 * np.cos(2 * theta))
    )
    atoms = Atoms(f"C{n}", positions=positions)
    structure = (
        MolecularCrystal(np.diag([12.0, 12.0, 12.0]), [atoms], pbc=(True, True, False))
        if periodic
        else atoms
    )
    policy = RingPolicy(
        range(n),
        bond_policy=bond_policy,
        bond_bounds_A=[(1.2, 1.9)] * n if bond_policy != "fixed" else None,
        angle_weight=100.0,
    )
    ring = build_ring_model(structure, policy)
    values = ring.model.reference_state().as_array()
    values[ring.model.layout.slice_for(f"mode:{ring.mode_id}")][0] = 0.05
    return ring, ring.model.forward(ring.model.state_from_array(values))


@pytest.mark.parametrize("size", [5, 6, 7])
def test_scheduled_full_endpoint_enforces_all_bonds_and_hard_positions(
    size, monkeypatch
):
    ring, target = synthetic_ring(size)
    model = ring.model
    calls = []
    original_solve = solver.solve_kinematic_ik

    def capture(problem):
        calls.append(problem)
        return original_solve(problem)

    monkeypatch.setattr(solver, "solve_kinematic_ik", capture)
    result = fit_state(model, Atoms(f"C{size}", positions=target), max_iterations=400)
    assert result.status is FitStatus.REPRESENTABLE, result.reason
    assert result.residuals.max_atom_A <= model.tolerances.fit_position_A
    assert result.diagnostics["scheduled_bond_target_count"] == size
    assert len(model.default_objectives) == size
    assert calls, (
        "default objectives must be consumed even for an already fitted endpoint"
    )
    for problem in calls:
        hard = [task for task in problem.tasks if task.mode == "hard"]
        distances = [task for task in hard if isinstance(task.observable, AtomDistance)]
        assert len(distances) == size
        assert any(task.name == "mapped_endpoint_positions" for task in hard)
    final = model.forward(result.state)
    measured = np.linalg.norm(np.roll(final, -1, axis=0) - final, axis=1)
    expected = np.linalg.norm(np.roll(target, -1, axis=0) - target, axis=1)
    assert np.max(np.abs(measured - expected)) <= model.tolerances.constraint_position_A
    scheduled = [
        report
        for report in result.constraint_reports
        if report.name.startswith("scheduled_target_bond_")
    ]
    assert len(scheduled) == size
    assert all(not report.violated() for report in scheduled)


@pytest.mark.parametrize("size", [5, 6, 7])
def test_scheduled_feasibility_stage_keeps_positions_hard_with_soft_defaults(
    size, monkeypatch
):
    import molcrys_kit.kinematics.inverse as inverse

    ring, target = synthetic_ring(size)
    # Force a deliberately incomplete hierarchical initial guess, so that
    # scheduled bonds and positions must be reached by the shared solver.
    monkeypatch.setattr(inverse, "_fit_modes", lambda _model, state, _target: state)
    result = fit_state(ring.model, (ring.model.atom_ids, target), max_iterations=400)
    assert result.status is FitStatus.POSITIONALLY_REPRESENTABLE, result.reason
    assert result.residuals.max_atom_A <= ring.model.tolerances.fit_position_A
    assert result.diagnostics["unified_ik_stages"][0] == "constraints"
    assert all(not report.violated() for report in result.constraint_reports)


@pytest.mark.parametrize("bond_policy", ["scheduled", "bounded"])
def test_default_soft_geometry_does_not_trade_away_exact_full_endpoint(bond_policy):
    ring, target = synthetic_ring(6, bond_policy=bond_policy)
    result = fit_state(ring.model, Atoms("C6", positions=target), max_iterations=400)
    assert result.status is FitStatus.REPRESENTABLE, result.reason
    assert result.residuals.max_atom_A <= ring.model.tolerances.fit_position_A
    assert all(not report.violated() for report in result.constraint_reports)


def test_fixed_ring_preserves_a_nontrivial_feasible_full_endpoint():
    ring, _ = synthetic_ring(6, bond_policy="fixed")
    model = ring.model
    initial = model.reference_state()
    cp = ring.observable.value(GeometrySnapshot.from_state(model, initial))
    task = ObservableTarget(ring.observable, cp + [0.03, -0.01, 0.02], tolerance=1e-6)
    source = solve_kinematic_ik(
        IKProblem(
            model,
            initial,
            tasks=(task,),
            active_dofs=ring.active_dofs(),
            max_iterations=400,
        )
    )
    assert source.accepted, source.message
    target = model.forward(source.state)
    result = fit_state(model, Atoms("C6", positions=target), max_iterations=400)
    assert result.status is FitStatus.REPRESENTABLE, result.reason
    assert result.residuals.max_atom_A <= model.tolerances.fit_position_A
    assert all(not report.violated() for report in result.constraint_reports)


def test_scheduled_target_outside_bond_bounds_is_never_accepted():
    ring, _ = synthetic_ring(6)
    target = np.asarray(ring.model.positions) * 1.4
    result = fit_state(ring.model, (ring.model.atom_ids, target), max_iterations=200)
    assert not result.accepted
    assert result.status in {
        FitStatus.UNSUPPORTED_TARGET,
        FitStatus.INFEASIBLE_CONSTRAINTS,
        FitStatus.RESIDUAL_EXCEEDS_TOLERANCE,
    }


def test_scheduled_bonds_are_independently_checked_without_refinement():
    ring, _ = synthetic_ring(6)
    model = ring.model
    target = model.forward(model.reference_state())
    result = fit_state(model, (model.atom_ids, target), refine=False)
    assert result.status is FitStatus.POSITIONALLY_REPRESENTABLE
    assert result.diagnostics["scheduled_bond_target_count"] == 6
    reports = [
        item
        for item in result.constraint_reports
        if item.name.startswith("scheduled_target_bond_")
    ]
    assert len(reports) == 6
    assert all(not item.violated() for item in reports)


def test_scheduled_periodic_target_bonds_are_invariant_to_atom_image_choices():
    ring, _ = synthetic_ring(6, periodic=True)
    model = ring.model
    state = model.reference_state()
    target = model.forward(state).copy()
    target[[0, 2, 5]] += model.lattice[0]
    tasks, checks = _scheduled_bond_contract(model, state, target, 1e-6)
    assert len(tasks) == len(checks) == 6
    assert all(
        not report.violated() for report in constraint_residuals(model, state, checks)
    )


def test_scheduled_winding_endpoint_is_refused_before_a_false_fit():
    ring, _ = synthetic_ring(5, periodic=True)
    target = np.zeros((5, 3))
    target[:, 0] = np.arange(5) * 12.0 / 5.0
    result = fit_state(ring.model, (ring.model.atom_ids, target))
    assert result.status is FitStatus.UNSUPPORTED_TARGET
    assert not result.accepted
    assert "winding" in result.reason
