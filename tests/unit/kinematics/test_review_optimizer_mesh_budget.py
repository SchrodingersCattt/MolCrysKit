"""Review regressions for the mesh weights and the solver budget (P2-3/P2-7).

* A non-uniform mesh integrates squared velocity and acceleration without an
  artificial image-count multiplier.
* ``max_iterations`` is a budget of the whole call, not of one inner solve, so a
  pair-list rebuild can no longer multiply the declared ceiling; the wall-clock
  deadline is anchored at the start of the call.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import (
    KinematicError,
    KinematicModel,
    KinematicState,
    apply_tangent,
    tangent_slices,
    tangent_size,
)
from molcrys_kit.kinematics.optimize import (
    SolverBudget,
    SolverStatus,
    TrajectoryObjective,
    interval_increments,
    objective_breakdown,
    optimize_kinematic_states,
)
from molcrys_kit.structures.crystal import MolecularCrystal

# ── fixtures ─────────────────────────────────────────────────────────


def zigzag(n_atoms: int = 4, length: float = 1.5, bend_deg: float = 35.0) -> np.ndarray:
    positions = np.zeros((n_atoms, 3), dtype=float)
    for index in range(1, n_atoms):
        angle = np.radians(bend_deg if index % 2 else -bend_deg)
        positions[index] = positions[index - 1] + length * np.array(
            [np.cos(angle), np.sin(angle), 0.0]
        )
    return positions


def chain_model() -> KinematicModel:
    return KinematicModel.from_structure(Atoms("C4", positions=zigzag(4)))


def joint_key(model: KinematicModel) -> str:
    return f"joint:{model.joints[0].joint_id}"


def joint_block(model: KinematicModel) -> slice:
    return model.layout.slice_for(joint_key(model))


def torsion_path(model: KinematicModel, values: tuple[float, ...]):
    """Path whose only motion is the torsion joint."""
    reference = model.reference_state()
    index = tangent_slices(model)[joint_key(model)].start
    states = []
    for value in values:
        tangent = np.zeros(tangent_size(model))
        tangent[index] = value
        states.append(apply_tangent(model, reference, tangent))
    return tuple(states)


def rebuild_model() -> KinematicModel:
    """Two molecules 8 A apart in a non-periodic cell."""
    crystal = MolecularCrystal(
        np.diag([12.0, 12.0, 12.0]),
        [
            Atoms("C4", positions=zigzag(4)),
            Atoms("C4", positions=zigzag(4) + np.array([0.0, 0.0, 8.0])),
        ],
        pbc=(False, False, False),
    )
    return KinematicModel.from_structure(crystal)


def rebuild_states(model: KinematicModel):
    """Path whose interior frame sits 1.5 A away from the frozen endpoints."""
    reference = model.reference_state()
    values = reference.as_array()
    root = [body for body in model.bodies if body.is_root][1]
    block = model.layout.slice_for(f"root:{root.body_id}")
    values[block.start + 4] += 1.5
    return (reference, KinematicState(values), reference)


REBUILD_OBJECTIVE = TrajectoryObjective(w_contact=1.0, w_length=0.05, w_smoothness=1.0)


# ── P2-3: mesh weights ───────────────────────────────────────────────


def test_uniform_mesh_integrates_velocity_and_acceleration():
    model = chain_model()
    states = torsion_path(model, (0.0, 0.3, 0.9, 1.0))
    objective = TrajectoryObjective(w_length=0.7, w_smoothness=1.3)
    values = objective_breakdown(model, states, objective)
    increments = interval_increments(model, states, objective)
    widths = np.full(3, 1.0 / 3.0)
    rates = increments / widths[:, None]
    expected_length = 0.7 * float(np.sum(widths[:, None] * rates * rates))
    dual = 0.5 * (widths[:-1] + widths[1:])
    acceleration = (rates[1:] - rates[:-1]) / dual[:, None]
    quadrature = dual.copy()
    quadrature[0] += widths[0] / 2
    quadrature[-1] += widths[-1] / 2
    expected_smoothness = 1.3 * float(
        np.sum(quadrature[:, None] * acceleration * acceleration)
    )
    assert values["length"] == pytest.approx(expected_length, rel=1e-12)
    assert values["smoothness"] == pytest.approx(expected_smoothness, rel=1e-12)
    assert values["mesh_uniform"] == 1.0
    assert values["interval_width_count"] == 3.0
    assert values["interval_width_min"] == pytest.approx(
        values["interval_width_max"], rel=1e-12
    )
    assert values["interval_width_0"] == pytest.approx(1.0 / 3.0, rel=1e-12)


def test_narrow_interval_scales_its_own_terms_by_its_width():
    model = chain_model()
    states = torsion_path(model, (0.0, 0.4, 1.0))
    lambdas = (0.0, 0.05, 1.0)
    objective = TrajectoryObjective(w_length=1.0, w_smoothness=1.0)
    values = objective_breakdown(model, states, objective, lambdas=lambdas)
    increments = interval_increments(model, states, objective)
    widths = np.array([0.05, 0.95])
    rates = increments / widths[:, None]
    expected_length = float(np.sum(widths[:, None] * rates * rates))
    node_width = 0.5 * float(widths.sum())
    second = rates[1:] - rates[:-1]
    # One interior acceleration covers both endpoint half intervals as well.
    expected_smoothness = float(widths.sum()) * float(
        np.sum((second / node_width) ** 2)
    )
    assert values["length"] == pytest.approx(expected_length, rel=1e-12)
    assert values["smoothness"] == pytest.approx(expected_smoothness, rel=1e-12)
    assert values["interval_width_0"] == pytest.approx(0.05, rel=1e-15)
    assert values["interval_width_1"] == pytest.approx(0.95, rel=1e-15)
    assert values["interval_width_mean"] == pytest.approx(0.5, rel=1e-15)
    assert values["mesh_uniform"] == 0.0
    uniform = objective_breakdown(model, states, objective)
    assert values["length"] > uniform["length"]
    narrow_share = 0.05 * float(np.sum(rates[0] * rates[0]))
    uniform_share = float(np.sum(increments[0] * increments[0])) / 0.5
    assert narrow_share > uniform_share


def test_zero_width_interval_is_a_typed_error():
    model = chain_model()
    states = torsion_path(model, (0.0, 0.5, 1.0))
    with pytest.raises(KinematicError, match="zero-width"):
        objective_breakdown(model, states, lambdas=(0.0, 0.0, 1.0))
    with pytest.raises(KinematicError, match="strictly increasing"):
        optimize_kinematic_states(model, states, lambdas=(0.0, 0.0, 1.0))
    # The raw per-interval increments stay mesh-free and unchanged.
    assert interval_increments(model, states).shape == (2, tangent_size(model))


def test_solver_report_carries_the_mesh_note():
    model = chain_model()
    states = torsion_path(model, (0.0, 0.5, 1.0))
    result = optimize_kinematic_states(
        model, states, lambdas=(0.0, 0.2, 1.0), budget=SolverBudget(max_iterations=20)
    )
    report = result.contact_report
    assert report["interval_widths"] == (pytest.approx(0.2), pytest.approx(0.8))
    assert report["mesh_uniform"] is False
    assert "quadrature weights" in report["mesh_note"]
    assert np.array_equal(result.lambdas, np.array([0.0, 0.2, 1.0]))


# ── P2-7: accumulated budgets ────────────────────────────────────────


def test_iteration_budget_is_not_restarted_by_a_pair_list_rebuild():
    model = rebuild_model()
    states = rebuild_states(model)
    budget = SolverBudget(max_iterations=2, max_pair_list_rebuilds=8)
    result = optimize_kinematic_states(
        model, states, objective=REBUILD_OBJECTIVE, budget=budget
    )
    assert result.pair_list_rebuilds >= 1
    assert result.iterations <= budget.max_iterations
    assert result.status is SolverStatus.BUDGET_EXHAUSTED
    report = result.contact_report
    assert "iteration_budget" in report["termination_reasons"]
    assert report["iteration_budget"] == budget.max_iterations
    assert report["iterations_accumulated"] == result.iterations
    assert sum(report["inner_solve_iterations"]) == result.iterations
    assert report["inner_solve_count"] == len(report["inner_solve_iterations"])


def test_every_inner_solve_receives_the_remaining_budget(monkeypatch):
    model = rebuild_model()
    states = rebuild_states(model)
    budget = SolverBudget(max_iterations=5, max_pair_list_rebuilds=8)
    captured: list[int] = []
    root = [body for body in model.bodies if body.is_root][1]
    index = tangent_slices(model)[f"root:{root.body_id}"].start + 3

    def fake_minimize(fun, x0, **kwargs):
        captured.append(int(kwargs["options"]["maxiter"]))
        # Step toward the frozen endpoints by much more than the skin in the
        # inner solver's conditioned variables. Every call must restart.
        x = np.array(x0, dtype=float, copy=True)
        x[index] -= 100.0
        used = min(int(kwargs["options"]["maxiter"]), 2)
        return SimpleNamespace(
            x=x, fun=float(fun(x)), success=False, message="budget-limited", nit=used
        )

    monkeypatch.setattr("scipy.optimize.minimize", fake_minimize)
    result = optimize_kinematic_states(
        model, states, objective=REBUILD_OBJECTIVE, budget=budget
    )
    # Each attempted step is aborted before the old frozen energy is called;
    # without an optimizer callback it still consumes one iteration budget.
    assert captured == [5, 4, 3, 2, 1]
    report = result.contact_report
    assert report["inner_solve_iterations"] == (1, 1, 1, 1, 1)
    assert result.iterations == 5
    assert result.iterations <= budget.max_iterations
    assert "iteration_budget" in report["termination_reasons"]
    assert result.status is SolverStatus.BUDGET_EXHAUSTED


def test_wall_clock_deadline_is_anchored_at_the_start_of_the_call(monkeypatch):
    """The deadline is one value for the whole call and is never reset."""
    model = rebuild_model()
    states = rebuild_states(model)
    calls: list[float] = []

    def fake_clock() -> float:
        calls.append(1e-4 * len(calls))
        return calls[-1]

    monkeypatch.setattr("molcrys_kit.kinematics.optimize.time.monotonic", fake_clock)
    budget = SolverBudget(
        max_iterations=200, max_pair_list_rebuilds=8, max_wall_seconds=1e-3
    )
    result = optimize_kinematic_states(
        model, states, objective=REBUILD_OBJECTIVE, budget=budget
    )
    assert len(calls) > 1
    assert result.status is SolverStatus.BUDGET_EXHAUSTED
    report = result.contact_report
    assert report["wall_clock_hit"] is True
    assert report["deadline_anchor"] == "start_of_call"
    assert report["wall_clock_budget_seconds"] == pytest.approx(1e-3)
    assert result.iterations <= budget.max_iterations
    assert "max_wall_seconds" in result.message


def test_wall_clock_budget_expires_before_the_first_evaluation(monkeypatch):
    model = rebuild_model()
    states = rebuild_states(model)
    calls: list[float] = []

    def fake_clock() -> float:
        calls.append(0.0 if not calls else 1e-6)
        return calls[-1]

    monkeypatch.setattr("molcrys_kit.kinematics.optimize.time.monotonic", fake_clock)
    result = optimize_kinematic_states(
        model,
        states,
        objective=REBUILD_OBJECTIVE,
        budget=SolverBudget(max_wall_seconds=1e-9),
    )
    assert result.status is SolverStatus.BUDGET_EXHAUSTED
    assert result.contact_report["reason_code"] == "wall_clock"
    assert result.contact_report["wall_clock_hit"] is True
    assert result.iterations == 0
    assert np.array_equal(result.states[0].values, states[0].values)
    assert np.array_equal(result.states[-1].values, states[-1].values)
