"""Review regressions for declared chart bounds (P1-6).

``apply_tangent`` is a pure exponential retraction (it never clips), and the
solver used to call the inner optimiser without ``bounds``, so a model declaring
``eta in [0, 1]`` could come back with ``eta = 2``. These tests pin the fixed
contract: the box is derived per movable frame in the solver's own offset
variables, it is handed to the inner solver, and a returned violation is
retracted to the bound with the objective re-evaluated there - while
``apply_tangent`` keeps leaving the declared box alone.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import (
    KinematicModel,
    apply_tangent,
    tangent_slices,
    tangent_size,
)
from molcrys_kit.kinematics.optimize import (
    SolverBudget,
    SolverStatus,
    objective_breakdown,
    optimize_kinematic_states,
)

# The declared ``eta`` interval of a pair-derived shape mode.
ETA_BOUNDS = (0.0, 1.0)


def zigzag(n_atoms: int = 4, length: float = 1.5, bend_deg: float = 35.0) -> np.ndarray:
    """Planar zig-zag carbon chain with the supplied bond length."""
    positions = np.zeros((n_atoms, 3), dtype=float)
    for index in range(1, n_atoms):
        angle = np.radians(bend_deg if index % 2 else -bend_deg)
        positions[index] = positions[index - 1] + length * np.array(
            [np.cos(angle), np.sin(angle), 0.0]
        )
    return positions


def bounded_mode_model() -> KinematicModel:
    """Pair-derived model with one bounded shape mode (``eta in [0, 1]``)."""
    initial = Atoms("C4", positions=zigzag(4))
    final = initial.copy()
    positions = final.get_positions()
    positions[3] += np.array([0.0, 0.0, 0.02])
    final.set_positions(positions)
    model = KinematicModel.from_structure_pair(initial, final)
    slots = model.layout.local_modes
    assert len(slots) == 1
    assert slots[0].bounds == ETA_BOUNDS
    return model


def mode_key(model: KinematicModel) -> str:
    return f"mode:{model.layout.local_modes[0].mode_id}"


def mode_index(model: KinematicModel) -> int:
    """Flat tangent index of the mode coordinate."""
    return int(tangent_slices(model)[mode_key(model)].start)


def state_at_eta(model: KinematicModel, eta: float):
    step = np.zeros(tangent_size(model))
    step[mode_index(model)] = eta
    return apply_tangent(model, model.reference_state(), step)


def eta_of(model: KinematicModel, state) -> float:
    return float(state.values[model.layout.slice_for(mode_key(model))][0])


def make_path(model: KinematicModel, etas: tuple[float, ...]):
    return tuple(state_at_eta(model, eta) for eta in etas)


def capture_minimize(
    monkeypatch: pytest.MonkeyPatch,
    index: int,
    value: float,
) -> list[dict[str, Any]]:
    """Patch ``scipy.optimize.minimize`` to return one out-of-box point."""
    calls: list[dict[str, Any]] = []

    def fake_minimize(fun, x0, **kwargs):
        calls.append({"x0": np.array(x0, dtype=float, copy=True), **kwargs})
        x = np.array(x0, dtype=float, copy=True)
        x[index] = value
        return SimpleNamespace(
            x=x,
            fun=float(fun(x)),
            success=True,
            message="mocked inner solve",
            nit=0,
        )

    monkeypatch.setattr("scipy.optimize.minimize", fake_minimize)
    return calls


# ── apply_tangent stays a pure retraction ────────────────────────────


def test_apply_tangent_does_not_clip_a_declared_bound():
    """Documented behaviour: the retraction leaves the declared box alone."""
    model = bounded_mode_model()
    reference = model.reference_state()
    assert eta_of(model, reference) == 0.0
    outside = state_at_eta(model, 2.0)
    assert eta_of(model, outside) == pytest.approx(2.0, abs=1e-12)
    assert eta_of(model, outside) > ETA_BOUNDS[1]
    assert eta_of(model, reference) == 0.0


# ── the solver enforces the box ──────────────────────────────────────


def test_offset_box_is_relative_to_each_frame_initial_state(
    monkeypatch: pytest.MonkeyPatch,
):
    model = bounded_mode_model()
    states = make_path(model, (0.0, 0.25, 0.75, 0.0))
    calls = capture_minimize(monkeypatch, mode_index(model), 0.0)
    result = optimize_kinematic_states(model, states)
    assert len(calls) == 1
    bounds = np.asarray(calls[0]["bounds"], dtype=float)
    size = tangent_size(model)
    assert bounds.shape == (2 * size, 2)
    index = mode_index(model)
    assert bounds[index] == pytest.approx((ETA_BOUNDS[0] - 0.25, ETA_BOUNDS[1] - 0.25))
    assert bounds[size + index] == pytest.approx(
        (ETA_BOUNDS[0] - 0.75, ETA_BOUNDS[1] - 0.75)
    )
    moved = np.ones(bounds.shape[0], dtype=bool)
    moved[[index, size + index]] = False
    assert np.all(np.isneginf(bounds[moved, 0]))
    assert np.all(np.isposinf(bounds[moved, 1]))
    assert result.contact_report["bounds_declared_slots"] == (mode_key(model),)
    assert result.contact_report["bounds_clipped"] is False


def test_optimizer_retracts_a_returned_bound_violation(
    monkeypatch: pytest.MonkeyPatch,
):
    model = bounded_mode_model()
    states = make_path(model, (0.0, 0.5, 0.0))
    calls = capture_minimize(monkeypatch, mode_index(model), 5.0)
    result = optimize_kinematic_states(
        model, states, budget=SolverBudget(max_iterations=7)
    )
    assert len(calls) == 1
    assert calls[0]["options"]["maxiter"] == 7
    assert np.asarray(calls[0]["bounds"], dtype=float)[mode_index(model)] == (
        pytest.approx((-0.5, 0.5))
    )
    # eta = 0.5 + 5.0 was returned; the solver retracts it to the bound 1.0.
    assert eta_of(model, result.states[1]) == pytest.approx(ETA_BOUNDS[1], abs=1e-12)
    assert result.contact_report["bounds_clipped"] is True
    assert result.contact_report["bounds_clipped_variables"] == 1
    assert result.contact_report["bounds_max_violation"] == pytest.approx(4.5)
    assert result.contact_report["bounds_remaining_violations"] == 0
    assert "retracted to their bound" in result.message
    assert result.status is SolverStatus.CONVERGED
    # The objective was re-evaluated at the retracted point.
    assert result.final_value == pytest.approx(
        objective_breakdown(model, result.states)["total"], rel=1e-8
    )


def test_optimizer_reports_no_clipping_inside_the_declared_box():
    model = bounded_mode_model()
    states = make_path(model, (0.0, 0.5, 0.0))
    result = optimize_kinematic_states(model, states)
    assert result.contact_report["bounds_clipped"] is False
    assert result.contact_report["bounds_clip_events"] == 0
    assert result.contact_report["bounds_remaining_violations"] == 0
    for state in result.states:
        assert ETA_BOUNDS[0] <= eta_of(model, state) <= ETA_BOUNDS[1]


def test_optimizer_refuses_an_input_path_outside_the_declared_bounds():
    model = bounded_mode_model()
    bad = state_at_eta(model, 1.5)
    assert eta_of(model, bad) > ETA_BOUNDS[1]
    result = optimize_kinematic_states(model, (model.reference_state(), bad, bad))
    assert result.status is SolverStatus.UNSUPPORTED
    assert result.contact_report["reason_code"] == "input_violates_declared_bounds"
    assert "declared chart bound" in result.message
    # The caller's states are never silently moved onto the declared chart.
    assert np.array_equal(result.states[1].values, bad.values)
    assert np.array_equal(result.states[2].values, bad.values)
    assert np.isnan(result.initial_value)


@pytest.mark.parametrize("eta", [0.0, 1.0, 0.5])
def test_bounds_are_enforced_for_a_path_that_sits_on_the_bound(eta: float):
    model = bounded_mode_model()
    states = make_path(model, (0.0, eta, 0.0))
    result = optimize_kinematic_states(model, states)
    assert result.status is not SolverStatus.UNSUPPORTED
    assert result.contact_report["bounds_remaining_violations"] == 0
    assert ETA_BOUNDS[0] <= eta_of(model, result.states[1]) <= ETA_BOUNDS[1]


def test_optimizer_retracts_a_lower_bound_violation_and_keeps_the_box_open(
    monkeypatch: pytest.MonkeyPatch,
):
    """A state on the lower bound keeps its full upward offset interval."""
    model = bounded_mode_model()
    states = make_path(model, (0.0, 0.0, 0.0))
    calls = capture_minimize(monkeypatch, mode_index(model), -3.0)
    result = optimize_kinematic_states(model, states)
    assert np.asarray(calls[0]["bounds"], dtype=float)[mode_index(model)] == (
        pytest.approx((0.0, 1.0))
    )
    assert eta_of(model, result.states[1]) == pytest.approx(ETA_BOUNDS[0], abs=1e-12)
    assert result.contact_report["bounds_clipped"] is True
    assert result.contact_report["bounds_remaining_violations"] == 0
