"""Analytic trajectory-objective gradient against independent finite differences.

The objective is the existing geometric length, smoothness, deformation and
contact total. These checks do not treat it as an energy, a nudged elastic
band or a transition state.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.constants.config import (
    KINEMATICS_DERIVATIVE_REL_TOL,
    KINEMATICS_POSITION_TOL_A,
)
from molcrys_kit.kinematics import (
    CellPolicy,
    FlexibilityPolicy,
    KinematicError,
    KinematicModel,
    KinematicState,
    apply_tangent,
    current_lattice,
    evaluate_positions,
    tangent_size,
    tangent_slices,
)
from molcrys_kit.kinematics.optimize import (
    SolverBudget,
    TrajectoryObjective,
    _build_screen,
    _metric_scale,
    _pair_distance,
    _path_frames,
    _path_terms,
    _weighting,
    objective_breakdown,
    optimize_kinematic_states,
)
from molcrys_kit.kinematics.trajectory_gradient import (
    _retraction_offset_gradient,
    finite_difference_gradient,
    trajectory_objective_gradient,
)
from molcrys_kit.structures.crystal import MolecularCrystal

# Central differences of a smooth quadratic chart are accurate well inside
# this mixed tolerance. Rotation blocks use the same rtol; atol absorbs a
# component whose absolute scale is set by the reference metric.
_ATOL = 1e-5
_STEP = 1e-6


def _zigzag(n_atoms: int = 4) -> np.ndarray:
    positions = np.zeros((n_atoms, 3), dtype=float)
    length = 1.5
    bend = np.radians(35.0)
    for index in range(1, n_atoms):
        angle = bend if index % 2 else -bend
        positions[index] = positions[index - 1] + length * np.array(
            [np.cos(angle), np.sin(angle), 0.0]
        )
    return positions


def _mode_model() -> KinematicModel:
    return KinematicModel.from_structure(
        Atoms("C4", positions=_zigzag()),
        flexibility=FlexibilityPolicy(
            mode="free", free_basis={"m0:a3": np.array([0.0, 0.0, 0.05])}
        ),
    )


def _chain_model() -> KinematicModel:
    return KinematicModel.from_structure(Atoms("C4", positions=_zigzag()))


def _compare(analytic: np.ndarray, numeric: np.ndarray, *, label: str) -> float:
    delta = np.abs(analytic - numeric)
    worst = float(np.max(delta)) if delta.size else 0.0
    denom = np.maximum(1.0, np.maximum(np.abs(analytic), np.abs(numeric)))
    scaled = float(np.max(delta / denom)) if delta.size else 0.0
    np.testing.assert_allclose(
        analytic,
        numeric,
        rtol=KINEMATICS_DERIVATIVE_REL_TOL,
        atol=_ATOL,
        err_msg=(
            f"{label}: worst abs error {worst:.6e}, worst scaled error {scaled:.6e}"
        ),
    )
    return worst


def _fixed_scale(model, states, objective):
    weighting = _weighting(model, objective)
    # The optimizer freezes the diagonal at the input start state.
    return weighting, _metric_scale(model, states[0], weighting)


def _gradient_pair(model, states, objective, *, lambdas, screen, free_indices, step):
    weighting, reference_scale = _fixed_scale(model, states, objective)
    kwargs = dict(
        lambdas=lambdas,
        weighting=weighting,
        reference_scale=reference_scale,
        screen=screen,
        free_indices=free_indices,
    )
    analytic = trajectory_objective_gradient(model, states, objective, **kwargs)
    numeric = finite_difference_gradient(model, states, objective, step=step, **kwargs)
    return analytic, numeric


def test_chart_gradient_matches_central_differences_with_mode_and_rotation():
    """Length, smoothness and deformation, including a nontrivial rotation log."""
    model = _mode_model()
    size = tangent_size(model)
    slices = tangent_slices(model)
    root = slices[f"root:{model.layout.roots[0].body_id}"]
    joint = slices[f"joint:{model.joints[0].joint_id}"]
    mode = slices[f"mode:{model.modes[0].mode_id}"]
    reference = model.reference_state()

    def posed(angle: float, shift, torsion: float, eta: float):
        step = np.zeros(size)
        step[root.start + 2] = angle
        step[root.start + 3 : root.start + 6] = shift
        step[joint] = torsion
        step[mode] = eta
        return apply_tangent(model, reference, step)

    states = (
        posed(0.0, (0.0, 0.0, 0.0), 0.0, 0.0),
        posed(0.22, (0.15, -0.08, 0.04), 0.35, 0.8),
        posed(-0.18, (0.28, 0.05, -0.06), 0.62, -0.35),
        posed(0.05, (0.40, 0.02, 0.01), 0.90, 0.15),
    )
    objective = TrajectoryObjective(
        w_length=1.1, w_smoothness=0.6, w_deformation=0.5, w_contact=0.0
    )
    lambdas = (0.0, 0.2, 0.55, 1.0)
    breakdown = objective_breakdown(model, states, objective, lambdas=lambdas)
    assert breakdown["deformation"] > 0.0
    assert breakdown["length"] > 0.0
    assert breakdown["smoothness"] > 0.0
    analytic, numeric = _gradient_pair(
        model,
        states,
        objective,
        lambdas=lambdas,
        screen=None,
        free_indices=(1, 2),
        step=_STEP,
    )
    assert analytic.shape == (2 * size,)
    _compare(analytic, numeric, label="chart gradient")
    # The relative rotation is far from both 0 and pi, so the rotation block
    # has to follow the left Jacobian rather than a pure translation pattern.
    assert abs(0.22 - (-0.18)) > 0.2


def test_frozen_contact_gradient_matches_central_differences():
    """One image inside the hinge and one pair outside it, on a fixed screen."""
    crystal = MolecularCrystal(
        np.diag([10.0, 10.0, 10.0]),
        [
            Atoms("C", positions=[[0.2, 5.0, 5.0]]),
            Atoms("C", positions=[[9.4, 5.0, 5.0]]),
            Atoms("C", positions=[[3.2, 5.0, 5.0]]),
        ],
        pbc=(True, True, True),
    )
    model = KinematicModel.from_structure(crystal)
    reference = model.reference_state()
    size = tangent_size(model)
    root = tangent_slices(model)[f"root:{model.layout.roots[0].body_id}"]
    step = np.zeros(size)
    step[root.start + 3] = 0.002
    states = (reference, apply_tangent(model, reference, step), reference)
    objective = TrajectoryObjective(
        w_length=0.3,
        w_smoothness=0.2,
        w_deformation=0.0,
        w_contact=2.0,
        contact_min_separation_A=1.6,
        contact_cutoff_A=4.0,
        contact_skin_A=0.5,
    )
    lambdas = (0.0, 0.3, 1.0)
    screen = _build_screen(model, objective, _path_frames(model, states))
    assert screen.pairs
    distances = [
        _pair_distance(
            pair,
            evaluate_positions(model, states[1]),
            screen.lattice,
        )
        for pair in screen.pairs
    ]
    assert any(distance < 1.6 for distance in distances)
    assert any(distance > 1.6 for distance in distances)
    assert any(any(pair.offset) for pair in screen.pairs)
    # Probes of 1e-6 fractional stay far from the hinge and from d = 0.
    assert min(abs(distance - 1.6) for distance in distances) > 0.5
    assert min(distances) > 0.5
    weighting, reference_scale = _fixed_scale(model, states, objective)
    assert np.allclose(
        reference_scale, _metric_scale(model, states[0], weighting), rtol=0.0, atol=0.0
    )
    analytic, numeric = _gradient_pair(
        model,
        states,
        objective,
        lambdas=lambdas,
        screen=screen,
        free_indices=(1,),
        step=_STEP,
    )
    _compare(analytic, numeric, label="frozen contact gradient")


def test_contact_gradient_includes_cell_strain_through_positions_and_lattice():
    """Variable-cell contact differentiates positions and the current lattice."""
    crystal = MolecularCrystal(
        np.diag([12.0, 12.0, 12.0]),
        [
            Atoms("C", positions=[[1.0, 2.0, 3.0]]),
            Atoms("C", positions=[[2.3, 2.0, 3.0]]),
        ],
        pbc=(True, True, True),
    )
    model = KinematicModel.from_structure(crystal, cell=CellPolicy(max_strain=0.2))
    assert model.layout.cell is not None
    reference = model.reference_state()
    size = tangent_size(model)
    step = np.zeros(size)
    step[tangent_slices(model)["cell"]] = (
        0.01,
        -0.004,
        0.006,
        0.002,
        -0.003,
        0.005,
    )
    states = (reference, apply_tangent(model, reference, step), reference)
    objective = TrajectoryObjective(
        w_length=0.2,
        w_smoothness=0.1,
        w_deformation=0.0,
        w_contact=1.5,
        contact_min_separation_A=1.6,
        contact_cutoff_A=4.0,
    )
    screen = _build_screen(model, objective, _path_frames(model, states))
    assert screen.variable_cell
    middle = evaluate_positions(model, states[1])
    distances = [
        _pair_distance(pair, middle, current_lattice(model, states[1]))
        for pair in screen.pairs
    ]
    assert distances
    assert min(distances) < 1.6
    assert min(distances) > 0.5
    analytic, numeric = _gradient_pair(
        model,
        states,
        objective,
        lambdas=(0.0, 0.4, 1.0),
        screen=screen,
        free_indices=(1,),
        step=_STEP,
    )
    cell = tangent_slices(model)["cell"]
    assert np.linalg.norm(analytic[cell]) > 1e-6
    _compare(analytic, numeric, label="cell-strain contact gradient")


def test_nonzero_image_offset_strain_gradient_matches_central_differences():
    """A frozen nonzero image makes ``m @ dL`` part of the contact gradient."""
    length = 12.0
    gap = 1.2
    crystal = MolecularCrystal(
        np.diag([length, length, length]),
        [
            Atoms("C", positions=[[0.2, 1.0, 0.0]]),
            Atoms("C", positions=[[0.2 - gap + length, 1.0, 0.0]]),
        ],
    )
    model = KinematicModel.from_structure(crystal, cell=CellPolicy(max_strain=0.2))
    reference = model.reference_state()
    states = (reference, reference, reference)
    objective = TrajectoryObjective(
        w_length=0.0,
        w_smoothness=0.0,
        w_deformation=0.0,
        w_contact=1.0,
        contact_min_separation_A=1.6,
        contact_cutoff_A=3.0,
        contact_skin_A=0.5,
    )
    screen = _build_screen(model, objective, _path_frames(model, states))
    assert screen.variable_cell
    assert any(any(pair.offset) for pair in screen.pairs)
    distances = [
        _pair_distance(
            pair,
            evaluate_positions(model, reference),
            current_lattice(model, reference),
        )
        for pair in screen.pairs
    ]
    assert min(distances) < 1.6
    assert min(abs(distance - 1.6) for distance in distances) > 0.2
    assert min(distances) > 0.5
    analytic, numeric = _gradient_pair(
        model,
        states,
        objective,
        lambdas=(0.0, 0.5, 1.0),
        screen=screen,
        free_indices=(1,),
        step=_STEP,
    )
    cell = tangent_slices(model)["cell"]
    assert np.linalg.norm(analytic[cell]) > 1e-4
    _compare(analytic, numeric, label="image-offset strain gradient")


def test_coincidence_floor_gradient_is_finite_and_matches_differences():
    """At and below the floor the scored distance is constant, so do not divide."""
    crystal = MolecularCrystal(
        np.diag([30.0, 30.0, 30.0]),
        [
            Atoms("C", positions=[[0.0, 0.0, 0.0]]),
            Atoms("C", positions=[[0.0, 0.0, 0.0]]),
            Atoms("C", positions=[[1.05, 0.0, 0.0]]),
        ],
        pbc=(False, False, False),
    )
    model = KinematicModel.from_structure(crystal)
    reference = model.reference_state()
    states = (reference, reference, reference)
    objective = TrajectoryObjective(
        w_length=0.0,
        w_smoothness=0.0,
        w_deformation=0.0,
        w_contact=1.0,
        contact_min_separation_A=1.6,
        contact_cutoff_A=4.0,
    )
    screen = _build_screen(model, objective, _path_frames(model, states))
    positions = evaluate_positions(model, reference)
    distances = [
        _pair_distance(pair, positions, screen.lattice) for pair in screen.pairs
    ]
    assert min(distances) <= KINEMATICS_POSITION_TOL_A
    assert any(distance > KINEMATICS_POSITION_TOL_A for distance in distances)
    analytic, numeric = _gradient_pair(
        model,
        states,
        objective,
        lambdas=None,
        screen=screen,
        free_indices=(1,),
        step=_STEP,
    )
    assert np.isfinite(analytic).all()
    _compare(analytic, numeric, label="exact coincidence")

    separated = reference.as_array().copy()
    root = model.layout.slice_for(f"root:{model.layout.roots[1].body_id}")
    separated[root.start + 4] = 0.25 * KINEMATICS_POSITION_TOL_A
    below = KinematicState(separated)
    below_states = (reference, below, reference)
    below_screen = _build_screen(model, objective, _path_frames(model, below_states))
    below_distance = min(
        _pair_distance(pair, evaluate_positions(model, below), below_screen.lattice)
        for pair in below_screen.pairs
    )
    assert below_distance < KINEMATICS_POSITION_TOL_A
    # The probe must remain inside the flat floor. 1e-6 would step out of it.
    margin = KINEMATICS_POSITION_TOL_A - below_distance
    step = 0.1 * margin
    analytic, numeric = _gradient_pair(
        model,
        below_states,
        objective,
        lambdas=None,
        screen=below_screen,
        free_indices=(1,),
        step=step,
    )
    _compare(analytic, numeric, label="below coincidence floor")


def test_near_pi_log_branch_is_not_differentiated():
    model = _chain_model()
    reference = model.reference_state()
    step = np.zeros(tangent_size(model))
    root = tangent_slices(model)[f"root:{model.layout.roots[0].body_id}"]
    step[root.start + 2] = np.pi - 5e-7
    turned = apply_tangent(model, reference, step)
    states = (reference, turned, reference)
    objective = TrajectoryObjective(w_contact=0.0)
    weighting, reference_scale = _fixed_scale(model, states, objective)
    with pytest.raises(KinematicError, match="not differentiated"):
        trajectory_objective_gradient(
            model,
            states,
            objective,
            lambdas=None,
            weighting=weighting,
            reference_scale=reference_scale,
            screen=None,
            free_indices=(1,),
        )


def test_stored_rotation_offset_uses_the_left_jacobian():
    """Solver variables are offsets on the input state, not on the retraction."""
    model = _chain_model()
    reference = model.reference_state()
    states = (reference, reference, reference)
    objective = TrajectoryObjective(
        w_length=1.0, w_smoothness=0.4, w_deformation=0.0, w_contact=0.0
    )
    lambdas = (0.0, 0.35, 1.0)
    weighting, reference_scale = _fixed_scale(model, states, objective)
    size = tangent_size(model)
    offset = np.zeros(size)
    root = tangent_slices(model)[f"root:{model.layout.roots[0].body_id}"]
    offset[root.start : root.start + 3] = (0.15, -0.22, 0.28)
    offset[root.start + 3 : root.start + 6] = (0.12, -0.04, 0.07)
    offset[tangent_slices(model)[f"joint:{model.joints[0].joint_id}"]] = 0.31
    moved = (
        reference,
        apply_tangent(model, reference, offset),
        reference,
    )
    tangent = trajectory_objective_gradient(
        model,
        moved,
        objective,
        lambdas=lambdas,
        weighting=weighting,
        reference_scale=reference_scale,
        screen=None,
        free_indices=(1,),
    )
    analytic = _retraction_offset_gradient(model, offset, tangent, (1,))

    def total(trial: np.ndarray) -> float:
        path = (
            reference,
            apply_tangent(model, reference, trial),
            reference,
        )
        terms, _notes, _scales, _diagnostics, _widths = _path_terms(
            model,
            path,
            objective,
            weighting,
            lambdas=lambdas,
            screen=None,
            reference_scale=reference_scale,
        )
        return float(terms["total"])

    numeric = np.zeros_like(analytic)
    for index in range(numeric.size):
        plus = offset.copy()
        minus = offset.copy()
        plus[index] += _STEP
        minus[index] -= _STEP
        numeric[index] = (total(plus) - total(minus)) / (2.0 * _STEP)
    _compare(analytic, numeric, label="stored rotation offset")


def test_optimizer_calls_the_analytic_gradient(monkeypatch):
    model = _chain_model()
    reference = model.reference_state()
    joint = tangent_slices(model)[f"joint:{model.joints[0].joint_id}"]
    step = np.zeros(tangent_size(model))
    step[joint] = 0.4
    states = (
        reference,
        apply_tangent(model, reference, step),
        apply_tangent(model, reference, step * 2.0),
    )
    calls = []
    original = trajectory_objective_gradient

    def wrapped(*args, **kwargs):
        calls.append(kwargs.get("free_indices"))
        return original(*args, **kwargs)

    monkeypatch.setattr(
        "molcrys_kit.kinematics.trajectory_gradient.trajectory_objective_gradient",
        wrapped,
    )
    result = optimize_kinematic_states(
        model,
        states,
        objective=TrajectoryObjective(w_contact=0.0),
        budget=SolverBudget(max_iterations=4, convergence_tol=1e-8),
    )
    assert calls
    assert result.status.value in {"converged", "budget_exhausted"}
