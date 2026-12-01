"""Adversarial-review regressions: constrained endpoint fitting (P2-1).

``fit_state(constraints=...)`` used to fit first and only verify afterwards, so
a target that *is* reachable under the declared constraints could be reported
``INFEASIBLE_CONSTRAINTS``. The projection stage is pinned here:

* a reachable constraint the unconstrained fit violates is satisfied by the
  bounded projection, and the price is paid in the *reported* positional
  residual;
* an unreachable constraint stays ``INFEASIBLE_CONSTRAINTS`` with the attempted
  iteration count, and the reason says the projection ran;
* an inequality constraint is projected with the active set (violated rows only,
  mapped to equality form);
* a ring-closure fixture is either closed within the declared tolerances or
  reported infeasible, and an independent re-evaluation confirms whichever is
  reported;
* ``constraints=()`` changes nothing.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import (
    DistanceConstraint,
    FitStatus,
    FixedAtomsConstraint,
    KinematicModel,
    constraint_residuals,
    evaluate_positions,
    fit_state,
    joint_world_frame,
)
from molcrys_kit.kinematics.decomposition import (
    DecompositionPolicy,
    build_decomposition,
    structure_view,
)
from molcrys_kit.kinematics import apply_tangent, tangent_size
from molcrys_kit.utils.geometry import get_rotation_matrix


def zigzag(n_atoms: int = 4, length: float = 1.5, bend_deg: float = 35.0) -> np.ndarray:
    positions = np.zeros((n_atoms, 3), dtype=float)
    for index in range(1, n_atoms):
        angle = np.radians(bend_deg if index % 2 else -bend_deg)
        positions[index] = positions[index - 1] + length * np.array(
            [np.cos(angle), np.sin(angle), 0.0]
        )
    return positions


def ring_positions(n_atoms: int = 6, length: float = 1.5) -> np.ndarray:
    radius = length / (2.0 * np.sin(np.pi / n_atoms))
    angles = np.linspace(0.0, 2.0 * np.pi, n_atoms, endpoint=False)
    return np.column_stack(
        [radius * np.cos(angles), radius * np.sin(angles), np.zeros(n_atoms)]
    )


def hinge_model() -> KinematicModel:
    return KinematicModel.from_structure(Atoms("C4", positions=zigzag(4)))


def rigid_model() -> KinematicModel:
    return KinematicModel.from_structure(
        Atoms("C4", positions=zigzag(4)),
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )


def open_ring_model() -> KinematicModel:
    view = structure_view(Atoms("C6", positions=ring_positions(6)))
    result = build_decomposition(
        view,
        policy=DecompositionPolicy(
            rotatable_policy="all_bridges",
            keep_rings_rigid=False,
            force_joints=((view.atom_ids[0], view.atom_ids[1]),),
        ),
    )
    return KinematicModel.from_decomposition(view, result)


def hinge_target(angle: float) -> tuple[KinematicModel, np.ndarray]:
    """Reference chain with the child subtree rotated by a known torsion."""
    model = hinge_model()
    frame = joint_world_frame(model, model.reference_state(), model.joints[0].joint_id)
    rotation = get_rotation_matrix(frame.axis_world, angle)
    positions = np.array(model.positions, dtype=float, copy=True)
    child = list(model.bodies[1].global_indices)
    positions[child] = (positions[child] - frame.pivot_world) @ rotation.T + (
        frame.pivot_world
    )
    return model, positions


def ring_target(opening: float) -> tuple[KinematicModel, np.ndarray]:
    model = open_ring_model()
    step = np.zeros(tangent_size(model), dtype=float)
    step[6] = opening
    positions = evaluate_positions(
        model, apply_tangent(model, model.reference_state(), step)
    )
    return model, positions


# ── stage 2: a reachable constraint is projected, not merely verified ─


def test_reachable_distance_constraint_is_projected_and_accepted():
    model, positions = hinge_target(0.5)
    atom_a, atom_b = model.atom_ids[0], model.atom_ids[-1]
    achieved = float(np.linalg.norm(positions[-1] - positions[0]))
    constraint = DistanceConstraint(
        atom_id_a=atom_a,
        atom_id_b=atom_b,
        tolerance=1e-8,
        target=achieved + 1e-6,
    )

    result = fit_state(
        model,
        Atoms("C4", positions=positions),
        constraints=(constraint,),
        tolerance=1e-5,
    )

    projection = result.diagnostics["constraint_projection"]
    assert projection["attempted"] is True
    assert projection["outer_iterations"] >= 1
    assert projection["worst_violation_start"] > 1.0
    assert projection["worst_violation_end"] <= 1.0
    assert projection["linear_converged"] is True
    assert result.constraint_reports[0].violated() is False
    assert result.accepted is True
    assert result.status is FitStatus.REPRESENTABLE
    # The projection moved the state and the drift is reported honestly.
    assert result.residuals.max_atom_A > 0.0
    assert result.residuals.max_atom_A <= 1e-5
    label, residual, tolerance_A, unit = constraint_residuals(
        model, result.state, (constraint,)
    )[0].worst()
    assert unit == "A"
    assert label == f"distance({atom_a}-{atom_b})"
    assert residual <= tolerance_A
    # The report says the projection ran, how often and whether it converged.
    assert "constrained projection ran 1 outer iteration(s)" in result.reason
    assert "linear_converged=True" in result.reason


def test_projection_is_not_run_when_stage_one_already_satisfies():
    model, positions = hinge_target(0.5)
    constraint = DistanceConstraint(
        atom_id_a=model.atom_ids[0],
        atom_id_b=model.atom_ids[-1],
        tolerance=1e-6,
        target=float(np.linalg.norm(positions[-1] - positions[0])),
    )

    result = fit_state(
        model, Atoms("C4", positions=positions), constraints=(constraint,)
    )

    projection = result.diagnostics["constraint_projection"]
    assert projection["attempted"] is False
    assert projection["outer_iterations"] == 0
    assert result.status is FitStatus.REPRESENTABLE
    assert result.constraint_reports[0].violated() is False


def test_constraint_satisfaction_never_hides_a_positional_drift():
    """A satisfied constraint that costs accuracy is not REPRESENTABLE."""
    model, positions = hinge_target(0.5)
    moved_atom = model.atom_ids[-1]
    constraint = FixedAtomsConstraint(atom_ids=(moved_atom,), tolerance=1e-6)

    result = fit_state(
        model, Atoms("C4", positions=positions), constraints=(constraint,)
    )

    assert result.status is FitStatus.RESIDUAL_EXCEEDS_TOLERANCE
    assert result.accepted is False
    assert result.constraint_reports[0].violated() is False
    assert result.residuals.max_atom_A > model.tolerances.fit_position_A
    assert result.diagnostics["constraint_projection"]["linear_converged"] is True


def test_infeasible_distance_constraint_reports_the_attempted_projection():
    model = rigid_model()
    constraint = DistanceConstraint(
        atom_id_a=model.atom_ids[0],
        atom_id_b=model.atom_ids[3],
        tolerance=1e-6,
        target=0.5,
    )

    result = fit_state(model, rigid_target(), constraints=(constraint,))

    assert result.status is FitStatus.INFEASIBLE_CONSTRAINTS
    assert result.accepted is False
    assert result.constraint_reports[0].violated() is True
    projection = result.diagnostics["constraint_projection"]
    assert projection["attempted"] is True
    assert projection["outer_iterations"] >= 1
    assert projection["inner_steps"] >= 1
    assert projection["linear_converged"] is False
    assert projection["linear_convergence_ratio"] > 0.0
    assert "projection ran" in result.reason
    # An invariant distance cannot be moved by a rigid body: the projection
    # leaves the state where the unconstrained fit put it.
    assert result.residuals.max_atom_A <= model.tolerances.fit_position_A


def rigid_target() -> Atoms:
    return Atoms("C4", positions=zigzag(4))


def test_inequality_constraint_is_projected_with_the_active_set():
    model, positions = hinge_target(0.5)
    distance = float(np.linalg.norm(positions[-1] - positions[0]))
    constraint = DistanceConstraint(
        atom_id_a=model.atom_ids[0],
        atom_id_b=model.atom_ids[-1],
        tolerance=1e-8,
        bounds=(distance + 5e-7, distance + 1.0),
    )

    result = fit_state(
        model,
        Atoms("C4", positions=positions),
        constraints=(constraint,),
        tolerance=1e-4,
    )

    projection = result.diagnostics["constraint_projection"]
    assert projection["attempted"] is True
    assert result.constraint_reports[0].violated() is False
    assert result.status is FitStatus.REPRESENTABLE
    assert result.residuals.max_atom_A <= 1e-4


# ── ring closure: reported status must survive re-evaluation ─────────


def test_ring_closure_status_is_confirmed_by_an_independent_evaluation():
    model, positions = ring_target(0.05)
    from molcrys_kit.kinematics import ring_closure_constraints

    closure = ring_closure_constraints(model, model.atom_ids)

    result = fit_state(model, Atoms("C6", positions=positions), constraints=closure)

    projection = result.diagnostics["constraint_projection"]
    assert projection["attempted"] is True
    assert projection["outer_iterations"] >= 1
    reported = result.constraint_reports[0]
    independent = constraint_residuals(model, result.state, closure)[0]
    assert np.allclose(reported.residuals, independent.residuals, atol=0.0)
    assert reported.violated() == independent.violated()
    if independent.violated():
        assert result.status is FitStatus.INFEASIBLE_CONSTRAINTS
        assert result.accepted is False
        assert "projection ran" in result.reason
        assert projection["linear_converged"] is False
    else:
        assert result.status is FitStatus.RESIDUAL_EXCEEDS_TOLERANCE
        assert result.accepted is False
        assert projection["linear_converged"] is True
        assert result.residuals.max_atom_A > model.tolerances.fit_position_A


def test_ring_closure_of_the_closed_reference_endpoint_is_already_satisfied():
    model = open_ring_model()
    from molcrys_kit.kinematics import ring_closure_constraints

    closure = ring_closure_constraints(model, model.atom_ids)

    result = fit_state(
        model, Atoms("C6", positions=model.positions), constraints=closure
    )

    assert result.diagnostics["constraint_projection"]["attempted"] is False
    assert result.constraint_reports[0].violated() is False
    assert result.status is FitStatus.REPRESENTABLE
    assert result.residuals.max_atom_A <= model.tolerances.fit_position_A


# ── optionality ─────────────────────────────────────────────────────


def test_no_constraints_means_no_projection_diagnostics():
    model, positions = hinge_target(0.3)

    result = fit_state(model, Atoms("C4", positions=positions))

    assert "constraint_projection" not in result.diagnostics
    assert result.constraint_reports == ()
    assert result.status is FitStatus.REPRESENTABLE


def test_constraints_and_no_constraints_agree_on_the_positional_fit():
    model, positions = hinge_target(0.3)
    constraint = DistanceConstraint(
        atom_id_a=model.atom_ids[0],
        atom_id_b=model.atom_ids[-1],
        tolerance=1e-8,
        target=float(np.linalg.norm(positions[-1] - positions[0])),
    )

    plain = fit_state(model, Atoms("C4", positions=positions))
    constrained = fit_state(
        model, Atoms("C4", positions=positions), constraints=(constraint,)
    )

    assert np.array_equal(plain.state.values, constrained.state.values)
    assert plain.residuals.max_atom_A == pytest.approx(
        constrained.residuals.max_atom_A, abs=0.0
    )
