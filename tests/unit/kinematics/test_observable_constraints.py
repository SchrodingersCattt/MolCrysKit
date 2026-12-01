"""A custom observable retains its own residual and derivative contract."""

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import KinematicModel, apply_tangent, tangent_size
from molcrys_kit.kinematics.constraints import ConstraintKind
from molcrys_kit.kinematics.errors import ConstraintError, KinematicError
from molcrys_kit.kinematics.observable_constraints import ObservableConstraint
from molcrys_kit.kinematics.solver import IKProblem, IKStatus, solve_kinematic_ik
from molcrys_kit.kinematics.tasks import ObservableTarget


class ScaledX:
    units = ("A",)

    def value(self, geometry):
        return np.array([geometry.positions[0, 0]])

    def residual(self, value, target):
        return 2.0 * (value - target)

    def jvp(self, geometry, tangent):
        return np.array([tangent.positions[0, 0]])


def test_observable_constraint_jacobian_includes_residual_chain_rule():
    model = KinematicModel.from_structure(Atoms("C", positions=[[0.2, 0, 0]]))
    state = model.reference_state()
    constraint = ObservableConstraint(
        ScaledX(), target=np.array([0.0]), tolerance=1e-6, units=("A",)
    )
    step = np.zeros(tangent_size(model))
    step[3] = 1e-6
    numerical = (
        constraint.residual(model, apply_tangent(model, state, step))
        - constraint.residual(model, apply_tangent(model, state, -step))
    ) / (2e-6)
    assert constraint.jacobian(model, state)[:, 3] == pytest.approx(numerical, abs=1e-7)
    assert numerical == pytest.approx([2.0])


def test_string_equality_keeps_observable_residual_contract():
    model = KinematicModel.from_structure(Atoms("C", positions=[[0.2, 0, 0]]))
    state = model.reference_state()
    constraint = ObservableConstraint(
        ScaledX(), target=np.array([0.0]), tolerance=0.3, units=("A",), kind="equality"
    )
    assert constraint.kind is ConstraintKind.EQUALITY
    assert constraint.residual(model, state) == pytest.approx([0.4])
    result = solve_kinematic_ik(
        IKProblem(model, state, constraints=(constraint,), active_dofs=())
    )
    assert not result.accepted
    assert result.status is IKStatus.CONSTRAINT_VIOLATION


def test_string_inequality_keeps_signed_analytic_jacobian():
    model = KinematicModel.from_structure(Atoms("C", positions=[[0.2, 0, 0]]))
    state = model.reference_state()
    constraint = ObservableConstraint(
        ScaledX(),
        target=np.array([0.0]),
        tolerance=1e-6,
        units=("A",),
        kind="inequality",
        signs=np.array([-1.0]),
    )
    assert constraint.kind is ConstraintKind.INEQUALITY
    assert constraint.residual(model, state) == pytest.approx([-0.2])
    assert constraint.jacobian(model, state)[:, 3] == pytest.approx([-1.0])
    with pytest.raises(ConstraintError, match="equality or inequality"):
        ObservableConstraint(
            ScaledX(),
            target=np.array([0.0]),
            tolerance=1e-6,
            units=("A",),
            kind="diagnostic",
        )


def test_empty_hard_task_never_reports_success():
    model = KinematicModel.from_structure(Atoms("C", positions=[[0, 0, 0]]))
    with pytest.raises(KinematicError, match="nonempty"):
        ObservableTarget(ScaledX(), [], mode="hard")

    class EmptyResidual(ScaledX):
        def residual(self, value, target):
            return np.array([])

    task = ObservableTarget(EmptyResidual(), [0.0], mode="hard")
    result = solve_kinematic_ik(
        IKProblem(model, model.reference_state(), tasks=(task,), active_dofs=())
    )
    assert not result.accepted
    assert result.status is IKStatus.UNSUPPORTED
