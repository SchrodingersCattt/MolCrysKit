"""Hard constraint kinds remain hard at every public consumer."""

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.kinematics.constraints import ConstraintKind, ConstraintResidual
from molcrys_kit.kinematics.errors import ConstraintError
from molcrys_kit.kinematics.forward import apply_tangent, tangent_size, tangent_slices
from molcrys_kit.kinematics.model import KinematicModel
from molcrys_kit.kinematics.optimize import (
    TrajectoryObjective,
    optimize_kinematic_states,
)
from molcrys_kit.kinematics.solver import IKProblem, IKStatus, solve_kinematic_ik
from molcrys_kit.operations.kinematic_path import path_from_states
from molcrys_kit.structures.crystal import MolecularCrystal


class _XConstraint:
    name = "x_constraint"
    units = ("A",)
    tolerances = (1e-6,)

    def __init__(self, kind="equality", target=1.0):
        self.kind = kind
        self.target = target

    def residual(self, model, state):
        return np.array([model.forward(state)[0, 0] - self.target])

    def jacobian(self, model, state):
        return None

    def labels(self):
        return ("x",)

    def describe(self):
        return "declared x constraint"


def test_residual_normalizes_kinds_and_snapshots_caller_lists():
    units, tolerances, labels = ["A"], [1e-6], ["x"]
    report = ConstraintResidual("pin", "equality", [1.0], units, tolerances, labels)
    units[0], tolerances[0], labels[0] = "changed", np.nan, "changed"
    assert report.kind is ConstraintKind.EQUALITY
    assert report.units == ("A",)
    assert report.tolerances == (1e-6,)
    assert report.labels == ("x",)
    assert report.violated()
    with pytest.raises(ConstraintError, match="unsupported kind"):
        ConstraintResidual("pin", "unknown", [1.0], ("A",), (1e-6,))


@pytest.mark.parametrize("kind", ["equality", "inequality"])
def test_string_hard_kind_is_enforced_by_ik_and_path_validator(kind):
    model = KinematicModel.from_structure(Atoms("C", positions=[[0, 0, 0]]))
    state = model.reference_state()
    constraint = _XConstraint(kind)
    result = solve_kinematic_ik(
        IKProblem(model, state, constraints=(constraint,), active_dofs=())
    )
    assert not result.accepted
    assert result.status is IKStatus.CONSTRAINT_VIOLATION
    assert result.constraint_reports[0].violated()
    path = path_from_states(model, (state, state), constraints=(constraint,))
    validation = validate_kinematic_path(path)
    assert not validation.accepted
    assert not validation.check("constraint_satisfaction").passed


def test_string_equality_can_be_solved_and_unknown_kind_is_rejected():
    model = KinematicModel.from_structure(Atoms("C", positions=[[0, 0, 0]]))
    state = model.reference_state()
    solved = solve_kinematic_ik(IKProblem(model, state, constraints=(_XConstraint(),)))
    assert solved.accepted
    assert model.forward(solved.state)[0, 0] == pytest.approx(1.0, abs=1e-6)
    bad = _XConstraint("unknown")
    result = solve_kinematic_ik(IKProblem(model, state, constraints=(bad,)))
    assert not result.accepted
    assert result.status is IKStatus.UNSUPPORTED
    validation = validate_kinematic_path(
        path_from_states(model, (state, state)), constraints=(bad,)
    )
    assert not validation.accepted
    assert not validation.check("constraint_satisfaction").passed


def test_trajectory_optimizer_enforces_string_equality_during_contact_relief():
    crystal = MolecularCrystal(
        np.diag([30.0] * 3),
        [Atoms("C", positions=[[0, 0, 0]]), Atoms("C", positions=[[-4, 0, 0]])],
        pbc=(False, False, False),
    )
    model = KinematicModel.from_structure(crystal)
    reference = model.reference_state()
    step = np.zeros(tangent_size(model))
    second = tangent_slices(model)[f"root:{model.layout.roots[1].body_id}"]
    step[second.start + 3] = 3.0
    middle = apply_tangent(model, reference, step)
    objective = TrajectoryObjective(
        w_length=1e-4,
        w_smoothness=0,
        w_deformation=0,
        w_contact=100,
        contact_min_separation_A=1.6,
    )
    anchor = _XConstraint("equality", target=0.0)
    result = optimize_kinematic_states(
        model,
        (reference, middle, reference),
        constraints=(anchor,),
        objective=objective,
    )
    assert result.converged, result.message
    assert abs(anchor.residual(model, result.states[1])[0]) <= anchor.tolerances[0]
    assert all(not report.violated() for report in result.constraint_reports)
