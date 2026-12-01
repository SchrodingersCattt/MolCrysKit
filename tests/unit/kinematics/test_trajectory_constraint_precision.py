"""A successful local solve must still meet each hard residual tolerance."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import (
    CellPolicy,
    KinematicModel,
    SolverBudget,
    SolverStatus,
    SymmetryCouplingConstraint,
    TrajectoryObjective,
    optimize_kinematic_states,
)
from molcrys_kit.kinematics.constraints import DistanceConstraint, constraint_residuals
from molcrys_kit.structures.crystal import MolecularCrystal


def _strained_model():
    crystal = MolecularCrystal(
        np.diag([10.0, 10.0, 10.0]), [Atoms("Na", positions=[[1.0, 2.0, 3.0]])]
    )
    model = KinematicModel.from_structure(crystal, cell=CellPolicy(max_strain=0.5))
    reference = model.reference_state()
    values = reference.as_array()
    values[model.layout.slice_for("cell")][0] = 0.02
    return model, reference, model.state_from_array(values)


def test_mixed_unit_hard_constraints_use_component_tolerances():
    model, reference, strained = _strained_model()
    atom = model.atom_ids[0]
    distance = DistanceConstraint(atom, atom, 1e-7, target=10, image_shift=(1, 0, 0))
    rotation = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])
    symmetry = SymmetryCouplingConstraint(
        pairs=(), operation=(rotation, np.zeros(3)), tolerance=1e-6
    )
    constraints = (distance, symmetry)
    result = optimize_kinematic_states(
        model,
        (reference, strained, reference),
        constraints=constraints,
        objective=TrajectoryObjective(w_contact=0),
    )
    assert result.converged, result.message
    assert all(
        not report.violated()
        for state in result.states
        for report in constraint_residuals(model, state, constraints)
    )
    assert (
        model.cell_chart.strain_norm(
            result.states[1].values[model.layout.slice_for("cell")]
        )
        <= model.cell_chart.max_strain
    )
    assert sum(result.contact_report["inner_solve_iterations"]) == result.iterations


@pytest.mark.parametrize("iteration_budget", [1, 4])
def test_zero_tolerance_refinement_is_budgeted_and_fails_closed(
    monkeypatch, iteration_budget
):
    model, reference, strained = _strained_model()
    atom = model.atom_ids[0]
    constraint = DistanceConstraint(atom, atom, 0.0, target=10, image_shift=(1, 0, 0))
    calls = []

    def misleading_success(fun, x0, **kwargs):
        calls.append(kwargs["options"]["ftol"])
        return SimpleNamespace(
            x=np.array(x0), fun=fun(x0), success=True, message="done", nit=1
        )

    monkeypatch.setattr("scipy.optimize.minimize", misleading_success)
    result = optimize_kinematic_states(
        model,
        (reference, strained, reference),
        constraints=(constraint,),
        objective=TrajectoryObjective(w_contact=0),
        budget=SolverBudget(max_iterations=iteration_budget),
    )
    assert result.status is SolverStatus.INFEASIBLE_CONSTRAINTS
    assert any(report.violated() for report in result.constraint_reports)
    assert result.iterations <= iteration_budget
    assert sum(result.contact_report["inner_solve_iterations"]) == result.iterations
    if iteration_budget == 1:
        assert len(calls) == 1
        assert result.contact_report["constraint_precision_refinements"] == 0
    else:
        assert len(calls) == 2
        assert calls[1] == np.finfo(float).eps < calls[0]
        assert result.contact_report["constraint_precision_refinements"] == 1
