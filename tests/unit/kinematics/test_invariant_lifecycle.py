"""Model invariants cannot disappear when callers pass no constraints."""

import numpy as np
from ase import Atoms

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.kinematics import (
    FixedAtomsConstraint,
    KinematicModel,
    apply_tangent,
    fit_state,
    tangent_size,
)
from molcrys_kit.kinematics.optimize import SolverStatus, optimize_kinematic_states
from molcrys_kit.operations.kinematic_path import interpolate_kinematic


def test_invariants_are_consumed_by_fitting_path_validation_and_optimizer():
    model = KinematicModel.from_structure(Atoms("C", positions=[[0, 0, 0]]))
    anchor = FixedAtomsConstraint(atom_ids=(model.atom_ids[0],), tolerance=1e-6)
    model.invariants = (anchor,)
    start = model.reference_state()
    step = np.zeros(tangent_size(model))
    step[3] = 0.5
    moved = apply_tangent(model, start, step)

    result = fit_state(model, (model.atom_ids, model.forward(moved)), constraints=())
    assert not result.accepted
    assert result.constraint_reports and not result.constraint_reports[0].violated()
    path = interpolate_kinematic(model, start, moved, n_images=3, constraints=())
    assert path.constraints == (anchor,)
    validation = validate_kinematic_path(path, constraints=())
    assert not validation.accepted
    assert not validation.check("constraint_satisfaction").passed
    solved = optimize_kinematic_states(model, path.states, constraints=())
    assert solved.status is SolverStatus.INFEASIBLE_CONSTRAINTS
