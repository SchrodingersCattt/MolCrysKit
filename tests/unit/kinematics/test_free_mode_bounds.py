"""Free-mode bounds survive construction and the shared feasibility contract."""

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.kinematics.decomposition import FlexibilityPolicy
from molcrys_kit.kinematics.errors import DecompositionError
from molcrys_kit.kinematics.forward import apply_tangent, tangent_size, tangent_slices
from molcrys_kit.kinematics.model import KinematicModel
from molcrys_kit.kinematics.observables import AtomPosition
from molcrys_kit.kinematics.optimize import SolverStatus, optimize_kinematic_states
from molcrys_kit.kinematics.solver import IKProblem, IKStatus, solve_kinematic_ik
from molcrys_kit.kinematics.tasks import ObservableTarget
from molcrys_kit.operations.kinematic_path import path_from_states
from molcrys_kit.structures.crystal import MolecularCrystal


def _model(bounds):
    atoms = Atoms(
        "C4", positions=[[0, 0, 0], [1.3, 0.86, 0], [2.6, 0, 0], [3.9, 0.86, 0]]
    )
    return KinematicModel.from_structure(
        atoms,
        flexibility=FlexibilityPolicy(
            mode="free", free_basis={"m0:a3": [0, 0, 0.05]}, free_bounds=bounds
        ),
    )


def _at_mode(model, value):
    step = np.zeros(tangent_size(model))
    step[tangent_slices(model)[f"mode:{model.modes[0].mode_id}"]] = value
    return apply_tangent(model, model.reference_state(), step)


def test_free_bounds_are_enforced_by_ik_validator_and_optimizer():
    model = _model((-0.1, 0.1))
    slot = model.layout.local_modes[0]
    assert model.modes[0].bounds == slot.bounds == (-0.1, 0.1)
    assert slot.bounded
    reference, out = model.reference_state(), _at_mode(model, 1.0)
    fit = solve_kinematic_ik(IKProblem(model, out, active_dofs=()))
    assert not fit.accepted
    assert fit.status is IKStatus.UNSUPPORTED
    assert "bounds" in fit.message
    path = path_from_states(model, (reference, out, reference))
    report = validate_kinematic_path(path)
    assert not report.accepted
    assert not report.check("state_bounds").passed
    optimized = optimize_kinematic_states(model, path.states)
    assert not optimized.converged
    assert optimized.status is SolverStatus.UNSUPPORTED
    assert optimized.contact_report["reason_code"] == "input_violates_declared_bounds"


def test_none_keeps_free_modes_unbounded():
    model = _model(None)
    assert model.modes[0].bounds is None
    assert model.layout.local_modes[0].bounds is None
    assert not model.layout.local_modes[0].bounded
    reference, out = model.reference_state(), _at_mode(model, 1.0)
    assert solve_kinematic_ik(IKProblem(model, out, active_dofs=())).accepted
    path = path_from_states(model, (reference, out, reference))
    assert validate_kinematic_path(path).check("state_bounds").passed
    assert (
        optimize_kinematic_states(model, path.states).status
        is not SolverStatus.UNSUPPORTED
    )


@pytest.mark.parametrize("eta,accepted", [(0.05, True), (1.0, False)])
def test_ik_search_keeps_free_mode_inside_declared_bounds(eta, accepted):
    model = _model((-0.1, 0.1))
    key = f"mode:{model.modes[0].mode_id}"
    mode = tangent_slices(model)[key]
    target = model.forward(_at_mode(model, eta))[3]
    problem = IKProblem(
        model,
        model.reference_state(),
        tasks=(
            ObservableTarget(AtomPosition(model.atom_ids[3]), target, tolerance=1e-7),
        ),
        active_dofs=tuple(range(mode.start, mode.stop)),
    )
    result = solve_kinematic_ik(problem)
    assert result.accepted is accepted
    actual = result.state.values[model.layout.slice_for(key)][0]
    assert -0.1 - 1e-12 <= actual <= 0.1 + 1e-12
    if accepted:
        assert actual == pytest.approx(eta, abs=1e-5)


@pytest.mark.parametrize(
    "bounds", [(-1, -1), (2, 1), (0, np.nan), (np.nan, 1), (0, np.inf), (1,), (1, 2, 3)]
)
def test_invalid_free_bounds_are_rejected_at_policy_construction(bounds):
    with pytest.raises(DecompositionError, match="free_bounds"):
        FlexibilityPolicy(mode="free", free_bounds=bounds)


def test_free_bounds_apply_to_each_mode_and_snapshot_caller_input():
    crystal = MolecularCrystal(
        np.diag([25.0] * 3),
        [
            Atoms("C2", positions=[[0, 0, 0], [1.4, 0, 0]]),
            Atoms("C2", positions=[[8, 0, 0], [9.4, 0, 0]]),
        ],
        pbc=(False, False, False),
    )
    bounds = [-0.2, 0.3]
    policy = FlexibilityPolicy(
        mode="free",
        free_basis={"m0:a1": [0, 0.05, 0], "m1:a1": [0, 0.05, 0]},
        free_bounds=bounds,
    )
    bounds[1] = 100
    model = KinematicModel.from_structure(crystal, flexibility=policy)
    assert len(model.modes) == 2
    assert all(mode.bounds == (-0.2, 0.3) for mode in model.modes)
    assert all(
        slot.bounded and slot.bounds == (-0.2, 0.3) for slot in model.layout.local_modes
    )
