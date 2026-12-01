"""Periodic distance constraints share observable geometry and derivatives."""

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.kinematics.constraints import (
    DistanceConstraint,
    SymmetryCouplingConstraint,
    constraint_jacobian,
    constraint_residuals,
)
from molcrys_kit.kinematics.decomposition import CellPolicy
from molcrys_kit.kinematics.errors import ConstraintError
from molcrys_kit.kinematics.forward import (
    apply_tangent,
    current_lattice,
    tangent_size,
    tangent_slices,
)
from molcrys_kit.kinematics.model import KinematicModel
from molcrys_kit.kinematics.optimize import (
    TrajectoryObjective,
    optimize_kinematic_states,
)
from molcrys_kit.kinematics.solver import IKProblem, solve_kinematic_ik
from molcrys_kit.operations.kinematic_path import path_from_states
from molcrys_kit.structures.crystal import MolecularCrystal


def _model(lattice=None, pbc=(True, True, True), *, pair=False):
    if lattice is None:
        lattice = np.diag([10.0, 10.0, 10.0])
    molecules = [Atoms("Na", positions=[[1.0, 2.0, 3.0]])]
    if pair:
        molecules.append(Atoms("Cl", positions=[[4.0, 5.0, 6.0]]))
    crystal = MolecularCrystal(lattice, molecules, pbc=pbc)
    return KinematicModel.from_structure(crystal, cell=CellPolicy(max_strain=0.5))


def _strain(model, values):
    state = model.reference_state().as_array()
    state[model.layout.slice_for("cell")] = values
    return model.state_from_array(state)


def _numeric_jacobian(constraint, model, state, step=1e-6):
    columns = []
    for direction in np.eye(tangent_size(model)):
        plus = constraint.residual(
            model, apply_tangent(model, state, direction, scale=step)
        )
        minus = constraint.residual(
            model, apply_tangent(model, state, direction, scale=-step)
        )
        columns.append((plus - minus) / (2 * step))
    return np.column_stack(columns)


@pytest.mark.parametrize("bounds", [False, True])
def test_ten_angstrom_self_image_derivative_covers_all_strain_directions(bounds):
    model = _model()
    atom = model.atom_ids[0]
    options = {"bounds": (8.0, 12.0)} if bounds else {"target": 10.0}
    constraint = DistanceConstraint(atom, atom, 1e-8, image_shift=(1, 0, 0), **options)
    reference = model.reference_state()
    cell = tangent_slices(model)["cell"]
    actual = constraint.jacobian(model, reference)
    assert actual[0, cell] == pytest.approx([10, 0, 0, 0, 0, 0], abs=1e-12)
    if bounds:
        assert np.allclose(actual[1], -actual[0])
    np.testing.assert_allclose(
        actual, _numeric_jacobian(constraint, model, reference), atol=1e-7
    )
    # The full Fréchet derivative matters away from the reference lattice.
    strained = _strain(model, [0.02, -0.01, 0.03, 0.015, -0.008, 0.012])
    np.testing.assert_allclose(
        constraint.jacobian(model, strained),
        _numeric_jacobian(constraint, model, strained),
        rtol=2e-6,
        atol=1e-7,
    )


@pytest.mark.parametrize("pair", [False, True])
@pytest.mark.parametrize("bounds", [False, True])
def test_triclinic_partial_pbc_distance_jacobian_matches_finite_differences(
    pair, bounds
):
    lattice = np.array([[8.0, 0, 0], [2.0, 9.0, 0], [1.0, 1.5, 10.0]])
    model = _model(lattice, pbc=(True, False, True), pair=pair)
    first, second = model.atom_ids[0], model.atom_ids[-1]
    options = {"bounds": (1.0, 30.0)} if bounds else {"target": 10.0}
    constraint = DistanceConstraint(
        first, second, 1e-8, image_shift=(1, 0, -1), **options
    )
    state = _strain(model, [0.03, -0.01, 0.02, 0.025, -0.012, 0.01])
    np.testing.assert_allclose(
        constraint_jacobian(model, state, constraint),
        _numeric_jacobian(constraint, model, state),
        rtol=2e-6,
        atol=1e-7,
    )


def test_declared_image_is_not_replaced_by_a_minimum_image():
    lattice = np.array([[8.0, 0, 0], [2.0, 9.0, 0], [1.0, 1.5, 10.0]])
    model = _model(lattice, pbc=(True, False, True))
    atom = model.atom_ids[0]
    shift = (2, 0, -1)
    constraint = DistanceConstraint(atom, atom, 1e-7, target=0.0, image_shift=shift)
    expected = np.linalg.norm(np.asarray(shift) @ lattice)
    assert expected > 10
    assert constraint.residual(model, model.reference_state()) == pytest.approx(
        [expected]
    )


def test_fixed_skew_cell_keeps_the_declared_image_derivative():
    lattice = np.array([[8.0, 0, 0], [2.0, 9.0, 0], [1.0, 1.5, 10.0]])
    variable = _model(lattice, pbc=(True, False, True), pair=True)
    model = KinematicModel.from_structure(variable.view.structure)
    assert model.layout.cell is None
    constraint = DistanceConstraint(
        *model.atom_ids, 1e-7, target=10.0, image_shift=(1, 0, -1)
    )
    state = model.reference_state()
    np.testing.assert_allclose(
        constraint.jacobian(model, state),
        _numeric_jacobian(constraint, model, state),
        rtol=2e-6,
        atol=1e-7,
    )


def test_zero_image_offset_retains_fractional_root_cell_derivatives():
    lattice = np.array([[8.0, 0, 0], [2.0, 9.0, 0], [1.0, 1.5, 10.0]])
    model = _model(lattice, pbc=(True, False, True), pair=True)
    constraint = DistanceConstraint(*model.atom_ids, 1e-7, target=10.0)
    state = _strain(model, [0.03, -0.01, 0.02, 0.025, -0.012, 0.01])
    expected = _numeric_jacobian(constraint, model, state)
    cell = tangent_slices(model)["cell"]
    assert np.linalg.norm(expected[0, cell]) > 0
    np.testing.assert_allclose(
        constraint.jacobian(model, state), expected, rtol=2e-6, atol=1e-7
    )


@pytest.mark.parametrize("bounded", [False, True])
def test_self_image_constraint_drives_cell_ik_and_is_independently_validated(bounded):
    model = _model()
    atom = model.atom_ids[0]
    options = {"bounds": (10.2, 10.4)} if bounded else {"target": 10.2}
    constraint = DistanceConstraint(atom, atom, 1e-7, image_shift=(1, 0, 0), **options)
    reference = model.reference_state()
    cell = tangent_slices(model)["cell"]
    problem = IKProblem(
        model, reference, constraints=(constraint,), active_dofs=(cell.start,)
    )
    result = solve_kinematic_ik(problem)
    assert result.accepted, result.message
    assert all(not report.violated() for report in result.constraint_reports)
    distance = np.linalg.norm(
        np.array([1, 0, 0]) @ current_lattice(model, result.state)
    )
    assert 10.2 - 1e-7 <= distance <= 10.4 + 1e-7
    bad = path_from_states(model, (reference, reference), constraints=(constraint,))
    report = validate_kinematic_path(bad)
    assert not report.accepted
    assert not report.check("constraint_satisfaction").passed
    good = path_from_states(
        model, (result.state, result.state), constraints=(constraint,)
    )
    assert validate_kinematic_path(good).check("constraint_satisfaction").passed


def test_trajectory_optimizer_revalidates_a_periodic_self_image_constraint():
    model = _model()
    atom = model.atom_ids[0]
    constraint = DistanceConstraint(
        atom, atom, 1e-7, target=10.0, image_shift=(1, 0, 0)
    )
    reference = model.reference_state()
    middle = _strain(model, [0.02, 0, 0, 0, 0, 0])
    result = optimize_kinematic_states(
        model,
        (reference, middle, reference),
        constraints=(constraint,),
        objective=TrajectoryObjective(w_contact=0),
    )
    assert result.converged, result.message
    assert all(not report.violated() for report in result.constraint_reports)
    assert all(
        not report.violated()
        for state in result.states
        for report in constraint_residuals(model, state, (constraint,))
    )


@pytest.mark.parametrize("shift", [(0, 1, 0), (1, -1, 0)])
def test_distance_and_general_symmetry_reject_nonperiodic_image_axis(shift):
    model = _model(pbc=(True, False, True))
    atom = model.atom_ids[0]
    distance = DistanceConstraint(atom, atom, 1e-7, target=10.0, image_shift=shift)
    symmetry = SymmetryCouplingConstraint(
        pairs=((atom, atom),),
        operation=lambda f: f,
        tolerance=1e-7,
        image_shifts=(shift,),
        crystallographic=False,
    )
    for constraint in (distance, symmetry):
        with pytest.raises(ConstraintError, match="non-periodic"):
            constraint.residual(model, model.reference_state())
        with pytest.raises(ConstraintError, match="non-periodic"):
            constraint_jacobian(model, model.reference_state(), constraint)


def test_invalid_image_is_not_accepted_by_ik_validator_or_optimizer():
    model = _model(pbc=(True, False, True))
    atom = model.atom_ids[0]
    invalid = DistanceConstraint(atom, atom, 1e-7, target=10.0, image_shift=(0, 1, 0))
    reference = model.reference_state()
    result = solve_kinematic_ik(
        IKProblem(model, reference, constraints=(invalid,), active_dofs=())
    )
    assert not result.accepted
    assert "non-periodic" in result.message
    path = path_from_states(
        model, (reference, reference, reference), constraints=(invalid,)
    )
    report = validate_kinematic_path(path)
    assert not report.accepted
    assert not report.check("constraint_satisfaction").passed
    with pytest.raises(ConstraintError, match="non-periodic"):
        optimize_kinematic_states(
            model,
            path.states,
            constraints=(invalid,),
            objective=TrajectoryObjective(w_contact=0),
        )


@pytest.mark.parametrize("shift", [(True, 0, 0), (1.5, 0, 0), (1, 0), (1, 0, 0, 0)])
def test_image_shifts_require_three_integers_in_both_constraints(shift):
    model = _model()
    atom = model.atom_ids[0]
    with pytest.raises(ConstraintError, match="integer triple"):
        DistanceConstraint(atom, atom, 1e-7, target=10.0, image_shift=shift)
    symmetry = SymmetryCouplingConstraint(
        pairs=((atom, atom),),
        operation=lambda f: f,
        tolerance=1e-7,
        image_shifts=(shift,),
        crystallographic=False,
    )
    with pytest.raises(ConstraintError, match="integer triple"):
        symmetry.residual(model, model.reference_state())


def test_geometric_coupling_may_translate_a_nonperiodic_axis_without_image_shift():
    model = _model(pbc=(True, False, True))
    atom = model.atom_ids[0]
    coupling = SymmetryCouplingConstraint(
        pairs=((atom, atom),),
        operation=lambda f: f + [0, 0.1, 0],
        tolerance=1e-7,
        crystallographic=False,
    )
    assert coupling.residual(model, model.reference_state()) == pytest.approx(
        [0, -1, 0]
    )
    shifted = SymmetryCouplingConstraint(
        pairs=((atom, atom),),
        operation=lambda f: f,
        tolerance=1e-7,
        image_shifts=((1, 0, -1),),
        crystallographic=False,
    )
    assert shifted.residual(model, model.reference_state()) == pytest.approx(
        [-10, 0, 10]
    )


def test_distance_constraint_keeps_its_zero_length_refusal():
    model = _model()
    atom = model.atom_ids[0]
    constraint = DistanceConstraint(atom, atom, 1e-7, target=0.0)
    with pytest.raises(ConstraintError, match="zero"):
        constraint.residual(model, model.reference_state())
    with pytest.raises(ConstraintError, match="zero"):
        constraint.jacobian(model, model.reference_state())


def test_distance_constraint_keeps_near_zero_length_refusal():
    atoms = Atoms("C2", positions=[[0, 0, 0], [5e-13, 0, 0]])
    model = KinematicModel.from_structure(atoms)
    constraint = DistanceConstraint(*model.atom_ids, 1e-7, target=0.0)
    with pytest.raises(ConstraintError, match="zero"):
        constraint.residual(model, model.reference_state())
    with pytest.raises(ConstraintError, match="zero"):
        constraint.jacobian(model, model.reference_state())
