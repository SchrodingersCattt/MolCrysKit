"""Cartesian cell strain is independent of the crystal basis and frame."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.kinematics._feasibility import state_bound_violations
from molcrys_kit.kinematics.constraints import DistanceConstraint, constraint_jacobian
from molcrys_kit.kinematics.coordinates import CellChart, clip_state
from molcrys_kit.kinematics.decomposition import CellPolicy
from molcrys_kit.kinematics.forward import (
    apply_tangent,
    current_lattice,
    tangent_size,
    tangent_slices,
)
from molcrys_kit.kinematics.inverse import (
    CELL_STRAIN_REL_TOL,
    FitStatus,
    _relative_lattice_residual,
    fit_state,
)
from molcrys_kit.kinematics.model import KinematicModel
from molcrys_kit.kinematics.observables import AtomDistance, GeometrySnapshot
from molcrys_kit.kinematics.optimize import (
    SolverStatus,
    TrajectoryObjective,
    optimize_kinematic_states,
)
from molcrys_kit.kinematics.ring import RingPolicy
from molcrys_kit.kinematics.solver import IKProblem, solve_kinematic_ik
from molcrys_kit.kinematics.tasks import ObservableTarget
from molcrys_kit.operations.kinematic_path import (
    interpolate_kinematic,
    path_from_states,
)
from molcrys_kit.operations.ring_conformation import (
    RingEndpointMismatchError,
    interpolate_ring_conformation,
)
from molcrys_kit.structures.crystal import MolecularCrystal


LATTICE = np.array([[8.0, 0, 0], [1.2, 7.2, 0], [0.8, 1.1, 9.0]])
STRAIN = np.array([0.02, -0.015, 0.01, 0.03, -0.02, 0.015])
# Non-orthogonal, determinant-one basis changes. The second keeps the
# span of axes 0 and 2 unchanged for a partially periodic model.
U_FULL = np.array([[1, 2, 0], [0, 1, 1], [0, 0, 1]])
U_PARTIAL = np.array([[1, 0, 1], [2, 1, -1], [1, 0, 2]])


def _crystal(lattice=LATTICE, pbc=(True, True, True), positions=None):
    if positions is None:
        positions = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    molecules = [
        Atoms("Na", positions=[positions[0]]),
        Atoms("Cl", positions=[positions[1]]),
    ]
    return MolecularCrystal(lattice, molecules, pbc=pbc)


def _state(model, strain):
    values = model.reference_state().as_array()
    values[model.layout.slice_for("cell")] = strain
    return model.state_from_array(values)


def _target(model, state):
    positions = model.forward(state)
    return _crystal(current_lattice(model, state), model.pbc, positions)


def _components(tensor):
    return np.array(
        [
            tensor[0, 0],
            tensor[1, 1],
            tensor[2, 2],
            2 * tensor[0, 1],
            2 * tensor[0, 2],
            2 * tensor[1, 2],
        ]
    )


@pytest.mark.parametrize("change", [U_FULL, U_PARTIAL])
def test_cartesian_chart_is_exact_under_nonorthogonal_unimodular_basis(change):
    assert round(np.linalg.det(change)) == 1
    base = CellChart(LATTICE, max_strain=0.1)
    rebased = CellChart(change @ LATTICE, max_strain=0.1)
    expected = LATTICE @ expm(base.strain_tensor(STRAIN))
    assert np.allclose(base.lattice(STRAIN), expected, atol=1e-13)
    assert np.allclose(rebased.lattice(STRAIN), change @ expected, atol=1e-13)
    assert np.allclose(base.strain_from_lattice(expected), STRAIN, atol=1e-12)
    assert np.allclose(
        rebased.strain_from_lattice(change @ expected), STRAIN, atol=1e-12
    )


@pytest.mark.parametrize("change", [U_FULL, U_PARTIAL])
@pytest.mark.parametrize("strain", [np.zeros(6), STRAIN])
def test_cartesian_chart_all_six_jvp_columns_match_basis_and_finite_difference(
    change, strain
):
    base = CellChart(LATTICE, max_strain=0.1)
    other = CellChart(change @ LATTICE, max_strain=0.1)
    h = 1e-6
    for direction in np.eye(6):
        analytic = base.jvp(strain, direction)
        numeric = (
            base.lattice(strain + h * direction) - base.lattice(strain - h * direction)
        ) / (2 * h)
        rebased_numeric = (
            other.lattice(strain + h * direction)
            - other.lattice(strain - h * direction)
        ) / (2 * h)
        np.testing.assert_allclose(analytic, numeric, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(
            other.jvp(strain, direction), change @ analytic, atol=1e-12
        )
        np.testing.assert_allclose(
            other.jvp(strain, direction), rebased_numeric, rtol=1e-7, atol=1e-9
        )


@pytest.mark.parametrize(
    "pbc,change", [((True, True, True), U_FULL), ((True, False, True), U_PARTIAL)]
)
def test_fitting_fk_and_periodic_distance_preserve_real_geometry_under_rebasing(
    pbc, change
):
    model = KinematicModel.from_structure(
        _crystal(pbc=pbc), cell=CellPolicy(max_strain=0.1)
    )
    other = KinematicModel.from_structure(
        _crystal(change @ LATTICE, pbc=pbc), cell=CellPolicy(max_strain=0.1)
    )
    state, other_state = _state(model, STRAIN), _state(other, STRAIN)
    np.testing.assert_allclose(
        current_lattice(other, other_state),
        change @ current_lattice(model, state),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        model.forward(state), other.forward(other_state), atol=1e-12
    )
    for candidate, candidate_state in ((model, state), (other, other_state)):
        target = _target(candidate, candidate_state)
        before = np.array(target.to_ase().positions, copy=True)
        result = fit_state(candidate, target)
        assert result.accepted, result.reason
        np.testing.assert_allclose(
            result.state.values[candidate.layout.slice_for("cell")], STRAIN, atol=1e-11
        )
        np.testing.assert_allclose(result.positions(), before, atol=1e-9)
        np.testing.assert_array_equal(target.to_ase().positions, before)
    image = np.array([1, 0, -1])
    transformed_image = np.rint(image @ np.linalg.inv(change)).astype(int)
    assert np.array_equal(transformed_image @ change, image)
    assert all(
        value == 0 for value, periodic in zip(transformed_image, pbc) if not periodic
    )
    first = DistanceConstraint(
        model.atom_ids[0], model.atom_ids[1], 1e-8, target=0.0, image_shift=tuple(image)
    )
    second = DistanceConstraint(
        other.atom_ids[0],
        other.atom_ids[1],
        1e-8,
        target=0.0,
        image_shift=tuple(transformed_image),
    )
    assert first.residual(model, state) == pytest.approx(
        second.residual(other, other_state), abs=1e-10
    )
    for axis in range(6):
        direction = np.zeros(tangent_size(model))
        direction[tangent_slices(model)["cell"].start + axis] = 1
        other_direction = np.zeros(tangent_size(other))
        other_direction[tangent_slices(other)["cell"].start + axis] = 1
        np.testing.assert_allclose(
            model.jvp(state, direction),
            other.jvp(other_state, other_direction),
            atol=1e-10,
        )
        h = 1e-6
        for candidate, sample, vec in (
            (model, state, direction),
            (other, other_state, other_direction),
        ):
            finite = (
                candidate.forward(apply_tangent(candidate, sample, vec, scale=h))
                - candidate.forward(apply_tangent(candidate, sample, vec, scale=-h))
            ) / (2 * h)
            np.testing.assert_allclose(
                candidate.jvp(sample, vec), finite, rtol=1e-6, atol=1e-8
            )
    np.testing.assert_allclose(
        constraint_jacobian(model, state, first)[0, tangent_slices(model)["cell"]],
        constraint_jacobian(other, other_state, second)[
            0, tangent_slices(other)["cell"]
        ],
        atol=1e-9,
    )


@pytest.mark.parametrize("magnitude,accepted", [(0.06, True), (0.08, False)])
def test_strain_bound_is_invariant_under_global_cartesian_rotation(magnitude, accepted):
    rotation = Rotation.from_euler("z", 45, degrees=True).as_matrix()
    original = _crystal()
    rotated = _crystal(
        LATTICE @ rotation, positions=original.to_ase().positions @ rotation
    )
    base = KinematicModel.from_structure(original, cell=CellPolicy(max_strain=0.07))
    other = KinematicModel.from_structure(rotated, cell=CellPolicy(max_strain=0.07))
    strain = np.array([magnitude, 0, 0, 0, 0, 0])
    rotated_strain = _components(
        rotation.T @ base.cell_chart.strain_tensor(strain) @ rotation
    )
    if accepted:
        assert (
            np.linalg.norm(rotated_strain) > 0.07
        )  # Old six-vector norm falsely rejected it.
    states = (_state(base, strain), _state(other, rotated_strain))
    assert base.cell_chart.strain_norm(strain) == pytest.approx(magnitude)
    assert other.cell_chart.strain_norm(rotated_strain) == pytest.approx(magnitude)
    np.testing.assert_allclose(
        current_lattice(other, states[1]),
        current_lattice(base, states[0]) @ rotation,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        other.forward(states[1]), base.forward(states[0]) @ rotation, atol=1e-12
    )
    for model, state in zip((base, other), states):
        assert (not state_bound_violations(model, state)) is accepted
        fit = fit_state(model, _target(model, state))
        assert fit.accepted is accepted, fit.reason
        if not accepted:
            assert fit.status is FitStatus.UNSUPPORTED_TARGET
        ik = solve_kinematic_ik(IKProblem(model, state, active_dofs=()))
        assert ik.accepted is accepted
        reference = model.reference_state()
        path = path_from_states(model, (reference, state, reference))
        assert validate_kinematic_path(path).check("state_bounds").passed is accepted
        optimized = optimize_kinematic_states(
            model, path.states, objective=TrajectoryObjective(w_contact=0)
        )
        assert (optimized.status is not SolverStatus.UNSUPPORTED) is accepted
        if accepted:
            assert all(
                not state_bound_violations(model, item) for item in optimized.states
            )


def test_frobenius_ball_gradient_and_explicit_clip():
    chart = CellChart(LATTICE, max_strain=0.07)
    strain = np.array([0.02, -0.01, 0.015, 0.04, -0.03, 0.02])
    h = 1e-6
    finite = np.array(
        [
            (
                chart.strain_norm(strain + h * axis) ** 2
                - chart.strain_norm(strain - h * axis) ** 2
            )
            / (2 * h)
            for axis in np.eye(6)
        ]
    )
    np.testing.assert_allclose(
        chart.strain_norm_squared_gradient(strain), finite, atol=1e-12
    )
    model = KinematicModel.from_structure(_crystal(), cell=CellPolicy(max_strain=0.07))
    outside = _state(model, [0, 0, 0, 0.12, 0, 0])
    clipped, names = clip_state(outside, model.layout)
    assert names == ("cell",)
    clipped_strain = clipped.values[model.layout.slice_for("cell")]
    assert chart.strain_norm(clipped_strain) == pytest.approx(0.07)
    assert clipped_strain[3] == pytest.approx(np.sqrt(2) * 0.07)
    assert outside.values[model.layout.slice_for("cell")][3] == pytest.approx(0.12)


def test_zero_strain_budget_clips_and_rejects_any_nonzero_state():
    model = KinematicModel.from_structure(_crystal(), cell=CellPolicy(max_strain=0.0))
    outside = _state(model, [0, 0, 0, 0.01, 0, 0])
    assert state_bound_violations(model, outside)
    assert not solve_kinematic_ik(IKProblem(model, outside, active_dofs=())).accepted
    clipped, names = clip_state(outside, model.layout)
    assert names == ("cell",)
    assert np.array_equal(clipped.values[model.layout.slice_for("cell")], np.zeros(6))


def test_endpoint_fitting_does_not_clip_cell_within_bound_tolerance():
    model = KinematicModel.from_structure(_crystal(), cell=CellPolicy(max_strain=0.07))
    value = 0.07 + 5e-13
    target = _target(model, _state(model, [value, 0, 0, 0, 0, 0]))
    result = fit_state(model, target)
    assert result.accepted, result.reason
    assert result.state.values[model.layout.slice_for("cell")][0] == pytest.approx(
        value, abs=5e-15
    )
    np.testing.assert_allclose(
        current_lattice(model, result.state), target.lattice, atol=1e-14, rtol=0
    )


def test_ik_and_optimizer_boxes_allow_frobenius_valid_engineering_shear(monkeypatch):
    model = KinematicModel.from_structure(_crystal(), cell=CellPolicy(max_strain=0.07))
    desired = np.array([0, 0, 0, 0.09, 0, 0])
    target_state = _state(model, desired)
    assert model.cell_chart.strain_norm(desired) < 0.07 < abs(desired[3])
    observable = AtomDistance(
        model.atom_ids[0], model.atom_ids[0], image_shift=(1, 1, 0)
    )
    target = observable.value(GeometrySnapshot.from_state(model, target_state))
    cell = tangent_slices(model)["cell"]
    problem = IKProblem(
        model,
        model.reference_state(),
        tasks=(ObservableTarget(observable, target, tolerance=1e-8),),
        active_dofs=(cell.start + 3,),
    )
    result = solve_kinematic_ik(problem)
    assert result.accepted, result.message
    assert result.state.values[model.layout.slice_for("cell")][3] == pytest.approx(
        0.09, abs=1e-7
    )

    def fake_minimize(fun, x0, **kwargs):
        assert kwargs["method"] == "SLSQP"
        x = np.array(x0, copy=True)
        x[cell.start + 3] = 0.09
        assert kwargs["bounds"][cell.start + 3][1] > 0.09
        assert kwargs["constraints"][-1]["fun"](x)[0] > 0
        return SimpleNamespace(x=x, fun=fun(x), success=True, message="fixture", nit=1)

    monkeypatch.setattr("scipy.optimize.minimize", fake_minimize)
    reference = model.reference_state()
    optimized = optimize_kinematic_states(
        model,
        (reference, reference, reference),
        objective=TrajectoryObjective(w_contact=0),
    )
    assert optimized.converged, optimized.message
    assert optimized.states[1].values[model.layout.slice_for("cell")][
        3
    ] == pytest.approx(0.09)


@pytest.mark.parametrize("angle", [1e-7, 0.1])
def test_rotated_target_cell_is_refused_without_modifying_original_coordinates(angle):
    model = KinematicModel.from_structure(_crystal(), cell=CellPolicy(max_strain=0.1))
    rotation = Rotation.from_rotvec([0, 0, angle]).as_matrix()
    positions = model.positions @ rotation
    lattice = LATTICE @ expm(model.cell_chart.strain_tensor(STRAIN)) @ rotation
    target = _crystal(lattice, positions=positions)
    before = target.to_ase().positions.copy()
    result = fit_state(model, target)
    assert result.status is FitStatus.UNSUPPORTED_TARGET
    assert not result.accepted
    assert "rotat" in result.reason.lower()
    np.testing.assert_array_equal(target.to_ase().positions, before)
    np.testing.assert_array_equal(target.lattice, lattice)


@pytest.mark.parametrize("scale,accepted", [(0.9, True), (1.1, False)])
def test_fixed_cell_residual_threshold_is_basis_and_rotation_invariant(scale, accepted):
    rotation = Rotation.from_euler("z", 31, degrees=True).as_matrix()
    delta = np.diag([0.0, scale * CELL_STRAIN_REL_TOL, 0.0])
    target_lattice = LATTICE @ (np.eye(3) + delta)
    positions = _crystal().to_ase().positions
    variants = (
        (LATTICE, target_lattice, positions),
        (U_FULL @ LATTICE, U_FULL @ target_lattice, positions),
        (LATTICE @ rotation, target_lattice @ rotation, positions @ rotation),
    )
    expected = scale * CELL_STRAIN_REL_TOL
    for reference_lattice, endpoint_lattice, coordinates in variants:
        measured = _relative_lattice_residual(
            reference_lattice, endpoint_lattice, reference_lattice
        )
        assert measured == pytest.approx(expected, rel=1e-7, abs=1e-15)
        source = _crystal(reference_lattice, positions=coordinates)
        target = _crystal(endpoint_lattice, positions=coordinates)
        model = KinematicModel.from_structure(source)
        fit = fit_state(model, target)
        assert fit.accepted is accepted, fit.reason
        assert fit.residuals.cell_strain_residual == pytest.approx(
            expected, rel=1e-7, abs=1e-15
        )
        pair = KinematicModel.from_structure_pair(source, target)
        reference = pair.reference_state()
        path = interpolate_kinematic(pair, reference, reference, n_images=2)
        assert validate_kinematic_path(path).check("endpoint_cell").passed is accepted


@pytest.mark.parametrize("scale,accepted", [(0.9, True), (1.1, False)])
def test_ring_complete_endpoint_uses_same_basis_independent_cell_tolerance(
    scale, accepted
):
    theta = np.arange(6) * np.pi / 3
    points = np.column_stack(
        [3 + 1.5 * np.cos(theta), 3 + 1.5 * np.sin(theta), 3 + 0.2 * np.cos(3 * theta)]
    )
    delta = np.diag([0.0, scale * CELL_STRAIN_REL_TOL, 0.0])
    for change in (np.eye(3), U_FULL):
        source = Atoms("C6", positions=points, cell=change @ LATTICE, pbc=True)
        target = Atoms(
            "C6",
            positions=points,
            cell=change @ LATTICE @ (np.eye(3) + delta),
            pbc=True,
        )
        if accepted:
            result = interpolate_ring_conformation(
                source,
                target,
                range(6),
                n_images=2,
                policy=RingPolicy(range(6), angle_policy="free"),
                return_result=True,
            )
            assert result.accepted, result.message
        else:
            with pytest.raises(RingEndpointMismatchError, match="lattice"):
                interpolate_ring_conformation(source, target, range(6), n_images=2)


def test_reference_handedness_and_tiny_nonzero_strain_are_not_silently_changed():
    with pytest.raises(ValueError, match="positive determinant"):
        CellChart(np.diag([-1.0, 1.0, 1.0]) @ LATTICE, max_strain=0.1)
    chart = CellChart(LATTICE, max_strain=0.1)
    with pytest.raises(ValueError, match="positive determinant"):
        chart.strain_from_lattice(LATTICE @ np.diag([-1.0, 1.0, 1.0]))
    assert np.array_equal(chart.strain_from_lattice(LATTICE.copy()), np.zeros(6))
    tiny = np.array([1e-13, 0, 0, 0, 0, 0])
    assert not np.array_equal(chart.lattice(tiny), LATTICE)
    assert chart.lattice(tiny) == pytest.approx(
        LATTICE @ expm(chart.strain_tensor(tiny)), abs=0
    )
