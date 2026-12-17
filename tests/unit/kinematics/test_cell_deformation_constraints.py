"""Composable cell-deformation constraints and their three acceptance scopes.

Everything here uses a synthetic two-atom periodic cell: no project data, no
force field, no experimental input. The scope tests are the point of the module:
the same constraint is shown to give *different* conclusions for the control
nodes, the continuous curve and the derived chords, and a sampled verdict is
shown not to speak between its samples.
"""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from scipy.linalg import logm
from scipy.optimize import minimize_scalar

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.kinematics import (
    AcceptanceScope,
    CellConstraintSet,
    CellCurve,
    CellDeformationConstraint,
    CellKinematicConstraint,
    ChordChart,
    EvidenceKind,
    PrincipalStrainBound,
    ProjectionStatus,
    ReferenceAxisShear,
    ReferenceCellPath,
    ReferencePathDeviation,
    SamplingSpec,
    TotalLogStrainBound,
    VerdictStatus,
    VolumeRatioBound,
)
from molcrys_kit.kinematics import cell_constraints
from molcrys_kit.kinematics.constraints import (
    ConstraintKind,
    constraint_jacobian,
    constraint_residuals,
)
from molcrys_kit.kinematics.coordinates import KinematicState
from molcrys_kit.kinematics.decomposition import CellPolicy
from molcrys_kit.kinematics.errors import ConstraintError
from molcrys_kit.kinematics.forward import (
    apply_tangent,
    current_lattice,
    tangent_size,
    tangent_slices,
)
from molcrys_kit.kinematics.model import KinematicModel
from molcrys_kit.kinematics.observables import AtomDistance, GeometrySnapshot
from molcrys_kit.kinematics.optimize import (
    SolverStatus,
    TrajectoryObjective,
    optimize_kinematic_states,
)
from molcrys_kit.kinematics.solver import IKProblem, IKStatus, solve_kinematic_ik
from molcrys_kit.kinematics.tasks import ObservableTarget
from molcrys_kit.operations.kinematic_path import path_from_states
from molcrys_kit.structures.crystal import MolecularCrystal

LATTICE = np.array([[8.0, 0, 0], [1.2, 7.2, 0], [0.8, 1.1, 9.0]])
RADIUS = 0.5
STRAIN = np.array([0.04, -0.03, 0.02, 0.05, -0.02, 0.03])
#: Orthonormal frame, not aligned with the Cartesian axes.
FRAME = np.linalg.qr(np.array([[1.0, 0.3, -0.2], [0.1, 1.0, 0.4], [-0.3, 0.2, 1.0]]))[
    0
].T
SHEAR_METRIC = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])  # Frobenius metric of the chart
#: Round-off allowance for closed-form identities of dimensionless strain, in
#: units of the larger of 1 and the compared magnitudes. A handful of floating
#: point operations (a 3 x 3 product, a matrix logarithm) accumulate a few machine
#: epsilons and LAPACK builds differ by about that much, so 64 epsilons (1.4e-14)
#: keeps the identities strict (every scientific effect is orders of magnitude
#: larger) without pinning one platform's last bit.
IDENTITY_EPSILONS = 64


def _identity_atol(*values):
    """Absolute tolerance ``IDENTITY_EPSILONS * eps * max(1, |values|)``."""
    scale = max([1.0, *(float(np.max(np.abs(value))) for value in values)])
    return IDENTITY_EPSILONS * np.finfo(float).eps * scale


def _crystal():
    molecules = [
        Atoms("Na", positions=[[1.0, 2.0, 3.0]]),
        Atoms("Cl", positions=[[4.0, 5.0, 6.0]]),
    ]
    return MolecularCrystal(LATTICE, molecules, pbc=(True, True, True))


@pytest.fixture(scope="module")
def model():
    return KinematicModel.from_structure(_crystal(), cell=CellPolicy(max_strain=RADIUS))


@pytest.fixture(scope="module")
def chart(model):
    return model.cell_chart


def _state(model, strain):
    values = model.reference_state().as_array()
    values[model.layout.slice_for("cell")] = strain
    return model.state_from_array(values)


def _swap_curve(chart, first=(1.2, 0.85, 1.0), second=(0.85, 1.2, 1.0)):
    """Two nodes with equal volume whose lattices differ only in the stretch split."""
    nodes = [
        np.concatenate([np.log(stretch), np.zeros(3)]) for stretch in (first, second)
    ]
    return CellCurve(chart, [0.0, 1.0], nodes)


def _all_members():
    reference = ReferenceCellPath.piecewise_linear(
        [0.0, 1.0], [np.zeros(6), [0.02, 0.01, 0.0, 0.03, 0.0, 0.0]]
    )
    return [
        VolumeRatioBound(0.9, 1.1),
        TotalLogStrainBound(),
        PrincipalStrainBound(-0.1, 0.1),
        ReferenceAxisShear(0.2, axes=FRAME),
        ReferencePathDeviation(reference, 0.1),
    ]


PROGRESS = 0.4


# ---------------------------------------------------------------------------
# What each component measures
# ---------------------------------------------------------------------------


def test_components_measure_what_they_name(chart):
    lattice = chart.lattice(STRAIN)
    tensor = logm(np.linalg.solve(LATTICE, lattice))
    np.testing.assert_allclose(tensor, chart.strain_tensor(STRAIN), atol=1e-12)

    volume = VolumeRatioBound(0.9, 1.1)
    assert np.exp(volume.values(chart, STRAIN)[0]) == pytest.approx(
        np.linalg.det(lattice) / np.linalg.det(LATTICE), rel=1e-12
    )

    assert TotalLogStrainBound().values(chart, STRAIN)[0] == pytest.approx(
        np.linalg.norm(tensor, "fro"), rel=1e-12
    )
    assert TotalLogStrainBound(0.07).radius(chart) == 0.07
    assert TotalLogStrainBound().radius(chart) == chart.max_strain

    principal = PrincipalStrainBound(-0.1, 0.1).values(chart, STRAIN)
    eigenvalues = np.linalg.eigvalsh(tensor)
    np.testing.assert_allclose(principal, [eigenvalues[0], eigenvalues[-1]], atol=1e-12)

    aligned = ReferenceAxisShear(0.2).values(chart, STRAIN)
    np.testing.assert_allclose(aligned, STRAIN[3:], atol=_identity_atol(STRAIN))
    rotated = FRAME @ tensor @ FRAME.T
    expected = [2 * rotated[0, 1], 2 * rotated[0, 2], 2 * rotated[1, 2]]
    np.testing.assert_allclose(
        ReferenceAxisShear(0.2, axes=FRAME).values(chart, STRAIN), expected, atol=1e-12
    )

    reference = ReferenceCellPath.piecewise_linear(
        [0.0, 1.0], [np.zeros(6), np.ones(6) * 0.01]
    )
    deviation = ReferencePathDeviation(reference, 0.1)
    offset = STRAIN - 0.01 * PROGRESS
    assert deviation.values(chart, STRAIN, PROGRESS)[0] == pytest.approx(
        chart.strain_norm(offset), rel=1e-12
    )


@pytest.mark.parametrize("index", range(5))
def test_component_jacobians_match_central_differences(chart, index):
    member = _all_members()[index]
    step = 1e-6
    numeric = np.array(
        [
            (
                member.values(chart, STRAIN + step * axis, PROGRESS)
                - member.values(chart, STRAIN - step * axis, PROGRESS)
            )
            / (2 * step)
            for axis in np.eye(6)
        ]
    ).T
    np.testing.assert_allclose(
        member.value_jacobian(chart, STRAIN, PROGRESS), numeric, atol=1e-8
    )


@pytest.mark.parametrize("index", range(5))
def test_optimizer_constraint_rows_follow_the_protocol(model, chart, index):
    member = _all_members()[index]
    bound = CellKinematicConstraint(member, chart, PROGRESS)
    state = _state(model, STRAIN)
    residual = bound.residual(model, state)
    rows = len(residual)
    assert bound.kind is ConstraintKind.INEQUALITY
    assert len(bound.units) == len(bound.tolerances) == len(bound.labels()) == rows
    assert bound.name == member.name
    assert np.array(residual) == pytest.approx(
        np.array(
            [
                sign * (member.values(chart, STRAIN, PROGRESS)[col] - limit)
                for col, sign, limit in _expected_rows(member, chart)
            ]
        )
    )

    # analytic Jacobian against central differences through apply_tangent
    size = tangent_size(model)
    analytic = constraint_jacobian(model, state, bound)
    step = 1e-6
    numeric = np.zeros((rows, size))
    for column in range(size):
        direction = np.zeros(size)
        direction[column] = step
        plus = bound.residual(model, apply_tangent(model, state, direction))
        minus = bound.residual(model, apply_tangent(model, state, -direction))
        numeric[:, column] = (plus - minus) / (2 * step)
    np.testing.assert_allclose(analytic, numeric, atol=1e-7)
    outside = np.ones(size, dtype=bool)
    outside[tangent_slices(model)["cell"]] = False
    assert not analytic[:, outside].any()


def _expected_rows(member, chart):
    rows = []
    for column, part in enumerate(member.components(chart)):
        if np.isfinite(part.lower):
            rows.append((column, 1.0, part.lower))
        if np.isfinite(part.upper):
            rows.append((column, -1.0, part.upper))
    return rows


def test_residual_is_zero_on_the_bound_and_positive_inside(model, chart):
    bound = CellKinematicConstraint(VolumeRatioBound(0.9, 1.1), chart)
    on_upper = _state(model, [np.log(1.1) / 3] * 3 + [0.0] * 3)
    inside = _state(model, np.zeros(6))
    residual = bound.residual(model, on_upper)
    assert residual[0] > 0 and residual[1] == pytest.approx(
        0.0, abs=_identity_atol(np.log(1.1))
    )
    assert (bound.residual(model, inside) > 0).all()
    assert bound.labels()[0].startswith("log_volume_ratio>=")


def test_optimizer_constraint_rejects_a_foreign_chart_and_a_fixed_cell(model, chart):
    other = type(chart)(2.0 * LATTICE, RADIUS)
    foreign = CellKinematicConstraint(VolumeRatioBound(0.9, 1.1), other)
    with pytest.raises(ConstraintError, match="different cell chart"):
        foreign.residual(model, model.reference_state())
    fixed = KinematicModel.from_structure(_crystal())
    with pytest.raises(ConstraintError, match="variable cell"):
        CellKinematicConstraint(VolumeRatioBound(0.9, 1.1), chart).residual(
            fixed, fixed.reference_state()
        )


# ---------------------------------------------------------------------------
# State check
# ---------------------------------------------------------------------------


def test_check_reports_value_bounds_margin_and_violation(model, chart):
    members = CellConstraintSet.from_model(
        model, [VolumeRatioBound(0.98, 1.02), PrincipalStrainBound(upper=0.05)]
    )
    state = _state(model, [0.03, 0.02, 0.01, 0.0, 0.0, 0.0])
    report = members.check(state)
    assert not report.satisfied
    by_label = {item.label: item for item in report.components}
    volume = by_label["log_volume_ratio"]
    assert volume.value == pytest.approx(0.06)
    assert volume.upper == pytest.approx(math.log(1.02))
    assert volume.margin == pytest.approx(math.log(1.02) - 0.06)
    assert volume.violation == pytest.approx(0.06 - math.log(1.02))
    assert not volume.satisfied
    principal = by_label["principal_strain_max"]
    assert principal.value == pytest.approx(0.03) and principal.satisfied
    assert principal.lower == -math.inf
    assert report.violated() == (volume,)
    assert report.max_violation == pytest.approx(volume.violation)
    assert by_label["log_strain_norm"].satisfied  # the chart's own ball is reported too

    json.dumps(report.to_dict())  # infinite bounds serialise as null
    assert principal.to_dict()["lower"] is None
    assert report.to_dict()["components"][0]["constraint"] == "volume_ratio"


def test_check_tolerance_sets_the_satisfied_flag_only(model):
    members = CellConstraintSet.from_model(model, [VolumeRatioBound(0.98, 1.02)])
    strain = [math.log(1.02) / 3 + 1e-10] * 3 + [0.0] * 3
    assert not members.check(strain).satisfied
    relaxed = members.check(strain, tolerance=1e-8)
    assert relaxed.satisfied and relaxed.max_violation == pytest.approx(3e-10, rel=1e-3)


def test_check_accepts_a_state_a_strain_and_a_lattice(model, chart):
    members = CellConstraintSet.from_model(model, [VolumeRatioBound(0.98, 1.02)])
    bare = CellConstraintSet(chart, [VolumeRatioBound(0.98, 1.02)])
    reports = [
        members.check(_state(model, STRAIN)),
        members.check(STRAIN),
        members.check(chart.lattice(STRAIN)),
        bare.check(STRAIN),
    ]
    for other in reports[1:]:
        assert [item.value for item in other.components] == pytest.approx(
            [item.value for item in reports[0].components]
        )
    with pytest.raises(ConstraintError, match="model-bound"):
        bare.check(_state(model, STRAIN))
    with pytest.raises(ConstraintError, match="shape"):
        members.check(np.zeros(5))


def test_a_reference_path_constraint_needs_the_progress_of_its_state(model, chart):
    reference = ReferenceCellPath.piecewise_linear(
        [0.0, 1.0], [np.zeros(6), [0.05, 0, 0, 0, 0, 0]]
    )
    members = CellConstraintSet.from_model(
        model, [ReferencePathDeviation(reference, 0.01)]
    )
    state = _state(model, [0.02, 0, 0, 0, 0, 0])
    with pytest.raises(ConstraintError, match="progress"):
        members.check(state)
    assert members.check(state, progress=0.4).satisfied
    assert not members.check(state, progress=0.9).satisfied
    with pytest.raises(ConstraintError, match="progress"):
        members.kinematic_constraints()
    (bound,) = members.kinematic_constraints(progress=0.4)
    assert "progress 0.4" in bound.describe()
    assert (bound.residual(model, state) > 0).all()


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------


def _feasible_near(members, chart, center, rng, count=6000, scale=0.03, progress=None):
    cloud = center + rng.normal(0.0, scale, (count, 6))
    return np.array(
        [
            point
            for point in cloud
            if members.check(point, progress=progress, tolerance=0.0).satisfied
        ]
    )


def _is_nearest(
    members, chart, start, projected, rng, progress=None, tolerance=1e-9, scale=0.03
):
    """Variational inequality ``<x - p, q - p> <= 0`` against feasible points near ``p``."""
    witnesses = _feasible_near(
        members, chart, projected, rng, scale=scale, progress=progress
    )
    assert len(witnesses) >= 30  # enough feasible neighbours for the inequality to bite
    return (
        float(np.max((witnesses - projected) @ SHEAR_METRIC @ (start - projected)))
        <= tolerance
    )


@pytest.mark.parametrize(
    "member,start",
    [
        (VolumeRatioBound(0.98, 1.02), [0.06, 0.02, 0.01, 0.02, 0.0, 0.0]),
        (VolumeRatioBound(0.98, 1.02), [-0.05, -0.03, 0.0, 0.0, 0.01, 0.0]),
        (TotalLogStrainBound(0.05), [0.06, -0.04, 0.02, 0.05, 0.0, 0.0]),
        (PrincipalStrainBound(-0.04, 0.04), [0.09, -0.07, 0.01, 0.05, 0.03, 0.0]),
        (PrincipalStrainBound(upper=0.02), [0.09, -0.07, 0.01, 0.05, 0.03, 0.0]),
        (ReferenceAxisShear(0.03), [0.01, 0.0, 0.0, 0.08, -0.05, 0.01]),
        (
            ReferenceAxisShear((0.01, 0.04), axes=FRAME),
            [0.01, 0.0, 0.0, 0.08, -0.05, 0.01],
        ),
    ],
)
def test_a_single_violated_constraint_projects_exactly_to_the_nearest_point(
    model, chart, member, start
):
    rng = np.random.default_rng(7)
    members = CellConstraintSet(chart, [member], include_chart_bound=False)
    start = np.array(start, dtype=float)
    result = members.project(start)
    assert result.status is ProjectionStatus.EXACT and result.reached
    assert result.active == (member.name,)
    assert result.max_violation <= 1e-12
    assert members.check(result.strain, tolerance=1e-12).satisfied
    assert result.distance == pytest.approx(chart.strain_norm(result.strain - start))
    assert result.distance > 0
    assert _is_nearest(members, chart, start, result.strain, rng)
    again = members.project(result.strain)
    assert again.status is ProjectionStatus.UNCHANGED and again.iterations == 0
    np.testing.assert_array_equal(again.strain, result.strain)


def test_the_reference_deviation_projects_onto_a_ball_around_the_reference(chart):
    reference = ReferenceCellPath.piecewise_linear(
        [0.0, 1.0], [np.zeros(6), [0.06, 0.0, 0.0, 0.0, 0.0, 0.0]]
    )
    member = ReferencePathDeviation(reference, 0.02)
    members = CellConstraintSet(chart, [member], include_chart_bound=False)
    start = np.array([0.0, 0.05, 0.0, 0.0, 0.0, 0.0])
    result = members.project(start, progress=0.5)
    center = np.array([0.03, 0, 0, 0, 0, 0])
    assert result.status is ProjectionStatus.EXACT
    assert chart.strain_norm(result.strain - center) == pytest.approx(0.02, abs=1e-12)
    direction = start - center
    np.testing.assert_allclose(
        result.strain - center,
        direction * 0.02 / chart.strain_norm(direction),
        atol=1e-12,
    )
    assert _is_nearest(
        members,
        chart,
        start,
        result.strain,
        np.random.default_rng(3),
        progress=0.5,
        scale=0.01,
    )


def test_composed_constraints_project_by_alternating_projection(chart):
    rng = np.random.default_rng(11)
    members = CellConstraintSet(
        chart,
        [
            VolumeRatioBound(0.98, 1.02),
            PrincipalStrainBound(-0.05, 0.05),
            ReferenceAxisShear(0.04),
        ],
        include_chart_bound=False,
    )
    start = np.array([0.12, 0.05, -0.03, 0.10, -0.08, 0.06])
    result = members.project(start)
    assert result.status is ProjectionStatus.CONVERGED and result.reached
    assert result.iterations > 1 and len(result.active) >= 2
    assert result.max_violation <= 1e-9
    assert members.check(result.strain, tolerance=1e-9).satisfied
    assert _is_nearest(members, chart, start, result.strain, rng, tolerance=1e-6)
    payload = result.to_dict()
    assert payload["status"] == "converged" and payload["reached"] is True
    json.dumps(payload)


def test_projection_reports_when_no_feasible_point_was_reached(chart):
    members = CellConstraintSet(
        chart,
        [TotalLogStrainBound(0.1), VolumeRatioBound(1.5, 1.6)],
        include_chart_bound=False,
    )
    # ln(1.5) / sqrt(3) > 0.1: the two sets do not intersect.
    result = members.project(np.zeros(6), max_iterations=60)
    assert result.status is ProjectionStatus.UNREACHED
    assert not result.reached and result.iterations == 60
    assert result.max_violation > 1e-3
    assert not members.check(result.strain).satisfied
    assert result.to_dict()["reached"] is False


def test_projection_of_a_kinematic_state_replaces_only_the_cell_block(model, chart):
    members = CellConstraintSet.from_model(model, [VolumeRatioBound(0.98, 1.02)])
    block = model.layout.slice_for("cell")
    shift = np.zeros(tangent_size(model))
    shift[0] = 0.1  # a root coordinate, so the other blocks differ from the reference
    moved = apply_tangent(model, model.reference_state(), shift)
    positions = moved.as_array()
    positions[block] = [0.06, 0.02, 0.01, 0.02, 0.0, 0.0]
    state = model.state_from_array(positions)
    assert not np.array_equal(
        state.values[: block.start], model.reference_state().values[: block.start]
    )
    result = members.project(state)
    assert isinstance(result.state, KinematicState)
    outside = np.ones(positions.size, dtype=bool)
    outside[block] = False
    np.testing.assert_array_equal(result.state.values[outside], state.values[outside])
    np.testing.assert_array_equal(result.state.values[block], result.strain)
    np.testing.assert_array_equal(
        state.values[block], [0.06, 0.02, 0.01, 0.02, 0.0, 0.0]
    )
    assert members.project(STRAIN).state is None


def test_the_chart_ball_is_part_of_the_default_set(model, chart):
    members = CellConstraintSet(chart, [VolumeRatioBound(0.5, 2.0)])
    assert members.constraints[-1].name == "chart_max_strain"
    far = np.array([0.6, 0.0, 0.0, 0.0, 0.0, 0.0])
    report = members.check(far)
    assert [item.constraint for item in report.violated()] == ["chart_max_strain"]
    result = members.project(far)
    assert chart.strain_norm(result.strain) == pytest.approx(RADIUS, abs=1e-12)
    # the optimizers enforce the ball themselves, so it is not duplicated by default
    names = [bound.name for bound in members.kinematic_constraints()]
    assert names == ["volume_ratio"]
    with_ball = [
        bound.name for bound in members.kinematic_constraints(include_chart_bound=True)
    ]
    assert with_ball == ["volume_ratio", "chart_max_strain"]


# ---------------------------------------------------------------------------
# The existing optimizers consume the constraints unchanged
# ---------------------------------------------------------------------------


def test_ik_stops_a_soft_target_at_the_constraint_and_refuses_a_hard_one(model):
    cell = tangent_slices(model)["cell"]
    observable = AtomDistance(
        model.atom_ids[0], model.atom_ids[0], image_shift=(1, 1, 0)
    )
    beyond = _state(model, [0, 0, 0, 0.2, 0, 0])
    target = observable.value(GeometrySnapshot.from_state(model, beyond))
    members = CellConstraintSet.from_model(
        model, [ReferenceAxisShear((-0.1, 0.1), pairs=((0, 1),))]
    )
    constraints = members.kinematic_constraints()

    def solve(mode, constraints):
        task = ObservableTarget(observable, target, tolerance=1e-8, mode=mode)
        problem = IKProblem(
            model,
            model.reference_state(),
            tasks=(task,) if mode == "hard" else (),
            objectives=(task,) if mode == "soft" else (),
            constraints=constraints,
            active_dofs=(cell.start + 3,),
        )
        return solve_kinematic_ik(problem)

    free = solve("soft", ())
    bounded = solve("soft", constraints)
    assert free.accepted and free.state.values[model.layout.slice_for("cell")][
        3
    ] == pytest.approx(0.2, abs=1e-6)
    assert bounded.accepted
    assert bounded.state.values[model.layout.slice_for("cell")][3] == pytest.approx(
        0.1, abs=1e-6
    )
    assert members.check(bounded.state, tolerance=1e-6).satisfied
    assert solve("hard", ()).accepted
    refused = solve("hard", constraints)
    assert refused.status is IKStatus.CONSTRAINT_VIOLATION and not refused.accepted


def test_trajectory_optimizer_enforces_the_constraint_on_free_frames(model):
    members = CellConstraintSet.from_model(model, [VolumeRatioBound(0.98, 1.02)])
    constraints = members.kinematic_constraints()
    objective = TrajectoryObjective(w_contact=0)
    reference = model.reference_state()
    inflated = _state(model, [0.05, 0.05, 0.0, 0.0, 0.0, 0.0])

    restored = optimize_kinematic_states(
        model,
        (reference, inflated, reference),
        objective=objective,
        constraints=constraints,
    )
    assert restored.status is SolverStatus.CONVERGED
    for state in restored.states:
        assert all(
            not r.violated() for r in constraint_residuals(model, state, constraints)
        )
    assert members.check(restored.states[1], tolerance=1e-7).satisfied

    # a frozen end frame that already violates cannot be repaired and is reported as such
    refused = optimize_kinematic_states(
        model,
        (reference, inflated, inflated),
        objective=objective,
        constraints=constraints,
    )
    assert refused.status is SolverStatus.INFEASIBLE_CONSTRAINTS


def test_the_path_validator_checks_the_constraints_at_the_stored_states(model, chart):
    curve = _swap_curve(chart)
    members = CellConstraintSet.from_model(model, [VolumeRatioBound(0.96, 1.03)])
    states = [_state(model, strain) for strain in curve.strains]
    path = path_from_states(model, states, lambdas=[0.0, 1.0])
    report = validate_kinematic_path(
        path,
        constraints=members.kinematic_constraints(),
        checks=("constraint_satisfaction",),
    )
    assert report.check("constraint_satisfaction").passed
    # ... which is the control-node scope: the lattice chord between the same states fails
    scoped = members.check_path(path)
    assert scoped.accepted(AcceptanceScope.CONTROL_NODES)
    assert not scoped.accepted(AcceptanceScope.DERIVED_CHORDS)


# ---------------------------------------------------------------------------
# Three acceptance scopes: the same constraint, different conclusions
# ---------------------------------------------------------------------------


def _volume_set(chart):
    return CellConstraintSet(
        chart, [VolumeRatioBound(0.96, 1.03)], include_chart_bound=False
    )


def test_volume_bound_is_met_at_the_nodes_on_the_curve_and_on_log_chords_but_not_on_lattice_chords(
    chart,
):
    curve = _swap_curve(chart)
    report = _volume_set(chart).check_path(curve)
    name = "volume_ratio"
    nodes = report.verdict(name, AcceptanceScope.CONTROL_NODES)
    curve_verdict = report.verdict(name, AcceptanceScope.CONTINUOUS_CURVE)
    log_chord = report.verdict(
        name, AcceptanceScope.DERIVED_CHORDS, ChordChart.LOG_STRAIN
    )
    lattice_chord = report.verdict(
        name, AcceptanceScope.DERIVED_CHORDS, ChordChart.LATTICE
    )

    assert (nodes.status, nodes.evidence) == (
        VerdictStatus.SATISFIED,
        EvidenceKind.NODES,
    )
    assert nodes.evaluations == 2
    assert nodes.worst_margin == pytest.approx(math.log(1.03) - math.log(1.02))
    assert (curve_verdict.status, curve_verdict.evidence) == (
        VerdictStatus.SATISFIED,
        EvidenceKind.ANALYTIC,
    )
    assert curve_verdict.worst_margin == pytest.approx(nodes.worst_margin)
    assert (log_chord.status, log_chord.evidence) == (
        VerdictStatus.SATISFIED,
        EvidenceKind.ANALYTIC,
    )

    # det of the lattice chord is ab + t (1 - t) (a - b)^2 for diagonal nodes (a, b, 1) and (b, a, 1)
    peak = 1.2 * 0.85 + 0.25 * (1.2 - 0.85) ** 2
    assert (lattice_chord.status, lattice_chord.evidence) == (
        VerdictStatus.VIOLATED,
        EvidenceKind.ANALYTIC,
    )
    assert lattice_chord.worst_margin == pytest.approx(
        math.log(1.03) - math.log(peak), abs=1e-9
    )
    assert lattice_chord.worst_progress == pytest.approx(0.5, abs=1e-6)
    assert lattice_chord.worst_component == "log_volume_ratio"
    assert not lattice_chord.established

    # the volume along the lattice chord, evaluated densely, agrees with the exact extremum
    first, second = (chart.lattice(strain) for strain in curve.strains)
    ratios = [
        np.linalg.det((1 - t) * first + t * second) / np.linalg.det(LATTICE)
        for t in np.linspace(0.0, 1.0, 20001)
    ]
    assert max(ratios) == pytest.approx(peak, rel=1e-12)

    assert report.accepted(AcceptanceScope.CONTROL_NODES)
    assert report.accepted(AcceptanceScope.CONTINUOUS_CURVE)
    assert not report.accepted(AcceptanceScope.DERIVED_CHORDS)
    only_log = _volume_set(chart).check_path(curve, chords=[ChordChart.LOG_STRAIN])
    assert only_log.accepted(AcceptanceScope.DERIVED_CHORDS)


def test_every_verdict_names_its_scope_and_what_it_does_not_imply(chart):
    report = _volume_set(chart).check_path(_swap_curve(chart))
    nodes, curve, log_chord, lattice_chord = report.verdicts
    assert nodes.scope is AcceptanceScope.CONTROL_NODES
    assert set(nodes.not_implied) == {"continuous_curve", "derived_chords"}
    assert "control nodes" in nodes.claim
    assert curve.scope is AcceptanceScope.CONTINUOUS_CURVE
    assert curve.not_implied == ("derived_chords",)
    assert "native log-strain curve" in curve.claim
    assert {log_chord.chart, lattice_chord.chart} == {
        ChordChart.LOG_STRAIN,
        ChordChart.LATTICE,
    }
    for chord in (log_chord, lattice_chord):
        assert "derived_chords_in_other_charts" in chord.not_implied
        assert "continuous_curve" in chord.not_implied
        assert chord.chart.value in chord.claim
    payload = json.loads(json.dumps(report.to_dict()))
    assert [item["scope"] for item in payload["verdicts"]] == [
        "control_nodes",
        "continuous_curve",
        "derived_chords",
        "derived_chords",
    ]
    assert [item["chart"] for item in payload["verdicts"]] == [
        None,
        None,
        "log_strain",
        "lattice",
    ]
    assert all(item["claim"] and item["not_implied"] for item in payload["verdicts"])


def test_scopes_and_chords_can_be_selected(chart):
    members = _volume_set(chart)
    curve = _swap_curve(chart)
    nodes_only = members.check_path(curve, scopes=[AcceptanceScope.CONTROL_NODES])
    assert [item.scope for item in nodes_only.verdicts] == [
        AcceptanceScope.CONTROL_NODES
    ]
    chords = members.check_path(
        curve, scopes=[AcceptanceScope.DERIVED_CHORDS], chords=[ChordChart.LATTICE]
    )
    assert [item.chart for item in chords.verdicts] == [ChordChart.LATTICE]
    assert nodes_only.select(AcceptanceScope.CONTINUOUS_CURVE) == ()
    assert not nodes_only.accepted(
        AcceptanceScope.CONTINUOUS_CURVE
    )  # nothing was verified
    with pytest.raises(KeyError):
        nodes_only.verdict("volume_ratio", AcceptanceScope.CONTINUOUS_CURVE)


def test_a_node_pass_does_not_cover_a_reference_path_excursion_between_nodes(chart):
    # The curve is the native chord 0 -> s1; the reference touches both nodes but
    # leaves the chord in between, so the deviation is zero at every node.
    end = np.array([0.04, 0.0, 0.0, 0.0, 0.0, 0.0])
    curve = CellCurve(chart, [0.0, 1.0], [np.zeros(6), end])
    midpoint = end / 2 + np.array([0.0, 0.0, 0.12, 0.0, 0.0, 0.0])
    reference = ReferenceCellPath.piecewise_linear(
        [0.0, 0.5, 1.0], [np.zeros(6), midpoint, end]
    )
    members = CellConstraintSet(
        chart, [ReferencePathDeviation(reference, 0.05)], include_chart_bound=False
    )
    report = members.check_path(curve)
    name = "reference_path_deviation"
    nodes = report.verdict(name, AcceptanceScope.CONTROL_NODES)
    along = report.verdict(name, AcceptanceScope.CONTINUOUS_CURVE)
    assert (
        nodes.status is VerdictStatus.SATISFIED
        and nodes.worst_margin == pytest.approx(0.05)
    )
    assert along.status is VerdictStatus.VIOLATED
    assert (
        along.evidence is EvidenceKind.ANALYTIC
    )  # the reference knot at 0.5 is a breakpoint
    assert along.worst_progress == pytest.approx(0.5)
    assert along.worst_margin == pytest.approx(0.05 - 0.12)
    # a reference that follows the curve's own nodes is met everywhere, with a proof
    same = ReferenceCellPath.from_curve(curve)
    followed = CellConstraintSet(
        chart, [ReferencePathDeviation(same, 0.05)], include_chart_bound=False
    ).check_path(curve)
    assert all(
        item.status is VerdictStatus.SATISFIED
        for item in followed.verdicts
        if item.chart is not ChordChart.LATTICE
    )


def test_a_curve_beyond_the_nodes_is_judged_by_sampling_while_the_log_chord_is_proved(
    chart,
):
    end = np.array([0.04, 0.0, 0.0, 0.0, 0.0, 0.0])

    def bulging(progress):
        return end * progress + np.array(
            [0.0, 0.0, 0.12 * math.sin(math.pi * progress), 0.0, 0.0, 0.0]
        )

    curve = CellCurve(chart, [0.0, 1.0], [np.zeros(6), end], function=bulging)
    assert not curve.is_native
    members = CellConstraintSet(
        chart, [TotalLogStrainBound(0.1)], include_chart_bound=False
    )
    report = members.check_path(curve)
    name = "total_log_strain"
    nodes = report.verdict(name, AcceptanceScope.CONTROL_NODES)
    along = report.verdict(name, AcceptanceScope.CONTINUOUS_CURVE)
    log_chord = report.verdict(
        name, AcceptanceScope.DERIVED_CHORDS, ChordChart.LOG_STRAIN
    )
    assert nodes.status is VerdictStatus.SATISFIED
    assert (
        log_chord.status is VerdictStatus.SATISFIED
        and log_chord.evidence is EvidenceKind.ANALYTIC
    )
    assert (
        along.status is VerdictStatus.VIOLATED
        and along.evidence is EvidenceKind.SAMPLED
    )
    # The sampled worst point is the best grid point, so it is judged against the true
    # maximiser of the strain norm (found independently of the sampling, near 0.5056)
    # within the gap the verdict itself reports, not against one particular grid point.
    true_peak = minimize_scalar(
        lambda progress: -chart.strain_norm(bulging(progress)),
        bounds=(0.4, 0.6),
        method="bounded",
        options={"xatol": 1e-10},
    ).x
    assert 0.5 < true_peak < 0.51
    assert along.sampling["max_gap_declared"] == pytest.approx(0.05)
    assert abs(along.worst_progress - true_peak) <= along.sampling["max_gap_realized"]
    # still a violation, and never worse than the true maximum of the strain norm
    deepest = 0.1 - chart.strain_norm(bulging(true_peak))
    assert deepest - _identity_atol() <= along.worst_margin < 0.0


def test_a_sampled_pass_says_nothing_between_its_samples(chart):
    narrow = np.array([0.0, 0.0, 0.12, 0.0, 0.0, 0.0])

    def spike(progress):
        return narrow * math.exp(-0.5 * ((progress - 0.5125) / 0.002) ** 2)

    curve = CellCurve(chart, [0.0, 1.0], [np.zeros(6), np.zeros(6)], function=spike)
    members = CellConstraintSet(
        chart, [TotalLogStrainBound(0.1)], include_chart_bound=False
    )
    coarse = members.check_path(
        curve, scopes=[AcceptanceScope.CONTINUOUS_CURVE]
    ).verdicts[0]
    assert coarse.status is VerdictStatus.SAMPLED_SATISFIED
    assert coarse.evidence is EvidenceKind.SAMPLED and not coarse.established
    assert "between_samples" in coarse.not_implied
    # The declared gap and tolerance are echoed back unchanged. How the grid is cut
    # is not a contract: the realized gap may be smaller than declared (and one
    # round-off above it when the declared gap does not divide the span exactly),
    # and the sample count follows from the span, never from how 1 / 0.05 rounds.
    assert coarse.sampling["max_gap_declared"] == 0.05
    assert coarse.sampling["tolerance"] == 1e-12
    realized = coarse.sampling["max_gap_realized"]
    assert 0.0 < realized <= 0.05 * (1.0 + _identity_atol())
    # 20 gaps of at most 0.05 are needed to cover [0, 1], hence 21 samples at least
    # (the 1e-9 keeps the integer 20 from becoming 21 through a rounded quotient)
    assert coarse.evaluations >= math.ceil(1.0 / 0.05 - 1e-9) + 1
    assert "nothing is established between those samples" in coarse.claim
    assert "0.05" in coarse.claim
    fine = members.check_path(
        curve,
        scopes=[AcceptanceScope.CONTINUOUS_CURVE],
        sampling=SamplingSpec(max_gap=0.001, tolerance=1e-9),
    ).verdicts[0]
    assert fine.status is VerdictStatus.VIOLATED
    assert abs(fine.worst_progress - 0.5125) <= 0.001
    assert fine.sampling["tolerance"] == 1e-9
    assert (
        members.check_path(curve, scopes=[AcceptanceScope.CONTINUOUS_CURVE]).accepted(
            AcceptanceScope.CONTINUOUS_CURVE
        )
        is False
    )
    assert members.check_path(
        curve, scopes=[AcceptanceScope.CONTINUOUS_CURVE]
    ).accepted(AcceptanceScope.CONTINUOUS_CURVE, allow_sampled=True)


def test_lattice_chords_of_non_volume_constraints_are_sampled_not_proved(chart):
    curve = _swap_curve(chart)
    members = CellConstraintSet(
        chart, [PrincipalStrainBound(upper=0.25)], include_chart_bound=False
    )
    report = members.check_path(curve)
    lattice = report.verdict(
        "principal_strain", AcceptanceScope.DERIVED_CHORDS, ChordChart.LATTICE
    )
    assert lattice.evidence is EvidenceKind.SAMPLED
    assert lattice.status is VerdictStatus.SAMPLED_SATISFIED and not lattice.established
    assert lattice.sampling["max_gap_realized"] <= 0.05
    # the log chords of the same constraint are proved
    log = report.verdict(
        "principal_strain", AcceptanceScope.DERIVED_CHORDS, ChordChart.LOG_STRAIN
    )
    assert (
        log.status is VerdictStatus.SATISFIED and log.evidence is EvidenceKind.ANALYTIC
    )
    assert report.accepted(AcceptanceScope.DERIVED_CHORDS, allow_sampled=True)
    assert not report.accepted(AcceptanceScope.DERIVED_CHORDS)


def test_a_lattice_chord_reference_cannot_be_certified_on_the_log_strain_curve(chart):
    curve = _swap_curve(chart)
    lattices = [chart.lattice(strain) for strain in curve.strains]
    reference = ReferenceCellPath.lattice_chords(chart, [0.0, 1.0], lattices)
    assert reference.breakpoints is None
    members = CellConstraintSet(
        chart, [ReferencePathDeviation(reference, 0.01)], include_chart_bound=False
    )
    report = members.check_path(curve)
    name = "reference_path_deviation"
    nodes = report.verdict(name, AcceptanceScope.CONTROL_NODES)
    along = report.verdict(name, AcceptanceScope.CONTINUOUS_CURVE)
    assert nodes.status is VerdictStatus.SATISFIED
    assert (
        along.evidence is EvidenceKind.SAMPLED
    )  # no analytic knots: sampled even on a native curve
    assert (
        along.status is VerdictStatus.VIOLATED
    )  # the two charts' midpoints differ by ~0.02
    assert along.worst_progress == pytest.approx(0.5, abs=0.03)
    assert along.worst_margin < -0.005
    lenient = CellConstraintSet(
        chart, [ReferencePathDeviation(reference, 0.05)], include_chart_bound=False
    ).check_path(curve)
    assert (
        lenient.verdict(name, AcceptanceScope.CONTINUOUS_CURVE).status
        is VerdictStatus.SAMPLED_SATISFIED
    )
    # each verdict agrees with the strain of the lattice chord that the reference draws
    midpoint = chart.strain_from_lattice(0.5 * (lattices[0] + lattices[1]))
    np.testing.assert_allclose(
        reference.strain_at(0.5), midpoint, atol=_identity_atol(midpoint)
    )


def test_a_path_with_a_variable_cell_can_be_checked_directly(model, chart):
    states = [
        _state(model, np.zeros(6)),
        _state(model, [0.02, 0.01, 0.0, 0.01, 0.0, 0.0]),
        _state(model, [0.0, 0.03, 0.02, 0.0, 0.02, 0.0]),
    ]
    path = path_from_states(model, states, lambdas=[0.0, 0.3, 1.0])
    curve = CellCurve.from_path(path)
    cell = model.layout.slice_for("cell")
    np.testing.assert_allclose(
        curve.progress, [float(value) for value in path.control_progress]
    )
    for progress in (0.0, 0.1, 0.3, 0.55, 1.0):
        on_path = path.evaluate(progress).values[cell]
        np.testing.assert_allclose(
            curve.strain_at(progress), on_path, atol=_identity_atol(on_path)
        )
    members = CellConstraintSet.from_model(model, [VolumeRatioBound(0.9, 1.1)])
    direct = members.check_path(path)
    assert direct.to_dict() == members.check_path(curve).to_dict()
    with pytest.raises(ConstraintError, match="variable cell"):
        CellCurve.from_path(
            SimpleNamespace(model=KinematicModel.from_structure(_crystal()))
        )
    with pytest.raises(ConstraintError, match="outside the curve span"):
        curve.strain_at(1.5)


def test_a_curve_and_a_set_must_share_the_chart(chart):
    other = type(chart)(2.0 * LATTICE, RADIUS)
    with pytest.raises(ConstraintError, match="different cell charts"):
        _volume_set(chart).check_path(_swap_curve(other))


# ---------------------------------------------------------------------------
# Construction and the public surface
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "build,message",
    [
        (lambda: VolumeRatioBound(1.1, 0.9), "positive, finite and increasing"),
        (lambda: VolumeRatioBound(0.0, 1.0), "positive, finite and increasing"),
        (lambda: VolumeRatioBound(0.9, math.inf), "positive, finite and increasing"),
        (lambda: TotalLogStrainBound(-1.0), "non-negative"),
        (lambda: PrincipalStrainBound(), "finite lower or upper"),
        (lambda: PrincipalStrainBound(0.1, 0.1), "increasing"),
        (lambda: ReferenceAxisShear(-0.1), "magnitude"),
        (lambda: ReferenceAxisShear(0.1, pairs=((1, 0),)), "pairs"),
        (lambda: ReferenceAxisShear(0.1, pairs=((0, 1), (0, 1))), "pairs"),
        (lambda: ReferenceAxisShear(0.1, axes=2.0 * np.eye(3)), "orthonormal"),
        (lambda: ReferencePathDeviation(None, 0.1), "ReferenceCellPath"),
        (
            lambda: ReferencePathDeviation(
                ReferenceCellPath.piecewise_linear([0, 1], np.zeros((2, 6))), -1.0
            ),
            "non-negative",
        ),
        (
            lambda: ReferenceCellPath.piecewise_linear([0.0], np.zeros((1, 6))),
            "at least two",
        ),
        (
            lambda: ReferenceCellPath.piecewise_linear([0.0, 1.0], np.zeros((2, 5))),
            "shape",
        ),
        (lambda: SamplingSpec(max_gap=0.0), "max_gap"),
        (lambda: SamplingSpec(tolerance=-1.0), "tolerance"),
    ],
)
def test_invalid_declarations_are_refused(build, message):
    with pytest.raises(ConstraintError, match=message):
        build()


def test_set_construction_is_validated(chart):
    with pytest.raises(ConstraintError, match="at least one"):
        CellConstraintSet(chart, [], include_chart_bound=False)
    with pytest.raises(ConstraintError, match="unique"):
        CellConstraintSet(
            chart, [VolumeRatioBound(0.9, 1.1), VolumeRatioBound(0.8, 1.2)]
        )
    with pytest.raises(ConstraintError, match="CellChart"):
        CellConstraintSet(None, [VolumeRatioBound(0.9, 1.1)])
    with pytest.raises(ConstraintError, match="CellDeformationConstraint"):
        CellConstraintSet(chart, [object()])
    with pytest.raises(ConstraintError, match="variable cell"):
        CellConstraintSet.from_model(
            KinematicModel.from_structure(_crystal()), [VolumeRatioBound(0.9, 1.1)]
        )
    renamed = CellConstraintSet(
        chart,
        [VolumeRatioBound(0.9, 1.1), VolumeRatioBound(0.8, 1.2, name="wide_volume")],
    )
    assert [item.name for item in renamed.constraints] == [
        "volume_ratio",
        "wide_volume",
        "chart_max_strain",
    ]
    extended = renamed.with_constraints(TotalLogStrainBound(0.2, name="tight"))
    assert [item.name for item in extended.constraints][-2:] == [
        "tight",
        "chart_max_strain",
    ]
    assert "volume ratio in [0.9, 1.1]" in extended.describe()


def test_reference_paths_validate_their_span(chart):
    reference = ReferenceCellPath.piecewise_linear(
        [0.0, 1.0], [np.zeros(6), np.ones(6) * 0.01]
    )
    np.testing.assert_allclose(reference.strain_at(0.5), np.ones(6) * 0.005)
    with pytest.raises(ConstraintError, match="outside the reference path span"):
        reference.strain_at(1.2)
    with pytest.raises(ConstraintError, match="callable"):
        ReferenceCellPath(None, (0.0, 1.0))
    with pytest.raises(ConstraintError, match="increasing span"):
        ReferenceCellPath(lambda value: np.zeros(6), (1.0, 0.0))


def test_new_public_names_are_exported_from_the_kinematics_package():
    import molcrys_kit.kinematics as kinematics

    assert set(cell_constraints.__all__) <= set(kinematics.__all__)
    for name in cell_constraints.__all__:
        assert getattr(kinematics, name) is getattr(cell_constraints, name)
    assert issubclass(VolumeRatioBound, CellDeformationConstraint)


def test_volume_stretch_axes_are_an_orthonormal_basis_led_by_the_isotropic_direction():
    axes = cell_constraints.VOLUME_STRETCH_AXES
    tolerance = _identity_atol(axes)
    np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=tolerance)
    np.testing.assert_allclose(axes[:, 0], np.ones(3) / math.sqrt(3.0), atol=tolerance)
    np.testing.assert_allclose(axes[:, 1:].sum(axis=0), [0.0, 0.0], atol=tolerance)


def test_acceptance_rejects_a_non_finite_tolerance(chart):
    """NaN must not compare false and report a violated state as acceptable."""
    members = CellConstraintSet(
        chart, [VolumeRatioBound(0.5, 0.9)], include_chart_bound=False
    )
    violated = np.zeros(6)
    for bad in (float("nan"), float("inf"), float("-inf"), -1e-8):
        with pytest.raises(ConstraintError, match="tolerance"):
            members.project(violated, tolerance=bad)
        with pytest.raises(ConstraintError, match="tolerance"):
            members.check(violated, tolerance=bad)
        with pytest.raises(ConstraintError, match="tolerance"):
            members.check_path(
                _swap_curve(chart), sampling=SamplingSpec(), tolerance=bad
            )
    with pytest.raises(ConstraintError, match="tolerance"):
        VolumeRatioBound(0.5, 0.9).accepts_trace(0.0, tolerance=float("nan"))
    for bad in (
        0,
        -1,
        True,
        np.bool_(True),
        1.5,
        float("inf"),
        float("-inf"),
        np.float64(2.0),
    ):
        with pytest.raises(ConstraintError, match="max_iterations"):
            members.project(violated, max_iterations=bad)
    assert members.project(violated, max_iterations=np.int64(8)).status is not None

    projected = members.project(violated, tolerance=1e-9)
    assert projected.status is not ProjectionStatus.UNCHANGED
    nodes = members.check_path(
        _swap_curve(chart), sampling=SamplingSpec(), tolerance=1e-9
    ).verdict("volume_ratio", AcceptanceScope.CONTROL_NODES)
    assert nodes.status is VerdictStatus.VIOLATED


def test_current_lattice_of_a_projected_state_satisfies_the_volume_bound(model):
    members = CellConstraintSet.from_model(model, [VolumeRatioBound(0.98, 1.02)])
    result = members.project(_state(model, [0.06, 0.02, 0.01, 0.02, 0.0, 0.0]))
    ratio = np.linalg.det(current_lattice(model, result.state)) / np.linalg.det(LATTICE)
    assert ratio == pytest.approx(1.02, abs=1e-10)


@pytest.mark.parametrize("bad", [True, np.bool_(True), "1e-9", None])
def test_a_boolean_or_non_number_is_never_read_as_a_tolerance(chart, bad):
    """``float(True)`` is 1.0, which would accept this violated state."""
    members = CellConstraintSet(
        chart, [VolumeRatioBound(0.96, 1.03)], include_chart_bound=False
    )
    violated = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert not members.check(violated).satisfied
    with pytest.raises(ConstraintError, match="tolerance"):
        SamplingSpec(tolerance=bad)
    with pytest.raises(ConstraintError, match="tolerance"):
        CellKinematicConstraint(VolumeRatioBound(0.96, 1.03), chart, tolerance=bad)
    if bad is None:
        return  # None means the default tolerance for check and project
    with pytest.raises(ConstraintError, match="tolerance"):
        members.check(violated, tolerance=bad)
    with pytest.raises(ConstraintError, match="tolerance"):
        members.project(violated, tolerance=bad)
    with pytest.raises(ConstraintError, match="tolerance"):
        members.check_path(_swap_curve(chart), tolerance=bad)


@pytest.mark.parametrize(
    "build",
    [
        lambda: SamplingSpec(max_gap=True),
        lambda: VolumeRatioBound(True, 2.0),
        lambda: TotalLogStrainBound(True),
        lambda: PrincipalStrainBound(upper=np.bool_(True)),
        lambda: ReferenceAxisShear(True),
        lambda: ReferenceAxisShear((False, 0.1)),
        lambda: ReferencePathDeviation(
            ReferenceCellPath.piecewise_linear([0, 1], np.zeros((2, 6))), True
        ),
    ],
)
def test_a_boolean_is_never_read_as_a_bound_or_a_sampling_gap(build):
    with pytest.raises(ConstraintError):
        build()


def test_reports_stay_json_serializable_for_numpy_scalar_arguments(chart):
    members = CellConstraintSet(
        chart,
        [VolumeRatioBound(np.float32(0.5), np.int64(2))],
        include_chart_bound=False,
    )
    state = np.zeros(6)
    json.dumps(members.check(state, progress=np.int64(0)).to_dict())
    json.dumps(members.check(state, progress=np.float32(0.5)).to_dict())
    json.dumps(members.project(state, progress=np.int64(1)).to_dict())
    spec = SamplingSpec(max_gap=np.int64(1), tolerance=np.float32(1e-9))
    json.dumps(members.check_path(_swap_curve(chart), sampling=spec).to_dict())


def test_a_curve_function_must_pass_through_its_control_nodes(chart):
    """Otherwise node and chord verdicts would speak for a different curve."""
    nodes = [np.zeros(6), np.zeros(6)]

    def elsewhere(progress):
        return np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0])

    with pytest.raises(ConstraintError, match="control node"):
        CellCurve(chart, [0.0, 1.0], nodes, function=elsewhere)

    def round_off(progress):
        return np.full(6, 1e-13 * progress)

    assert not CellCurve(chart, [0.0, 1.0], nodes, function=round_off).is_native


@pytest.mark.parametrize("max_gap", [1e-300, 5e-324, 1e-7])
def test_a_sampling_gap_that_needs_an_unbounded_grid_is_refused(chart, max_gap):
    members = CellConstraintSet(
        chart, [TotalLogStrainBound(0.1)], include_chart_bound=False
    )
    curve = CellCurve(
        chart, [0.0, 1.0], [np.zeros(6), np.zeros(6)], function=lambda p: np.zeros(6)
    )
    with pytest.raises(ConstraintError, match="samples"):
        members.check_path(
            curve,
            scopes=[AcceptanceScope.CONTINUOUS_CURVE],
            sampling=SamplingSpec(max_gap=max_gap),
        )
