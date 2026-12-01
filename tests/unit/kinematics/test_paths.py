"""Direct kinematic paths: interpolation, evaluation and resampling (M3).

The fixtures are hand-built so every bond length passes the package bonding
threshold; a straight chain makes the single torsion joint uniformly
parameterised so a ``2*pi`` step is exactly a branch jump. Interpolation is
checked per chart: ``SO(3)`` geodesics for root rotations, lifted torsions,
unwrapped fractional translations, modes and cell strain.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import (
    DecompositionPolicy,
    KinematicModel,
    KinematicState,
    SolverBudget,
    apply_tangent,
    replace_root_pose,
    root_rotation,
    root_translation,
    tangent_size,
)
from molcrys_kit.kinematics.coordinates import interpolate_states
from molcrys_kit.kinematics.decomposition import CellPolicy
from molcrys_kit.kinematics.errors import KinematicError
from molcrys_kit.operations.kinematic_path import (
    LAMBDA_TOLERANCE,
    interpolate_kinematic,
    optimize_kinematic_path,
    path_from_states,
    resample_kinematic_path,
)
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.utils.geometry import get_rotation_matrix

Z_AXIS = np.array([0.0, 0.0, 1.0])


def zigzag(n_atoms: int = 4, length: float = 1.5, bend_deg: float = 35.0) -> np.ndarray:
    """Return a planar zig-zag carbon chain with bond lengths ``length``."""
    positions = np.zeros((n_atoms, 3), dtype=float)
    for index in range(1, n_atoms):
        angle = np.radians(bend_deg if index % 2 else -bend_deg)
        step = length * np.array([np.cos(angle), np.sin(angle), 0.0])
        positions[index] = positions[index - 1] + step
    return positions


def straight_chain() -> np.ndarray:
    """Collinear carbons: the torsion rotates about the chain axis."""
    return np.column_stack([np.arange(4) * 1.5, np.zeros(4), np.zeros(4)])


def rigid_model() -> KinematicModel:
    """One rigid body with a single Cartesian root translation."""
    return KinematicModel.from_structure(
        Atoms("C4", positions=zigzag(4)),
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )


def chain_model() -> KinematicModel:
    """Two bodies joined by one torsion joint."""
    return KinematicModel.from_structure(Atoms("C4", positions=straight_chain()))


def periodic_model(*, with_cell: bool = False) -> KinematicModel:
    """Two molecules 8 A apart in a 20 A cubic cell."""
    lattice = np.diag([20.0, 20.0, 20.0])
    molecule = zigzag(4)
    crystal = MolecularCrystal(
        lattice,
        [
            Atoms("C4", positions=molecule),
            Atoms("C4", positions=molecule + np.array([8.0, 0.0, 0.0])),
        ],
        pbc=(True, True, True),
    )
    return KinematicModel.from_structure(
        crystal,
        decomposition=DecompositionPolicy(rotatable_policy="none"),
        cell=CellPolicy() if with_cell else None,
    )


def root_block(model: KinematicModel, index: int = 0) -> slice:
    body_id = model.layout.roots[index].body_id
    return model.layout.slice_for(f"root:{body_id}")


def joint_block(model: KinematicModel, index: int = 0) -> slice:
    joint_id = model.layout.joints[index].joint_id
    return model.layout.slice_for(f"joint:{joint_id}")


def state_with(model: KinematicModel, block: slice, value) -> KinematicState:
    values = model.reference_state().as_array()
    values[block] = value
    return model.state_from_array(values)


def rotation_angle(rotation: np.ndarray) -> float:
    trace = float(np.trace(np.asarray(rotation, dtype=float)))
    return float(np.arccos(np.clip(0.5 * (trace - 1.0), -1.0, 1.0)))


# ── interpolation: frame count, schedule, endpoints ──────────────────


def test_frame_count_counts_endpoints_and_lambdas_are_monotone():
    model = chain_model()
    start = model.reference_state()
    stop = state_with(model, joint_block(model), 0.4)
    path = interpolate_kinematic(model, start, stop, n_images=5)
    assert path.n_frames == 5
    assert path.lambdas.size == 5
    assert path.lambdas[0] == 0.0
    assert path.lambdas[-1] == 1.0
    assert np.all(np.diff(path.lambdas) > 0.0)
    assert np.all(path.lambdas >= 0.0) and np.all(path.lambdas <= 1.0)
    assert not path.lambdas.flags.writeable


def test_endpoints_are_stored_exactly_without_refitting():
    model = rigid_model()
    start = model.reference_state()
    stop = replace_root_pose(
        start,
        model.layout,
        model.layout.roots[0].body_id,
        translation=root_translation(start, model.layout, "body000")
        + np.array([0.3, -0.2, 0.1]),
    )
    path = interpolate_kinematic(model, start, stop, n_images=7)
    assert path.start is start
    assert path.stop is stop
    assert path.states[0].values is start.values
    assert path.states[-1].values is stop.values
    assert np.abs(model.forward(path.states[0]) - model.forward(start)).max() == 0.0


@pytest.mark.parametrize("index", [0, 1, 2, 3, 4])
def test_evaluate_at_stored_lambdas_returns_the_stored_state(index: int):
    model = chain_model()
    start = model.reference_state()
    stop = state_with(model, joint_block(model), 0.6)
    path = interpolate_kinematic(model, start, stop, n_images=5)
    evaluated = path.evaluate(path.lambdas[index])
    assert evaluated is path.states[index]
    assert np.array_equal(evaluated.values, path.states[index].values)
    assert evaluated == path.states[index]


def test_explicit_schedule_is_honoured():
    model = chain_model()
    schedule = [0.0, 0.2, 0.55, 0.9, 1.0]
    path = interpolate_kinematic(
        model,
        model.reference_state(),
        state_with(model, joint_block(model), 0.5),
        schedule=schedule,
    )
    assert np.array_equal(path.lambdas, np.asarray(schedule))
    assert path.n_frames == len(schedule)
    assert path.provenance["schedule"] == "explicit"
    with pytest.raises(KinematicError, match="must match"):
        interpolate_kinematic(
            model, model.reference_state(), path.stop, schedule=schedule, n_images=3
        )
    with pytest.raises(KinematicError, match="must match"):
        resample_kinematic_path(
            path, n_images=7, schedule=[0.0, 1.0], preserve_knots=False
        )
    assert path.provenance["n_images"] == len(schedule)


@pytest.mark.parametrize(
    "schedule",
    [
        [0.0],
        [0.0, 0.5],
        [0.2, 0.5, 1.0],
        [0.0, 0.5, 0.5, 1.0],
        [0.0, 0.6, 0.4, 1.0],
        [0.0, 0.5, 1.2],
        [0.0, -0.1, 1.0],
        [0.0, float("nan"), 1.0],
    ],
)
def test_invalid_schedules_raise(schedule):
    model = rigid_model()
    with pytest.raises(KinematicError):
        interpolate_kinematic(
            model, model.reference_state(), model.reference_state(), schedule=schedule
        )


@pytest.mark.parametrize("n_images", [1, 0, -3, 2.5, "5", True, None])
def test_invalid_frame_counts_raise(n_images):
    model = rigid_model()
    with pytest.raises(KinematicError):
        interpolate_kinematic(
            model, model.reference_state(), model.reference_state(), n_images=n_images
        )


def test_state_size_mismatch_raises():
    model = rigid_model()
    other = chain_model().reference_state()
    with pytest.raises(KinematicError):
        interpolate_kinematic(model, other, model.reference_state())


def test_unknown_branch_policy_raises():
    model = rigid_model()
    with pytest.raises(ValueError):
        interpolate_kinematic(
            model,
            model.reference_state(),
            model.reference_state(),
            branch_policy="sideways",
        )


def test_branch_policy_and_source_are_recorded():
    model = rigid_model()
    path = interpolate_kinematic(
        model,
        model.reference_state(),
        model.reference_state(),
        n_images=3,
        branch_policy="lift",
        source="direct-tilt",
    )
    assert path.branch_policy == "lift"
    assert path.provenance["branch_policy"] == "lift"
    assert path.source == "direct-tilt"
    assert path.provenance["source"] == "direct-tilt"


def test_provenance_records_policy_coordinates_and_source():
    model = chain_model()
    path = interpolate_kinematic(
        model, model.reference_state(), model.reference_state(), n_images=3
    )
    provenance = path.provenance
    assert provenance["model_policy"] == model.endpoint_policy.value
    assert provenance["coordinates"] == model.layout.size
    assert provenance["branch_policy"] == "shortest"
    assert provenance["source"] == "direct"
    assert provenance["schedule"] == "uniform"
    assert provenance["n_images"] == 3


# ── interpolation: charts ────────────────────────────────────────────


def test_torsion_crosses_pi_on_the_lifted_branch():
    model = chain_model()
    block = joint_block(model)
    start = state_with(model, block, 3.1)
    stop = state_with(model, block, 3.3)
    path = interpolate_kinematic(model, start, stop, n_images=5)
    values = np.array([float(state.values[block.start]) for state in path.states])
    assert np.allclose(values, np.linspace(3.1, 3.3, 5), atol=1e-14)
    assert values[2] > np.pi
    assert abs(values[2] - 3.2) <= 1e-12
    steps = [
        float(np.abs(model.forward(after) - model.forward(before)).max())
        for before, after in zip(path.states[:-1], path.states[1:])
    ]
    assert max(steps) < 0.5


def test_root_rotation_takes_the_shortest_geodesic():
    model = rigid_model()
    body_id = model.layout.roots[0].body_id
    start = model.reference_state()
    stop = replace_root_pose(
        start,
        model.layout,
        body_id,
        rotation=get_rotation_matrix(Z_AXIS, np.radians(350.0)),
    )
    path = interpolate_kinematic(model, start, stop, n_images=3)
    midpoint = path.states[1]
    angle = np.degrees(rotation_angle(root_rotation(midpoint, model.layout, body_id)))
    assert angle == pytest.approx(5.0, abs=1e-9)

    centroid = model.positions.mean(axis=0)
    short = get_rotation_matrix(Z_AXIS, np.radians(-5.0))
    expected = (model.positions - centroid) @ short.T + centroid
    assert np.allclose(model.forward(midpoint), expected, atol=1e-9)

    long = get_rotation_matrix(Z_AXIS, np.radians(175.0))
    wrong_branch = (model.positions - centroid) @ long.T + centroid
    assert np.abs(model.forward(midpoint) - wrong_branch).max() > 1.0


def test_periodic_root_leaves_the_cell_on_a_linear_unwrapped_chart():
    model = periodic_model()
    body_id = model.layout.roots[1].body_id
    block = model.layout.slice_for(f"root:{body_id}")
    start = model.reference_state()
    fractional = start.values[block.start + 4 : block.start + 7].copy()
    stop = replace_root_pose(
        start,
        model.layout,
        body_id,
        translation=fractional + np.array([1.5, 0.0, 0.0]),
    )
    path = interpolate_kinematic(model, start, stop, n_images=3)
    midpoint = path.states[1].values[block.start + 4 : block.start + 7]
    assert np.allclose(midpoint, fractional + np.array([0.75, 0.0, 0.0]))
    assert float(midpoint[0]) > 1.0
    assert np.abs(midpoint - (fractional + np.array([0.75, 0.0, 0.0]))).max() <= 1e-14


def test_positions_at_matches_evaluated_state():
    model = chain_model()
    path = interpolate_kinematic(
        model,
        model.reference_state(),
        state_with(model, joint_block(model), 0.5),
        n_images=5,
    )
    lam = 0.42
    state = path.evaluate(lam)
    assert np.array_equal(path.positions_at(lam), model.forward(state))
    assert path.frame(3) == path.states[3]


# ── evaluation range and validation ──────────────────────────────────


def test_evaluate_outside_the_stored_range_raises():
    model = rigid_model()
    path = interpolate_kinematic(
        model, model.reference_state(), model.reference_state(), n_images=3
    )
    with pytest.raises(KinematicError):
        path.evaluate(1.0 + 1e-6)
    with pytest.raises(KinematicError):
        path.evaluate(-1e-6)
    with pytest.raises(KinematicError):
        path.evaluate(float("inf"))


def test_evaluate_clamps_progress_within_the_documented_tolerance():
    model = rigid_model()
    path = interpolate_kinematic(
        model, model.reference_state(), model.reference_state(), n_images=3
    )
    inside = 0.5 * LAMBDA_TOLERANCE
    assert path.evaluate(1.0 + inside) == path.states[-1]
    assert path.evaluate(-inside) == path.states[0]


def test_evaluate_rejects_non_scalar_progress():
    model = rigid_model()
    path = interpolate_kinematic(
        model, model.reference_state(), model.reference_state(), n_images=3
    )
    with pytest.raises(KinematicError):
        path.evaluate(np.array([0.5]))


# ── resampling ───────────────────────────────────────────────────────


def test_resampling_is_reproducible_and_records_provenance():
    model = chain_model()
    path = interpolate_kinematic(
        model,
        model.reference_state(),
        state_with(model, joint_block(model), 0.8),
        n_images=5,
    )
    first = resample_kinematic_path(path, n_images=9)
    second = resample_kinematic_path(path, n_images=9)
    assert first.source == "resampled"
    assert first.provenance["original_frame_count"] == path.n_frames
    assert first.provenance["resampled_from"] == "direct"
    assert first.n_frames == 9
    assert all(left == right for left, right in zip(first.states, second.states))
    assert all(
        np.array_equal(left.values, right.values)
        for left, right in zip(first.states, second.states)
    )


def test_resampling_preserves_model_endpoints_and_flags():
    model = periodic_model(with_cell=True)
    body_id = model.layout.roots[1].body_id
    block = model.layout.slice_for(f"root:{body_id}")
    start = model.reference_state()
    stop = replace_root_pose(
        start,
        model.layout,
        body_id,
        translation=start.values[block.start + 4 : block.start + 7]
        + np.array([0.05, 0.05, 0.0]),
    )
    path = interpolate_kinematic(model, start, stop, n_images=4, branch_policy="lift")
    resampled = resample_kinematic_path(path, n_images=6)
    assert resampled.model is path.model
    assert resampled.constraints == path.constraints
    assert resampled.branch_policy == path.branch_policy == "lift"
    assert resampled.approximate is path.approximate
    assert resampled.actual_endpoints == path.actual_endpoints
    assert resampled.endpoint_residuals == path.endpoint_residuals
    assert resampled.provenance["coordinates"] == model.layout.size
    assert resampled.states[0] == path.states[0]
    assert resampled.states[-1] == path.states[-1]


def test_resampling_matches_the_continuous_path():
    model = chain_model()
    path = interpolate_kinematic(
        model,
        model.reference_state(),
        state_with(model, joint_block(model), 0.9),
        n_images=5,
    )
    resampled = resample_kinematic_path(path, n_images=9)
    for index, lam in enumerate(resampled.lambdas):
        assert resampled.states[index] == path.evaluate(float(lam))
    # Independent recomputation from the enclosing samples on the same charts
    # (a rigid model keeps the coordinate-layer helper usable directly).
    rigid = rigid_model()
    rigid_path = interpolate_kinematic(
        rigid,
        rigid.reference_state(),
        replace_root_pose(
            rigid.reference_state(),
            rigid.layout,
            rigid.layout.roots[0].body_id,
            translation=root_translation(
                rigid.reference_state(), rigid.layout, "body000"
            )
            + np.array([0.4, 0.1, 0.0]),
        ),
        n_images=5,
    )
    rigid_resampled = resample_kinematic_path(rigid_path, n_images=9)
    lam = 0.6
    upper = int(np.searchsorted(rigid_resampled.lambdas, lam, side="right"))
    lower = upper - 1
    fraction = (lam - float(rigid_resampled.lambdas[lower])) / (
        float(rigid_resampled.lambdas[upper]) - float(rigid_resampled.lambdas[lower])
    )
    expected = interpolate_states(
        rigid.layout,
        rigid_resampled.states[lower],
        rigid_resampled.states[upper],
        fraction,
        branch_policy=rigid_resampled.branch_policy,
    )
    assert np.allclose(
        rigid_resampled.evaluate(lam).values, expected.values, atol=1e-12
    )
    assert np.allclose(
        rigid_resampled.evaluate(lam).values,
        rigid_path.evaluate(lam).values,
        atol=1e-12,
    )


def test_resampling_honours_an_explicit_schedule_and_the_path_method():
    model = rigid_model()
    body_id = model.layout.roots[0].body_id
    start = model.reference_state()
    stop = replace_root_pose(
        start,
        model.layout,
        body_id,
        translation=root_translation(start, model.layout, body_id)
        + np.array([0.2, 0.0, 0.0]),
    )
    path = interpolate_kinematic(model, start, stop, n_images=3)
    schedule = [0.0, 0.125, 1.0]
    # ``preserve_knots=False`` is the explicit "use exactly this schedule" mode:
    # the stored knot 0.5 is dropped and recorded in the provenance.
    resampled = resample_kinematic_path(path, schedule=schedule, preserve_knots=False)
    assert np.array_equal(resampled.lambdas, np.asarray(schedule))
    assert resampled.provenance["schedule"] == "explicit"
    assert resampled.provenance["knots_dropped"] == 1
    assert resampled.provenance["preserve_knots"] is False
    # By default the stored knots are kept, so the returned style is the union.
    union = resample_kinematic_path(path, schedule=schedule)
    assert np.array_equal(union.lambdas, np.array([0.0, 0.125, 0.5, 1.0]))
    assert union.provenance["knots_dropped"] == 0
    from_method = path.resampled(5)
    assert from_method.n_frames == 5
    assert from_method.source == "resampled"
    assert from_method.states[0] == path.states[0]
    assert from_method.states[-1] == path.states[-1]


def test_downsampling_preserves_stored_knots_by_default():
    """The default keeps every stored knot, so the curve is reproduced exactly."""
    model = chain_model()
    block = joint_block(model)
    states = tuple(state_with(model, block, value) for value in (0.0, 0.9, 0.1, 1.0))
    lambdas = np.array([0.0, 0.25, 0.6, 1.0])
    path = path_from_states(model, states, lambdas=lambdas)
    downsampled = resample_kinematic_path(path, n_images=2)
    assert downsampled.provenance["preserve_knots"] is True
    assert downsampled.provenance["knots_dropped"] == 0
    assert downsampled.provenance["requested_frame_count"] == 2
    # The frame count exceeds the requested n_images on purpose: the stored
    # knots are part of the returned schedule.
    assert downsampled.n_frames == 4
    assert np.array_equal(downsampled.lambdas, lambdas)
    for index, lam in enumerate(lambdas):
        evaluated = downsampled.evaluate(float(lam))
        assert np.array_equal(evaluated.values, states[index].values)
        assert evaluated == path.evaluate(float(lam))


def test_downsampling_without_knot_preservation_records_dropped_knots():
    """``preserve_knots=False`` samples the curve, it does not reproduce it."""
    model = chain_model()
    block = joint_block(model)
    states = tuple(state_with(model, block, value) for value in (0.0, 0.9, 0.1, 1.0))
    lambdas = np.array([0.0, 0.25, 0.6, 1.0])
    path = path_from_states(model, states, lambdas=lambdas)
    schedule = [0.0, 1.0]
    sampled = resample_kinematic_path(path, schedule=schedule, preserve_knots=False)
    assert np.array_equal(sampled.lambdas, np.asarray(schedule))
    assert sampled.provenance["preserve_knots"] is False
    assert sampled.provenance["knots_dropped"] == 2
    assert sampled.provenance["original_frame_count"] == 4
    assert sampled.states[0] == path.states[0]
    assert sampled.states[-1] == path.states[-1]
    # The dropped knot is gone: the returned curve equals the original only at
    # the samples it kept (this is the documented limitation of that mode).
    assert not np.allclose(sampled.evaluate(0.25).values, path.evaluate(0.25).values)
    assert not np.allclose(sampled.evaluate(0.6).values, path.evaluate(0.6).values)


def test_upsampling_is_unaffected_by_knot_preservation():
    model = chain_model()
    block = joint_block(model)
    states = tuple(state_with(model, block, value) for value in (0.0, 0.4, 1.0))
    path = path_from_states(model, states)
    schedule = [0.0, 0.25, 0.5, 0.75, 1.0]
    preserved = resample_kinematic_path(path, schedule=schedule)
    sampled = resample_kinematic_path(path, schedule=schedule, preserve_knots=False)
    assert np.array_equal(preserved.lambdas, np.asarray(schedule))
    assert np.array_equal(sampled.lambdas, np.asarray(schedule))
    assert preserved.n_frames == sampled.n_frames == 5
    assert all(
        np.array_equal(left.values, right.values)
        for left, right in zip(preserved.states, sampled.states, strict=True)
    )


@pytest.mark.parametrize("preserve_knots", [True, False])
def test_resampling_with_the_flag_is_deterministic(preserve_knots: bool):
    model = chain_model()
    block = joint_block(model)
    states = tuple(state_with(model, block, value) for value in (0.0, 0.9, 0.1, 1.0))
    path = path_from_states(model, states, lambdas=np.array([0.0, 0.25, 0.6, 1.0]))
    first = resample_kinematic_path(path, n_images=3, preserve_knots=preserve_knots)
    second = resample_kinematic_path(path, n_images=3, preserve_knots=preserve_knots)
    assert np.array_equal(first.lambdas, second.lambdas)
    assert first.provenance["knots_dropped"] == second.provenance["knots_dropped"]
    assert all(
        np.array_equal(left.values, right.values)
        for left, right in zip(first.states, second.states, strict=True)
    )


def test_resampling_accepts_any_object_with_the_path_attributes():
    model = chain_model()
    path = interpolate_kinematic(
        model,
        model.reference_state(),
        state_with(model, joint_block(model), 0.3),
        n_images=5,
    )
    duck = SimpleNamespace(
        model=path.model,
        states=path.states,
        lambdas=path.lambdas,
        branch_policy=path.branch_policy,
        constraints=path.constraints,
        provenance=dict(path.provenance),
    )
    resampled = resample_kinematic_path(duck, n_images=4, preserve_knots=False)
    assert resampled.n_frames == 4
    assert resampled.source == "resampled"
    assert resampled.provenance["original_frame_count"] == 5
    preserved = resample_kinematic_path(duck, n_images=4)
    assert preserved.n_frames > 4
    assert preserved.provenance["knots_dropped"] == 0


@pytest.mark.parametrize(
    "broken",
    [
        object(),
        SimpleNamespace(model=None, states=(), lambdas=np.array([0.0, 1.0])),
        SimpleNamespace(model=rigid_model(), states=(), lambdas=np.array([0.0])),
    ],
)
def test_resampling_rejects_objects_without_a_path(broken):
    with pytest.raises((KinematicError, AttributeError)):
        resample_kinematic_path(broken, n_images=3)


# ── milestone boundary ───────────────────────────────────────────────


def test_trajectory_optimisation_is_reachable_through_the_path_api():
    """The optional M4 solver stays reachable from the path workflow.

    Milestone M3 shipped while the solver was still a stub; after M4 the same
    call must run the solver and hand back a path with frozen endpoints. The
    detailed solver behaviour is covered by ``test_optimize.py``.
    """
    model = rigid_model()
    reference = model.reference_state()
    step = np.zeros(tangent_size(model))
    step[:3] = np.array([0.0, 0.0, 0.35])
    step[3:6] = np.array([0.2, 0.0, 0.0])
    interior = apply_tangent(model, reference, step)
    path = path_from_states(model, [reference, interior, reference])
    result = optimize_kinematic_path(path, budget=SolverBudget(max_iterations=60))
    assert result.path.source == "optimized"
    assert result.path.n_frames == path.n_frames
    assert np.array_equal(result.path.states[0].values, path.states[0].values)
    assert np.array_equal(result.path.states[-1].values, path.states[-1].values)
    assert result.objective_history
    assert result.status is not None
