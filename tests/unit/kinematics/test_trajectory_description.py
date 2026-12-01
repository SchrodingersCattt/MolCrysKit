"""Trajectory description and path comparison in kinematic coordinates (M5).

The fixtures are hand-built: a rigid molecule, a torsion-jointed chain, a
two-molecule periodic crystal and a single-body pair with one bounded shape
mode. A described frame must report chemically meaningful coordinates and the
fit residual it achieved, and must never claim representability it did not
verify. A comparison reports model compatibility, positional deviation,
endpoint agreement and the declared objective; it never equates a different
branch with invalidity.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from scipy.spatial.transform import Rotation

from molcrys_kit.analysis.path_diagnostics import (
    CHECK_KIND_DIAGNOSTIC,
    CHECK_KIND_HARD,
    compare_kinematic_paths,
    describe_trajectory,
    nearest_image_report,
)
from molcrys_kit.kinematics import (
    DecompositionPolicy,
    EndpointPolicy,
    EndpointRepresentationError,
    KinematicError,
    KinematicModel,
    KinematicState,
    replace_root_pose,
    root_rotation,
    root_translation,
)
from molcrys_kit.kinematics.decomposition import CellPolicy
from molcrys_kit.operations.kinematic_bridge import (
    crystal_frames_from_path,
    path_to_ase_images,
)
from molcrys_kit.operations.kinematic_path import (
    KinematicPath,
    interpolate_kinematic,
    path_from_states,
)
from molcrys_kit.structures.crystal import MolecularCrystal

CELL_A = 20.0


def zigzag(n_atoms: int = 4, length: float = 1.5, bend_deg: float = 35.0) -> np.ndarray:
    """Return a planar zig-zag carbon chain with ``length`` bonds."""
    positions = np.zeros((n_atoms, 3), dtype=float)
    for index in range(1, n_atoms):
        angle = np.radians(bend_deg if index % 2 else -bend_deg)
        positions[index] = positions[index - 1] + length * np.array(
            [np.cos(angle), np.sin(angle), 0.0]
        )
    return positions


def rigid_model() -> KinematicModel:
    """One rigid body with a single Cartesian root translation."""
    return KinematicModel.from_structure(
        Atoms("C4", positions=zigzag()),
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )


def joint_model() -> KinematicModel:
    """Two bodies joined by one torsion joint."""
    return KinematicModel.from_structure(Atoms("C4", positions=zigzag()))


def periodic_model(*, with_cell: bool = False) -> KinematicModel:
    """Two molecules ``8 A`` apart in a periodically repeated 20 A cell."""
    molecule = zigzag()
    crystal = MolecularCrystal(
        np.diag([CELL_A, CELL_A, CELL_A]),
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


def pair_mode_model() -> KinematicModel:
    """Single-body pair whose final endpoint needs one bounded shape mode."""
    initial = Atoms("C4", positions=zigzag())
    positions = zigzag()
    positions[3] += np.array([0.0, 0.0, 0.02])
    final = Atoms("C4", positions=positions)
    return KinematicModel.from_structure_pair(
        initial,
        final,
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )


def root_block(model: KinematicModel, index: int = 0) -> slice:
    body_id = model.layout.roots[index].body_id
    return model.layout.slice_for(f"root:{body_id}")


def joint_block(model: KinematicModel, index: int = 0) -> slice:
    joint_id = model.layout.joints[index].joint_id
    return model.layout.slice_for(f"joint:{joint_id}")


def with_joint(model: KinematicModel, angle: float) -> KinematicState:
    values = model.reference_state().as_array()
    values[joint_block(model)] = angle
    return model.state_from_array(values)


def translated_root(model: KinematicModel, delta: np.ndarray) -> KinematicState:
    """Return the reference state with one periodic root translated."""
    start = model.reference_state()
    body_id = model.layout.roots[0].body_id
    block = root_block(model)
    translation = np.array(start.values[block.start + 4 : block.start + 7], dtype=float)
    return replace_root_pose(
        start, model.layout, body_id, translation=translation + delta
    )


def deformed_atoms(offset: float = 0.3) -> Atoms:
    positions = zigzag()
    positions[3] += np.array([0.0, 0.0, offset])
    return Atoms("C4", positions=positions)


# ── states are described, never re-fitted ────────────────────────────


def test_states_are_described_without_fitting(monkeypatch):
    model = rigid_model()

    def fail(*args, **kwargs):
        raise AssertionError("a supplied KinematicState must not be fitted")

    monkeypatch.setattr("molcrys_kit.analysis.path_diagnostics.fit_state", fail)
    description = describe_trajectory(
        model, [model.reference_state(), model.reference_state()]
    )
    assert description.status == "described"
    assert all(frame.fit_residual_A is None for frame in description.frames)
    assert description.max_fit_residual_A == 0.0


def test_frame_indices_and_uniform_progress():
    model = joint_model()
    path = interpolate_kinematic(
        model, model.reference_state(), with_joint(model, 0.4), n_images=5
    )
    description = describe_trajectory(model, path.states)
    assert [frame.index for frame in description.frames] == [0, 1, 2, 3, 4]
    assert [frame.lam for frame in description.frames] == pytest.approx(
        [0.0, 0.25, 0.5, 0.75, 1.0]
    )


def test_joint_values_equal_the_state_values():
    model = joint_model()
    path = interpolate_kinematic(
        model, model.reference_state(), with_joint(model, 0.6), n_images=4
    )
    description = describe_trajectory(model, path.states)
    joint_id = model.layout.joints[0].joint_id
    for frame, state in zip(description.frames, path.states):
        assert frame.joint_values[joint_id] == pytest.approx(
            float(state.values[joint_block(model)][0])
        )


def test_root_poses_match_the_coordinate_helpers():
    model = periodic_model()
    reference = model.reference_state()
    body_id = model.layout.roots[0].body_id
    rotation = Rotation.from_rotvec([0.0, 0.0, 0.5]).as_matrix()
    block = root_block(model)
    values = reference.as_array()
    from molcrys_kit.utils.geometry import rotation_matrix_to_quaternion

    values[block.start : block.start + 4] = rotation_matrix_to_quaternion(rotation)
    state = model.state_from_array(values)
    frame = describe_trajectory(model, [state]).frames[0]
    reported_rotation, reported_translation, shift = frame.root_poses[body_id]
    assert np.allclose(reported_rotation, root_rotation(state, model.layout, body_id))
    assert np.allclose(
        reported_translation,
        root_translation(state, model.layout, body_id, lattice=model.lattice),
    )
    assert shift == (0, 0, 0)
    assert set(frame.root_poses) == {slot.body_id for slot in model.layout.roots}


def test_image_shift_is_reported_for_a_translated_periodic_molecule():
    model = periodic_model()
    moved = translated_root(model, np.array([1.2, 0.0, 0.0]))
    description = describe_trajectory(model, [model.reference_state(), moved])
    body_id = model.layout.roots[0].body_id
    assert description.frames[0].image_shift[body_id] == (0, 0, 0)
    assert description.frames[1].image_shift[body_id] == (1, 0, 0)
    assert description.frames[1].image_shift == dict(nearest_image_report(moved, model))


def test_image_shift_is_empty_without_a_periodic_root():
    model = rigid_model()
    frame = describe_trajectory(model, [model.reference_state()]).frames[0]
    assert frame.image_shift == {}


# ── continuity ───────────────────────────────────────────────────────


def test_static_trajectory_has_zero_continuity():
    model = joint_model()
    state = with_joint(model, 0.3)
    description = describe_trajectory(model, [state, state, state])
    assert description.continuity
    assert all(value == 0.0 for value in description.continuity.values())


def test_moving_joint_increases_its_continuity_entry():
    model = joint_model()
    path = interpolate_kinematic(
        model, model.reference_state(), with_joint(model, 0.6), n_images=4
    )
    description = describe_trajectory(model, path.states)
    key = f"joint:{model.layout.joints[0].joint_id}"
    assert description.continuity[key] == pytest.approx(0.6 / 3.0)


def test_translated_root_continuity_is_positive():
    model = periodic_model()
    moved = translated_root(model, np.array([0.3, 0.0, 0.0]))
    description = describe_trajectory(model, [model.reference_state(), moved])
    body_id = model.layout.roots[0].body_id
    assert description.continuity[f"root:{body_id}:rotation_rad"] == pytest.approx(0.0)
    assert description.continuity[f"root:{body_id}:translation_A"] == pytest.approx(
        0.3 * CELL_A
    )
    assert description.continuity[f"root:{body_id}:image_shift"] == 0.0


def test_rotated_root_continuity_records_rotation():
    model = rigid_model()
    reference = model.reference_state()
    body_id = model.layout.roots[0].body_id
    rotation = Rotation.from_rotvec([0.0, 0.0, 0.4]).as_matrix()
    moved = replace_root_pose(reference, model.layout, body_id, rotation=rotation)
    description = describe_trajectory(model, [reference, moved])
    assert description.continuity[f"root:{body_id}:rotation_rad"] == pytest.approx(0.4)


def test_mode_values_match_the_fitted_state():
    model = pair_mode_model()
    start = model.fit(Atoms("C4", positions=zigzag()))
    positions = zigzag()
    positions[3] += np.array([0.0, 0.0, 0.02])
    stop = model.fit(Atoms("C4", positions=positions))
    assert model.modes
    description = describe_trajectory(model, [start.state, stop.state])
    mode_id = model.modes[0].mode_id
    assert description.frames[0].mode_values[mode_id] == pytest.approx(np.zeros(1))
    assert description.frames[1].mode_values[mode_id] == pytest.approx(
        np.asarray(stop.diagnostics["mode_values"][mode_id])
    )
    assert description.continuity[f"mode:{mode_id}"] == pytest.approx(
        abs(description.frames[1].mode_values[mode_id][0]), abs=1e-6
    )


def test_cell_strain_is_none_without_a_cell_slot():
    model = periodic_model()
    frame = describe_trajectory(model, [model.reference_state()]).frames[0]
    assert frame.cell_strain is None
    assert (
        "cell:strain"
        not in describe_trajectory(
            model, [model.reference_state(), model.reference_state()]
        ).continuity
    )


def test_cell_strain_reports_the_state_chart():
    model = periodic_model(with_cell=True)
    block = model.layout.slice_for("cell")
    strained = model.reference_state().as_array()
    strained[block] = np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.0])
    state = model.state_from_array(strained)
    description = describe_trajectory(model, [model.reference_state(), state])
    assert description.frames[0].cell_strain == pytest.approx(np.zeros(6))
    assert description.frames[1].cell_strain == pytest.approx(
        np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.0])
    )
    assert description.continuity["cell:strain"] == pytest.approx(0.01)


# ── structural trajectories are fitted and report residuals ──────────


def test_structure_trajectory_reports_fit_residuals():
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
    path = interpolate_kinematic(model, start, stop, n_images=4)
    description = describe_trajectory(model, path_to_ase_images(path))
    assert description.status == "described"
    assert all(frame.fit_residual_A is not None for frame in description.frames)
    residuals = [frame.fit_residual_A for frame in description.frames]
    assert max(residuals) <= model.tolerances.fit_position_A
    assert description.max_fit_residual_A == pytest.approx(max(residuals))


def test_crystal_trajectory_is_fitted_the_same_way():
    model = periodic_model()
    moved = translated_root(model, np.array([0.1, 0.0, 0.0]))
    path = interpolate_kinematic(model, model.reference_state(), moved, n_images=3)
    description = describe_trajectory(model, crystal_frames_from_path(path))
    assert description.status == "described"
    assert description.max_fit_residual_A <= model.tolerances.fit_position_A


def test_strict_refusal_raises_endpoint_representation_error():
    model = rigid_model()
    frames = [Atoms("C4", positions=zigzag()), deformed_atoms()]
    with pytest.raises(EndpointRepresentationError):
        describe_trajectory(model, frames, strict=True)


def test_non_strict_refusal_is_reported_with_a_count():
    model = rigid_model()
    frames = [Atoms("C4", positions=zigzag()), deformed_atoms()]
    description = describe_trajectory(model, frames)
    assert description.status.startswith("partially_unrepresentable")
    assert "1/2" in description.status
    assert description.max_fit_residual_A > model.tolerances.fit_position_A


def test_tolerance_argument_controls_the_refusal_status():
    model = rigid_model()
    frames = [Atoms("C4", positions=zigzag()), deformed_atoms()]
    relaxed = describe_trajectory(model, frames, tolerance=1.0)
    assert relaxed.status == "described"
    strict = describe_trajectory(model, frames, tolerance=1e-9)
    assert strict.status.startswith("partially_unrepresentable")


def test_joint_drift_accumulates_the_lifted_change():
    model = joint_model()
    path = interpolate_kinematic(
        model, model.reference_state(), with_joint(model, 0.5), n_images=3
    )
    description = describe_trajectory(model, path.states)
    joint_id = model.layout.joints[0].joint_id
    assert description.joint_drift[joint_id] == pytest.approx(0.5)


# ── input validation ─────────────────────────────────────────────────


def test_empty_frames_raise():
    model = rigid_model()
    with pytest.raises(KinematicError, match="at least one frame"):
        describe_trajectory(model, [])


def test_mismatched_state_layout_raises():
    model = rigid_model()
    with pytest.raises(KinematicError, match="layout expects"):
        describe_trajectory(model, [KinematicState(np.zeros(3))])


# ── path comparison ──────────────────────────────────────────────────


def comparison_path(angle: float = 0.5, n_images: int = 5):
    """Reference-like joint path used as the comparison baseline."""
    model = joint_model()
    return interpolate_kinematic(
        model, model.reference_state(), with_joint(model, angle), n_images=n_images
    )


def perturbed_path(path, index: int = 2, delta: float = 0.05):
    """Same lambdas, one interior joint value moved."""
    model = path.model
    values = path.states[index].as_array()
    values[joint_block(model)] += delta
    states = list(path.states)
    states[index] = model.state_from_array(values)
    return path_from_states(model, states, lambdas=path.lambdas)


def test_identical_paths_compare_as_compatible_with_zero_deviation():
    path = comparison_path()
    comparison = compare_kinematic_paths(path, path)
    assert comparison.compatible is True
    assert comparison.max_deviation_A == 0.0
    assert comparison.endpoint_agreement_A == 0.0
    assert comparison.sample_index == 0
    assert [check.name for check in comparison.checks] == [
        "model_compatibility",
        "sample_deviation",
        "endpoint_agreement",
    ]
    assert all(check.passed for check in comparison.checks)
    assert "divergence, not an invalidity" in comparison.message


def test_resampled_candidate_is_compared_like_for_like():
    path = comparison_path(n_images=17)
    candidate = path.resampled(5)
    comparison = compare_kinematic_paths(path, candidate)
    assert comparison.compatible is True
    assert comparison.max_deviation_A <= path.model.tolerances.position_A
    assert comparison.endpoint_agreement_A <= path.model.tolerances.position_A
    assert "candidate evaluated at the reference lambdas" in comparison.message


def test_perturbed_path_reports_the_deviation_at_the_right_sample():
    path = comparison_path(n_images=5)
    candidate = perturbed_path(path, index=2)
    comparison = compare_kinematic_paths(path, candidate)
    assert comparison.compatible is True
    assert comparison.sample_index == 2
    assert comparison.max_deviation_A > 0.01
    assert comparison.endpoint_agreement_A == 0.0


def test_sample_deviation_check_is_hard_and_names_the_worst_atom():
    path = comparison_path(n_images=5)
    comparison = compare_kinematic_paths(path, perturbed_path(path))
    check = next(item for item in comparison.checks if item.name == "sample_deviation")
    assert check.kind == CHECK_KIND_HARD
    assert check.passed is False
    assert check.sample_index == 2
    assert check.tolerance == pytest.approx(path.model.tolerances.fit_position_A)
    assert "worst atom" in check.detail


def test_incompatible_atom_ids_report_incompatible():
    def model_with(prefix: str) -> KinematicModel:
        atoms = Atoms("C4", positions=zigzag())
        atoms.set_array("mck_atom_id", np.asarray([f"{prefix}{i}" for i in range(4)]))
        return KinematicModel.from_structure(
            atoms, decomposition=DecompositionPolicy(rotatable_policy="none")
        )

    left = model_with("a")
    right = model_with("b")
    reference = interpolate_kinematic(
        left, left.reference_state(), left.reference_state(), n_images=3
    )
    candidate = interpolate_kinematic(
        right, right.reference_state(), right.reference_state(), n_images=3
    )
    comparison = compare_kinematic_paths(reference, candidate)
    assert comparison.compatible is False
    assert np.isnan(comparison.max_deviation_A)
    assert np.isnan(comparison.endpoint_agreement_A)
    assert comparison.sample_index is None
    assert "incompatible" in comparison.message
    assert all(not check.passed for check in comparison.checks)


def test_incompatible_layout_size_reports_incompatible():
    rigid = rigid_model()
    jointed = joint_model()
    reference = interpolate_kinematic(
        rigid, rigid.reference_state(), rigid.reference_state(), n_images=3
    )
    candidate = interpolate_kinematic(
        jointed, jointed.reference_state(), jointed.reference_state(), n_images=3
    )
    comparison = compare_kinematic_paths(reference, candidate)
    assert comparison.compatible is False
    assert "layout sizes" in comparison.message


def test_different_endpoint_policy_reports_incompatible():
    model = rigid_model()
    path = interpolate_kinematic(
        model, model.reference_state(), model.reference_state(), n_images=3
    )
    other = dataclasses.replace(
        model, endpoint_policy=EndpointPolicy.BOUNDED_FLEXIBILITY
    )
    other_path = interpolate_kinematic(
        other, other.reference_state(), other.reference_state(), n_images=3
    )
    comparison = compare_kinematic_paths(path, other_path)
    assert comparison.compatible is False
    assert "endpoint policies" in comparison.message


def test_differing_branches_with_equal_endpoints_are_not_rejected_as_invalid():
    model = joint_model()
    reference = model.reference_state()
    values = reference.as_array()
    values[joint_block(model)] = 2.0 * np.pi
    turned = model.state_from_array(values)
    reference_path = interpolate_kinematic(model, reference, turned, n_images=5)
    candidate_path = interpolate_kinematic(model, reference, reference, n_images=5)
    comparison = compare_kinematic_paths(reference_path, candidate_path)
    assert comparison.compatible is True
    assert comparison.endpoint_agreement_A <= model.tolerances.fit_position_A
    assert comparison.max_deviation_A > 1.0
    assert "divergence, not an invalidity" in comparison.message


def test_tolerance_override_controls_the_sample_deviation_check():
    path = comparison_path(n_images=5)
    candidate = perturbed_path(path, index=2, delta=1e-3)
    strict = compare_kinematic_paths(path, candidate)
    relaxed = compare_kinematic_paths(
        path,
        candidate,
        tolerances=path.model.tolerances.with_overrides(fit_position_A=1e-2),
    )
    assert strict.checks[1].passed is False
    assert relaxed.checks[1].passed is True


def test_objective_breakdowns_are_attached_without_claiming_validity(monkeypatch):
    from molcrys_kit.kinematics.optimize import TrajectoryObjective

    def fake_breakdown(model, states, objective, *, lambdas=None):
        return {"length": 1.5, "smoothness": 0.25, "total": 1.75}

    monkeypatch.setattr(
        "molcrys_kit.kinematics.optimize.objective_breakdown", fake_breakdown
    )
    path = comparison_path()
    comparison = compare_kinematic_paths(path, path, objective=TrajectoryObjective())
    assert comparison.compatible is True
    assert "objective terms" in comparison.message
    check = next(
        item for item in comparison.checks if item.name == "objective_comparison"
    )
    assert check.kind == CHECK_KIND_DIAGNOSTIC
    assert "1.500000e+00" in check.detail
    assert "not validity" in check.detail


def test_path_comparison_uses_the_actual_nonuniform_lambda_mesh():
    """Objective terms must follow the stored or aligned mesh, not a uniform one."""
    from molcrys_kit.kinematics import apply_tangent, tangent_size, tangent_slices
    from molcrys_kit.kinematics.optimize import TrajectoryObjective, objective_breakdown

    model = rigid_model()
    initial = model.reference_state()
    root = model.layout.roots[0].body_id
    index = tangent_slices(model)[f"root:{root}"].start + 3
    mesh = np.array([0.0, 0.1, 0.2, 0.6, 1.0])
    stop_step = np.zeros(tangent_size(model))
    stop_step[index] = 1.0
    stop = apply_tangent(model, initial, stop_step)
    reference = interpolate_kinematic(model, initial, stop, schedule=mesh)
    candidate = interpolate_kinematic(model, initial, stop, n_images=5)
    objective = TrajectoryObjective(
        w_length=1, w_smoothness=1, w_deformation=0, w_contact=0
    )
    expected = objective_breakdown(
        model, reference.states, objective, lambdas=reference.lambdas
    )
    ignored = objective_breakdown(model, reference.states, objective)
    assert expected["length"] == pytest.approx(4.0, abs=1e-10)
    assert expected["smoothness"] == pytest.approx(0.0, abs=1e-20)
    assert [expected[f"interval_width_{k}"] for k in range(4)] == pytest.approx(
        [0.1, 0.1, 0.4, 0.4]
    )
    assert ignored["length"] == pytest.approx(5.44, abs=1e-10)
    assert ignored["smoothness"] == pytest.approx(23.04, abs=1e-10)

    def terms_text(breakdown):
        return ", ".join(
            f"{str(key)} = {float(value):.6e}" for key, value in dict(breakdown).items()
        )

    comparison = compare_kinematic_paths(reference, candidate, objective=objective)
    check = next(
        item for item in comparison.checks if item.name == "objective_comparison"
    )
    expected_text = terms_text(expected)
    assert f"reference objective terms: {expected_text}" in check.detail
    assert f"candidate objective terms: {expected_text}" in check.detail
    assert terms_text(ignored) not in check.detail


def test_objective_breakdown_is_reported_when_the_solver_is_available():
    """The objective surface is available, so the comparison reports values.

    M5 shipped while the optional solver was still a stub and the fallback
    wording was "unavailable on this build"; after M4 merged, the comparison
    must report the real per-term breakdown through the diagnostic check.
    """
    from molcrys_kit.kinematics.optimize import TrajectoryObjective

    path = comparison_path()
    comparison = compare_kinematic_paths(path, path, objective=TrajectoryObjective())
    assert comparison.compatible is True
    assert "unavailable on this build" not in comparison.message
    check = next(
        item for item in comparison.checks if item.name == "objective_comparison"
    )
    assert check.passed is True
    assert check.detail


def test_candidate_without_continuous_evaluation_compares_by_stored_samples():
    path = comparison_path()
    candidate = SimpleNamespace(
        model=path.model, states=path.states, lambdas=path.lambdas.copy()
    )
    comparison = compare_kinematic_paths(path, candidate)
    assert comparison.compatible is True
    assert comparison.max_deviation_A == 0.0
    assert "stored samples share the reference lambdas" in comparison.message


def test_partial_candidate_is_reported_honestly():
    path = comparison_path(n_images=5)
    partial = KinematicPath(
        model=path.model,
        states=(path.states[1], path.states[3]),
        lambdas=np.array([0.25, 0.75]),
    )
    comparison = compare_kinematic_paths(path, partial)
    assert comparison.compatible is True
    assert np.isnan(comparison.max_deviation_A)
    assert np.isnan(comparison.endpoint_agreement_A)
    assert "candidate evaluation failed" in comparison.message
    assert all(not check.passed for check in comparison.checks[1:])
