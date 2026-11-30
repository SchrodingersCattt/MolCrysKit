"""Forward kinematics, tangent conventions and derivative contracts (M1).

The fixtures are hand-built so every bond length passes the package bonding
threshold (C-C < 1.52 A) and 1-3 distances stay above it; a bent chain keeps
the single hinge non-degenerate.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import (
    DecompositionPolicy,
    KinematicModel,
    KinematicModelError,
    KinematicState,
    apply_tangent,
    body_transforms,
    build_decomposition,
    evaluate_positions,
    finite_difference_positions,
    joint_world_frame,
    jvp,
    local_mode_displacements,
    materialize_jacobian,
    structure_view,
    tangent_size,
    tangent_slices,
    validate_state,
    vjp,
)
from molcrys_kit.kinematics.decomposition import CellPolicy
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.utils.geometry import (
    get_rotation_matrix,
    quaternion_to_rotation_matrix,
    rotation_exp_vector,
    rotation_matrix_to_quaternion,
)

REL_TOL = 1e-5


def zigzag(n_atoms: int = 4, length: float = 1.5, bend_deg: float = 35.0) -> np.ndarray:
    """Return a planar zig-zag carbon chain with bond lengths ``length``."""
    positions = np.zeros((n_atoms, 3), dtype=float)
    for index in range(1, n_atoms):
        angle = np.radians(bend_deg if index % 2 else -bend_deg)
        step = length * np.array([np.cos(angle), np.sin(angle), 0.0])
        positions[index] = positions[index - 1] + step
    return positions


def ring_positions(n_atoms: int = 6, length: float = 1.5) -> np.ndarray:
    radius = length / (2.0 * np.sin(np.pi / n_atoms))
    angles = np.linspace(0.0, 2.0 * np.pi, n_atoms, endpoint=False)
    return np.column_stack(
        [radius * np.cos(angles), radius * np.sin(angles), np.zeros(n_atoms)]
    )


def chain_model(n_atoms: int = 4) -> KinematicModel:
    atoms = Atoms(f"C{n_atoms}", positions=zigzag(n_atoms))
    return KinematicModel.from_structure(atoms)


def rigid_model() -> KinematicModel:
    atoms = Atoms("C4", positions=zigzag(4))
    return KinematicModel.from_structure(
        atoms, decomposition=DecompositionPolicy(rotatable_policy="none")
    )


def branched_positions() -> np.ndarray:
    """Central carbon with three two-atom arms."""
    apex = np.array([0.0, 0.0, 0.0])
    directions = np.array(
        [
            [1.0, 0.0, 0.0],
            [-0.5, np.sqrt(3.0) / 2.0, 0.0],
            [-0.5, -np.sqrt(3.0) / 2.0, 0.0],
        ]
    )
    first = apex + 1.5 * directions
    second = first + 1.5 * directions
    return np.vstack([apex, first, second])


def branched_model() -> KinematicModel:
    return KinematicModel.from_structure(Atoms("C7", positions=branched_positions()))


def reference_rotation(state: KinematicState, model: KinematicModel, body_id: str):
    block = model.layout.slice_for(f"root:{body_id}")
    return quaternion_to_rotation_matrix(state.values[block.start : block.start + 4])


def _pair_endpoints():
    initial = Atoms("C4", positions=zigzag(4))
    target = initial.copy()
    positions = target.get_positions()
    axis = positions[2] - positions[1]
    axis = axis / np.linalg.norm(axis)
    rotation = get_rotation_matrix(axis, np.radians(25.0))
    pivot = positions[1]
    for index in (2, 3):
        positions[index] = (positions[index] - pivot) @ rotation.T + pivot
    positions[3] += np.array([0.0, 0.0, 0.02])
    target.set_positions(positions)
    return initial, target


def periodic_model(pbc=(True, False, False), with_cell: bool = True) -> KinematicModel:
    lattice = np.diag([12.0, 12.0, 12.0])
    crystal = MolecularCrystal(lattice, [Atoms("C4", positions=zigzag(4))], pbc=pbc)
    cell = CellPolicy() if with_cell else None
    return KinematicModel.from_structure(crystal, cell=cell)


# ── exact reference reproduction ─────────────────────────────────────


def test_single_body_reference_is_exact():
    model = rigid_model()
    assert len(model.bodies) == 1
    positions = evaluate_positions(model, model.reference_state())
    assert np.abs(positions - model.positions).max() <= 1e-12


def test_two_body_hinge_reference_is_exact():
    model = chain_model(4)
    assert len(model.bodies) == 2
    assert len(model.joints) == 1
    positions = evaluate_positions(model, model.reference_state())
    assert np.abs(positions - model.positions).max() <= 1e-12


def test_reference_state_round_trips_through_tangent():
    model = chain_model(4)
    state = model.reference_state()
    moved = apply_tangent(model, state, np.zeros(tangent_size(model)))
    assert moved.is_close(state)


def test_branched_three_joint_reference_and_derivatives():
    model = branched_model()
    assert len(model.bodies) == 4
    assert len(model.joints) == 3
    state = model.reference_state()
    assert np.abs(evaluate_positions(model, state) - model.positions).max() <= 1e-12
    rng = np.random.default_rng(31)
    step = rng.normal(size=tangent_size(model)) * 0.2
    analytic = jvp(model, state, step)
    numeric = finite_difference_positions(model, state, step)
    assert np.linalg.norm(analytic - numeric) / np.linalg.norm(numeric) <= REL_TOL
    gradient = rng.normal(size=(model.view.n_atoms, 3))
    left = float(np.sum(gradient * analytic))
    right = float(vjp(model, state, gradient) @ step)
    assert abs(left - right) <= 1e-10 * max(1.0, abs(left))
    for body in model.bodies:
        indices = list(body.global_indices)
        reference = model.positions[indices]
        moved = evaluate_positions(model, apply_tangent(model, state, step))[indices]
        assert (
            np.abs(
                np.linalg.norm(moved[:, None] - moved[None, :], axis=-1)
                - np.linalg.norm(reference[:, None] - reference[None, :], axis=-1)
            ).max()
            <= 1e-10
        )


# ── rigid motion ─────────────────────────────────────────────────────


def test_root_motion_preserves_body_distances_and_determinant():
    model = chain_model(4)
    state = model.reference_state()
    size = tangent_size(model)
    step = np.zeros(size)
    step[0:3] = [0.2, -0.4, 0.3]
    step[3:6] = [0.35, -0.15, 0.2]
    moved = apply_tangent(model, state, step)
    positions = evaluate_positions(model, moved)
    for body in model.bodies:
        indices = list(body.global_indices)
        reference = model.positions[indices]
        current = positions[indices]
        reference_distances = np.linalg.norm(
            reference[:, None, :] - reference[None, :, :], axis=-1
        )
        current_distances = np.linalg.norm(
            current[:, None, :] - current[None, :, :], axis=-1
        )
        assert np.abs(current_distances - reference_distances).max() <= 1e-10
    for rotation, translation in body_transforms(model, moved):
        assert np.linalg.det(rotation) == pytest.approx(1.0)
        assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
        assert translation.shape == (3,)


def test_apply_tangent_uses_left_trivialised_rotation():
    model = chain_model(4)
    state = model.reference_state()
    size = tangent_size(model)
    step = np.zeros(size)
    omega = np.array([0.1, -0.2, 0.05])
    step[0:3] = omega
    moved = apply_tangent(model, state, step)
    root = model.bodies[0].body_id
    expected = rotation_exp_vector(omega) @ reference_rotation(state, model, root)
    assert np.allclose(reference_rotation(moved, model, root), expected, atol=1e-14)


def test_nested_root_and_joint_motion_is_not_overwritten():
    model = chain_model(4)
    state = model.reference_state()
    size = tangent_size(model)
    root_step = np.zeros(size)
    root_step[0:3] = [0.0, 0.0, 0.4]
    joint_step = np.zeros(size)
    joint_step[-1] = 0.6

    reference = evaluate_positions(model, state)
    rotated = evaluate_positions(model, apply_tangent(model, state, root_step))
    child_atoms = list(model.bodies[1].global_indices)
    assert np.abs(rotated[child_atoms] - reference[child_atoms]).max() > 1e-3

    joint_only = evaluate_positions(model, apply_tangent(model, state, joint_step))
    root_atoms = list(model.bodies[0].global_indices)
    assert np.abs(joint_only[root_atoms] - reference[root_atoms]).max() <= 1e-12
    assert np.abs(joint_only[child_atoms] - reference[child_atoms]).max() > 1e-3

    combined = np.zeros(size)
    combined[0:3] = root_step[0:3]
    combined[-1] = joint_step[-1]
    both = evaluate_positions(model, apply_tangent(model, state, combined))
    assert np.abs(both[child_atoms] - rotated[child_atoms]).max() > 1e-3
    assert np.abs(both[child_atoms] - joint_only[child_atoms]).max() > 1e-3


def test_joint_world_frame_matches_decomposition_geometry():
    model = chain_model(4)
    state = model.reference_state()
    joint = model.joints[0]
    frame = joint_world_frame(model, state, joint.joint_id)
    parent_atom, child_atom = joint.chemical_anchor
    expected_axis = (
        model.positions[model.global_index(child_atom)]
        - model.positions[model.global_index(parent_atom)]
    )
    expected_axis = expected_axis / np.linalg.norm(expected_axis)
    assert np.allclose(frame.axis_world, expected_axis, atol=1e-12)
    assert np.allclose(
        frame.pivot_world, model.positions[model.global_index(parent_atom)]
    )


# ── ownership failures ───────────────────────────────────────────────


def test_overlapping_body_ownership_raises():
    atoms = Atoms("C4", positions=zigzag(4))
    view = structure_view(atoms)
    result = build_decomposition(view)
    bodies = list(result.bodies)
    assert len(bodies) >= 2
    duplicate = replace(
        bodies[1],
        atom_ids=(bodies[0].atom_ids[0],) + bodies[1].atom_ids[1:],
    )
    broken = replace(result, bodies=(bodies[0], duplicate, *bodies[2:]))
    with pytest.raises(KinematicModelError, match="declared by bodies"):
        KinematicModel.from_decomposition(view, broken)


def test_unowned_atom_raises():
    atoms = Atoms("C4", positions=zigzag(4))
    view = structure_view(atoms)
    result = build_decomposition(view)
    bodies = list(result.bodies)
    trimmed = replace(
        bodies[0],
        atom_ids=bodies[0].atom_ids[:-1],
        global_indices=bodies[0].global_indices[:-1],
        local_positions=bodies[0].local_positions[:-1],
    )
    broken = replace(result, bodies=(trimmed, *bodies[1:]))
    with pytest.raises(KinematicModelError, match="not owned"):
        KinematicModel.from_decomposition(view, broken)


# ── tangent conventions ──────────────────────────────────────────────


def test_tangent_layout_differs_from_state_layout():
    model = chain_model(4)
    slices = tangent_slices(model)
    root_key = f"root:{model.bodies[0].body_id}"
    assert slices[root_key] == slice(0, 6)
    assert model.layout.slice_for(root_key) == slice(0, 7)
    assert tangent_size(model) == 6 * len(model.layout.roots) + len(model.layout.joints)
    assert tangent_size(model) == model.layout.size - len(model.layout.roots)


def test_validate_state_rejects_wrong_length():
    model = chain_model(4)
    with pytest.raises(KinematicModelError):
        validate_state(model, KinematicState(np.zeros(model.layout.size + 1)))


def test_kinematic_state_step_is_interpreted_as_tangent():
    model = chain_model(4)
    state = model.reference_state()
    rotation = rotation_exp_vector(np.array([0.0, 0.1, 0.0]))
    block = model.layout.slice_for(f"root:{model.bodies[0].body_id}")
    values = np.zeros(model.layout.size)
    values[block.start : block.start + 4] = rotation_matrix_to_quaternion(rotation)
    values[block.start + 4 : block.start + 7] = [0.05, 0.0, 0.0]
    left = jvp(model, state, KinematicState(values))
    plain = np.zeros(tangent_size(model))
    plain[0:3] = [0.0, 0.1, 0.0]
    plain[3:6] = [0.05, 0.0, 0.0]
    assert np.allclose(left, jvp(model, state, plain), atol=1e-12)


# ── derivatives ──────────────────────────────────────────────────────


def test_jvp_matches_central_differences():
    model = chain_model(4)
    state = model.reference_state()
    size = tangent_size(model)
    rng = np.random.default_rng(11)
    step = rng.normal(size=size) * 0.2
    analytic = jvp(model, state, step).reshape(-1)
    numeric = finite_difference_positions(model, state, step).reshape(-1)
    assert np.linalg.norm(analytic - numeric) / np.linalg.norm(numeric) <= REL_TOL


def test_vjp_matches_jvp_dot_product():
    model = chain_model(4)
    state = model.reference_state()
    size = tangent_size(model)
    rng = np.random.default_rng(5)
    step = rng.normal(size=size) * 0.3
    gradient = rng.normal(size=(model.view.n_atoms, 3))
    forward = jvp(model, state, step)
    left = float(np.sum(gradient * forward))
    right = float(vjp(model, state, gradient) @ step)
    assert abs(left - right) <= 1e-10 * max(1.0, abs(left))


def test_materialized_jacobian_shape_and_action():
    model = chain_model(4)
    state = model.reference_state()
    size = tangent_size(model)
    jacobian = materialize_jacobian(model, state)
    assert jacobian.shape == (3 * model.view.n_atoms, size)
    rng = np.random.default_rng(2)
    step = rng.normal(size=size)
    assert np.allclose(jacobian @ step, jvp(model, state, step).reshape(-1), atol=1e-12)


def test_derivative_agreement_on_a_four_joint_chain():
    model = chain_model(7)
    assert len(model.joints) == 4
    state = model.reference_state()
    rng = np.random.default_rng(21)
    step = rng.normal(size=tangent_size(model)) * 0.25
    analytic = jvp(model, state, step)
    numeric = finite_difference_positions(model, state, step)
    assert np.linalg.norm(analytic - numeric) / np.linalg.norm(numeric) <= REL_TOL
    gradient = rng.normal(size=(model.view.n_atoms, 3))
    left = float(np.sum(gradient * analytic))
    right = float(vjp(model, state, gradient) @ step)
    assert abs(left - right) <= 1e-10 * max(1.0, abs(left))


def test_root_translation_is_a_pure_translation_for_a_rigid_body():
    model = rigid_model()
    state = model.reference_state()
    step = np.zeros(tangent_size(model))
    step[3:6] = [1.0, 2.0, 3.0]
    forward = jvp(model, state, step)
    assert np.allclose(forward, np.broadcast_to(step[3:6], forward.shape))


# ── pair workflow ────────────────────────────────────────────────────


def test_pair_workflow_adds_one_bounded_mode_per_distorted_body():
    initial, target = _pair_endpoints()
    model = KinematicModel.from_structure_pair(initial, target)
    assert len(model.modes) == 1
    mode = model.modes[0]
    assert mode.kind == "bounded_shape"
    assert mode.bounds == (0.0, 1.0)
    assert mode.provenance == "pair-derived"
    assert mode.basis.shape == (1, model.body(mode.body_id).size, 3)

    body = model.body(mode.body_id)
    (joint,) = [joint for joint in model.joints if joint.child_body_id == body.body_id]
    assert joint.chemical_anchor[1] in body.atom_ids
    # The mode is derived for the state-dependent joint frame, so it has to carry
    # the endpoint's attachment displacement exactly: the declared pair endpoint
    # stays representable instead of being distorted by the joint coordinate.
    result = model.fit(target, strict=True)
    assert result.accepted is True
    assert result.residuals.max_atom_A <= model.tolerances.fit_position_A
    anchor_index = body.atom_ids.index(joint.chemical_anchor[1])
    assert float(np.linalg.norm(mode.basis[0][anchor_index])) > 0.0

    state = model.reference_state()
    eta_block = model.layout.slice_for(f"mode:{mode.mode_id}")
    values = state.as_array()
    values[eta_block] = 1.0
    displaced_state = KinematicState(values)
    displaced = local_mode_displacements(model, displaced_state)
    body_index = [item.body_id for item in model.bodies].index(mode.body_id)
    body_rotation = body_transforms(model, displaced_state)[body_index][0]
    assert np.allclose(displaced[mode.mode_id], mode.basis[0] @ body_rotation.T)


def test_pair_workflow_derivatives_include_mode_block():
    initial, target = _pair_endpoints()
    model = KinematicModel.from_structure_pair(initial, target)
    state = model.reference_state()
    step = np.zeros(tangent_size(model))
    eta = tangent_slices(model)[f"mode:{model.modes[0].mode_id}"]
    step[eta.start] = 1.0
    analytic = jvp(model, state, step)
    numeric = finite_difference_positions(model, state, step)
    assert np.linalg.norm(analytic - numeric) / np.linalg.norm(numeric) <= REL_TOL
    gradient = np.ones((model.view.n_atoms, 3))
    left = float(np.sum(gradient * analytic))
    right = float(vjp(model, state, gradient) @ step)
    assert abs(left - right) <= 1e-10 * max(1.0, abs(left))


# ── periodic roots and cell strain ──────────────────────────────────


def test_periodic_reference_is_exact():
    model = periodic_model()
    positions = evaluate_positions(model, model.reference_state())
    assert np.abs(positions - model.positions).max() <= 1e-12


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_fractional_root_translation_derivative_is_the_row_lattice(axis: int):
    model = periodic_model(pbc=(True, False, False), with_cell=False)
    state = model.reference_state()
    slices = tangent_slices(model)
    root_key = next(iter(slices))
    step = np.zeros(tangent_size(model))
    step[slices[root_key].start + 3 + axis] = 1.0
    derivative = jvp(model, state, step)
    lattice = model.view.lattice
    assert np.allclose(derivative, np.broadcast_to(lattice[axis], derivative.shape))


def test_cell_strain_moves_lattice_but_not_intra_body_geometry():
    model = periodic_model()
    state = model.reference_state()
    slices = tangent_slices(model)
    step = np.zeros(tangent_size(model))
    step[slices["cell"].start] = 0.01
    step[slices["cell"].start + 3] = 0.005
    strained = apply_tangent(model, state, step)
    before = evaluate_positions(model, state)
    after = evaluate_positions(model, strained)
    for body in model.bodies:
        indices = list(body.global_indices)
        reference = before[indices]
        current = after[indices]
        assert (
            np.abs(
                np.linalg.norm(current[:, None] - current[None, :], axis=-1)
                - np.linalg.norm(reference[:, None] - reference[None, :], axis=-1)
            ).max()
            <= 1e-10
        )
    chart = model.layout.cell.chart
    cell_block = model.layout.slice_for("cell")
    assert not np.allclose(
        chart.lattice(strained.values[cell_block]), model.view.lattice
    )
    root_key = next(iter(slices))
    root_block = model.layout.slice_for(root_key)
    fractional = state.values[root_block.start + 4 : root_block.start + 7]
    expected_translation = fractional @ chart.lattice(strained.values[cell_block])
    transforms = body_transforms(model, strained)
    assert np.allclose(transforms[0][1], expected_translation, atol=1e-12)


def test_cell_strain_derivative_matches_finite_differences():
    model = periodic_model()
    state = model.reference_state()
    step = np.zeros(tangent_size(model))
    step[tangent_slices(model)["cell"]] = [
        0.004,
        -0.003,
        0.002,
        0.001,
        0.0,
        0.0,
    ]
    analytic = jvp(model, state, step).reshape(-1)
    numeric = finite_difference_positions(model, state, step).reshape(-1)
    assert np.linalg.norm(analytic - numeric) / np.linalg.norm(numeric) <= REL_TOL


def test_full_tangent_derivative_agrees_on_a_periodic_model():
    model = periodic_model(pbc=(True, True, True))
    state = model.reference_state()
    rng = np.random.default_rng(13)
    step = rng.normal(size=tangent_size(model)) * 0.05
    step[tangent_slices(model)["cell"]] *= 0.01
    analytic = jvp(model, state, step).reshape(-1)
    numeric = finite_difference_positions(model, state, step).reshape(-1)
    assert np.linalg.norm(analytic - numeric) / np.linalg.norm(numeric) <= REL_TOL
