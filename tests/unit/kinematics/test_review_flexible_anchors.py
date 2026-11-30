"""Flexible-body modes may not move frozen joint attachment atoms (P1-8).

A joint frame is composed from the reference pivot and axis, so the parent-side
pivot atom and the child-side anchor atom have to stay at the reference
attachment geometry. ``FlexibilityPolicy.freeze_joint_anchors`` (default) makes
the decomposition project the anchor displacement out of the declared mode
bases, records what was removed, and refuses a mode that would be left without
content. ``freeze_joint_anchors=False`` is the auditable escape hatch that keeps
the displacement and says so.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms

import molcrys_kit.kinematics.decomposition as decomposition_module
from molcrys_kit.kinematics import (
    DecompositionError,
    DecompositionPolicy,
    FlexibilityPolicy,
    KinematicModel,
    build_decomposition,
    evaluate_positions,
    structure_view,
)


def zigzag(n_atoms: int = 4, length: float = 1.5, bend_deg: float = 35.0) -> np.ndarray:
    """Planar zig-zag chain with ``length`` bonds, as in the other fixtures."""
    positions = np.zeros((n_atoms, 3), dtype=float)
    for index in range(1, n_atoms):
        angle = np.radians(bend_deg if index % 2 else -bend_deg)
        positions[index] = positions[index - 1] + length * np.array(
            [np.cos(angle), np.sin(angle), 0.0]
        )
    return positions


def hinge_views(shift: float = 0.2):
    """Two-body hinge whose two ends deform away from the joint.

    Body 0 owns atoms ``a0``/``a1`` and body 1 owns ``a2``/``a3``; ``a1`` and
    ``a2`` are the joint attachment atoms. Moving ``a0`` and ``a3`` gives both
    bodies a pair-derived mode, and each mode carries an anchor displacement
    because the Kabsch residual is spread over the whole body.
    """
    initial = Atoms("C4", positions=zigzag(4))
    target = initial.copy()
    positions = target.get_positions()
    positions[0] += np.array([0.0, 0.0, shift])
    positions[3] += np.array([0.0, 0.0, shift])
    target.set_positions(positions)
    return structure_view(initial), structure_view(target)


def mode_row(result, atom_id: str):
    """Return ``(mode, body, local_index, basis block)`` for the mode on ``atom_id``."""
    for mode in result.modes:
        body = next(body for body in result.bodies if body.body_id == mode.body_id)
        if atom_id in body.atom_ids:
            index = body.atom_ids.index(atom_id)
            return mode, body, index, mode.basis[:, index, :]
    raise AssertionError(f"no declared mode covers atom {atom_id!r}")


def projections_by_atom(result) -> dict[str, dict]:
    return {
        entry["atom"]: entry
        for entry in result.provenance["joint_anchors"]["projections"]
    }


def sweep_anchor_distance(model, joint_anchor: tuple[str, str], *, angles: int = 13):
    """Return the anchor bond length while one joint runs over a full turn."""
    reference = model.reference_state()
    values = reference.as_array()
    for mode in model.modes:
        values[model.layout.slice_for(f"mode:{mode.mode_id}")] = 1.0
    joint_id = model.joints[0].joint_id
    block = model.layout.slice_for(f"joint:{joint_id}")
    parent_index = model.view.index(joint_anchor[0])
    child_index = model.view.index(joint_anchor[1])
    lengths = []
    for angle in np.linspace(0.0, 2.0 * np.pi, angles):
        frame = values.copy()
        frame[block] = angle
        positions = evaluate_positions(model, model.state_from_array(frame))
        lengths.append(
            float(np.linalg.norm(positions[parent_index] - positions[child_index]))
        )
    return np.asarray(lengths)


# ── default policy: project the anchor displacement out ─────────────


def test_pair_derived_modes_lose_their_anchor_displacement():
    view, target = hinge_views()
    frozen = build_decomposition(view, pair=target, flexibility=FlexibilityPolicy())
    raw = build_decomposition(
        view, pair=target, flexibility=FlexibilityPolicy(freeze_joint_anchors=False)
    )
    (joint,) = frozen.joints
    assert len(frozen.modes) == 2
    records = projections_by_atom(frozen)
    for role, atom_id in (
        ("parent", joint.chemical_anchor[0]),
        ("child", joint.chemical_anchor[1]),
    ):
        mode, _body, _index, row = mode_row(frozen, atom_id)
        assert np.array_equal(row, np.zeros((1, 3))), "the anchor must not move"
        magnitude = float(np.linalg.norm(mode_row(raw, atom_id)[3][0]))
        assert magnitude > 1e-4, "fixture must actually displace the anchor"
        entry = records[atom_id]
        assert entry["mode"] == mode.mode_id
        assert entry["joint"] == joint.joint_id
        assert entry["role"] == role
        assert entry["frozen"] is True
        assert entry["anchor_displacement_A"] == pytest.approx(magnitude)
        assert entry["removed_norm_A"] == pytest.approx(magnitude)
        assert entry["displacement_per_coordinate_A"] == pytest.approx([magnitude])
        assert any(
            atom_id in warning
            and mode.mode_id in warning
            and "projected out" in warning
            for warning in frozen.warnings
        )
    # The projection only touches the attachment atoms.
    for mode in frozen.modes:
        body = next(body for body in frozen.bodies if body.body_id == mode.body_id)
        for atom_id in body.atom_ids:
            if atom_id in joint.chemical_anchor:
                continue
            index = body.atom_ids.index(atom_id)
            assert np.allclose(mode_row(raw, atom_id)[3][0], mode.basis[0, index])
            assert np.linalg.norm(mode.basis[0, index]) > 1e-6


def test_below_threshold_anchor_displacement_is_recorded_without_a_warning():
    view = structure_view(Atoms("C4", positions=zigzag(4)))
    (joint,) = build_decomposition(view).joints
    child_atom = joint.chemical_anchor[1]
    far_atom = view.atom_ids[3]
    basis = {
        child_atom: np.array([0.0, 0.0, 1e-12]),
        far_atom: np.array([0.01, 0.0, 0.0]),
    }
    result = build_decomposition(
        view, flexibility=FlexibilityPolicy(mode="free", free_basis=basis)
    )
    entry = projections_by_atom(result)[child_atom]
    assert entry["anchor_displacement_A"] == pytest.approx(1e-12, abs=1e-20)
    assert entry["removed_norm_A"] == pytest.approx(1e-12, abs=1e-20)
    assert not any(child_atom in warning for warning in result.warnings)
    assert np.allclose(mode_row(result, far_atom)[3][0], basis[far_atom])


# ── opt-out: keep the displacement and say so ───────────────────────


def test_freeze_opt_out_keeps_the_anchor_displacement_and_warns():
    view, target = hinge_views()
    result = build_decomposition(
        view, pair=target, flexibility=FlexibilityPolicy(freeze_joint_anchors=False)
    )
    (joint,) = result.joints
    records = projections_by_atom(result)
    for atom_id in joint.chemical_anchor:
        _mode, _body, _index, row = mode_row(result, atom_id)
        magnitude = float(np.linalg.norm(row[0]))
        assert magnitude > 1e-4
        entry = records[atom_id]
        assert entry["frozen"] is False
        assert entry["removed_norm_A"] == 0.0
        assert entry["anchor_displacement_A"] == pytest.approx(magnitude)
    assert any(
        joint.joint_id in warning
        and "does not follow" in warning
        and "freeze_joint_anchors is False" in warning
        for warning in result.warnings
    )
    assert result.provenance["joint_anchors"]["freeze"] is False


def test_unfrozen_anchors_let_the_anchor_bond_follow_the_joint_coordinate():
    view = structure_view(Atoms("C4", positions=zigzag(4)))
    (joint,) = build_decomposition(view).joints
    parent_atom, child_atom = joint.chemical_anchor
    basis = {
        parent_atom: np.array([0.0, 0.0, 0.05]),
        child_atom: np.array([0.0, 0.0, 0.03]),
    }
    # Both displacements are perpendicular to the joint axis, so the unprojected
    # anchor distance depends on the joint angle.
    result = build_decomposition(
        view,
        flexibility=FlexibilityPolicy(
            mode="free", free_basis=basis, freeze_joint_anchors=False
        ),
    )
    model = KinematicModel.from_decomposition(view, result)
    lengths = sweep_anchor_distance(model, joint.chemical_anchor)
    assert float(lengths.max() - lengths.min()) > 1e-4
    # The default policy refuses exactly this declaration instead.
    with pytest.raises(DecompositionError):
        build_decomposition(
            view, flexibility=FlexibilityPolicy(mode="free", free_basis=basis)
        )


# ── refusal: a mode that is only anchor displacement ────────────────


def test_free_mode_that_only_moves_the_anchor_is_refused():
    view = structure_view(Atoms("C4", positions=zigzag(4)))
    (joint,) = build_decomposition(view).joints
    child_atom = joint.chemical_anchor[1]
    displacement = np.array([0.0, 0.0, 0.03])
    with pytest.raises(DecompositionError) as excinfo:
        build_decomposition(
            view,
            flexibility=FlexibilityPolicy(
                mode="free", free_basis={child_atom: displacement}
            ),
        )
    message = str(excinfo.value)
    assert "mode000" in message
    assert joint.joint_id in message
    assert child_atom in message
    assert "0.03" in message
    assert "leaves the anchor atom fixed" in message
    assert "freeze_joint_anchors=False" in message

    allowed = build_decomposition(
        view,
        flexibility=FlexibilityPolicy(
            mode="free",
            free_basis={child_atom: displacement},
            freeze_joint_anchors=False,
        ),
    )
    assert np.allclose(mode_row(allowed, child_atom)[3][0], displacement)


def test_free_mode_keeps_content_away_from_the_anchor():
    view = structure_view(Atoms("C4", positions=zigzag(4)))
    (joint,) = build_decomposition(view).joints
    child_atom = joint.chemical_anchor[1]
    far_atom = view.atom_ids[3]
    result = build_decomposition(
        view,
        flexibility=FlexibilityPolicy(
            mode="free",
            free_basis={
                child_atom: np.array([0.0, 0.0, 0.03]),
                far_atom: np.array([0.02, 0.0, 0.0]),
            },
        ),
    )
    assert np.array_equal(mode_row(result, child_atom)[3], np.zeros((1, 3)))
    assert np.allclose(mode_row(result, far_atom)[3][0], [0.02, 0.0, 0.0])
    assert projections_by_atom(result)[child_atom]["removed_norm_A"] == pytest.approx(
        0.03
    )
    assert any(child_atom in warning for warning in result.warnings)


# ── the physical statement: reference and anchor bond are preserved ─


def test_projected_model_reconstructs_the_reference_and_keeps_the_anchor_bond():
    view, target = hinge_views()
    result = build_decomposition(view, pair=target, flexibility=FlexibilityPolicy())
    model = KinematicModel.from_decomposition(view, result)
    reference = model.reference_state()
    assert np.abs(evaluate_positions(model, reference) - view.positions).max() <= 1e-12

    (joint,) = result.joints
    parent_index = view.index(joint.chemical_anchor[0])
    child_index = view.index(joint.chemical_anchor[1])
    reference_length = float(
        np.linalg.norm(view.positions[parent_index] - view.positions[child_index])
    )
    lengths = sweep_anchor_distance(model, joint.chemical_anchor)
    assert np.abs(lengths - reference_length).max() <= 1e-10

    # The modes are not zero, so the frozen anchors are the only reason the
    # distance is constant.
    values = reference.as_array()
    for mode in result.modes:
        values[model.layout.slice_for(f"mode:{mode.mode_id}")] = 1.0
    displaced = evaluate_positions(model, model.state_from_array(values))
    assert np.abs(displaced - view.positions).max() > 1e-4
    assert np.abs(displaced[parent_index] - view.positions[parent_index]).max() <= 1e-12
    assert np.abs(displaced[child_index] - view.positions[child_index]).max() <= 1e-12


# ── protected groups and anchors coexist ────────────────────────────


def test_protected_groups_still_project_while_anchors_stay_frozen():
    initial = Atoms("C6", positions=zigzag(6))
    view = structure_view(initial)
    policy = DecompositionPolicy(
        forbid_joints=(
            (view.atom_ids[2], view.atom_ids[3]),
            (view.atom_ids[3], view.atom_ids[4]),
        )
    )
    positions = initial.get_positions()
    positions[5] += np.array([0.0, 0.0, 0.02])
    target = structure_view(Atoms("C6", positions=positions))
    group = (view.atom_ids[3], view.atom_ids[4], view.atom_ids[5])
    result = build_decomposition(
        view,
        pair=target,
        policy=policy,
        flexibility=FlexibilityPolicy(protected_atom_groups=(group,)),
    )
    assert result.provenance["protected_projections"]
    assert result.provenance["joint_anchors"]["projections"]
    (joint,) = result.joints
    mode, body, _index, row = mode_row(result, joint.chemical_anchor[0])
    assert np.array_equal(row, np.zeros((1, 3)))

    # The protected-group projection is still orthogonal to rigid motion.
    indices = [body.atom_ids.index(atom_id) for atom_id in group]
    group_basis = mode.basis[0][indices]
    points = body.local_positions[indices]
    centered = points - points.mean(axis=0)
    for axis in np.eye(3):
        assert abs(float(np.dot(group_basis.sum(axis=0), axis))) <= 1e-12
        rotation = np.cross(axis, centered).reshape(-1)
        assert abs(float(np.dot(group_basis.reshape(-1), rotation))) <= 1e-12
    assert any("protected atom groups" in warning for warning in result.warnings)
    assert any("anchor atom" in warning for warning in result.warnings)


# ── determinism and skipped joints ──────────────────────────────────


def test_anchor_projection_is_deterministic():
    view, target = hinge_views()
    first = build_decomposition(view, pair=target, flexibility=FlexibilityPolicy())
    second = build_decomposition(view, pair=target, flexibility=FlexibilityPolicy())
    assert first.warnings == second.warnings
    assert first.provenance["joint_anchors"] == second.provenance["joint_anchors"]
    assert [mode.mode_id for mode in first.modes] == [
        mode.mode_id for mode in second.modes
    ]
    for left, right in zip(first.modes, second.modes):
        assert np.array_equal(left.basis, right.basis)


def test_joint_without_an_anchor_pair_is_reported_as_skipped():
    view, target = hinge_views()
    result = build_decomposition(view, pair=target, flexibility=FlexibilityPolicy())
    anchorless = replace(result.joints[0], chemical_anchor=None)
    warnings: list[str] = []
    modes, report = decomposition_module._freeze_joint_anchor_modes(
        (anchorless,),
        result.bodies,
        result.modes,
        freeze=True,
        warnings=warnings,
    )
    assert report["sites"] == []
    assert report["projections"] == []
    assert report["skipped"] == [
        {
            "joint": anchorless.joint_id,
            "reason": "no chemical anchor pair; nothing to freeze",
        }
    ]
    assert warnings == []
    assert [mode.mode_id for mode in modes] == [mode.mode_id for mode in result.modes]
    for projected_mode, original_mode in zip(modes, result.modes):
        assert np.array_equal(projected_mode.basis, original_mode.basis)
