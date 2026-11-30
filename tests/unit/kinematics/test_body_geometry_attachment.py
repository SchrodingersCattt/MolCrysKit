"""Gauge-free body modes and reference-exact attachment transport."""

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics.attachments import (
    FixedAttachmentFrame,
    ThreeAtomAttachmentFrame,
    TwoAtomAttachmentFrame,
    validate_attachment_pose,
)
from molcrys_kit.kinematics.body_geometry import (
    CartesianGeometry,
    LinearModeGeometry,
    RigidGeometry,
)
from molcrys_kit.kinematics.decomposition import DecompositionResult, structure_view
from molcrys_kit.kinematics.errors import KinematicModelError
from molcrys_kit.kinematics.forward import (
    finite_difference_positions,
    jvp,
    tangent_size,
    vjp,
)
from molcrys_kit.kinematics.model import BodySpec, JointSpec, KinematicModel
from molcrys_kit.utils.geometry import (
    rotation_exp_vector,
    rotation_matrix_to_quaternion,
)


def geometry_fixture(child_size=1, joint_kind="torsion"):
    parent = np.array([[0, 0, 0], [1.2, 0, 0], [0.3, 1.1, 0]], dtype=float)
    child = np.array([[0, 0, 1.4], [1.0, 0, 1.4], [0.2, 0.8, 1.4]], dtype=float)[
        :child_size
    ]
    view = structure_view(
        Atoms(f"C{3 + child_size}", positions=np.vstack((parent, child)))
    )
    parent_centroid = parent.mean(axis=0)
    child_centroid = child.mean(axis=0)
    geometry = CartesianGeometry(parent - parent_centroid)
    root = BodySpec(
        "root",
        view.atom_ids[:3],
        (0, 1, 2),
        None,
        None,
        parent - parent_centroid,
        True,
        geometry=geometry,
    )
    sub = BodySpec(
        "child",
        view.atom_ids[3:],
        tuple(range(3, 3 + child_size)),
        "root",
        "link",
        child - child_centroid,
        False,
    )
    joint = JointSpec(
        "link",
        joint_kind,
        "root",
        "child",
        np.array([0, 0, 1]),
        parent[0] - parent_centroid,
        2 * np.pi if joint_kind == "torsion" else None,
        None,
        chemical_anchor=(view.atom_ids[0], view.atom_ids[3]),
        parent_attachment=ThreeAtomAttachmentFrame(tuple(view.atom_ids[:3])),
    )
    modes = [geometry.as_mode("root", "shape")]
    if child_size == 3:
        child_geometry = CartesianGeometry(child - child_centroid)
        sub = replace(sub, geometry=child_geometry)
        joint = replace(
            joint, child_attachment=ThreeAtomAttachmentFrame(tuple(view.atom_ids[3:]))
        )
        modes.append(child_geometry.as_mode("child", "child_shape"))
    result = DecompositionResult(
        bodies=(root, sub), joints=(joint,), modes=tuple(modes)
    )
    return view, KinematicModel.from_decomposition(view, result), geometry


def test_cartesian_chart_removes_rigid_modes_and_supports_derivatives():
    view, model, geometry = geometry_fixture()
    assert geometry.size == 3 * 3 - 6
    reference = model.reference_state()
    assert np.allclose(model.forward(reference), view.positions, atol=1e-12)
    basis = geometry.basis.reshape(geometry.size, -1)
    assert np.allclose(basis @ basis.T, np.eye(geometry.size), atol=1e-12)
    assert np.allclose(geometry.basis.sum(axis=1), 0.0, atol=1e-12)
    assert np.allclose(
        np.cross(geometry.reference_positions[None, :, :], geometry.basis).sum(axis=1),
        0.0,
        atol=1e-12,
    )
    z = np.array([0.03, -0.02, 0.04])
    dz = np.array([-0.4, 0.2, 0.1])
    weights = np.arange(9, dtype=float).reshape(3, 3)
    assert np.allclose(
        geometry.jvp(z, dz),
        (geometry.value(z + 1e-6 * dz) - geometry.value(z - 1e-6 * dz)) / 2e-6,
    )
    assert np.sum(weights * geometry.jvp(z, dz)) == pytest.approx(
        geometry.vjp(z, weights) @ dz
    )
    assert RigidGeometry(geometry.reference_positions).size == 0
    assert (
        LinearModeGeometry(geometry.reference_positions, geometry.basis).size
        == geometry.size
    )


def test_cartesian_chart_refuses_degenerate_reference_and_collapsed_state():
    with pytest.raises(KinematicModelError, match="collinear"):
        CartesianGeometry(np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]]))
    _, model, geometry = geometry_fixture()
    values = model.reference_state().as_array()
    values[model.layout.slice_for("mode:shape")] = np.einsum(
        "kij,ij->k", geometry.basis, -geometry.reference_positions
    )
    with pytest.raises(KinematicModelError, match="gauge"):
        model.forward(model.state_from_array(values))


def test_attachment_transport_keeps_single_atom_and_joint_bond_with_analytic_jvp():
    view, model, geometry = geometry_fixture()
    values = model.reference_state().as_array()
    values[model.layout.slice_for("mode:shape")] = [0.08, -0.04, 0.03]
    values[model.layout.slice_for("joint:link")] = 0.7
    state = model.state_from_array(values)
    positions = model.forward(state)
    assert np.linalg.norm(positions[3] - positions[0]) == pytest.approx(
        np.linalg.norm(view.positions[3] - view.positions[0]), abs=1e-12
    )
    assert np.linalg.norm(positions[3] - view.positions[3]) > 1e-3
    step = np.linspace(-0.4, 0.5, tangent_size(model))
    analytic = jvp(model, state, step)
    numeric = finite_difference_positions(model, state, step, step_size=1e-6)
    assert np.allclose(analytic, numeric, atol=2e-7, rtol=1e-6)
    weights = np.arange(12, dtype=float).reshape(4, 3)
    assert np.sum(weights * analytic) == pytest.approx(
        vjp(model, state, weights) @ step, abs=1e-9
    )


def test_parent_and_child_frames_propagate_both_mode_derivatives():
    view, model, _ = geometry_fixture(child_size=3)
    assert np.allclose(
        model.forward(model.reference_state()), view.positions, atol=1e-12
    )
    values = model.reference_state().as_array()
    values[model.layout.slice_for("mode:shape")] = [0.02, -0.04, 0.05]
    values[model.layout.slice_for("mode:child_shape")] = [-0.03, 0.01, 0.05]
    values[model.layout.slice_for("joint:link")] = 0.3
    root = model.layout.slice_for("root:root")
    values[root.start : root.start + 4] = rotation_matrix_to_quaternion(
        rotation_exp_vector(np.array([0.2, -0.3, 0.4]))
    )
    state = model.state_from_array(values)
    step = np.linspace(-0.3, 0.7, tangent_size(model))
    actual = jvp(model, state, step)
    expected = finite_difference_positions(model, state, step, step_size=1e-6)
    assert np.allclose(actual, expected, atol=2e-7, rtol=1e-6)
    weights = np.arange(18, dtype=float).reshape(6, 3)
    assert np.sum(weights * actual) == pytest.approx(
        vjp(model, state, weights) @ step, abs=1e-8
    )


def test_prismatic_joint_attachment_and_child_mode_have_correct_derivatives():
    view, model, _ = geometry_fixture(child_size=3, joint_kind="prismatic")
    assert np.allclose(
        model.forward(model.reference_state()), view.positions, atol=1e-12
    )
    values = model.reference_state().as_array()
    values[model.layout.slice_for("mode:shape")] = [0.02, -0.04, 0.05]
    values[model.layout.slice_for("mode:child_shape")] = [-0.03, 0.01, 0.05]
    values[model.layout.slice_for("joint:link")] = 0.3
    state = model.state_from_array(values)
    step = np.linspace(-0.3, 0.7, tangent_size(model))
    actual = jvp(model, state, step)
    assert np.allclose(
        actual,
        finite_difference_positions(model, state, step, step_size=1e-6),
        atol=2e-7,
        rtol=1e-6,
    )
    weights = np.arange(18, dtype=float).reshape(6, 3)
    assert np.sum(weights * actual) == pytest.approx(
        vjp(model, state, weights) @ step, abs=1e-8
    )


def test_attachment_frames_reject_degenerate_anchors_and_improper_rotations():
    _, model, _ = geometry_fixture()
    body = model.body("root")
    with pytest.raises(KinematicModelError, match="owned"):
        ThreeAtomAttachmentFrame(
            (body.atom_ids[0], body.atom_ids[1], model.atom_ids[3])
        ).pose(body, body.local_positions)
    with pytest.raises(KinematicModelError, match="collinear"):
        TwoAtomAttachmentFrame(body.atom_ids[:2], np.array([1.0, 0.0, 0.0])).pose(
            body, body.local_positions
        )
    with pytest.raises(KinematicModelError, match="proper"):
        FixedAttachmentFrame(rotation=np.diag([-1.0, 1.0, 1.0]))
    bad_joint = replace(
        model.joints[0],
        parent_attachment=ThreeAtomAttachmentFrame(
            (body.atom_ids[0], body.atom_ids[1], model.atom_ids[3])
        ),
    )
    bad_result = DecompositionResult(
        bodies=model.bodies, joints=(bad_joint,), modes=model.modes
    )
    with pytest.raises(KinematicModelError, match="owned"):
        KinematicModel.from_decomposition(model.view, bad_result)


@pytest.mark.parametrize("frame_kind", ["three_atom", "two_atom"])
def test_near_collinear_frame_remains_proper_and_its_jvp_is_consistent(frame_kind):
    _, model, _ = geometry_fixture()
    body = model.body("root")
    # A fixed rotated, nearly antiparallel configuration. Projection-based
    # construction produced a ~5e-12 nonorthogonal rotation on this input.
    points = np.array(
        [
            [-0.4936948992325543, 0.9830011193118303, -0.7147962301285494],
            [-0.8503119462291763, -0.4714406794265077, -0.6286374472088898],
            [-0.13702328760321342, 2.437437802976226, -0.8008153830483663],
        ]
    )
    directions = np.random.default_rng(503).normal(size=(3, 3, 3))
    if frame_kind == "two_atom":
        frame = TwoAtomAttachmentFrame(body.atom_ids[:2], points[2] - points[0])
        directions[:, 2] = directions[:, 0]
    else:
        frame = ThreeAtomAttachmentFrame(body.atom_ids)
    rotation, origin = validate_attachment_pose(frame, body, points)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=2e-15, rtol=0)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=2e-15)
    np.testing.assert_allclose(origin, points[0])
    derivatives, origin_derivatives = frame.jvp(body, points, directions)
    np.testing.assert_allclose(origin_derivatives, directions[:, 0])
    for tangent, derivative in zip(directions, derivatives):
        step = 1e-8
        numerical = (
            frame.pose(body, points + step * tangent)[0]
            - frame.pose(body, points - step * tangent)[0]
        ) / (2 * step)
        relative_error = np.max(np.abs(numerical - derivative)) / max(
            1.0, np.max(np.abs(derivative))
        )
        assert relative_error < 1e-6
        tangent_to_so3 = rotation.T @ derivative
        np.testing.assert_allclose(
            tangent_to_so3 + tangent_to_so3.T, np.zeros((3, 3)), atol=1e-9, rtol=0
        )


def test_near_straight_rotated_frames_stay_orthogonal_without_relaxing_checks():
    _, model, _ = geometry_fixture()
    body = model.body("root")
    frame = ThreeAtomAttachmentFrame(body.atom_ids)
    rng = np.random.default_rng(20261201)
    for _ in range(128):
        orientation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        origin = rng.normal(size=3)
        axis, plane = orientation[:, 0], orientation[:, 1]
        points = np.array(
            [
                origin,
                origin + 1.5 * axis,
                origin + 1.5 * (-np.cos(1e-4) * axis + np.sin(1e-4) * plane),
            ]
        )
        rotation, _ = validate_attachment_pose(frame, body, points)
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=2e-15, rtol=0)
        assert np.linalg.det(rotation) == pytest.approx(1.0, abs=2e-15)


@pytest.mark.parametrize(
    "points,reason",
    [
        ([[0, 0, 0], [0, 0, 0], [0, 1, 0]], "coincident"),
        ([[0, 0, 0], [1, 0, 0], [2, 0, 0]], "collinear"),
        ([[0, 0, 0], [1, 0, 0], [2, 1e-13, 0]], "collinear"),
        ([[0, 0, 0], [1e12, 0, 0], [2e12, 1e-2, 0]], "collinear"),
    ],
)
def test_degenerate_attachment_still_raises_typed_error(points, reason):
    _, model, _ = geometry_fixture()
    body = model.body("root")
    frame = ThreeAtomAttachmentFrame(body.atom_ids)
    with pytest.raises(KinematicModelError, match=reason):
        frame.pose(body, np.asarray(points, dtype=float))
    with pytest.raises(KinematicModelError, match=reason):
        frame.jvp(body, np.asarray(points, dtype=float), np.zeros((1, 3, 3)))


def test_model_rejects_a_chart_with_an_inconsistent_mode_basis():
    _, model, geometry = geometry_fixture()
    changed_mode = replace(model.modes[0], basis=-geometry.basis)
    result = DecompositionResult(
        bodies=model.bodies, joints=model.joints, modes=(changed_mode,)
    )
    with pytest.raises(KinematicModelError, match="basis"):
        KinematicModel.from_decomposition(model.view, result)
