"""Nonlinear body charts evaluated through value, jvp and vjp."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics.attachments import ThreeAtomAttachmentFrame
from molcrys_kit.kinematics.body_geometry import (
    BodyGeometry,
    CartesianGeometry,
    LinearModeGeometry,
    NonlinearGeometry,
    RigidGeometry,
)
from molcrys_kit.kinematics.decomposition import DecompositionResult, structure_view
from molcrys_kit.kinematics.errors import KinematicModelError
from molcrys_kit.kinematics.forward import (
    body_transforms,
    finite_difference_positions,
    jvp,
    local_mode_displacements,
    tangent_size,
    tangent_slices,
    vjp,
)
from molcrys_kit.kinematics.inverse import fit_state
from molcrys_kit.kinematics.model import (
    BodySpec,
    JointSpec,
    KinematicModel,
    LocalModeSpec,
)
from molcrys_kit.utils.geometry import (
    rotation_exp_vector,
    rotation_matrix_to_quaternion,
)
from .test_body_geometry_attachment import geometry_fixture


def _centered(points):
    points = np.asarray(points, dtype=float)
    return points - points.mean(axis=0)


def _chart_directions():
    return np.array(
        [
            [[0.16, 0.0, 0.02], [-0.06, 0.11, 0.0], [-0.10, -0.07, 0.04]],
            [[0.0, -0.05, 0.06], [0.07, 0.03, -0.04], [-0.04, 0.06, 0.01]],
        ],
        dtype=float,
    )


def _triangle():
    return _centered([[0.0, 0.0, 0.0], [1.4, 0.15, 0.0], [0.25, 1.15, 0.35]])


def _single_model(local, directions, *, geometry=None, modes=None):
    """One root body. The mode basis is intentionally not the chart directions."""
    local = np.asarray(local, dtype=float)
    if geometry is None:
        geometry = NonlinearGeometry(local, directions)
    if modes is None:
        dummy = np.ones_like(geometry.directions)
        modes = (
            LocalModeSpec(
                "shape",
                "root",
                dummy,
                kind="free",
                provenance="nonlinear chart",
            ),
        )
    world = local + np.array([1.0, -2.0, 0.5])
    view = structure_view(Atoms(f"C{len(local)}", positions=world))
    body = BodySpec(
        "root",
        view.atom_ids,
        tuple(range(len(local))),
        None,
        None,
        local,
        True,
        geometry=geometry,
    )
    result = DecompositionResult(bodies=(body,), joints=(), modes=tuple(modes))
    return view, KinematicModel.from_decomposition(view, result), geometry


def _posed_state(model, eta, *, rotation_vector=None, translation=None):
    values = model.reference_state().as_array()
    values[model.layout.slice_for("mode:shape")] = eta
    if rotation_vector is not None or translation is not None:
        root = model.layout.slice_for("root:root")
        if rotation_vector is not None:
            values[root.start : root.start + 4] = rotation_matrix_to_quaternion(
                rotation_exp_vector(np.asarray(rotation_vector, dtype=float))
            )
        if translation is not None:
            values[root.start + 4 : root.start + 7] = np.asarray(
                translation, dtype=float
            )
    return model.state_from_array(values)


def test_affine_charts_keep_the_basis_flag_and_finite_difference_jvp():
    assert LinearModeGeometry.affine is True
    assert RigidGeometry.affine is True
    assert CartesianGeometry.affine is True
    _, model, _ = geometry_fixture()
    assert model.body("root").geometry.affine is True
    values = model.reference_state().as_array()
    values[model.layout.slice_for("mode:shape")] = [0.08, -0.04, 0.03]
    values[model.layout.slice_for("joint:link")] = 0.7
    state = model.state_from_array(values)
    step = np.linspace(-0.4, 0.5, tangent_size(model))
    analytic = jvp(model, state, step)
    numeric = finite_difference_positions(model, state, step, step_size=1e-6)
    assert np.allclose(analytic, numeric, atol=2e-7, rtol=1e-6)


def test_nonlinear_chart_derivative_is_the_chain_rule_of_its_value():
    reference = _triangle()
    directions = _chart_directions()
    geometry = NonlinearGeometry(reference, directions)
    assert geometry.affine is False
    assert geometry.size == 2
    zeros = np.zeros(geometry.size)
    assert np.allclose(geometry.value(zeros), reference, atol=0.0, rtol=0.0)
    eta = np.array([0.4, -0.25])
    tangent = np.array([-0.3, 0.55])
    step = 1e-6
    numeric = (
        geometry.value(eta + step * tangent) - geometry.value(eta - step * tangent)
    ) / (2.0 * step)
    assert np.allclose(geometry.jvp(eta, tangent), numeric, atol=1e-9, rtol=0.0)
    weights = np.arange(reference.size, dtype=float).reshape(reference.shape)
    assert np.sum(weights * geometry.jvp(eta, tangent)) == pytest.approx(
        float(geometry.vjp(eta, weights) @ tangent)
    )
    bad = directions.copy()
    bad[0, 0, 0] = np.inf
    with pytest.raises(KinematicModelError):
        NonlinearGeometry(reference, bad)
    with pytest.raises(KinematicModelError):
        NonlinearGeometry(reference, directions[:, :2])
    with pytest.raises(KinematicModelError):
        geometry.value(np.array([0.0, np.nan]))
    with pytest.raises(KinematicModelError):
        geometry.jvp(eta, np.ones(1))
    with pytest.raises(KinematicModelError):
        geometry.vjp(eta, np.ones((2, 3)))
    with pytest.raises(KinematicModelError):
        geometry.validate_positions(np.ones((2, 3)))


def test_nonlinear_chart_at_zero_reproduces_the_template():
    local = _triangle()
    view, model, geometry = _single_model(local, _chart_directions())
    assert not np.allclose(model.modes[0].basis, geometry.directions)
    assert np.allclose(
        model.forward(model.reference_state()), view.positions, atol=1e-12, rtol=0.0
    )
    state = _posed_state(
        model,
        np.zeros(geometry.size),
        rotation_vector=[0.2, -0.1, 0.15],
        translation=[0.4, -0.3, 1.1],
    )
    rotation, translation = body_transforms(model, state)[0]
    expected = geometry.value(np.zeros(geometry.size)) @ rotation.T + translation
    assert np.allclose(model.forward(state), expected, atol=1e-12, rtol=0.0)


def test_custom_geometry_requires_an_explicit_chart_kind():
    local, directions = _triangle(), _chart_directions()
    example = NonlinearGeometry(local, directions)
    geometry = SimpleNamespace(
        reference_positions=local,
        size=example.size,
        value=example.value,
        jvp=example.jvp,
        vjp=example.vjp,
        validate_positions=example.validate_positions,
    )
    modes = (LocalModeSpec("shape", "root", np.zeros_like(directions), kind="free"),)
    assert not isinstance(geometry, BodyGeometry)
    with pytest.raises(KinematicModelError, match="affine"):
        _single_model(local, directions, geometry=geometry, modes=modes)
    geometry.affine = False
    assert isinstance(geometry, BodyGeometry)
    _, model, _ = _single_model(local, directions, geometry=geometry, modes=modes)
    assert np.allclose(model.forward(model.reference_state()), model.view.positions)


def test_nonlinear_chart_positions_jvp_and_vjp_follow_the_root_pose():
    local = _triangle()
    view, model, geometry = _single_model(local, _chart_directions())
    del view
    eta = np.array([0.35, -0.22])
    state = _posed_state(
        model,
        eta,
        rotation_vector=[0.25, 0.1, -0.3],
        translation=[0.7, -0.4, 0.2],
    )
    rotation, translation = body_transforms(model, state)[0]
    expected = geometry.value(eta) @ rotation.T + translation
    assert np.allclose(model.forward(state), expected, atol=1e-12, rtol=0.0)
    phi = local_mode_displacements(model, state)["shape"]
    expected_phi = (geometry.value(eta) - geometry.reference_positions) @ rotation.T
    assert np.allclose(phi, expected_phi, atol=1e-12, rtol=0.0)
    step = np.linspace(-0.2, 0.35, tangent_size(model))
    analytic = jvp(model, state, step)
    numeric = finite_difference_positions(model, state, step, step_size=1e-6)
    assert np.allclose(analytic, numeric, atol=1e-6, rtol=1e-6)
    gradient = np.arange(local.size, dtype=float).reshape(local.shape)
    assert np.sum(gradient * analytic) == pytest.approx(
        float(vjp(model, state, gradient) @ step), abs=1e-8
    )
    assert np.array_equal(model.modes[0].basis, np.ones_like(geometry.directions))


def test_nonlinear_parent_frame_moves_the_child():
    parent = _centered([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.3, 1.1, 0.0]])
    child = _centered([[0.0, 0.0, 0.0], [1.0, 0.1, 0.05], [0.2, 0.85, -0.1]])
    parent_world = parent + np.array([0.2, -0.4, 0.1])
    child_world = child + np.array([0.4, 0.2, 1.6])
    view = structure_view(
        Atoms("CCCCCC", positions=np.vstack((parent_world, child_world)))
    )
    directions = _chart_directions()
    geometry = NonlinearGeometry(parent, directions)
    root = BodySpec(
        "root",
        view.atom_ids[:3],
        (0, 1, 2),
        None,
        None,
        parent,
        True,
        geometry=geometry,
    )
    sub = BodySpec(
        "child",
        view.atom_ids[3:],
        (3, 4, 5),
        "root",
        "link",
        child,
        False,
    )
    joint = JointSpec(
        "link",
        "torsion",
        "root",
        "child",
        np.array([0.0, 0.0, 1.0]),
        parent_world[0] - parent_world.mean(axis=0),
        2.0 * np.pi,
        None,
        chemical_anchor=(view.atom_ids[0], view.atom_ids[3]),
        parent_attachment=ThreeAtomAttachmentFrame(tuple(view.atom_ids[:3])),
        child_attachment=ThreeAtomAttachmentFrame(tuple(view.atom_ids[3:])),
    )
    mode = LocalModeSpec(
        "shape",
        "root",
        np.full_like(directions, 0.25),
        kind="free",
        provenance="nonlinear chart",
    )
    model = KinematicModel.from_decomposition(
        view,
        DecompositionResult(bodies=(root, sub), joints=(joint,), modes=(mode,)),
    )
    stored_basis = np.array(model.modes[0].basis, copy=True)
    eta = np.array([0.28, -0.17])
    values = model.reference_state().as_array()
    values[model.layout.slice_for("mode:shape")] = eta
    values[model.layout.slice_for("joint:link")] = 0.45
    root_slot = model.layout.slice_for("root:root")
    values[root_slot.start : root_slot.start + 4] = rotation_matrix_to_quaternion(
        rotation_exp_vector(np.array([0.15, -0.2, 0.1]))
    )
    state = model.state_from_array(values)
    step = np.linspace(-0.25, 0.4, tangent_size(model))
    analytic = jvp(model, state, step)
    numeric = finite_difference_positions(model, state, step, step_size=1e-6)
    assert np.allclose(analytic, numeric, atol=1e-6, rtol=1e-6)
    gradient = np.arange(view.positions.size, dtype=float).reshape(view.positions.shape)
    assert np.sum(gradient * analytic) == pytest.approx(
        float(vjp(model, state, gradient) @ step), abs=1e-8
    )
    mode_step = np.zeros(tangent_size(model))
    mode_step[tangent_slices(model)["mode:shape"]] = np.array([0.2, -0.15])
    child_motion = jvp(model, state, mode_step)[
        list(model.body("child").global_indices)
    ]
    assert np.linalg.norm(child_motion) > 1e-4
    assert np.array_equal(model.modes[0].basis, stored_basis)


def test_fit_recovers_a_nonzero_nonlinear_coordinate_and_child_pose():
    """Endpoint fitting uses the chart value and JVP, not the stored basis."""
    local = _triangle()
    directions = _chart_directions()
    _view, model, _geometry = _single_model(local, directions)
    eta = np.array([0.5, -0.25])
    values = model.reference_state().as_array()
    values[model.layout.slice_for("mode:shape")] = eta
    target = model.state_from_array(values)
    positions = model.forward(target)
    fitted = fit_state(model, (model.atom_ids, positions), strict=True)
    assert fitted.accepted, fitted.message
    recovered = fitted.state.values[model.layout.slice_for("mode:shape")]
    assert np.allclose(recovered, eta, atol=1e-5, rtol=0.0)
    assert np.allclose(model.forward(fitted.state), positions, atol=1e-6, rtol=0.0)
    assert not np.allclose(model.modes[0].basis, directions)

    parent = _centered([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.3, 1.1, 0.0]])
    child = _centered([[0.0, 0.0, 0.0], [1.0, 0.1, 0.05], [0.2, 0.85, -0.1]])
    parent_world = parent + np.array([0.2, -0.4, 0.1])
    child_world = child + np.array([0.4, 0.2, 1.6])
    view = structure_view(
        Atoms("CCCCCC", positions=np.vstack((parent_world, child_world)))
    )
    geometry = NonlinearGeometry(parent, directions)
    root = BodySpec(
        "root",
        view.atom_ids[:3],
        (0, 1, 2),
        None,
        None,
        parent,
        True,
        geometry=geometry,
    )
    sub = BodySpec(
        "child",
        view.atom_ids[3:],
        (3, 4, 5),
        "root",
        "link",
        child,
        False,
    )
    joint = JointSpec(
        "link",
        "torsion",
        "root",
        "child",
        np.array([0.0, 0.0, 1.0]),
        parent_world[0] - parent_world.mean(axis=0),
        2.0 * np.pi,
        (-1.0, 1.0),
        chemical_anchor=(view.atom_ids[0], view.atom_ids[3]),
        parent_attachment=ThreeAtomAttachmentFrame(tuple(view.atom_ids[:3])),
        child_attachment=ThreeAtomAttachmentFrame(tuple(view.atom_ids[3:])),
    )
    mode = LocalModeSpec(
        "shape",
        "root",
        np.full_like(directions, 0.25),
        kind="free",
        bounds=(-1.0, 1.0),
        provenance="nonlinear chart",
    )
    attached = KinematicModel.from_decomposition(
        view,
        DecompositionResult(bodies=(root, sub), joints=(joint,), modes=(mode,)),
    )
    pose = attached.reference_state().as_array()
    pose[attached.layout.slice_for("mode:shape")] = np.array([0.4, -0.15])
    pose[attached.layout.slice_for("joint:link")] = 0.35
    posed = attached.state_from_array(pose)
    target_positions = attached.forward(posed)
    recovered_pose = fit_state(
        attached, (attached.atom_ids, target_positions), strict=True
    )
    assert recovered_pose.accepted, recovered_pose.message
    assert np.allclose(
        recovered_pose.state.values[attached.layout.slice_for("mode:shape")],
        pose[attached.layout.slice_for("mode:shape")],
        atol=1e-4,
        rtol=0.0,
    )
    assert np.allclose(
        attached.forward(recovered_pose.state), target_positions, atol=1e-5, rtol=0.0
    )


def test_model_rejects_a_nonlinear_chart_whose_origin_leaves_the_template():
    local = _triangle()

    class Shifted(NonlinearGeometry):
        def value(self, coordinates):
            return super().value(coordinates) + np.array([0.2, 0.0, 0.0])

    geometry = Shifted(local, _chart_directions())
    assert np.allclose(geometry.reference_positions, local, atol=0.0, rtol=0.0)
    with pytest.raises(KinematicModelError, match="origin"):
        _single_model(local, _chart_directions(), geometry=geometry)


def test_model_rejects_two_modes_on_one_nonlinear_body():
    local = _triangle()
    directions = _chart_directions()
    basis = np.zeros_like(directions)
    modes = (
        LocalModeSpec("shape", "root", basis, kind="free"),
        LocalModeSpec("other", "root", basis, kind="free"),
    )
    with pytest.raises(KinematicModelError, match="exactly one"):
        _single_model(local, directions, modes=modes)
