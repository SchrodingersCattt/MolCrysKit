"""End-to-end kinematic path workflows (M5).

These tests follow the documented caller interface:

``KinematicModel.from_structure_pair`` -> ``model.fit(..., strict=True)`` for
both endpoints -> ``interpolate_kinematic`` -> ``validate_kinematic_path`` ->
``PathValidationError`` on rejection, with the ASE and crystal adapters used on
the resulting path. The fixtures are hand-built and cover a rigid molecule, a
two-body hinge with a pair-derived shape mode, a mapped molecular-crystal pair
with a periodic root, a refused over-limit deformation and a cut monocyclic
ring with an explicit closure constraint.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from scipy.spatial.transform import Rotation

from molcrys_kit.analysis.path_diagnostics import (
    describe_trajectory,
    validate_kinematic_path,
)
from molcrys_kit.kinematics import (
    DecompositionPolicy,
    EndpointPolicy,
    EndpointRepresentationError,
    KinematicModel,
    PathValidationError,
    build_decomposition,
    ring_closure_constraints,
    structure_view,
)
from molcrys_kit.operations.kinematic_bridge import (
    crystal_frames_from_path,
    path_to_ase_images,
)
from molcrys_kit.operations.kinematic_path import interpolate_kinematic
from molcrys_kit.structures.crystal import MolecularCrystal

CELL_A = 20.0
RIGID_DECOMPOSITION = DecompositionPolicy(rotatable_policy="none")


def zigzag(n_atoms: int = 4, length: float = 1.5, bend_deg: float = 35.0) -> np.ndarray:
    """Return a planar zig-zag carbon chain with ``length`` bonds."""
    positions = np.zeros((n_atoms, 3), dtype=float)
    for index in range(1, n_atoms):
        angle = np.radians(bend_deg if index % 2 else -bend_deg)
        positions[index] = positions[index - 1] + length * np.array(
            [np.cos(angle), np.sin(angle), 0.0]
        )
    return positions


def ring_positions(n_atoms: int = 6, length: float = 1.5) -> np.ndarray:
    """Return a regular planar polygon, so every ring angle is defined."""
    radius = length / (2.0 * np.sin(np.pi / n_atoms))
    angles = np.linspace(0.0, 2.0 * np.pi, n_atoms, endpoint=False)
    return np.column_stack(
        [radius * np.cos(angles), radius * np.sin(angles), np.zeros(n_atoms)]
    )


def rigid_endpoints():
    """One molecule moved by a known proper rotation and translation."""
    initial = Atoms("C4", positions=zigzag())
    rotation = Rotation.from_rotvec([0.0, 0.0, 0.7]).as_matrix()
    centroid = initial.get_positions().mean(axis=0)
    final = initial.copy()
    final.set_positions(
        (initial.get_positions() - centroid) @ rotation.T
        + centroid
        + np.array([1.2, -0.8, 0.4])
    )
    return initial, final


def hinge_shape_endpoints(*, angle_deg: float = 55.0, scale: float = 1.03):
    """Two-body hinge plus an isotropic local shape change of the child body."""
    initial = Atoms("C4", positions=zigzag())
    positions = initial.get_positions()
    axis = positions[2] - positions[1]
    axis = axis / np.linalg.norm(axis)
    centroid = positions[[2, 3]].mean(axis=0)
    target = positions.copy()
    target[[2, 3]] = centroid + scale * (positions[[2, 3]] - centroid)
    rotation = Rotation.from_rotvec(axis * np.radians(angle_deg)).as_matrix()
    target[[2, 3]] = (target[[2, 3]] - positions[1]) @ rotation.T + positions[1]
    final = Atoms("C4", positions=target)
    return initial, final


def periodic_pair():
    """Two molecules in one cell; the second rotates about its own centroid."""
    molecule = zigzag()
    first = Atoms("C4", positions=molecule)
    second = Atoms("C4", positions=molecule + np.array([8.0, 0.0, 0.0]))
    initial = MolecularCrystal(
        np.diag([CELL_A, CELL_A, CELL_A]), [first, second], pbc=(True, True, True)
    )
    centroid = molecule.mean(axis=0)
    rotation = Rotation.from_rotvec([0.0, 0.0, np.pi / 3.0]).as_matrix()
    rotated = (molecule - centroid) @ rotation.T + centroid
    final = MolecularCrystal(
        np.diag([CELL_A, CELL_A, CELL_A]),
        [
            Atoms("C4", positions=molecule),
            Atoms("C4", positions=rotated + np.array([8.0, 0.0, 0.0])),
        ],
        pbc=(True, True, True),
    )
    return initial, final


def run_core_workflow(model, initial, final, *, n_images: int = 9):
    """The documented interface: fit, interpolate, validate, refuse loudly."""
    start = model.fit(initial, strict=True)
    stop = model.fit(final, strict=True)
    path = interpolate_kinematic(model, start.state, stop.state, n_images=n_images)
    report = validate_kinematic_path(path)
    if not report.accepted:
        raise PathValidationError(report)
    return start, stop, path, report


# ── (a) rigid molecule ───────────────────────────────────────────────


def test_rigid_molecule_end_to_end():
    initial, final = rigid_endpoints()
    model = KinematicModel.from_structure_pair(
        initial, final, decomposition=RIGID_DECOMPOSITION
    )
    assert model.endpoint_policy is EndpointPolicy.STRICT_RIGID
    start, stop, path, report = run_core_workflow(model, initial, final)

    assert start.accepted is True and stop.accepted is True
    assert stop.residuals.max_atom_A <= model.tolerances.rigid_position_A
    assert report.accepted is True
    assert report.check("identity_preservation").passed is True
    assert np.allclose(model.forward(path.stop), final.get_positions(), atol=1e-8)

    images = path.to_ase_images()
    assert len(images) == path.n_frames
    assert np.allclose(images[-1].get_positions(), final.get_positions(), atol=1e-8)
    assert np.allclose(images[0].get_positions(), initial.get_positions(), atol=1e-8)


# ── (b) two-body hinge with a pair-derived bounded shape mode ────────


def test_two_body_hinge_with_pair_derived_shape_mode():
    initial, final = hinge_shape_endpoints()
    model = KinematicModel.from_structure_pair(initial, final)
    assert model.endpoint_policy is EndpointPolicy.BOUNDED_FLEXIBILITY
    assert len(model.joints) == 1
    assert len(model.modes) == 1
    start, stop, path, report = run_core_workflow(model, initial, final)

    assert report.accepted is True
    mode_id = model.modes[0].mode_id
    amplitude = stop.diagnostics["mode_values"][mode_id][0]
    assert amplitude == pytest.approx(1.0, abs=1e-5)
    assert model.modes[0].bounds[0] <= amplitude <= model.modes[0].bounds[1]
    assert stop.residuals.max_atom_A <= model.tolerances.fit_position_A

    # The mode value is an independently evaluable state variable: it grows
    # from zero to the fitted endpoint amplitude along the direct path.
    mode_block = model.layout.slice_for(f"mode:{mode_id}")
    sampled = [
        float(path.states[index].values[mode_block][0])
        for index in range(path.n_frames)
    ]
    assert sampled[0] == pytest.approx(0.0, abs=1e-12)
    assert sampled[-1] == pytest.approx(amplitude)
    assert np.all(np.diff(sampled) > 0.0)
    assert np.allclose(model.forward(path.stop), final.get_positions(), atol=1e-8)


# ── (c) mapped molecular-crystal pair with a periodic root ───────────


def test_mapped_periodic_pair_uses_crystal_frames_and_contact_screen():
    initial, final = periodic_pair()
    mapping = {atom_id: atom_id for atom_id in initial.to_ase().arrays["mck_atom_id"]}
    model = KinematicModel.from_structure_pair(
        initial, final, mapping=mapping, decomposition=RIGID_DECOMPOSITION
    )
    assert model.endpoint_policy is EndpointPolicy.STRICT_RIGID
    assert model.layout.roots and all(slot.periodic for slot in model.layout.roots)
    start, stop, path, report = run_core_workflow(model, initial, final)

    assert set(start.mapping) == set(model.atom_ids)
    assert report.accepted is True
    contact = report.check("periodic_contact")
    assert contact.passed is True
    assert "sampled frames only" in contact.detail

    frames = path.to_crystal_frames()
    assert len(frames) == path.n_frames
    for frame in frames:
        assert np.allclose(frame.lattice, initial.lattice)
        assert tuple(frame.pbc) == tuple(initial.pbc)

    description = describe_trajectory(model, frames)
    assert description.status == "described"
    shifts = {tuple(sorted(frame.image_shift.items())) for frame in description.frames}
    assert len(shifts) == 1, "the trajectory must stay on one lattice image"
    assert description.continuity[
        f"root:{model.layout.roots[0].body_id}:image_shift"
    ] == pytest.approx(0.0)
    assert description.frames[0].image_shift[model.layout.roots[1].body_id] == (
        0,
        0,
        0,
    )
    rotated_root = description.frames[-1].root_poses[model.layout.roots[1].body_id][0]
    assert not np.allclose(rotated_root, np.eye(3))


# ── (d) over-limit deformation is refused, never approximated ────────


def test_over_limit_deformation_is_refused():
    initial, final = hinge_shape_endpoints(scale=1.03)
    model = KinematicModel.from_structure_pair(initial, final)
    _, over_limit = hinge_shape_endpoints(scale=1.12)
    result = model.fit(over_limit, strict=True)
    assert result.accepted is False
    assert result.residuals.max_atom_A > model.tolerances.fit_position_A
    with pytest.raises(EndpointRepresentationError):
        result.require_representable()
    # The declared pair endpoint itself stays representable.
    assert model.fit(final, strict=True).accepted is True


# ── (e) cut ring: closure constraint reported by validation ──────────


def open_ring_model() -> KinematicModel:
    """Six-ring cut at one bond, with bridges kept as explicit joints."""
    view = structure_view(Atoms("C6", positions=ring_positions(6)))
    result = build_decomposition(
        view,
        policy=DecompositionPolicy(
            rotatable_policy="all_bridges",
            keep_rings_rigid=False,
            force_joints=((view.atom_ids[0], view.atom_ids[1]),),
        ),
    )
    return KinematicModel.from_decomposition(view, result)


def test_cut_ring_closure_constraint_is_reported_by_validation():
    model = open_ring_model()
    assert model.closure_edges
    (constraint,) = ring_closure_constraints(model, model.atom_ids)
    assert constraint.name == "ring_closure"
    assert sorted(constraint.units) == ["A", "rad", "rad"]

    reference = model.reference_state()
    static = interpolate_kinematic(
        model, reference, reference, n_images=3, constraints=(constraint,)
    )
    accepted = validate_kinematic_path(static, constraints=static.constraints)
    assert accepted.accepted is True
    assert accepted.check("constraint_satisfaction").passed is True

    joint_block = model.layout.slice_for(f"joint:{model.layout.joints[0].joint_id}")
    values = reference.as_array()
    values[joint_block] = 0.2
    moved = interpolate_kinematic(
        model,
        reference,
        model.state_from_array(values),
        n_images=3,
        constraints=(constraint,),
    )
    report = validate_kinematic_path(moved, constraints=moved.constraints)
    assert report.accepted is False
    check = report.check("constraint_satisfaction")
    assert check.passed is False
    assert "ring_closure" in check.detail
    assert "violates its tolerance" in check.detail


# ── (f) evaluation is independent of path progress ───────────────────


def test_identical_state_evaluation_is_independent_of_path_progress():
    initial, final = periodic_pair()
    model = KinematicModel.from_structure_pair(
        initial, final, decomposition=RIGID_DECOMPOSITION
    )
    start = model.fit(initial, strict=True)
    stop = model.fit(final, strict=True)
    dense = interpolate_kinematic(model, start.state, stop.state, n_images=21)
    sparse = interpolate_kinematic(model, start.state, stop.state, n_images=5)

    for lam in (0.0, 0.3, 0.5, 0.8, 1.0):
        assert np.allclose(
            model.forward(dense.evaluate(lam)),
            model.forward(sparse.evaluate(lam)),
            atol=model.tolerances.position_A,
        )
    assert dense.evaluate(0.0).is_close(dense.start, atol=1e-12)
    assert dense.evaluate(1.0).is_close(dense.stop, atol=1e-12)
    assert np.array_equal(dense.positions_at(0.4), model.forward(dense.evaluate(0.4)))

    state = dense.states[7]
    before = model.forward(state).copy()
    dense.to_ase_images()
    path_to_ase_images(dense)
    crystal_frames_from_path(dense)
    after = model.forward(state)
    assert np.array_equal(before, after)
