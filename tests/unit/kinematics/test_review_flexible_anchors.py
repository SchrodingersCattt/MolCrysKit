"""State-dependent joint attachment for flexible bodies (review P1-8).

``docs/kinematics.md`` section 3 offers two resolutions for a temporary
attachment geometry that moves when a flexible body deforms. The default is the
state-dependent one: ``_build_context`` reconstructs every joint frame from the
*deformed* attachment atoms, so the child anchor stays on the rotation axis and
the anchor bond keeps exactly its mode-deformed length for every joint
coordinate. ``FlexibilityPolicy.freeze_joint_anchors=True`` is the explicit
opt-out that projects the anchor displacement out of the mode instead.

The derivative surface follows: a mode that reorients a joint frame moves the
whole affected subtree, so ``jvp``/``vjp`` gain the chain
``mode -> axis/pivot -> descendant``.
"""

from __future__ import annotations

from dataclasses import replace

import networkx as nx
import numpy as np
import pytest
from ase import Atoms

import molcrys_kit.kinematics.decomposition as decomposition_module
import molcrys_kit.kinematics.forward as forward_module
from molcrys_kit.kinematics import (
    DecompositionError,
    DecompositionPolicy,
    EndpointRepresentationError,
    FlexibilityPolicy,
    KinematicError,
    KinematicModel,
    UnsupportedStructureError,
    build_decomposition,
    evaluate_positions,
    finite_difference_positions,
    joint_world_frame,
    jvp,
    structure_view,
    tangent_slices,
    tangent_size,
    vjp,
)
from molcrys_kit.operations import interpolate_kinematic
from molcrys_kit.structures.records import (
    CONNECTIVITY_REGIME_EXTENDED,
    ComponentConnectivity,
    ConnectivityReport,
)
from molcrys_kit.utils.geometry import (
    quaternion_to_rotation_matrix,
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


def hinge_views(shift: float = 0.1):
    """Two-body hinge whose *child anchor* deforms.

    Body 0 owns ``a0``/``a1`` and body 1 owns ``a2``/``a3``; ``a1`` and ``a2``
    are the joint attachment atoms. Moving ``a2`` gives the child body a
    pair-derived mode that carries a genuine anchor-bond change (the bond is in
    the xy plane, so a z displacement stretches it).
    """
    initial = Atoms("C4", positions=zigzag(4))
    target = initial.copy()
    positions = target.get_positions()
    positions[2] += np.array([0.0, 0.0, shift])
    target.set_positions(positions)
    return structure_view(initial), structure_view(target)


def two_body_hinge_views(shift: float = 0.1):
    """Same hinge with a mode on *both* bodies (parent pivot atom moves too)."""
    initial = Atoms("C4", positions=zigzag(4))
    target = initial.copy()
    positions = target.get_positions()
    positions[0] += np.array([0.0, 0.0, shift])
    positions[2] += np.array([0.0, 0.0, shift])
    target.set_positions(positions)
    return structure_view(initial), structure_view(target)


def hinge_model(flexibility: FlexibilityPolicy | None = None):
    view, target = hinge_views()
    result = build_decomposition(
        view, pair=target, flexibility=flexibility or FlexibilityPolicy()
    )
    return view, target, result, KinematicModel.from_decomposition(view, result)


def two_body_hinge_model(flexibility: FlexibilityPolicy | None = None):
    view, target = two_body_hinge_views()
    result = build_decomposition(
        view, pair=target, flexibility=flexibility or FlexibilityPolicy()
    )
    return view, target, result, KinematicModel.from_decomposition(view, result)


def test_exact_closure_attachment_progress_derivative():
    initial, final = two_body_hinge_views(0.08)
    mode = FlexibilityPolicy(mode="bounded_exact", max_local_displacement_A=0.2)
    model = KinematicModel.from_structure_pair(initial.structure, final.structure, flexibility=mode)
    assert model.joints and model.modes
    start = model.fit(initial.structure).require_representable().state
    stop = model.fit(final.structure).require_representable().state
    path = interpolate_kinematic(model, start, stop, n_images=2)
    assert np.allclose(path.positions_at(1), final.positions, atol=1e-5)
    step = 1e-6
    for u in (.15, .37, .79):
        numeric = (path.positions_at(u + step) - path.positions_at(u - step)) / (2 * step)
        assert np.allclose(path.positions_derivative_at(u), numeric, atol=1e-5)


def test_exact_closure_refuses_excess_and_marked_stereo_inversion():
    initial, final = two_body_hinge_views(0.15)
    with pytest.raises(EndpointRepresentationError, match="local displacement"):
        KinematicModel.from_structure_pair(initial.structure, final.structure,
                                          flexibility=FlexibilityPolicy(mode="bounded_exact", max_local_displacement_A=.001))
    tetrahedron = Atoms("CH4", positions=[[0, 0, 0], [.63, .63, .63], [.63, -.63, -.63],
                                           [-.63, .63, -.63], [-.63, -.63, .63]])
    tetrahedron.new_array("stereochemistry", np.array(["R", "", "", "", ""]))
    target = tetrahedron.copy()
    target.positions[:, 2] *= -1
    with pytest.raises(EndpointRepresentationError, match="handedness"):
        KinematicModel.from_structure_pair(tetrahedron, target,
                                          flexibility=FlexibilityPolicy(mode="bounded_exact", max_local_displacement_A=2.))


@pytest.mark.parametrize("ring", [False, True])
def test_exact_closure_supports_nested_joints_and_a_substituted_cycle(ring):
    if ring:
        coordinates = [[0., 0., .1], [1.5, 0., -.1], [1.5, 1.5, .1], [0., 1.5, -.1],
                       [-1.5, 0., .1], [-2.12, 0., .98], [-1.82, -.95, -.32], [-1.82, .95, -.32]]
        initial = Atoms("C5H3", positions=coordinates)
    else:
        initial = Atoms("C7", positions=zigzag(7))
    target = initial.copy()
    target.positions[:, 2] += np.linspace(-.04, .09, len(target))
    target.positions[2, 0] += .045
    model = KinematicModel.from_structure_pair(initial, target,
                                             flexibility=FlexibilityPolicy(mode="bounded_exact", max_local_displacement_A=.25))
    result = model.fit(target).require_representable()
    assert model.joints
    if ring:
        assert any(len(body.atom_ids) == 4 for body in model.bodies)
    else:
        assert len(model.joints) >= 2
    assert np.allclose(model.forward(result.state), target.positions, atol=1e-6)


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


def deformed_state(model, *, amplitude: float = 1.0, angle: float = 0.0):
    values = model.reference_state().as_array().copy()
    for mode in model.modes:
        values[model.layout.slice_for(f"mode:{mode.mode_id}")] = amplitude
    for joint in model.joints:
        values[model.layout.slice_for(f"joint:{joint.joint_id}")] = angle
    return model.state_from_array(values)


def sweep_anchor_distance(model, joint_anchor: tuple[str, str], *, angles: int = 17):
    """Anchor bond length while one joint runs a full turn at ``eta = 1``."""
    values = deformed_state(model).as_array()
    block = model.layout.slice_for(f"joint:{model.joints[0].joint_id}")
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


# ── default: the frame follows the deformed attachment atoms ─────────


def test_pair_derived_mode_keeps_its_anchor_displacement():
    view, target, result, model = hinge_model()
    (joint,) = result.joints
    child_atom = joint.chemical_anchor[1]
    mode, body, index, row = mode_row(result, child_atom)
    assert body.body_id == joint.child_body_id
    # The joint frame follows the anchor, so the mode carries the endpoint's
    # attachment displacement instead of having it projected away.
    assert float(np.linalg.norm(row[0])) > 1e-3
    entry = projections_by_atom(result)[child_atom]
    assert entry["frozen"] is False
    assert entry["removed_norm_A"] == 0.0
    assert entry["anchor_displacement_A"] == pytest.approx(
        float(np.linalg.norm(row[0]))
    )
    assert result.provenance["joint_anchors"]["freeze"] is False
    assert not any(child_atom in warning for warning in result.warnings)
    # The endpoint stays representable, which is what the attachment needs.
    fitted = model.fit(target.structure, strict=True)
    assert fitted.accepted is True
    assert fitted.residuals.max_atom_A <= model.tolerances.fit_position_A
    assert np.linalg.norm(mode.basis[0, index]) > 1e-3


def test_two_body_pair_endpoint_stays_representable():
    _view, target, result, model = two_body_hinge_model()
    assert len(result.modes) == 2, "both bodies declare a mode"
    fitted = model.fit(target.structure, strict=True)
    assert fitted.accepted is True
    assert fitted.residuals.max_atom_A <= model.tolerances.fit_position_A


def test_anchor_bond_is_preserved_along_the_joint_coordinate():
    view, _target, result, model = hinge_model()
    (joint,) = result.joints
    parent_index = view.index(joint.chemical_anchor[0])
    child_index = view.index(joint.chemical_anchor[1])
    reference_length = float(
        np.linalg.norm(view.positions[parent_index] - view.positions[child_index])
    )
    deformed = evaluate_positions(model, deformed_state(model))
    mode_deformed_length = float(
        np.linalg.norm(deformed[parent_index] - deformed[child_index])
    )
    lengths = sweep_anchor_distance(model, joint.chemical_anchor)
    assert np.abs(lengths - mode_deformed_length).max() <= 1e-10
    # The anchor bond really did change, so this is not the trivial rigid case.
    assert abs(mode_deformed_length - reference_length) > 1e-3


def test_joint_frame_is_reconstructed_from_the_deformed_anchors():
    view, target, result, model = two_body_hinge_model()
    (joint,) = result.joints
    parent_atom, child_atom = joint.chemical_anchor
    frame = joint_world_frame(model, deformed_state(model), joint.joint_id)
    # The parent body carries a mode too, so its pivot atom also moved.
    parent_row = mode_row(result, parent_atom)[3][0]
    expected_pivot = view.positions[view.index(parent_atom)] + parent_row
    expected_axis = (
        view.positions[view.index(child_atom)]
        + mode_row(result, child_atom)[3][0]
        - expected_pivot
    )
    expected_axis = expected_axis / np.linalg.norm(expected_axis)
    assert np.allclose(frame.axis_world, expected_axis)
    assert np.allclose(frame.pivot_world, expected_pivot)
    assert not np.allclose(frame.axis_world, joint.axis_parent)


def test_reconstructed_frame_matches_the_declared_frame_at_the_reference():
    view, _target, result, model = hinge_model()
    (joint,) = result.joints
    reference = model.reference_state()
    assert np.abs(evaluate_positions(model, reference) - view.positions).max() <= 1e-12
    parent_body = next(
        body for body in result.bodies if body.body_id == joint.parent_body_id
    )
    region = model.layout.slice_for(f"root:{parent_body.body_id}")
    parent_rotation = quaternion_to_rotation_matrix(
        reference.values[region.start : region.start + 4]
    )
    parent_translation = reference.values[region.start + 4 : region.start + 7]
    frame = joint_world_frame(model, reference, joint.joint_id)
    assert (
        np.abs(frame.axis_world - joint.axis_parent @ parent_rotation.T).max() <= 1e-12
    )
    assert (
        np.abs(
            frame.pivot_world
            - (joint.pivot_parent @ parent_rotation.T + parent_translation)
        ).max()
        <= 1e-12
    )
    attachment = forward_module._build_context(model, reference).joint_attachments[
        joint.joint_id
    ]
    assert attachment.reconstructed is True


# ── opt-out: freeze the frame and project the displacement out ───────


def test_freeze_opt_out_projects_the_anchor_and_warns():
    _view, _target, result, _model = two_body_hinge_model(
        FlexibilityPolicy(freeze_joint_anchors=True)
    )
    (joint,) = result.joints
    for role, atom_id in (
        ("parent", joint.chemical_anchor[0]),
        ("child", joint.chemical_anchor[1]),
    ):
        mode, _body, _index, row = mode_row(result, atom_id)
        entry = projections_by_atom(result)[atom_id]
        assert entry["role"] == role
        assert entry["frozen"] is True
        assert entry["removed_norm_A"] == pytest.approx(entry["anchor_displacement_A"])
        if entry["anchor_displacement_A"] > 1e-8:
            assert np.array_equal(row, np.zeros((1, 3)))
            assert any(
                atom_id in warning and mode.mode_id in warning
                for warning in result.warnings
            )


def test_frozen_mode_that_only_moves_the_anchor_is_refused():
    view = structure_view(Atoms("C4", positions=zigzag(4)))
    (joint,) = build_decomposition(view).joints
    child_atom = joint.chemical_anchor[1]
    displacement = np.array([0.0, 0.0, 0.03])
    with pytest.raises(DecompositionError) as excinfo:
        build_decomposition(
            view,
            flexibility=FlexibilityPolicy(
                mode="free",
                free_basis={child_atom: displacement},
                freeze_joint_anchors=True,
            ),
        )
    message = str(excinfo.value)
    assert "mode000" in message
    assert joint.joint_id in message
    assert child_atom in message
    assert "0.03" in message
    assert "freeze_joint_anchors=False" in message
    # The same declaration is legitimate under the default policy.
    result = build_decomposition(
        view,
        flexibility=FlexibilityPolicy(
            mode="free", free_basis={child_atom: displacement}
        ),
    )
    assert np.allclose(mode_row(result, child_atom)[3][0], displacement)


# ── degenerate geometry and fallbacks ───────────────────────────────


def test_degenerate_attachment_is_refused():
    view = structure_view(Atoms("C4", positions=zigzag(4)))
    (joint,) = build_decomposition(view).joints
    parent_atom, child_atom = joint.chemical_anchor
    bond = (
        view.positions[view.index(child_atom)] - view.positions[view.index(parent_atom)]
    )
    result = build_decomposition(
        view, flexibility=FlexibilityPolicy(mode="free", free_basis={child_atom: -bond})
    )
    model = KinematicModel.from_decomposition(view, result)
    with pytest.raises(KinematicError, match="coincide"):
        evaluate_positions(model, deformed_state(model))


def test_anchorless_joint_falls_back_to_the_declared_frame():
    view = structure_view(Atoms("C4", positions=zigzag(4)))
    result = build_decomposition(view)
    anchorless = replace(result.joints[0], chemical_anchor=None)
    model = KinematicModel.from_decomposition(
        view, replace(result, joints=(anchorless,))
    )
    reference = model.reference_state()
    attachment = forward_module._build_context(model, reference).joint_attachments[
        anchorless.joint_id
    ]
    assert attachment.reconstructed is False
    parent = next(
        body for body in result.bodies if body.body_id == anchorless.parent_body_id
    )
    region = model.layout.slice_for(f"root:{parent.body_id}")
    parent_rotation = quaternion_to_rotation_matrix(
        reference.values[region.start : region.start + 4]
    )
    frame = joint_world_frame(model, reference, anchorless.joint_id)
    assert np.allclose(frame.axis_world, anchorless.axis_parent @ parent_rotation.T)


# ── derivatives ─────────────────────────────────────────────────────


def test_jvp_matches_finite_differences_for_the_frame_coupling():
    _view, _target, result, model = two_body_hinge_model()
    assert len(result.modes) == 2, "fixture must have a parent and a child mode"
    state = deformed_state(model, amplitude=0.5, angle=0.7)
    slices = tangent_slices(model)
    worst = 0.0
    for mode in result.modes:
        block = slices[f"mode:{mode.mode_id}"]
        for index in range(block.start, block.stop):
            step = np.zeros(tangent_size(model))
            step[index] = 1.0
            analytic = jvp(model, state, step)
            numeric = finite_difference_positions(model, state, step)
            worst = max(
                worst,
                float(np.linalg.norm(analytic - numeric))
                / max(float(np.linalg.norm(numeric)), 1e-30),
            )
    assert worst <= 1e-5


def test_vjp_is_the_exact_transpose_of_jvp():
    _view, _target, result, model = two_body_hinge_model()
    state = deformed_state(model, amplitude=0.5, angle=0.7)
    gradient = np.random.default_rng(7).normal(size=(model.view.n_atoms, 3))
    slices = tangent_slices(model)
    for mode in result.modes:
        block = slices[f"mode:{mode.mode_id}"]
        for index in range(block.start, block.stop):
            step = np.zeros(tangent_size(model))
            step[index] = 1.0
            left = float(np.sum(gradient * jvp(model, state, step)))
            right = float(vjp(model, state, gradient) @ step)
            assert abs(left - right) <= 1e-9 * max(1.0, abs(left))


def test_parent_mode_moves_the_pivot_and_the_whole_subtree():
    view = structure_view(Atoms("C4", positions=zigzag(4)))
    (joint,) = build_decomposition(view).joints
    parent_atom, child_atom = joint.chemical_anchor
    far_atom = view.atom_ids[3]
    # A perpendicular displacement of the parent pivot atom; the child body has no
    # mode of its own, so the only path to its atoms is the reconstructed frame.
    perpendicular = np.cross(joint.axis_parent, [0.0, 0.0, 1.0])
    perpendicular = perpendicular / np.linalg.norm(perpendicular)
    result = build_decomposition(
        view,
        flexibility=FlexibilityPolicy(
            mode="free", free_basis={parent_atom: 0.05 * perpendicular}
        ),
    )
    model = KinematicModel.from_decomposition(view, result)
    state = deformed_state(model, amplitude=0.5, angle=0.7)
    mode = result.modes[0]
    block = tangent_slices(model)[f"mode:{mode.mode_id}"]
    step = np.zeros(tangent_size(model))
    step[block.start] = 1.0
    numeric = finite_difference_positions(model, state, step)
    parent_index = view.index(parent_atom)
    child_index = view.index(child_atom)
    far_index = view.index(far_atom)
    # The pivot atom moves, the anchor stays glued to the reconstructed axis, and
    # the rest of the child body follows: dropping the parent-side term would
    # leave the subtree motion out of the analytic derivative.
    assert np.linalg.norm(numeric[parent_index]) > 1e-6
    assert np.allclose(numeric[child_index], 0.0, atol=1e-8)
    assert np.linalg.norm(numeric[far_index]) > 1e-6
    assert np.allclose(jvp(model, state, step), numeric, atol=1e-6)


def test_protected_groups_and_anchor_records_coexist():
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
    mode, body, _index, _row = mode_row(result, joint.chemical_anchor[0])
    indices = [body.atom_ids.index(atom_id) for atom_id in group]
    group_basis = mode.basis[0][indices]
    points = body.local_positions[indices]
    centered = points - points.mean(axis=0)
    for axis in np.eye(3):
        assert abs(float(np.dot(group_basis.sum(axis=0), axis))) <= 1e-12
        rotation = np.cross(axis, centered).reshape(-1)
        assert abs(float(np.dot(group_basis.reshape(-1), rotation))) <= 1e-12
    assert any("protected atom groups" in warning for warning in result.warnings)


def test_anchor_records_are_deterministic():
    view, target = two_body_hinge_views()
    first = build_decomposition(view, pair=target, flexibility=FlexibilityPolicy())
    second = build_decomposition(view, pair=target, flexibility=FlexibilityPolicy())
    assert first.warnings == second.warnings
    assert first.provenance["joint_anchors"] == second.provenance["joint_anchors"]
    assert [mode.mode_id for mode in first.modes] == [
        mode.mode_id for mode in second.modes
    ]
    for left, right in zip(first.modes, second.modes):
        assert np.array_equal(left.basis, right.basis)
    assert (
        first.provenance["pair"]["attachment_aware_bodies"]
        == second.provenance["pair"]["attachment_aware_bodies"]
    )


# ── translation-symmetric components ────────────────────────────────


class _GraphSource:
    """Minimal component source exposing a pre-built graph."""

    def __init__(self, graph):
        self._graph = graph

    def get_graph(self):
        return self._graph


def _ring_view(rank: int = 1, self_image: bool = False):
    """Six-ring whose closing bond crosses a cell face, plus a connectivity report."""
    n_atoms = 6
    graph = nx.Graph()
    for node in range(n_atoms):
        graph.add_node(node)
    if self_image:
        graph.add_edge(0, 0, distance=1.5, image_shift=(0, 1, 0))
    for node in range(n_atoms):
        data = {"distance": 1.5}
        if node == n_atoms - 1:
            data["image_shift"] = (1, 0, 0)
        graph.add_edge(node, (node + 1) % n_atoms, **data)
    positions = np.column_stack(
        [np.arange(n_atoms) * 1.5, np.zeros(n_atoms), np.zeros(n_atoms)]
    )
    atom_ids = tuple(f"a{index}" for index in range(n_atoms))
    component = decomposition_module.ComponentView(
        index=0,
        source=_GraphSource(graph),
        atom_ids=atom_ids,
        symbols=tuple("C" for _ in range(n_atoms)),
        positions=positions,
        global_indices=tuple(range(n_atoms)),
    )
    generator_count = max(rank, 1)
    generators = tuple((1, 0, 0) for _ in range(min(generator_count, 3)))
    report = ConnectivityReport(
        regime=CONNECTIVITY_REGIME_EXTENDED,
        max_rank=rank,
        components=(
            ComponentConnectivity(
                molecule_index=0,
                rank=rank,
                regime=CONNECTIVITY_REGIME_EXTENDED,
                translation_generators=generators,
            ),
        ),
    )
    return decomposition_module.StructureView(
        structure=None,
        atom_ids=atom_ids,
        symbols=tuple("C" for _ in range(n_atoms)),
        positions=positions,
        lattice=np.diag([9.0, 9.0, 9.0]),
        pbc=(True, True, True),
        components=(component,),
        index_of={atom_id: index for index, atom_id in enumerate(atom_ids)},
        connectivity_regime=report.regime,
        connectivity_report=report,
    )


def test_translation_symmetric_component_gets_a_periodic_root():
    view = _ring_view()
    result = build_decomposition(view)
    records = result.provenance["symmetric_components"]
    assert [record["component"] for record in records] == [0]
    assert records[0]["rank"] == 1
    assert records[0]["translation_basis"] == [[1, 0, 0]]
    assert any("whole-lattice translation" in warning for warning in result.warnings)
    # The wrapping bond is kept, so the ring stays one body.
    assert len(result.bodies) == 1
    assert result.joints == ()
    model = KinematicModel.from_decomposition(view, result)
    assert model.layout.roots[0].periodic is True


def test_full_dimensional_winding_is_still_refused():
    with pytest.raises(UnsupportedStructureError, match="every periodic direction"):
        build_decomposition(_ring_view(rank=3))


def test_self_image_bond_is_still_refused():
    with pytest.raises(UnsupportedStructureError, match="own periodic image"):
        build_decomposition(_ring_view(self_image=True))
