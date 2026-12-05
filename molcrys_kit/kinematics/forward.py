"""Forward kinematics and tangent derivatives.

Evaluation is single valued: ``evaluate_positions(model, state)`` depends only
on the model and the state, never on path progress. Body transforms compose as
``A_p o K_j`` with the row-vector convention of
:mod:`molcrys_kit.utils.geometry`::

    K_j(theta) = Rot(axis, pivot, theta) o (I, c_child - c_parent)
    world(r)   = r @ R.T + t

The joint frame is state dependent (``docs/kinematics.md`` section 3): ``axis``
and ``pivot`` are reconstructed from the *deformed* attachment atoms, so the
child anchor always lies on the rotation axis and the anchor bond keeps exactly
its mode-deformed length for every joint coordinate. A joint without a usable
chemical anchor pair falls back to the declared
:class:`~molcrys_kit.kinematics.model.JointSpec` frame, and the fallback is
recorded in the evaluation context. Explicit parent or child attachment frames
instead use the reference-calibrated SE(3) composition
``A_parent(q) J(theta) A_child(q)^-1``. Their derivatives are included in the
same JVP/VJP chain as the existing two-anchor joints.

The analytic tangent blocks are (see ``docs/kinematics.md``, section 4):

* rotational joint ``j``: ``dX_i/dtheta_j = axis_world x (X_i - pivot_world)``;
* Cartesian root translation: identity block;
* fractional root translation at fixed cell: the row lattice ``L``;
* cell strain: ``L_ref @ frechet_derivative(expm, A, E_a)`` for the six
  symmetric generators;
* local modes: the body-frame basis rotated into the world frame, plus the
  joint-frame reorientation the mode causes on every joint attached to its body
  (``daxis/deta = (I - axis axis^T) dd/deta / |d|``, ``dR/daxis`` from
  Rodrigues, and ``(I - R) dpivot/deta`` for descendants of the pivot).
  A nonlinear body chart replaces that basis with its own derivative: the
  local row is ``geometry.jvp(eta, tangent)``, and attachment derivatives use
  the instantaneous columns ``geometry.jvp(eta, e_k)``. Affine charts keep
  ``mode.basis``.

Nothing here builds a dense global Jacobian unless the caller asks for it, and
no derivative is defined across a minimum-image switch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..utils.geometry import (
    get_rotation_matrix,
    quaternion_to_rotation_matrix,
    rotation_exp_vector,
    rotation_log_vector,
    rotation_matrix_to_quaternion,
)
from .coordinates import KinematicState
from .errors import KinematicModelError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .model import KinematicModel


@dataclass(frozen=True)
class JointFrame:
    """World-frame axis and pivot of one joint at a state."""

    axis_world: np.ndarray
    pivot_world: np.ndarray


#: Below this distance the two attachment atoms of a joint have coalesced and the
#: joint axis is undefined; a mode that collapses them is refused, not smoothed.
_DEGENERATE_ATTACHMENT_A = 1e-12


@dataclass(frozen=True)
class _JointAttachment:
    """Deformed attachment geometry of one joint, in the parent body frame.

    ``axis`` and ``pivot`` are reconstructed from the *deformed* attachment
    atoms when ``reconstructed`` is true; otherwise they are the declared
    ``JointSpec`` values (a joint without a usable chemical anchor pair). The
    flag is what makes the fallback auditable in the evaluation context.
    """

    parent_body_id: str
    child_body_id: str
    pivot_index: int | None
    anchor_index: int | None
    axis: np.ndarray
    pivot: np.ndarray
    distance: float
    reconstructed: bool


@dataclass
class _Evaluation:
    """Everything one forward evaluation needs for value and tangent queries."""

    lattice: np.ndarray | None
    rotations: dict[str, np.ndarray]
    translations: dict[str, np.ndarray]
    fractional_roots: dict[str, np.ndarray]
    joint_values: dict[str, float]
    joint_frames: dict[str, JointFrame]
    mode_phi: dict[str, np.ndarray]
    body_atoms: dict[str, np.ndarray]
    subtree_atoms: dict[str, np.ndarray]
    body_local: dict[str, np.ndarray] = field(default_factory=dict)
    joint_attachments: dict[str, _JointAttachment] = field(default_factory=dict)
    joint_rotations: dict[str, np.ndarray] = field(default_factory=dict)
    joint_translations: dict[str, np.ndarray] = field(default_factory=dict)
    centroids: dict[str, np.ndarray] = field(default_factory=dict)
    children: dict[str, list[str]] = field(default_factory=dict)
    positions: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _current_lattice(
    model: "KinematicModel", state: KinematicState
) -> np.ndarray | None:
    """Lattice at the state: the strain-chart image or the fixed reference."""
    if model.layout.cell is None:
        return model.view.lattice
    block = model.layout.slice_for("cell")
    return model.layout.cell.chart.lattice(state.values[block])


def current_lattice(
    model: "KinematicModel", state: KinematicState
) -> np.ndarray | None:
    """Lattice of a state: the strain-chart image, or the fixed reference.

    This is the single state-dependent cell accessor every consumer must use -
    forward kinematics, endpoint fitting (including the cell residual),
    periodic constraints, contact screening and the structure/ASE adapters. A
    model without a cell slot always reports the reference lattice, so the
    fixed-cell case is the degenerate case of the same code path rather than a
    separate convention.

    The returned matrix follows the row convention (rows are lattice vectors)
    and is a fresh array; mutating it never touches the model.
    """
    if not isinstance(state, KinematicState):
        raise KinematicModelError("current_lattice expects a KinematicState")
    if state.values.shape[0] != model.layout.size:
        raise KinematicModelError(
            f"state carries {state.values.shape[0]} coordinates; the model layout "
            f"expects {model.layout.size}"
        )
    lattice = _current_lattice(model, state)
    if lattice is None:
        return None
    return np.array(lattice, dtype=float, copy=True)


def _body_centroid(model: "KinematicModel", body) -> np.ndarray:
    return np.asarray(
        model.view.positions[list(body.global_indices)], dtype=float
    ).mean(axis=0)


def _joint_attachments(
    model: "KinematicModel",
    body_by_id: dict[str, object],
    body_phi: dict[str, np.ndarray],
    centroids: dict[str, np.ndarray],
) -> dict[str, _JointAttachment]:
    """Deformed attachment geometry of every joint, in the parent body frame.

    ``pivot_local = r0[parent_pivot_atom] + phi_parent[pivot_atom]`` and
    ``anchor_local = (c_child - c_parent) + r0[child_anchor_atom] +
    phi_child[anchor_atom]`` with ``r0`` the body-local reference template and
    ``phi`` the mode displacement of the owning body. The axis is the normalized
    vector between the two *deformed* attachment atoms.

    Two consequences make this the state-dependent attachment of
    ``docs/kinematics.md`` section 3: the child anchor lies on the rotation axis
    for every joint coordinate, so rotating the joint never changes the anchor
    bond; and the anchor bond length is exactly its mode-deformed value, so a
    local mode can carry an attachment-bond change that a frozen frame cannot.

    A joint whose ``chemical_anchor`` is missing or unusable keeps the declared
    :class:`~molcrys_kit.kinematics.model.JointSpec` frame and is flagged
    ``reconstructed=False`` in the evaluation context. At zero mode amplitude the
    reconstruction reproduces the declared frame to machine precision, so
    ``reference_state()`` still reproduces the reference structure exactly.
    """
    attachments: dict[str, _JointAttachment] = {}
    for joint in model.joints:
        parent = body_by_id.get(joint.parent_body_id)
        child = body_by_id.get(joint.child_body_id)
        if parent is None or child is None:  # pragma: no cover - model validation
            raise KinematicModelError(
                f"joint {joint.joint_id!r} references an unknown body"
            )
        if joint.parent_attachment is not None or joint.child_attachment is not None:
            attachments[joint.joint_id] = _JointAttachment(
                parent_body_id=joint.parent_body_id,
                child_body_id=joint.child_body_id,
                pivot_index=None,
                anchor_index=None,
                axis=joint.axis_parent,
                pivot=joint.pivot_parent,
                distance=0.0,
                reconstructed=False,
            )
            continue
        pivot_index = anchor_index = None
        anchor = joint.chemical_anchor
        if anchor is not None and len(anchor) == 2:
            parent_atom, child_atom = anchor
            if parent_atom in parent.atom_ids and child_atom in child.atom_ids:
                pivot_index = parent.atom_ids.index(parent_atom)
                anchor_index = child.atom_ids.index(child_atom)
        if pivot_index is None or anchor_index is None:
            attachments[joint.joint_id] = _JointAttachment(
                parent_body_id=joint.parent_body_id,
                child_body_id=joint.child_body_id,
                pivot_index=None,
                anchor_index=None,
                axis=joint.axis_parent,
                pivot=joint.pivot_parent,
                distance=0.0,
                reconstructed=False,
            )
            continue
        parent_atom = parent.atom_ids[pivot_index]
        child_atom = child.atom_ids[anchor_index]
        parent_centroid = centroids[parent.body_id]
        # Reference position minus the parent centroid plus the body-local mode
        # displacement: the body frames are identity-oriented at the reference,
        # so the sum is directly the deformed coordinate in the parent frame.
        # An undeformed atom gives exactly the declared pivot/axis operands.
        pivot_local = (
            model.view.positions[model.view.index(parent_atom)]
            - parent_centroid
            + body_phi[parent.body_id][pivot_index]
        )
        anchor_local = (
            model.view.positions[model.view.index(child_atom)]
            - parent_centroid
            + body_phi[child.body_id][anchor_index]
        )
        direction = anchor_local - pivot_local
        distance = float(np.linalg.norm(direction))
        if distance <= _DEGENERATE_ATTACHMENT_A:
            raise KinematicModelError(
                f"joint {joint.joint_id!r} attachment atoms {parent_atom!r}-"
                f"{child_atom!r} coincide ({distance:.3e} A); the joint axis is "
                "undefined. Declare a mode that keeps the attachment atoms apart"
            )
        attachments[joint.joint_id] = _JointAttachment(
            parent_body_id=joint.parent_body_id,
            child_body_id=joint.child_body_id,
            pivot_index=pivot_index,
            anchor_index=anchor_index,
            axis=direction / distance,
            pivot=pivot_local,
            distance=distance,
            reconstructed=True,
        )
    return attachments


def _general_joint_data(joint, parent, child, body_local, centroids, theta):
    """Evaluate ``A_parent J A_child^-1`` with exact reference calibration."""
    from .attachments import FixedAttachmentFrame, validate_attachment_pose

    parent_frame = joint.parent_attachment or FixedAttachmentFrame(
        origin=joint.pivot_parent
    )
    child_frame = joint.child_attachment or FixedAttachmentFrame()
    parent_rotation, parent_origin = validate_attachment_pose(
        parent_frame, parent, body_local[parent.body_id]
    )
    child_rotation, child_origin = validate_attachment_pose(
        child_frame, child, body_local[child.body_id]
    )
    parent_ref, parent_origin_ref = validate_attachment_pose(
        parent_frame, parent, parent.local_positions
    )
    child_ref, child_origin_ref = validate_attachment_pose(
        child_frame, child, child.local_positions
    )
    offset = centroids[child.body_id] - centroids[parent.body_id]
    constant_rotation = parent_ref.T @ child_ref
    constant_translation = parent_ref.T @ (
        offset + child_origin_ref - parent_origin_ref
    )
    local_axis = parent_ref.T @ joint.axis_parent
    if joint.kind == "prismatic":
        joint_rotation = np.eye(3)
        joint_shift = local_axis * theta
    else:
        joint_rotation = get_rotation_matrix(local_axis, theta)
        joint_shift = np.zeros(3)
    shift = joint_rotation @ constant_translation + joint_shift
    relative_rotation = (
        parent_rotation @ joint_rotation @ constant_rotation @ child_rotation.T
    )
    relative_translation = (
        parent_origin + parent_rotation @ shift - relative_rotation @ child_origin
    )
    return (
        relative_rotation,
        relative_translation,
        parent_rotation @ local_axis,
        parent_origin,
        parent_frame,
        child_frame,
        parent_rotation,
        child_rotation,
        child_origin,
        joint_rotation,
        constant_rotation,
        shift,
    )


def _nonlinear_geometry(body):
    """Return a body's chart when it is explicitly nonlinear, else ``None``.

    Missing geometry and every affine chart (including objects that do not
    declare ``affine``) stay on the linear ``mode.basis`` path.
    """
    geometry = getattr(body, "geometry", None)
    if geometry is None or geometry.affine:
        return None
    return geometry


def _instantaneous_displacement_basis(body, coordinates: np.ndarray) -> np.ndarray:
    """Columns ``geometry.jvp(eta, e_k)``, shaped ``(k, n, 3)``.

    This is the displacement basis attachment derivatives need at the current
    chart point. It is not written back onto ``LocalModeSpec.basis``.
    """
    geometry = body.geometry
    size = int(geometry.size)
    coordinates = np.asarray(coordinates, dtype=float)
    columns = [
        np.asarray(geometry.jvp(coordinates, column), dtype=float)
        for column in np.eye(size, dtype=float)
    ]
    if columns:
        basis = np.stack(columns, axis=0)
    else:
        basis = np.zeros((0, body.local_positions.shape[0], 3), dtype=float)
    expected = (size, body.local_positions.shape[0], 3)
    if basis.shape != expected or not np.isfinite(basis).all():
        raise KinematicModelError(
            f"body {body.body_id!r} nonlinear geometry jvp did not return a "
            f"finite {expected} displacement"
        )
    return basis


def _general_joint_derivatives(
    joint, parent, child, body_local, centroids, theta, mode, basis=None
):
    """Analytic mode derivatives of the generalized relative pose.

    ``basis`` is an optional instantaneous displacement basis of shape
    ``(k, n, 3)``. Affine modes omit it and keep ``mode.basis``.
    """
    (
        rotation,
        _translation,
        _axis,
        _pivot,
        parent_frame,
        child_frame,
        parent_rotation,
        child_rotation,
        child_origin,
        joint_rotation,
        constant_rotation,
        shift,
    ) = _general_joint_data(joint, parent, child, body_local, centroids, theta)
    displacement = mode.basis if basis is None else basis
    size = displacement.shape[0]
    d_parent, d_parent_origin = np.zeros((size, 3, 3)), np.zeros((size, 3))
    d_child, d_child_origin = np.zeros((size, 3, 3)), np.zeros((size, 3))
    if mode.body_id == parent.body_id:
        d_parent, d_parent_origin = parent_frame.jvp(
            parent, body_local[parent.body_id], displacement
        )
    if mode.body_id == child.body_id:
        d_child, d_child_origin = child_frame.jvp(
            child, body_local[child.body_id], displacement
        )
    d_parent, d_parent_origin = (
        np.asarray(d_parent, dtype=float),
        np.asarray(d_parent_origin, dtype=float),
    )
    d_child, d_child_origin = (
        np.asarray(d_child, dtype=float),
        np.asarray(d_child_origin, dtype=float),
    )
    for derivative, origin_derivative in (
        (d_parent, d_parent_origin),
        (d_child, d_child_origin),
    ):
        if (
            np.shape(derivative) != (size, 3, 3)
            or np.shape(origin_derivative) != (size, 3)
            or not np.isfinite(derivative).all()
            or not np.isfinite(origin_derivative).all()
        ):
            raise KinematicModelError(
                "attachment frame jvp returned an invalid or non-finite derivative"
            )
    d_rotation = (
        d_parent @ joint_rotation @ constant_rotation @ child_rotation.T
        + parent_rotation
        @ joint_rotation
        @ constant_rotation
        @ d_child.transpose(0, 2, 1)
    )
    d_translation = (
        d_parent_origin
        + np.einsum("kij,j->ki", d_parent, shift)
        - np.einsum("kij,j->ki", d_rotation, child_origin)
        - d_child_origin @ rotation.T
    )
    return d_rotation, d_translation


def _attachment_derivative(
    context: "_Evaluation",
    joint,
    mode,
    basis=None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(d axis, d pivot)`` of one joint frame w.r.t. one mode's coordinates.

    Only a mode on one of the two bodies that own the attachment atoms can move
    the frame: the child anchor row belongs to the child body's basis, the
    parent pivot row to the parent's. ``d axis = (I - a a^T) d w / |w|`` with
    ``d w`` the difference of those two rows. ``basis``, when given, replaces
    ``mode.basis`` with the instantaneous chart derivative and is not stored
    on the mode.
    """
    displacement = mode.basis if basis is None else basis
    size = displacement.shape[0]
    attachment = context.joint_attachments[joint.joint_id]
    if not attachment.reconstructed:
        return np.zeros((size, 3)), np.zeros((size, 3))
    direction = np.zeros((size, 3))
    pivot = np.zeros((size, 3))
    if attachment.child_body_id == mode.body_id:
        direction += displacement[:, attachment.anchor_index, :]
    if attachment.parent_body_id == mode.body_id:
        direction -= displacement[:, attachment.pivot_index, :]
        pivot += displacement[:, attachment.pivot_index, :]
    axis = attachment.axis
    projector = np.eye(3) - np.outer(axis, axis)
    return (direction @ projector) / attachment.distance, pivot


def _mode_frame_effect(
    model: "KinematicModel",
    context: "_Evaluation",
    mode,
    basis=None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """``(dR, dt)`` per body moved by the joint frames that a mode reorients.

    The joint frame of a joint is a function of the two attachment atoms, so a
    mode on the parent body (through the pivot row) and a mode on the child body
    (through the anchor row) changes ``axis`` and ``pivot`` of that joint, and
    therefore the transform of the whole child subtree. The walk starts at the
    mode's own body -- whose incoming joint is reoriented by the mode's own
    anchor row -- and descends the body forest, so the parent-side pivot motion
    reaches every descendant.

    Derivative chain, with ``M`` and ``J`` the joint rotation and translation::

        dR_b = dR_p M + R_p dM
        dJ   = dpivot (I - M^T) + (offset - pivot) dM^T     # torsion
        dJ   = daxis * theta                               # prismatic
        dt_b = dJ R_p^T + J dR_p^T + dt_p

    ``basis`` is the optional instantaneous displacement basis of a nonlinear
    chart. Affine modes leave it unset and differentiate ``mode.basis``.
    """
    displacement = mode.basis if basis is None else basis
    size = displacement.shape[0]
    body_by_id = {body.body_id: body for body in model.bodies}
    joint_by_id = {joint.joint_id: joint for joint in model.joints}
    d_rotations: dict[str, np.ndarray] = {}
    d_translations: dict[str, np.ndarray] = {}
    mode_body = body_by_id[mode.body_id]

    def joint_terms(joint, parent_id: str, child_id: str):
        if joint.parent_attachment is not None or joint.child_attachment is not None:
            return _general_joint_derivatives(
                joint,
                body_by_id[parent_id],
                body_by_id[child_id],
                context.body_local,
                context.centroids,
                context.joint_values[joint.joint_id],
                mode,
                basis,
            )
        d_axis, d_pivot = _attachment_derivative(context, joint, mode, basis)
        theta = context.joint_values[joint.joint_id]
        joint_rotation = context.joint_rotations[joint.joint_id]
        if joint.kind == "prismatic":
            d_rotation = np.zeros((size, 3, 3))
            d_translation = d_axis * theta
        else:
            sin_theta = np.sin(theta)
            cos_theta = np.cos(theta)
            axis = context.joint_attachments[joint.joint_id].axis
            skew = np.zeros((size, 3, 3))
            skew[:, 0, 1] = -d_axis[:, 2]
            skew[:, 0, 2] = d_axis[:, 1]
            skew[:, 1, 0] = d_axis[:, 2]
            skew[:, 1, 2] = -d_axis[:, 0]
            skew[:, 2, 0] = -d_axis[:, 1]
            skew[:, 2, 1] = d_axis[:, 0]
            d_rotation = sin_theta * skew + (1.0 - cos_theta) * (
                d_axis[:, :, None] * axis[None, None, :]
                + axis[None, :, None] * d_axis[:, None, :]
            )
            offset = context.centroids[child_id] - context.centroids[parent_id]
            pivot = context.joint_attachments[joint.joint_id].pivot
            d_translation = d_pivot @ (np.eye(3) - joint_rotation.T) + (
                offset - pivot
            ) @ d_rotation.transpose(0, 2, 1)
        return d_rotation, d_translation

    if mode_body.parent_id is not None:
        joint = joint_by_id[mode_body.joint_id]
        parent_rotation = context.rotations[mode_body.parent_id]
        d_rotation, d_translation = joint_terms(
            joint, mode_body.parent_id, mode_body.body_id
        )
        d_rotations[mode_body.body_id] = parent_rotation @ d_rotation
        d_translations[mode_body.body_id] = d_translation @ parent_rotation.T
    else:
        d_rotations[mode_body.body_id] = np.zeros((size, 3, 3))
        d_translations[mode_body.body_id] = np.zeros((size, 3))

    queue = [mode_body.body_id]
    cursor = 0
    while cursor < len(queue):
        body_id = queue[cursor]
        cursor += 1
        for child_id in context.children[body_id]:
            child = body_by_id[child_id]
            joint = joint_by_id[child.joint_id]
            d_rotation, d_translation = joint_terms(joint, body_id, child_id)
            parent_rotation = context.rotations[body_id]
            joint_translation = context.joint_translations[joint.joint_id]
            d_rotations[child_id] = (
                d_rotations[body_id] @ context.joint_rotations[joint.joint_id]
                + parent_rotation @ d_rotation
            )
            d_translations[child_id] = (
                d_translation @ parent_rotation.T
                + joint_translation @ d_rotations[body_id].transpose(0, 2, 1)
                + d_translations[body_id]
            )
            queue.append(child_id)
    return d_rotations, d_translations


def _build_context(model: "KinematicModel", state: KinematicState) -> _Evaluation:
    validate_state(model, state)
    layout = model.layout
    lattice = _current_lattice(model, state)
    bodies = tuple(model.bodies)
    body_by_id = {body.body_id: body for body in bodies}
    children: dict[str, list[str]] = {body.body_id: [] for body in bodies}
    roots: list[str] = []
    for body in bodies:
        if body.is_root:
            roots.append(body.body_id)
            continue
        if body.parent_id is None or body.joint_id is None:
            raise KinematicModelError(
                f"body {body.body_id!r} is not a root but has no parent joint"
            )
        if body.parent_id not in body_by_id:
            raise KinematicModelError(
                f"body {body.body_id!r} references unknown parent {body.parent_id!r}"
            )
        children[body.parent_id].append(body.body_id)
    if not roots:
        raise KinematicModelError("the model has no root body")

    mode_phi: dict[str, np.ndarray] = {}
    mode_ids_by_body: dict[str, list[str]] = {body.body_id: [] for body in bodies}
    for mode in model.modes:
        if mode.body_id not in body_by_id:
            raise KinematicModelError(
                f"mode {mode.mode_id!r} references unknown body {mode.body_id!r}"
            )
        eta = state.values[layout.slice_for(f"mode:{mode.mode_id}")]
        mode_ids_by_body[mode.body_id].append(mode.mode_id)
        if _nonlinear_geometry(body_by_id[mode.body_id]) is not None:
            continue
        mode_phi[mode.mode_id] = np.einsum("k,kij->ij", eta, mode.basis)

    joint_by_id = {joint.joint_id: joint for joint in model.joints}
    joint_values = {
        joint.joint_id: float(
            state.values[layout.slice_for(f"joint:{joint.joint_id}")][0]
        )
        for joint in model.joints
    }
    root_slots = {slot.body_id: slot for slot in layout.roots}

    rotations: dict[str, np.ndarray] = {}
    translations: dict[str, np.ndarray] = {}
    fractional_roots: dict[str, np.ndarray] = {}
    for root_id in roots:
        block = layout.slice_for(f"root:{root_id}")
        slot = root_slots.get(root_id)
        if slot is None:
            raise KinematicModelError(
                f"root body {root_id!r} has no root slot in the layout"
            )
        quaternion = state.values[block.start : block.start + 4]
        rotations[root_id] = quaternion_to_rotation_matrix(quaternion)
        translation = np.array(
            state.values[block.start + 4 : block.start + 7], dtype=float
        )
        if slot.periodic:
            if lattice is None:
                raise KinematicModelError(f"periodic root {root_id!r} needs a lattice")
            fractional_roots[root_id] = translation
            translations[root_id] = translation @ lattice
        else:
            translations[root_id] = translation

    centroids = {body.body_id: _body_centroid(model, body) for body in bodies}
    body_local: dict[str, np.ndarray] = {}
    body_phi: dict[str, np.ndarray] = {}
    for body in bodies:
        geometry = _nonlinear_geometry(body)
        if geometry is None:
            local = np.array(body.local_positions, dtype=float, copy=True)
            for mode_id in mode_ids_by_body[body.body_id]:
                local = local + mode_phi[mode_id]
            if body.geometry is not None:
                body.geometry.validate_positions(local)
            body_local[body.body_id] = local
            body_phi[body.body_id] = local - np.asarray(
                body.local_positions, dtype=float
            )
            continue
        mode_ids = mode_ids_by_body[body.body_id]
        if len(mode_ids) != 1:
            raise KinematicModelError(
                f"body {body.body_id!r} nonlinear geometry requires exactly one "
                f"local mode, found {len(mode_ids)}"
            )
        eta = state.values[layout.slice_for(f"mode:{mode_ids[0]}")]
        local = np.array(geometry.value(eta), dtype=float, copy=True)
        geometry.validate_positions(local)
        reference = np.asarray(geometry.reference_positions, dtype=float)
        if reference.shape != local.shape:
            raise KinematicModelError(
                f"body {body.body_id!r} nonlinear geometry reference has shape "
                f"{reference.shape}, expected {local.shape}"
            )
        mode_phi[mode_ids[0]] = local - reference
        body_local[body.body_id] = local
        body_phi[body.body_id] = local - np.asarray(body.local_positions, dtype=float)

    attachments = _joint_attachments(model, body_by_id, body_phi, centroids)

    joint_frames: dict[str, JointFrame] = {}
    joint_rotations: dict[str, np.ndarray] = {}
    joint_translations: dict[str, np.ndarray] = {}
    order: list[str] = []
    queue = list(roots)
    cursor = 0
    while cursor < len(queue):
        body_id = queue[cursor]
        cursor += 1
        order.append(body_id)
        body = body_by_id[body_id]
        queue.extend(children[body_id])
        if body.is_root:
            continue
        parent_id = body.parent_id
        joint = joint_by_id[body.joint_id]
        theta = joint_values[joint.joint_id]
        parent_rotation = rotations[parent_id]
        parent_translation = translations[parent_id]
        offset = centroids[body_id] - centroids[parent_id]
        attachment = attachments[joint.joint_id]
        if joint.parent_attachment is not None or joint.child_attachment is not None:
            general = _general_joint_data(
                joint, body_by_id[parent_id], body, body_local, centroids, theta
            )
            joint_rotation, joint_translation, axis, pivot = general[:4]
        elif joint.kind == "prismatic":
            joint_rotation = np.eye(3)
            joint_translation = offset + attachment.axis * theta
            axis, pivot = attachment.axis, attachment.pivot
        else:
            joint_rotation = get_rotation_matrix(attachment.axis, theta)
            pivot = attachment.pivot
            axis = attachment.axis
            joint_translation = pivot + (offset - pivot) @ joint_rotation.T
        rotations[body_id] = parent_rotation @ joint_rotation
        translations[body_id] = (
            joint_translation @ parent_rotation.T + parent_translation
        )
        joint_rotations[joint.joint_id] = joint_rotation
        joint_translations[joint.joint_id] = joint_translation
        joint_frames[joint.joint_id] = JointFrame(
            axis_world=axis @ parent_rotation.T,
            pivot_world=pivot @ parent_rotation.T + parent_translation,
        )
    if len(order) != len(bodies):
        raise KinematicModelError(
            "the body forest is disconnected; every body needs a root-to-body path"
        )

    body_atoms = {
        body.body_id: np.asarray(body.global_indices, dtype=int) for body in bodies
    }
    subtree_atoms: dict[str, list[int]] = {
        body.body_id: list(body.global_indices) for body in bodies
    }
    for body_id in reversed(order):
        body = body_by_id[body_id]
        if body.parent_id is not None:
            subtree_atoms[body.parent_id].extend(subtree_atoms[body_id])
    subtree_arrays = {
        key: np.asarray(sorted(value), dtype=int)
        for key, value in subtree_atoms.items()
    }

    positions = np.zeros((model.view.n_atoms, 3), dtype=float)
    for body in bodies:
        local = body_local[body.body_id]
        assigned = local @ rotations[body.body_id].T + translations[body.body_id]
        positions[body_atoms[body.body_id]] = assigned

    return _Evaluation(
        lattice=lattice,
        rotations=rotations,
        translations=translations,
        fractional_roots=fractional_roots,
        joint_values=joint_values,
        joint_frames=joint_frames,
        mode_phi=mode_phi,
        body_atoms=body_atoms,
        subtree_atoms=subtree_arrays,
        body_local=body_local,
        joint_attachments=attachments,
        joint_rotations=joint_rotations,
        joint_translations=joint_translations,
        centroids=centroids,
        children=children,
        positions=positions,
    )


def evaluate_positions(model: "KinematicModel", state: KinematicState) -> np.ndarray:
    """Return Cartesian positions ``(N, 3)`` for a generalized-coordinate state.

    The reference structure must be reproduced exactly at
    ``model.reference_state()``. Positions are returned in the model's flat atom
    order (``model.atom_ids``), in Angstrom.
    """
    context = _build_context(model, state)
    return np.array(context.positions, dtype=float, copy=True)


def body_transforms(model: "KinematicModel", state: KinematicState):
    """Return the world transform of every body as ``(R, t)`` pairs.

    ``R`` is a ``(3, 3)`` proper rotation and ``t`` a ``(3,)`` translation such
    that ``world = local @ R.T + t``. Deterministic per-body order follows
    ``model.bodies``. Used by diagnostics and by the fitting layer.
    """
    context = _build_context(model, state)
    return tuple(
        (
            np.array(context.rotations[body.body_id], dtype=float, copy=True),
            np.array(context.translations[body.body_id], dtype=float, copy=True),
        )
        for body in model.bodies
    )


def joint_world_frame(
    model: "KinematicModel",
    state: KinematicState,
    joint_id: str,
) -> JointFrame:
    """Return the world axis and pivot of one joint at a state."""
    model.joint(joint_id)
    context = _build_context(model, state)
    try:
        frame = context.joint_frames[joint_id]
    except KeyError:  # pragma: no cover - guarded by model.joint above
        raise KinematicModelError(f"joint {joint_id!r} has no world frame") from None
    return JointFrame(
        axis_world=np.array(frame.axis_world, dtype=float, copy=True),
        pivot_world=np.array(frame.pivot_world, dtype=float, copy=True),
    )


# ---------------------------------------------------------------------------
# Tangent layout
# ---------------------------------------------------------------------------


def tangent_slices(model: "KinematicModel") -> dict[str, slice]:
    """Slice map of tangent keys (same names as ``model.layout.slices``)."""
    offsets: dict[str, slice] = {}
    cursor = 0
    for slot in model.layout.roots:
        offsets[f"root:{slot.body_id}"] = slice(cursor, cursor + 6)
        cursor += 6
    for slot in model.layout.joints:
        offsets[f"joint:{slot.joint_id}"] = slice(cursor, cursor + 1)
        cursor += 1
    for slot in model.layout.local_modes:
        offsets[f"mode:{slot.mode_id}"] = slice(cursor, cursor + slot.size)
        cursor += slot.size
    if model.layout.cell is not None:
        offsets["cell"] = slice(cursor, cursor + model.layout.cell.size)
        cursor += model.layout.cell.size
    return offsets


def tangent_size(model: "KinematicModel") -> int:
    """Number of tangent components (rotations use three log coordinates).

    ``state.values`` stores quaternions; the tangent convention is different and
    must not be confused with it:

    * each root rotation contributes **3** left-trivialised log increments;
    * each root translation contributes 3 components (Cartesian, or unwrapped
      fractional for a periodic root);
    * joints, local modes and the cell block keep their layout widths.

    The two conventions are bridged by :func:`tangent_slices`,
    :func:`apply_tangent` and the private state-to-tangent coercion used by
    :func:`jvp`; the contract names that bridge ``tangent_from_state`` but does
    not declare it as a public export.
    """
    total = 6 * len(model.layout.roots)
    total += sum(slot.size for slot in model.layout.joints)
    total += sum(slot.size for slot in model.layout.local_modes)
    if model.layout.cell is not None:
        total += model.layout.cell.size
    return total


def _coerce_tangent(
    model: "KinematicModel", step: np.ndarray | KinematicState
) -> np.ndarray:
    """Return ``step`` as a flat tangent vector in the tangent layout."""
    size = tangent_size(model)
    if isinstance(step, KinematicState):
        if step.values.shape[0] != model.layout.size:
            raise KinematicModelError(
                f"state-shaped tangent step has {step.values.shape[0]} values, "
                f"the model layout has {model.layout.size}"
            )
        values = np.zeros(size, dtype=float)
        slices = tangent_slices(model)
        for slot in model.layout.roots:
            key = f"root:{slot.body_id}"
            layout_block = model.layout.slice_for(key)
            tangent_block = slices[key]
            quaternion = step.values[layout_block.start : layout_block.start + 4]
            if float(np.linalg.norm(quaternion)) <= 0.0:
                raise KinematicModelError(
                    f"state-shaped tangent step has a zero quaternion on {key}"
                )
            values[tangent_block.start : tangent_block.start + 3] = rotation_log_vector(
                quaternion_to_rotation_matrix(quaternion)
            )
            values[tangent_block.start + 3 : tangent_block.stop] = step.values[
                layout_block.start + 4 : layout_block.start + 7
            ]
        for slot in model.layout.joints:
            key = f"joint:{slot.joint_id}"
            values[slices[key]] = step.values[model.layout.slice_for(key)]
        for slot in model.layout.local_modes:
            key = f"mode:{slot.mode_id}"
            values[slices[key]] = step.values[model.layout.slice_for(key)]
        if model.layout.cell is not None:
            values[slices["cell"]] = step.values[model.layout.slice_for("cell")]
        return values
    array = np.asarray(step, dtype=float)
    if array.shape != (size,):
        raise KinematicModelError(
            f"tangent step has shape {array.shape}, expected ({size},)"
        )
    if not np.isfinite(array).all():
        raise KinematicModelError("tangent step must be finite")
    return np.array(array, dtype=float, copy=True)


# ---------------------------------------------------------------------------
# Derivatives
# ---------------------------------------------------------------------------


def _jvp_with_context(
    model: "KinematicModel",
    state: KinematicState,
    context: _Evaluation,
    step: np.ndarray,
) -> np.ndarray:
    slices = tangent_slices(model)
    result = np.zeros_like(context.positions)
    for slot in model.layout.roots:
        key = f"root:{slot.body_id}"
        block = slices[key]
        omega = step[block.start : block.start + 3]
        translation = step[block.start + 3 : block.start + 6]
        atoms = context.subtree_atoms[slot.body_id]
        if np.any(omega):
            relative = context.positions[atoms] - context.translations[slot.body_id]
            result[atoms] += np.cross(omega, relative)
        if np.any(translation):
            if slot.periodic:
                assert context.lattice is not None
                result[atoms] += translation @ context.lattice
            else:
                result[atoms] += translation
    for joint in model.joints:
        delta = step[slices[f"joint:{joint.joint_id}"]][0]
        if delta == 0.0:
            continue
        atoms = context.subtree_atoms[joint.child_body_id]
        frame = context.joint_frames[joint.joint_id]
        if joint.kind == "prismatic":
            result[atoms] += delta * frame.axis_world
        else:
            relative = context.positions[atoms] - frame.pivot_world
            result[atoms] += delta * np.cross(frame.axis_world, relative)
    body_by_id = {body.body_id: body for body in model.bodies}
    for mode in model.modes:
        eta = step[slices[f"mode:{mode.mode_id}"]]
        if not np.any(eta):
            continue
        atoms = context.body_atoms[mode.body_id]
        body = body_by_id[mode.body_id]
        geometry = _nonlinear_geometry(body)
        displacement_basis = None
        if geometry is None:
            local = np.einsum("k,kij->ij", eta, mode.basis)
        else:
            coordinates = state.values[model.layout.slice_for(f"mode:{mode.mode_id}")]
            local = np.asarray(geometry.jvp(coordinates, eta), dtype=float)
            if (
                local.shape != body.local_positions.shape
                or not np.isfinite(local).all()
            ):
                raise KinematicModelError(
                    f"body {body.body_id!r} nonlinear geometry jvp returned an "
                    "invalid displacement"
                )
            displacement_basis = _instantaneous_displacement_basis(body, coordinates)
        result[atoms] += local @ context.rotations[mode.body_id].T
        # A mode also reorients the frames of the joints attached to its body,
        # which moves the whole affected subtree on top of the local row.
        d_rotations, d_translations = _mode_frame_effect(
            model, context, mode, displacement_basis
        )
        for body_id, d_rotation in d_rotations.items():
            body_atoms = context.body_atoms[body_id]
            moved = (
                context.body_local[body_id] @ d_rotation.transpose(0, 2, 1)
                + d_translations[body_id][:, None, :]
            )
            result[body_atoms] += np.einsum("k,kij->ij", eta, moved)
    if model.layout.cell is not None:
        strain_step = step[slices["cell"]]
        if np.any(strain_step):
            chart = model.layout.cell.chart
            block = model.layout.slice_for("cell")
            strain = state.values[block]
            derivatives = [chart.jvp(strain, np.eye(6)[index]) for index in range(6)]
            for slot in model.layout.roots:
                if not slot.periodic:
                    continue
                fractional = context.fractional_roots[slot.body_id]
                atoms = context.subtree_atoms[slot.body_id]
                for index, derivative in enumerate(derivatives):
                    if strain_step[index] == 0.0:
                        continue
                    result[atoms] += strain_step[index] * (fractional @ derivative)
    return result


def jvp(
    model: "KinematicModel",
    state: KinematicState,
    step: np.ndarray | KinematicState,
) -> np.ndarray:
    """Jacobian-vector product ``J . dq``, shaped ``(N, 3)``.

    ``step`` is either a flat tangent vector of length
    ``tangent_size(model)`` or a :class:`KinematicState` whose values are
    interpreted as the tangent step (rotations as first-order log increments in
    the root slot frame). The state layout is wider than the tangent layout
    because a root stores a quaternion where the tangent stores three numbers.
    """
    tangent = _coerce_tangent(model, step)
    context = _build_context(model, state)
    return _jvp_with_context(model, state, context, tangent)


def vjp(
    model: "KinematicModel",
    state: KinematicState,
    cartesian_gradient: np.ndarray,
) -> np.ndarray:
    """Transpose-Jacobian-vector product ``J^T . g``, shaped ``(n,)``.

    ``cartesian_gradient`` has shape ``(N, 3)``. The result is a generalized
    force in the same units as ``step`` in :func:`jvp`, so ``vjp`` is the only
    surface a gradient-based solver needs.
    """
    gradient = np.asarray(cartesian_gradient, dtype=float)
    if gradient.shape != (model.view.n_atoms, 3):
        raise KinematicModelError(
            f"cartesian_gradient has shape {gradient.shape}, expected "
            f"({model.view.n_atoms}, 3)"
        )
    context = _build_context(model, state)
    return _vjp_rows_with_context(model, state, context, gradient[None])[0]


def _vjp_rows_with_context(model, state, context, gradients):
    """Pull back several position gradients at one evaluated geometry."""
    slices = tangent_slices(model)
    result = np.zeros((len(gradients), tangent_size(model)), dtype=float)
    for slot in model.layout.roots:
        key = f"root:{slot.body_id}"
        block = slices[key]
        atoms = context.subtree_atoms[slot.body_id]
        atom_gradient = gradients[:, atoms]
        relative = context.positions[atoms] - context.translations[slot.body_id]
        result[:, block.start : block.start + 3] += np.sum(
            np.cross(relative, atom_gradient), axis=1
        )
        total = atom_gradient.sum(axis=1)
        if slot.periodic:
            assert context.lattice is not None
            total = total @ context.lattice.T
        result[:, block.start + 3 : block.start + 6] += total
    for joint in model.joints:
        block = slices[f"joint:{joint.joint_id}"]
        atoms = context.subtree_atoms[joint.child_body_id]
        frame = context.joint_frames[joint.joint_id]
        atom_gradient = gradients[:, atoms]
        if joint.kind == "prismatic":
            projection = atom_gradient.sum(axis=1) @ frame.axis_world
        else:
            relative = context.positions[atoms] - frame.pivot_world
            projection = np.sum(np.cross(relative, atom_gradient), axis=1) @ frame.axis_world
        result[:, block.start] += projection
    body_by_id = {body.body_id: body for body in model.bodies}
    for mode in model.modes:
        block = slices[f"mode:{mode.mode_id}"]
        atoms = context.body_atoms[mode.body_id]
        body = body_by_id[mode.body_id]
        rotated_gradient = gradients[:, atoms] @ context.rotations[mode.body_id]
        geometry = _nonlinear_geometry(body)
        displacement_basis = None
        if geometry is None:
            result[:, block] += np.einsum("kij,bij->bk", mode.basis, rotated_gradient)
        else:
            coordinates = state.values[model.layout.slice_for(f"mode:{mode.mode_id}")]
            for row, gradient in enumerate(rotated_gradient):
                force = np.asarray(geometry.vjp(coordinates, gradient), dtype=float)
                if (
                    force.shape != (block.stop - block.start,)
                    or not np.isfinite(force).all()
                ):
                    raise KinematicModelError(
                        f"body {body.body_id!r} nonlinear geometry vjp returned an "
                        "invalid cotangent"
                    )
                result[row, block] += force
            displacement_basis = _instantaneous_displacement_basis(body, coordinates)
        d_rotations, d_translations = _mode_frame_effect(
            model, context, mode, displacement_basis
        )
        for body_id, d_rotation in d_rotations.items():
            body_atoms = context.body_atoms[body_id]
            body_gradient = gradients[:, body_atoms]
            result[:, block] += np.einsum(
                "bni,kij,nj->bk",
                body_gradient,
                d_rotation,
                context.body_local[body_id],
            )
            result[:, block] += np.einsum(
                "kj,bij->bk", d_translations[body_id], body_gradient
            )
    if model.layout.cell is not None:
        chart = model.layout.cell.chart
        block = model.layout.slice_for("cell")
        strain = state.values[block]
        derivatives = [chart.jvp(strain, np.eye(6)[index]) for index in range(6)]
        for slot in model.layout.roots:
            if not slot.periodic:
                continue
            atoms = context.subtree_atoms[slot.body_id]
            total = gradients[:, atoms].sum(axis=1)
            fractional = context.fractional_roots[slot.body_id]
            for index, derivative in enumerate(derivatives):
                result[:, slices["cell"].start + index] += total @ (fractional @ derivative)
    return result


def materialize_jacobian(
    model: "KinematicModel",
    state: KinematicState,
) -> np.ndarray:
    """Materialise the Jacobian as ``(3 * N, tangent_size(model))``.

    The column count follows the tangent convention (three log increments per
    root rotation), not the state vector width. Provided for tests, diagnostics
    and small fixtures; solvers must prefer :func:`jvp` / :func:`vjp`.
    """
    context = _build_context(model, state)
    size = tangent_size(model)
    jacobian = np.zeros((3 * model.view.n_atoms, size), dtype=float)
    for index in range(size):
        direction = np.zeros(size, dtype=float)
        direction[index] = 1.0
        jacobian[:, index] = _jvp_with_context(
            model, state, context, direction
        ).reshape(-1)
    return jacobian


def local_mode_displacements(
    model: "KinematicModel",
    state: KinematicState,
) -> dict[str, np.ndarray]:
    """Return the world-frame local deformation of each mode-owning body.

    Keyed by mode id; shaped ``(n_local, 3)`` in the body's world frame. This
    is the quantity flexible-body reports and deformation objectives use; it is
    zero for strict rigid bodies. For a nonlinear chart the body-local field is
    ``value(eta) - reference``, rotated into the world frame.
    """
    context = _build_context(model, state)
    displacements: dict[str, np.ndarray] = {}
    for mode in model.modes:
        phi = context.mode_phi[mode.mode_id]
        displacements[mode.mode_id] = phi @ context.rotations[mode.body_id].T
    return displacements


# ---------------------------------------------------------------------------
# Retraction and finite differences
# ---------------------------------------------------------------------------


def apply_tangent(
    model: "KinematicModel",
    state: KinematicState,
    step: np.ndarray,
    *,
    scale: float = 1.0,
) -> KinematicState:
    """Retract a tangent step onto the manifold (exponential retraction).

    Rotations update as ``R_new = exp(scale * omega) @ R`` in the spatial
    (left-trivialised) convention; translations, joints, modes and cell strain
    update additively on their chart. This is the only supported way to move a
    state by a numeric step; solvers must not add tangent components directly
    to quaternion entries.
    """
    validate_state(model, state)
    tangent = _coerce_tangent(model, step)
    slices = tangent_slices(model)
    values = state.as_array()
    factor = float(scale)
    for slot in model.layout.roots:
        key = f"root:{slot.body_id}"
        tangent_block = slices[key]
        layout_block = model.layout.slice_for(key)
        omega = factor * tangent[tangent_block.start : tangent_block.start + 3]
        if np.any(omega):
            rotation = quaternion_to_rotation_matrix(
                values[layout_block.start : layout_block.start + 4]
            )
            updated = rotation_exp_vector(omega) @ rotation
            values[layout_block.start : layout_block.start + 4] = (
                rotation_matrix_to_quaternion(updated)
            )
        values[layout_block.start + 4 : layout_block.start + 7] += (
            factor * tangent[tangent_block.start + 3 : tangent_block.start + 6]
        )
    for slot in model.layout.joints:
        key = f"joint:{slot.joint_id}"
        values[model.layout.slice_for(key)] += factor * tangent[slices[key]]
    for slot in model.layout.local_modes:
        key = f"mode:{slot.mode_id}"
        values[model.layout.slice_for(key)] += factor * tangent[slices[key]]
    if model.layout.cell is not None:
        values[model.layout.slice_for("cell")] += factor * tangent[slices["cell"]]
    return KinematicState(values)


def finite_difference_positions(
    model: "KinematicModel",
    state: KinematicState,
    step: np.ndarray,
    *,
    step_size: float = 1e-6,
) -> np.ndarray:
    """Central-difference directional derivative of FK along a tangent step.

    Used to verify :func:`jvp`; the step is applied through
    :func:`apply_tangent`, so singular charts and image switches are the
    caller's responsibility.
    """
    if step_size <= 0.0:
        raise KinematicModelError("step_size must be positive")
    tangent = _coerce_tangent(model, step)
    plus = evaluate_positions(
        model, apply_tangent(model, state, tangent, scale=step_size)
    )
    minus = evaluate_positions(
        model, apply_tangent(model, state, tangent, scale=-step_size)
    )
    return (plus - minus) / (2.0 * float(step_size))


def validate_state(model: "KinematicModel", state: KinematicState) -> None:
    """Raise :class:`KinematicModelError` unless the state fits the model."""
    if not isinstance(state, KinematicState):
        raise KinematicModelError("state must be a KinematicState")
    if state.values.shape[0] != model.layout.size:
        raise KinematicModelError(
            f"state has {state.values.shape[0]} coordinates, model expects "
            f"{model.layout.size}"
        )
    if not np.isfinite(state.values).all():  # pragma: no cover - enforced by state
        raise KinematicModelError("state values must be finite")
    for slot in model.layout.roots:
        block = model.layout.slice_for(f"root:{slot.body_id}")
        norm = float(np.linalg.norm(state.values[block.start : block.start + 4]))
        if norm <= 0.0:
            raise KinematicModelError(
                f"root {slot.body_id!r} carries a zero quaternion"
            )
        if slot.periodic and model.view.lattice is None:
            raise KinematicModelError(
                f"periodic root {slot.body_id!r} needs a lattice in the view"
            )


__all__ = [
    "JointFrame",
    "apply_tangent",
    "body_transforms",
    "current_lattice",
    "evaluate_positions",
    "finite_difference_positions",
    "joint_world_frame",
    "jvp",
    "local_mode_displacements",
    "materialize_jacobian",
    "tangent_slices",
    "tangent_size",
    "validate_state",
    "vjp",
]
