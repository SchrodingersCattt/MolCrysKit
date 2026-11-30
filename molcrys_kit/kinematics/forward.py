"""Forward kinematics and tangent derivatives.

Evaluation is single valued: ``evaluate_positions(model, state)`` depends only
on the model and the state, never on path progress. Body transforms compose as
``A_p o K_j`` with the row-vector convention of
:mod:`molcrys_kit.utils.geometry`::

    K_j(theta) = Rot(axis, pivot, theta) o (I, c_child - c_parent)
    world(r)   = r @ R.T + t

The analytic tangent blocks are (see ``docs/kinematics.md``, section 4):

* rotational joint ``j``: ``dX_i/dtheta_j = axis_world x (X_i - pivot_world)``;
* Cartesian root translation: identity block;
* fractional root translation at fixed cell: the row lattice ``L``;
* cell strain: ``frechet_derivative(expm, A, E_a) @ L_ref`` for the six
  symmetric generators;
* local modes: the body-frame basis rotated into the world frame.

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
        mode_phi[mode.mode_id] = np.einsum("k,kij->ij", eta, mode.basis)
        mode_ids_by_body[mode.body_id].append(mode.mode_id)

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
    joint_frames: dict[str, JointFrame] = {}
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
        if joint.kind == "prismatic":
            joint_rotation = np.eye(3)
            joint_translation = offset + joint.axis_parent * theta
        else:
            joint_rotation = get_rotation_matrix(joint.axis_parent, theta)
            joint_translation = (
                joint.pivot_parent + (offset - joint.pivot_parent) @ joint_rotation.T
            )
        rotations[body_id] = parent_rotation @ joint_rotation
        translations[body_id] = (
            joint_translation @ parent_rotation.T + parent_translation
        )
        joint_frames[joint.joint_id] = JointFrame(
            axis_world=joint.axis_parent @ parent_rotation.T,
            pivot_world=joint.pivot_parent @ parent_rotation.T + parent_translation,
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
        local = np.array(body.local_positions, dtype=float, copy=True)
        for mode_id in mode_ids_by_body[body.body_id]:
            local = local + mode_phi[mode_id]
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
    for mode in model.modes:
        eta = step[slices[f"mode:{mode.mode_id}"]]
        if not np.any(eta):
            continue
        atoms = context.body_atoms[mode.body_id]
        local = np.einsum("k,kij->ij", eta, mode.basis)
        result[atoms] += local @ context.rotations[mode.body_id].T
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
    slices = tangent_slices(model)
    result = np.zeros(tangent_size(model), dtype=float)
    for slot in model.layout.roots:
        key = f"root:{slot.body_id}"
        block = slices[key]
        atoms = context.subtree_atoms[slot.body_id]
        atom_gradient = gradient[atoms]
        relative = context.positions[atoms] - context.translations[slot.body_id]
        result[block.start : block.start + 3] += np.sum(
            np.cross(relative, atom_gradient), axis=0
        )
        if slot.periodic:
            assert context.lattice is not None
            result[block.start + 3 : block.start + 6] += (
                atom_gradient.sum(axis=0) @ context.lattice.T
            )
        else:
            result[block.start + 3 : block.start + 6] += atom_gradient.sum(axis=0)
    for joint in model.joints:
        block = slices[f"joint:{joint.joint_id}"]
        atoms = context.subtree_atoms[joint.child_body_id]
        frame = context.joint_frames[joint.joint_id]
        atom_gradient = gradient[atoms]
        if joint.kind == "prismatic":
            result[block] += float(frame.axis_world @ atom_gradient.sum(axis=0))
        else:
            relative = context.positions[atoms] - frame.pivot_world
            result[block] += float(
                frame.axis_world @ np.sum(np.cross(relative, atom_gradient), axis=0)
            )
    for mode in model.modes:
        block = slices[f"mode:{mode.mode_id}"]
        atoms = context.body_atoms[mode.body_id]
        rotated_gradient = gradient[atoms] @ context.rotations[mode.body_id]
        result[block] += np.einsum("kij,ij->k", mode.basis, rotated_gradient)
    if model.layout.cell is not None:
        chart = model.layout.cell.chart
        block = model.layout.slice_for("cell")
        strain = state.values[block]
        derivatives = [chart.jvp(strain, np.eye(6)[index]) for index in range(6)]
        for slot in model.layout.roots:
            if not slot.periodic:
                continue
            atoms = context.subtree_atoms[slot.body_id]
            total = gradient[atoms].sum(axis=0)
            fractional = context.fractional_roots[slot.body_id]
            for index, derivative in enumerate(derivatives):
                result[slices["cell"].start + index] += float(
                    (fractional @ derivative) @ total
                )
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
    zero for strict rigid bodies.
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
