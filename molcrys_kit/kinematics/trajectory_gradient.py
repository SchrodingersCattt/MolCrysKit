"""Analytic gradient of the fixed-topology trajectory objective.

The objective is the geometric total assembled by
:func:`molcrys_kit.kinematics.optimize._path_terms`: scaled chart length,
mesh smoothness, trapezoidal deformation and, when a frozen screen is
supplied, trapezoidal contact. It is not a physical energy, a nudged elastic
band or a transition-state model.

:func:`trajectory_objective_gradient` differentiates that total with respect
to a tangent increment applied by :func:`~molcrys_kit.kinematics.forward.apply_tangent`
to each free frame of the supplied states. The linearisation point is a zero
increment on those states. Translations, joints, local modes and cell strain
are additive on that increment. Root rotations use the spatial retraction
``R = exp(omega) @ R_state``; the chart increment ``Log(R_next @ R_cur.T)``
is differentiated with the SO(3) left Jacobian. A logarithm within ``1e-6``
of pi is refused rather than wrapped.

The stored offsets of :func:`~molcrys_kit.kinematics.optimize.optimize_kinematic_states`
are increments on the original input states, not on the retracted states.
:func:`_retraction_offset_gradient` carries the tangent gradient back through
``J_l(omega)`` on each root rotation. Additive blocks are unchanged. The
reference metric is the caller-supplied positive diagonal; it is not rebuilt
from the retracted states.

Contact uses the frozen ``(i, j, m)`` list. A fixed-cell screen scores
``||x_i - x_j + m L||`` on ``screen.lattice``, so strain enters only through
the Cartesian positions. A variable-cell screen scores the same integer offset
on each frame's current lattice: strain then enters both through those
positions and through ``m @ dL``. The scored distance is floored at
``KINEMATICS_POSITION_TOL_A``. At and below that floor the floored distance is
locally constant, and the gradient contribution is the zero subgradient: the
implementation does not divide by the separation. Above the pair threshold the
hinge gradient is the zero subgradient as well. Affine mode deformation uses
the linear basis. A nonlinear body chart uses that chart's VJP, so the
deformation term is ``||value(eta) - reference||^2`` and is not quadratic in
``eta``.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..utils.geometry import (
    _left_jacobian_so3,
    _left_jacobian_so3_inverse,
    rotation_log_vector,
)
from .coordinates import KinematicState
from .errors import KinematicError
from .forward import (
    apply_tangent,
    current_lattice,
    evaluate_positions,
    tangent_size,
    tangent_slices,
    vjp,
)
from .optimize import (
    TrajectoryObjective,
    _COINCIDENCE_TOLERANCE_A,
    _additive_keys,
    _contact_policy,
    _lattice_offset,
    _mesh_node_weights,
    _mesh_widths,
    _path_terms,
    _root_rotations,
    _scaled_increments,
    _validate_states,
)

# Angle (radian) at which the spatial logarithm is left undifferentiated.
_LOG_BRANCH_MARGIN_RAD = 1e-6


def _resolved_free_indices(
    n_frames: int, free_indices: Sequence[int]
) -> tuple[int, ...]:
    """Frame order of the gradient blocks, validated against the path."""
    free = tuple(int(index) for index in free_indices)
    if any(index < 0 or index >= n_frames for index in free):
        raise KinematicError("free_indices must refer to frames of the supplied path")
    if len(set(free)) != len(free):
        raise KinematicError("free_indices must not repeat a frame")
    return free


def _unscaled_increment_jacobians(
    model: Any,
    rotation_cur: dict[str, np.ndarray],
    rotation_next: dict[str, np.ndarray],
    *,
    frame: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Derivatives of one unscaled chart increment w.r.t. the two frames.

    Rows are tangent components of the increment. Columns are tangent
    components of a zero-offset :func:`apply_tangent` step on that frame.
    Root rotations differentiate ``Log(R_next @ R_cur.T)`` in the spatial
    convention ``R(xi) = exp(xi) @ R``: the next frame contributes
    ``J_l(phi)^{-1}`` and the current frame contributes ``-J_l(-phi)^{-1}``.
    Every additive block contributes ``+I`` on the next frame and ``-I`` on
    the current frame.
    """
    size = tangent_size(model)
    slices = tangent_slices(model)
    d_cur = np.zeros((size, size), dtype=float)
    d_next = np.zeros((size, size), dtype=float)
    for slot in model.layout.roots:
        body_id = slot.body_id
        block = slices[f"root:{body_id}"]
        rotation = slice(block.start, block.start + 3)
        translation = slice(block.start + 3, block.stop)
        relative = rotation_next[body_id] @ rotation_cur[body_id].T
        phi = rotation_log_vector(relative)
        angle = float(np.linalg.norm(phi))
        if angle >= np.pi - _LOG_BRANCH_MARGIN_RAD:
            raise KinematicError(
                f"root:{body_id} spatial log between frames {frame} and "
                f"{frame + 1} is within 1e-6 of pi (theta={angle:.9f} rad); "
                "the log branch is not differentiated and is not wrapped"
            )
        d_next[rotation, rotation] = _left_jacobian_so3_inverse(phi)
        d_cur[rotation, rotation] = -_left_jacobian_so3_inverse(-phi)
        eye = np.eye(translation.stop - translation.start)
        d_next[translation, translation] = eye
        d_cur[translation, translation] = -eye
    for key in _additive_keys(model):
        block = slices[key]
        eye = np.eye(block.stop - block.start)
        d_next[block, block] = eye
        d_cur[block, block] = -eye
    return d_cur, d_next


def _length_smoothness_upstream(
    objective: TrajectoryObjective,
    scaled_increments: np.ndarray,
    lambdas: Sequence[float] | np.ndarray | None,
    n_frames: int,
) -> np.ndarray:
    """∂J/∂u for the length and smoothness terms, with u the scaled increment.

    The expressions match :func:`_path_terms`: ``u`` is already scaled by the
    fixed reference diagonal, length is ``w_l Σ ||u||² / h``, and smoothness
    is the squared acceleration integral with the same dual-cell weights.
    """
    upstream = np.zeros_like(scaled_increments)
    count = scaled_increments.shape[0]
    if count == 0 or (objective.w_length <= 0.0 and objective.w_smoothness <= 0.0):
        return upstream
    widths = _mesh_widths(lambdas, n_frames)
    if objective.w_length > 0.0:
        upstream += (2.0 * float(objective.w_length) / widths)[
            :, None
        ] * scaled_increments
    if count > 1 and objective.w_smoothness > 0.0:
        rates = scaled_increments / widths[:, None]
        second = rates[1:] - rates[:-1]
        node_widths = 0.5 * (widths[1:] + widths[:-1])
        quadrature = node_widths.copy()
        quadrature[0] += 0.5 * widths[0]
        quadrature[-1] += 0.5 * widths[-1]
        coeff = (
            2.0
            * float(objective.w_smoothness)
            * quadrature
            / (node_widths * node_widths)
        )
        d_second = coeff[:, None] * second
        d_rate = np.zeros_like(rates)
        d_rate[1:] += d_second
        d_rate[:-1] -= d_second
        upstream += d_rate / widths[:, None]
    return upstream


def _accumulate_chart_gradient(
    model: Any,
    states: Sequence[KinematicState],
    objective: TrajectoryObjective,
    weighting: np.ndarray,
    *,
    lambdas: Sequence[float] | np.ndarray | None,
    reference_scale: np.ndarray,
    free: tuple[int, ...],
    gradient: np.ndarray,
) -> None:
    """Add length and smoothness derivatives into ``gradient`` (free, size)."""
    if objective.w_length <= 0.0 and objective.w_smoothness <= 0.0:
        return
    scaled, scales, _notes = _scaled_increments(
        model, states, weighting, reference_scale=reference_scale
    )
    if scaled.shape[0] == 0:
        return
    upstream = _length_smoothness_upstream(objective, scaled, lambdas, len(states))
    if not np.any(upstream):
        return
    scale = scales[0]
    free_set = set(free)
    slot_of = {frame: slot for slot, frame in enumerate(free)}
    rotations = [_root_rotations(model, state) for state in states]
    for frame in range(scaled.shape[0]):
        if frame not in free_set and (frame + 1) not in free_set:
            continue
        d_cur, d_next = _unscaled_increment_jacobians(
            model,
            rotations[frame],
            rotations[frame + 1],
            frame=frame,
        )
        # u = S * inc, so ∂J/∂inc = S * ∂J/∂u and ∂J/∂ξ = (∂inc/∂ξ).T @ ∂J/∂inc.
        force = scale * upstream[frame]
        if frame in free_set:
            gradient[slot_of[frame]] += d_cur.T @ force
        if frame + 1 in free_set:
            gradient[slot_of[frame + 1]] += d_next.T @ force


def _accumulate_deformation_gradient(
    model: Any,
    states: Sequence[KinematicState],
    objective: TrajectoryObjective,
    weighting: np.ndarray,
    *,
    lambdas: Sequence[float] | np.ndarray | None,
    free: tuple[int, ...],
    gradient: np.ndarray,
) -> None:
    """Add trapezoidal deformation derivatives for the current affine modes.

    ``local_mode_displacements`` is ``phi @ R.T`` with ``phi = basis @ eta``.
    A rotation preserves the weighted squared norm, so the energy depends only
    on the additive mode coordinate and endpoint frames that are not free
    contribute nothing.
    """
    if objective.w_deformation <= 0.0 or not model.modes:
        return
    node_weights = _mesh_node_weights(_mesh_widths(lambdas, len(states)))
    weight = float(objective.w_deformation)
    slices = tangent_slices(model)
    slot_of = {frame: slot for slot, frame in enumerate(free)}
    for frame in free:
        if node_weights[frame] == 0.0:
            continue
        state = states[frame]
        scale = weight * float(node_weights[frame])
        for mode in model.modes:
            block = slices[f"mode:{mode.mode_id}"]
            eta = np.asarray(
                state.values[model.layout.slice_for(f"mode:{mode.mode_id}")],
                dtype=float,
            )
            body = model.body(mode.body_id)
            atoms = np.asarray(body.global_indices, dtype=int)
            geometry = body.geometry
            if geometry is not None and not getattr(geometry, "affine", True):
                reference = np.asarray(geometry.reference_positions, dtype=float)
                phi = np.asarray(geometry.value(eta), dtype=float) - reference
                cotangent = weighting[atoms, None] * phi
                gradient[slot_of[frame], block] += scale * (
                    2.0 * np.asarray(geometry.vjp(eta, cotangent), dtype=float)
                )
                continue
            phi = np.einsum("k,kij->ij", eta, mode.basis)
            weighted_phi = weighting[atoms, None] * phi
            gradient[slot_of[frame], block] += scale * (
                2.0 * np.einsum("kij,ij->k", mode.basis, weighted_phi)
            )


def _screen_distance_lattice(model: Any, screen: Any, state: KinematicState):
    """Lattice used by ``_contact_sum`` for this frozen screen and frame."""
    if getattr(screen, "variable_cell", False):
        return current_lattice(model, state)
    return screen.lattice


def _hinge_slope(distance: float, threshold: float, factor: float) -> float | None:
    """Derivative factor of the squared hinge, or ``None`` for a zero subgradient."""
    if distance <= _COINCIDENCE_TOLERANCE_A or distance >= threshold:
        return None
    return factor * (-2.0) * (threshold - distance)


def _contact_position_gradient(
    objective: TrajectoryObjective,
    screen: Any,
    positions: np.ndarray,
    frame_weight: float,
    policy: Any,
    lattice: np.ndarray | None,
) -> np.ndarray:
    """∂(w_c * frame_weight * Σ hinge) / ∂positions for one frozen frame.

    Below the coincidence floor the scored distance is the constant floor, so
    its position derivative is zero and the separation is never inverted. At
    the floor and at the hinge threshold the accepted subgradient is zero.
    ``lattice`` is the lattice ``_contact_sum`` uses for this frame.
    """
    cartesian = np.zeros_like(positions, dtype=float)
    factor = float(objective.w_contact) * float(frame_weight)
    if factor == 0.0 or not screen.pairs:
        return cartesian
    for pair in screen.pairs:
        shift = _lattice_offset(lattice, np.asarray(pair.offset, dtype=float))
        separation = positions[pair.first] - positions[pair.second] + shift
        distance = float(np.linalg.norm(separation))
        threshold = float(policy.threshold(pair.first, pair.second))
        slope = _hinge_slope(distance, threshold, factor)
        if slope is None:
            continue
        unit = separation / distance
        cartesian[pair.first] += slope * unit
        cartesian[pair.second] -= slope * unit
    return cartesian


def _contact_strain_gradient(
    model: Any,
    state: KinematicState,
    objective: TrajectoryObjective,
    screen: Any,
    positions: np.ndarray,
    frame_weight: float,
    policy: Any,
    lattice: np.ndarray | None,
) -> np.ndarray:
    """∂contact / ∂strain from ``m @ L`` at fixed Cartesian positions.

    Empty when the screen holds the lattice fixed. Variable-cell screens add
    this term on top of the forward VJP, which already carries position motion.
    """
    if (
        not getattr(screen, "variable_cell", False)
        or model.layout.cell is None
        or lattice is None
    ):
        return np.zeros(0, dtype=float)
    chart = model.layout.cell.chart
    strain = np.asarray(state.values[model.layout.slice_for("cell")], dtype=float)
    factor = float(objective.w_contact) * float(frame_weight)
    gradient = np.zeros(6, dtype=float)
    if factor == 0.0 or not screen.pairs:
        return gradient
    for pair in screen.pairs:
        offset = np.asarray(pair.offset, dtype=float)
        shift = _lattice_offset(lattice, offset)
        separation = positions[pair.first] - positions[pair.second] + shift
        distance = float(np.linalg.norm(separation))
        threshold = float(policy.threshold(pair.first, pair.second))
        slope = _hinge_slope(distance, threshold, factor)
        if slope is None:
            continue
        unit = separation / distance
        for index in range(6):
            step = np.zeros(6, dtype=float)
            step[index] = 1.0
            gradient[index] += slope * float(unit @ (offset @ chart.jvp(strain, step)))
    return gradient


def _accumulate_contact_gradient(
    model: Any,
    states: Sequence[KinematicState],
    objective: TrajectoryObjective,
    *,
    lambdas: Sequence[float] | np.ndarray | None,
    screen: Any,
    free: tuple[int, ...],
    gradient: np.ndarray,
) -> None:
    """Add frozen-list contact derivatives, mapped by each free frame's VJP."""
    if objective.w_contact <= 0.0 or screen is None:
        return
    node_weights = _mesh_node_weights(_mesh_widths(lambdas, len(states)))
    policy = _contact_policy(objective).bind(model)
    slot_of = {frame: slot for slot, frame in enumerate(free)}
    for frame in free:
        if node_weights[frame] == 0.0:
            continue
        positions = evaluate_positions(model, states[frame])
        lattice = _screen_distance_lattice(model, screen, states[frame])
        weight = float(node_weights[frame])
        cartesian = _contact_position_gradient(
            objective, screen, positions, weight, policy, lattice
        )
        if np.any(cartesian):
            # Positions depend on the tangent, including cell strain.
            gradient[slot_of[frame]] += vjp(model, states[frame], cartesian)
        strain_gradient = _contact_strain_gradient(
            model,
            states[frame],
            objective,
            screen,
            positions,
            weight,
            policy,
            lattice,
        )
        if strain_gradient.size:
            gradient[slot_of[frame], tangent_slices(model)["cell"]] += strain_gradient


def trajectory_objective_gradient(
    model: Any,
    states: Sequence[KinematicState],
    objective: TrajectoryObjective,
    *,
    lambdas: Sequence[float] | np.ndarray | None,
    weighting: np.ndarray,
    reference_scale: np.ndarray,
    screen: Any,
    free_indices: Sequence[int],
) -> np.ndarray:
    """Gradient of the geometric path total w.r.t. free-frame tangent offsets.

    Parameters
    ----------
    states :
        Path at which the total is evaluated. Each free frame is the input of
        :func:`~molcrys_kit.kinematics.forward.apply_tangent`; the derivative
        is taken at a zero offset on that input.
    reference_scale :
        Fixed positive diagonal metric. It is not recomputed from ``states``.
    screen :
        Frozen contact list. Required when ``objective.w_contact > 0``.
        Fixed-cell distances use ``screen.lattice``. Variable-cell distances
        use each frame's current lattice, including ``m @ dL``.
    free_indices :
        Frames that own variables, in the order of the returned blocks.
        Frames absent from this sequence, including frozen endpoints, have no
        columns.

    Returns
    -------
    np.ndarray
        Shape ``(len(free_indices) * tangent_size,)``.
    """
    state_tuple = tuple(states)
    _validate_states(model, state_tuple)
    free = _resolved_free_indices(len(state_tuple), free_indices)
    if objective.w_contact > 0.0 and screen is None:
        raise KinematicError("the analytic contact gradient needs the frozen pair list")
    size = tangent_size(model)
    gradient = np.zeros((len(free), size), dtype=float)
    _accumulate_chart_gradient(
        model,
        state_tuple,
        objective,
        weighting,
        lambdas=lambdas,
        reference_scale=reference_scale,
        free=free,
        gradient=gradient,
    )
    _accumulate_deformation_gradient(
        model,
        state_tuple,
        objective,
        weighting,
        lambdas=lambdas,
        free=free,
        gradient=gradient,
    )
    _accumulate_contact_gradient(
        model,
        state_tuple,
        objective,
        lambdas=lambdas,
        screen=screen,
        free=free,
        gradient=gradient,
    )
    flat = gradient.reshape(-1)
    if not np.isfinite(flat).all():
        raise KinematicError("the trajectory objective gradient is not finite")
    return flat


def _retraction_offset_gradient(
    model: Any,
    physical_offsets: np.ndarray,
    tangent_gradient: np.ndarray,
    free_indices: Sequence[int],
) -> np.ndarray:
    """Map a retracted-state tangent gradient onto stored input offsets.

    The solver stores one offset per free frame and retracts the original
    input by :func:`apply_tangent`. On a root rotation that offset is
    ``omega`` in ``R = exp(omega) @ R_input``, while
    :func:`trajectory_objective_gradient` differentiates a further left
    perturbation ``xi`` of the retracted rotation. Those coordinates are
    related by ``xi = J_l(omega) @ domega``, so the stored-offset gradient is
    ``J_l(omega).T @ g_xi``. Additive tangent blocks are the same coordinate
    in both charts.
    """
    size = tangent_size(model)
    free = tuple(free_indices)
    expected = len(free) * size
    offsets = np.asarray(physical_offsets, dtype=float).reshape(-1)
    tangent = np.asarray(tangent_gradient, dtype=float).reshape(-1)
    if offsets.shape != (expected,) or tangent.shape != (expected,):
        raise KinematicError(
            "retraction pullback expected "
            f"{expected} offset components, got {offsets.size} and {tangent.size}"
        )
    pulled = tangent.reshape(len(free), size).copy()
    stored = offsets.reshape(len(free), size)
    slices = tangent_slices(model)
    for slot in model.layout.roots:
        block = slices[f"root:{slot.body_id}"]
        rotation = slice(block.start, block.start + 3)
        for row in range(len(free)):
            omega = stored[row, rotation]
            pulled[row, rotation] = _left_jacobian_so3(omega).T @ pulled[row, rotation]
    return pulled.reshape(-1)


def finite_difference_gradient(
    model: Any,
    states: Sequence[KinematicState],
    objective: TrajectoryObjective,
    *,
    lambdas: Sequence[float] | np.ndarray | None,
    weighting: np.ndarray,
    reference_scale: np.ndarray,
    screen: Any,
    free_indices: Sequence[int],
    step: float = 1e-6,
) -> np.ndarray:
    """Central difference of the same total, at a zero offset on ``states``.

    Validation helper only. The production solve calls
    :func:`trajectory_objective_gradient` and does not replace it with this
    probe. ``step`` is the tangent increment passed to :func:`apply_tangent`.
    """
    if not np.isfinite(step) or step <= 0.0:
        raise KinematicError("finite-difference step must be finite and positive")
    base = tuple(states)
    _validate_states(model, base)
    free = _resolved_free_indices(len(base), free_indices)
    size = tangent_size(model)
    gradient = np.zeros(len(free) * size, dtype=float)

    def total(offsets: np.ndarray) -> float:
        moved = list(base)
        for slot, frame in enumerate(free):
            block = offsets[slot * size : (slot + 1) * size]
            if np.any(block):
                moved[frame] = apply_tangent(model, base[frame], block)
        terms, _notes, _scales, _diagnostics, _widths = _path_terms(
            model,
            moved,
            objective,
            weighting,
            lambdas=lambdas,
            screen=screen,
            reference_scale=reference_scale,
        )
        return float(terms["total"])

    for index in range(gradient.size):
        plus = np.zeros(gradient.size, dtype=float)
        minus = np.zeros(gradient.size, dtype=float)
        plus[index] = step
        minus[index] = -step
        gradient[index] = (total(plus) - total(minus)) / (2.0 * float(step))
    return gradient


__all__ = [
    "finite_difference_gradient",
    "trajectory_objective_gradient",
]
