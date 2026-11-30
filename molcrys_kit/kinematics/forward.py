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

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .coordinates import KinematicState
from .errors import KinematicModelError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .model import KinematicModel


@dataclass(frozen=True)
class JointFrame:
    """World-frame axis and pivot of one joint at a state."""

    axis_world: np.ndarray
    pivot_world: np.ndarray


def evaluate_positions(model: "KinematicModel", state: KinematicState) -> np.ndarray:
    """Return Cartesian positions ``(N, 3)`` for a generalized-coordinate state.

    The reference structure must be reproduced exactly at
    ``model.reference_state()``. Positions are returned in the model's flat atom
    order (``model.atom_ids``), in Angstrom.
    """
    raise NotImplementedError("M1: forward kinematics is implemented in milestone M1")


def body_transforms(model: "KinematicModel", state: KinematicState):
    """Return the world transform of every body as ``(R, t)`` pairs.

    ``R`` is a ``(3, 3)`` proper rotation and ``t`` a ``(3,)`` translation such
    that ``world = local @ R.T + t``. Deterministic per-body order follows
    ``model.bodies``. Used by diagnostics and by the fitting layer.
    """
    raise NotImplementedError("M1: transform evaluation is implemented in milestone M1")


def joint_world_frame(
    model: "KinematicModel",
    state: KinematicState,
    joint_id: str,
) -> JointFrame:
    """Return the world axis and pivot of one joint at a state."""
    raise NotImplementedError("M1: joint frames are implemented in milestone M1")


def jvp(
    model: "KinematicModel",
    state: KinematicState,
    step: np.ndarray | KinematicState,
) -> np.ndarray:
    """Jacobian-vector product ``J . dq``, shaped ``(N, 3)``.

    ``step`` is either a flat tangent vector of length ``model.layout.size`` or
    a :class:`KinematicState` whose values are interpreted as the tangent step
    (rotations as first-order log increments in the root slot frame).
    """
    raise NotImplementedError("M1: tangent products are implemented in milestone M1")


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
    raise NotImplementedError("M1: tangent products are implemented in milestone M1")


def materialize_jacobian(
    model: "KinematicModel",
    state: KinematicState,
) -> np.ndarray:
    """Materialise the Jacobian as ``(3 * N, layout.size)``.

    Provided for tests, diagnostics and small fixtures; solvers must prefer
    :func:`jvp` / :func:`vjp`.
    """
    raise NotImplementedError(
        "M1: Jacobian materialisation is implemented in milestone M1"
    )


def local_mode_displacements(
    model: "KinematicModel",
    state: KinematicState,
) -> dict[str, np.ndarray]:
    """Return the world-frame local deformation of each mode-owning body.

    Keyed by mode id; shaped ``(n_local, 3)`` in the body's world frame. This
    is the quantity flexible-body reports and deformation objectives use; it is
    zero for strict rigid bodies.
    """
    raise NotImplementedError(
        "M1: local mode evaluation is implemented in milestone M1"
    )


def tangent_size(model: "KinematicModel") -> int:
    """Number of tangent components (rotations use three log coordinates).

    ``state.values`` stores quaternions; the tangent convention is different and
    must not be confused with it:

    * each root rotation contributes **3** left-trivialised log increments;
    * each root translation contributes 3 components (Cartesian, or unwrapped
      fractional for a periodic root);
    * joints, local modes and the cell block keep their layout widths.

    The two conventions are bridged by :func:`tangent_slices`,
    :func:`apply_tangent` and :func:`tangent_from_state`.
    """
    raise NotImplementedError("M1: tangent layout is implemented in milestone M1")


def tangent_slices(model: "KinematicModel") -> dict[str, slice]:
    """Slice map of tangent keys (same names as ``model.layout.slices``)."""
    raise NotImplementedError("M1: tangent layout is implemented in milestone M1")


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
    raise NotImplementedError("M1: tangent retraction is implemented in milestone M1")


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
    raise NotImplementedError(
        "M1: finite-difference checks are implemented in milestone M1"
    )


def validate_state(model: "KinematicModel", state: KinematicState) -> None:
    """Raise :class:`KinematicModelError` unless the state fits the model."""
    if state.values.shape[0] != model.layout.size:
        raise KinematicModelError(
            f"state has {state.values.shape[0]} coordinates, model expects "
            f"{model.layout.size}"
        )


__all__ = [
    "JointFrame",
    "apply_tangent",
    "body_transforms",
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
