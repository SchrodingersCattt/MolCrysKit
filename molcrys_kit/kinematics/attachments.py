"""Differentiable attachment frames for parent and child body geometry.

All poses are column-form ``(R, t)`` with ``R`` a proper rotation and ``t``
in body-local coordinates.  Atom-defined frames reject coincident or collinear
anchors instead of returning an arbitrary orientation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from ..constants.config import (
    KINEMATICS_ATTACHMENT_FRAME_TOL,
    RING_CONFORMATION_TOLERANCE_FACTOR,
)
from .errors import KinematicModelError


@runtime_checkable
class AttachmentFrame(Protocol):
    """A local SE(3) frame and its directional derivatives."""

    def pose(self, body, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...

    def jvp(
        self, body, positions: np.ndarray, tangents: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]: ...


def validate_attachment_pose(
    frame: AttachmentFrame, body, positions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a user or built-in frame and require a finite proper SE(3) pose."""
    try:
        rotation, origin = frame.pose(body, positions)
    except AttributeError as exc:
        raise KinematicModelError(
            "attachment frame must provide pose() and jvp()"
        ) from exc
    rotation, origin = (
        np.asarray(rotation, dtype=float),
        np.asarray(origin, dtype=float),
    )
    if (
        rotation.shape != (3, 3)
        or origin.shape != (3,)
        or not np.isfinite(rotation).all()
        or not np.isfinite(origin).all()
    ):
        raise KinematicModelError(
            "attachment frame must return a finite (3,3) rotation and (3,) origin"
        )
    if not np.allclose(
        rotation.T @ rotation, np.eye(3), atol=KINEMATICS_ATTACHMENT_FRAME_TOL, rtol=0
    ) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=KINEMATICS_ATTACHMENT_FRAME_TOL, rtol=0
    ):
        raise KinematicModelError(
            "attachment frame rotation must be proper and orthogonal"
        )
    if not callable(getattr(frame, "jvp", None)):
        raise KinematicModelError("attachment frame must provide an analytic jvp()")
    return rotation, origin


def _anchors(body, positions, atom_ids):
    values = np.asarray(positions, dtype=float)
    if values.shape != (body.size, 3) or not np.isfinite(values).all():
        raise KinematicModelError(
            "attachment frame requires finite body-local positions"
        )
    if len(set(atom_ids)) != len(atom_ids):
        raise KinematicModelError("attachment frame atom ids must be distinct")
    try:
        indices = tuple(body.atom_ids.index(atom_id) for atom_id in atom_ids)
    except ValueError as exc:
        raise KinematicModelError(
            "attachment frame atoms must be owned by its body"
        ) from exc
    return values, indices


def _triad(origin, axis_point, plane_point, d_origin, d_axis_point, d_plane_point):
    u = axis_point - origin
    length = float(np.linalg.norm(u))
    if not np.isfinite(length) or length <= KINEMATICS_ATTACHMENT_FRAME_TOL:
        raise KinematicModelError("attachment frame axis atoms are coincident")
    ex = u / length
    v = plane_point - origin
    # Subtracting the parallel projection of v is ill-conditioned near a
    # straight angle: round-off in that subtraction can leave a component
    # along ex larger than the strict orthogonality tolerance. Construct a
    # normal by cross product and explicitly reconstruct the transverse axes.
    normal = np.cross(ex, v)
    height = float(np.linalg.norm(normal))
    relative_floor = (
        RING_CONFORMATION_TOLERANCE_FACTOR
        * np.finfo(float).eps
        * float(np.linalg.norm(v))
    )
    if not np.isfinite(height) or height <= max(
        KINEMATICS_ATTACHMENT_FRAME_TOL, relative_floor
    ):
        raise KinematicModelError("attachment frame anchors are collinear")
    normal_unit = normal / height
    transverse = np.cross(normal_unit, ex)
    transverse_norm = float(np.linalg.norm(transverse))
    if not np.isfinite(transverse_norm) or transverse_norm == 0.0:
        raise KinematicModelError("attachment frame anchors are collinear")
    ey = transverse / transverse_norm
    ez = np.cross(ex, ey)
    rotation = np.column_stack((ex, ey, ez))
    du = d_axis_point - d_origin
    dv = d_plane_point - d_origin
    dex = (du - np.outer(du @ ex, ex)) / length
    dnormal = np.cross(dex, v) + np.cross(ex, dv)
    dnormal_unit = (dnormal - np.outer(dnormal @ normal_unit, normal_unit)) / height
    dtransverse = np.cross(dnormal_unit, ex) + np.cross(normal_unit, dex)
    dey = (dtransverse - np.outer(dtransverse @ ey, ey)) / transverse_norm
    dez = np.cross(dex, ey) + np.cross(ex, dey)
    return rotation, np.stack((dex, dey, dez), axis=2)


@dataclass(frozen=True, eq=False)
class FixedAttachmentFrame:
    """A user-declared fixed proper local frame."""

    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        rotation = np.array(self.rotation, dtype=float, copy=True)
        origin = np.array(self.origin, dtype=float, copy=True)
        if (
            rotation.shape != (3, 3)
            or origin.shape != (3,)
            or not np.isfinite(rotation).all()
            or not np.isfinite(origin).all()
        ):
            raise KinematicModelError(
                "fixed attachment frame requires finite (3,3) rotation and (3,) origin"
            )
        if not np.allclose(
            rotation.T @ rotation,
            np.eye(3),
            atol=KINEMATICS_ATTACHMENT_FRAME_TOL,
            rtol=0,
        ) or not np.isclose(
            np.linalg.det(rotation), 1.0, atol=KINEMATICS_ATTACHMENT_FRAME_TOL, rtol=0
        ):
            raise KinematicModelError(
                "fixed attachment frame must be a proper rotation"
            )
        rotation.setflags(write=False)
        origin.setflags(write=False)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "origin", origin)

    def pose(self, body, positions):
        del body, positions
        return self.rotation, self.origin

    def jvp(self, body, positions, tangents):
        del body, positions
        return np.zeros((len(tangents), 3, 3)), np.zeros((len(tangents), 3))


@dataclass(frozen=True)
class ThreeAtomAttachmentFrame:
    """Right-handed frame from origin, axis and plane atoms owned by one body."""

    atom_ids: tuple[str, str, str]

    def pose(self, body, positions):
        values, (origin, axis, plane) = _anchors(body, positions, self.atom_ids)
        zero = np.zeros((1, 3))
        rotation, _ = _triad(
            values[origin], values[axis], values[plane], zero, zero, zero
        )
        return rotation, values[origin]

    def jvp(self, body, positions, tangents):
        values, (origin, axis, plane) = _anchors(body, positions, self.atom_ids)
        directions = np.asarray(tangents, dtype=float)
        if (
            directions.ndim != 3
            or directions.shape[1:] != values.shape
            or not np.isfinite(directions).all()
        ):
            raise KinematicModelError(
                "attachment frame tangents must be finite and shaped (k,n,3)"
            )
        _, derivative = _triad(
            values[origin],
            values[axis],
            values[plane],
            directions[:, origin],
            directions[:, axis],
            directions[:, plane],
        )
        return derivative, directions[:, origin]


@dataclass(frozen=True, eq=False)
class TwoAtomAttachmentFrame:
    """A two-atom axis oriented with a fixed body-local transverse hint."""

    atom_ids: tuple[str, str]
    normal_hint: np.ndarray

    def __post_init__(self):
        hint = np.array(self.normal_hint, dtype=float, copy=True)
        if hint.shape != (3,) or not np.isfinite(hint).all():
            raise KinematicModelError("attachment normal hint must be a finite vector")
        hint.setflags(write=False)
        object.__setattr__(self, "normal_hint", hint)

    def pose(self, body, positions):
        values, (origin, axis) = _anchors(body, positions, self.atom_ids)
        zero = np.zeros((1, 3))
        rotation, _ = _triad(
            values[origin],
            values[axis],
            values[origin] + self.normal_hint,
            zero,
            zero,
            zero,
        )
        return rotation, values[origin]

    def jvp(self, body, positions, tangents):
        values, (origin, axis) = _anchors(body, positions, self.atom_ids)
        directions = np.asarray(tangents, dtype=float)
        if (
            directions.ndim != 3
            or directions.shape[1:] != values.shape
            or not np.isfinite(directions).all()
        ):
            raise KinematicModelError(
                "attachment frame tangents must be finite and shaped (k,n,3)"
            )
        _, derivative = _triad(
            values[origin],
            values[axis],
            values[origin] + self.normal_hint,
            directions[:, origin],
            directions[:, axis],
            directions[:, origin],
        )
        return derivative, directions[:, origin]
