"""Local body geometry charts represented by existing kinematic mode slots.

The first backend is an affine Cartesian chart: body poses and local modes
remain the sole coordinates used by forward kinematics.  A nondegenerate
reference body's six rigid motions are removed from its local displacement
basis.  The resulting affine slice is local, so its rotational gauge is
checked at every evaluated state; it is not a global shape parameterisation.

``NonlinearGeometry`` is a separate smooth chart. Forward kinematics evaluates
it through ``value``, ``jvp`` and ``vjp`` instead of adding ``mode.basis``
weighted by the mode coordinates. Affine charts are never routed through that
class.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from ..constants.config import KINEMATICS_CARTESIAN_GAUGE_TOL
from .errors import KinematicModelError


@runtime_checkable
class BodyGeometry(Protocol):
    """A body-local map from `size` coordinates to the reference atom order.

    Affine charts also expose a `basis` with shape (size, n_atoms, 3)
    matching their local-mode slots. A nonlinear chart owns one mode slot and
    implements the coordinate map and its derivatives directly.
    """

    @property
    def affine(self) -> bool: ...

    @property
    def size(self) -> int: ...

    @property
    def reference_positions(self) -> np.ndarray: ...

    def value(self, coordinates: np.ndarray) -> np.ndarray: ...

    def jvp(self, coordinates: np.ndarray, tangent: np.ndarray) -> np.ndarray: ...

    def vjp(self, coordinates: np.ndarray, cotangent: np.ndarray) -> np.ndarray: ...

    def validate_positions(self, positions: np.ndarray) -> None: ...


def _positions(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
        raise KinematicModelError(
            "body geometry positions must be finite and shaped (n, 3)"
        )
    return np.array(array, copy=True)


def _rigid_generators(positions: np.ndarray) -> np.ndarray:
    centered = positions - positions.mean(axis=0)
    columns = [np.broadcast_to(axis, positions.shape).reshape(-1) for axis in np.eye(3)]
    columns.extend(np.cross(axis, centered).reshape(-1) for axis in np.eye(3))
    return np.column_stack(columns)


class LinearModeGeometry:
    """A reference template plus an explicitly supplied linear mode basis."""

    affine = True

    def __init__(self, reference_positions: np.ndarray, basis: np.ndarray):
        reference = _positions(reference_positions)
        basis = np.array(basis, dtype=float, copy=True)
        if (
            basis.ndim != 3
            or basis.shape[1:] != reference.shape
            or not np.isfinite(basis).all()
        ):
            raise KinematicModelError(
                "body geometry basis must be finite and shaped (k, n, 3)"
            )
        reference.setflags(write=False)
        basis.setflags(write=False)
        self.reference_positions = reference
        self.basis = basis

    @property
    def size(self) -> int:
        return int(self.basis.shape[0])

    def value(self, coordinates: np.ndarray) -> np.ndarray:
        values = np.asarray(coordinates, dtype=float)
        if values.shape != (self.size,) or not np.isfinite(values).all():
            raise KinematicModelError(
                f"body geometry coordinates must be finite with shape ({self.size},)"
            )
        positions = self.reference_positions + np.einsum(
            "k,kij->ij", values, self.basis
        )
        self.validate_positions(positions)
        return positions

    def jvp(self, coordinates: np.ndarray, tangent: np.ndarray) -> np.ndarray:
        self.value(coordinates)
        values = np.asarray(tangent, dtype=float)
        if values.shape != (self.size,) or not np.isfinite(values).all():
            raise KinematicModelError(
                "body geometry tangent has an invalid shape or non-finite values"
            )
        return np.einsum("k,kij->ij", values, self.basis)

    def vjp(self, coordinates: np.ndarray, cotangent: np.ndarray) -> np.ndarray:
        self.value(coordinates)
        values = _positions(cotangent)
        if values.shape != self.reference_positions.shape:
            raise KinematicModelError("body geometry cotangent has an invalid shape")
        return np.einsum("kij,ij->k", self.basis, values)

    def validate_positions(self, positions: np.ndarray) -> None:
        if _positions(positions).shape != self.reference_positions.shape:
            raise KinematicModelError("body geometry positions have an invalid shape")

    def as_mode(self, body_id: str, mode_id: str):
        """Create the existing local-mode slot consumed by FK and derivatives."""
        from .model import LocalModeSpec

        if not self.size:
            raise KinematicModelError("a rigid geometry has no local-mode coordinates")
        return LocalModeSpec(
            mode_id=mode_id,
            body_id=body_id,
            basis=self.basis,
            kind="free",
            provenance="body geometry chart",
        )


class RigidGeometry(LinearModeGeometry):
    """Fixed body template with no internal coordinates."""

    def __init__(self, reference_positions: np.ndarray):
        reference = _positions(reference_positions)
        super().__init__(reference, np.zeros((0, *reference.shape)))


class CartesianGeometry(LinearModeGeometry):
    """Reference-centered local affine chart with no infinitesimal rigid modes."""

    def __init__(self, reference_positions: np.ndarray):
        reference = _positions(reference_positions)
        if reference.shape[0] < 3:
            raise KinematicModelError(
                "Cartesian geometry needs at least three non-collinear atoms"
            )
        rigid = _rigid_generators(reference)
        left, singular, _ = np.linalg.svd(rigid, full_matrices=True)
        if singular[-1] <= KINEMATICS_CARTESIAN_GAUGE_TOL * singular[0]:
            raise KinematicModelError(
                "Cartesian geometry reference is collinear or gauge-degenerate"
            )
        self._reference_rigid = left[:, :6]
        self._reference_rigid.setflags(write=False)
        basis = left[:, 6:].T.reshape(-1, *reference.shape)
        # Singular-vector signs are arbitrary; canonicalise each mode for reproducibility.
        for row in basis:
            flat = row.reshape(-1)
            pivot = int(np.argmax(np.abs(flat)))
            if flat[pivot] < 0.0:
                row *= -1.0
        super().__init__(reference, basis)

    def validate_positions(self, positions: np.ndarray) -> None:
        super().validate_positions(positions)
        overlap = self._reference_rigid.T @ _rigid_generators(
            np.asarray(positions, dtype=float)
        )
        singular = np.linalg.svd(overlap, compute_uv=False)
        if singular[-1] <= KINEMATICS_CARTESIAN_GAUGE_TOL * singular[0]:
            raise KinematicModelError(
                "Cartesian geometry gauge is degenerate at this state"
            )


class NonlinearGeometry:
    """Example nonlinear chart for checking body mapping, derivatives and fitting.

    Coordinates ``eta`` move the template by
    ``value(eta) = reference + sum_k f(eta_k) direction_k`` with the
    component law ``f(eta) = eta + 0.5 * eta**2``. Thus ``f(0) = 0``,
    ``f'(eta) = 1 + eta``, and ``value(0)`` reproduces the reference.
    ``jvp`` and ``vjp`` are the exact derivatives of that map.

    The derivative vanishes at eta = -1. The two sides of this fold can
    yield the same displacement. Use a single regular branch when fitting
    coordinates that must be locally identifiable. Deformation energy for this
    chart is ``||value(eta) - reference||^2`` and is not a quadratic form in
    ``eta``.
    """

    affine = False

    def __init__(self, reference_positions: np.ndarray, directions: np.ndarray):
        reference = _positions(reference_positions)
        directions = np.array(directions, dtype=float, copy=True)
        if (
            directions.ndim != 3
            or directions.shape[1:] != reference.shape
            or not np.isfinite(directions).all()
        ):
            raise KinematicModelError(
                "nonlinear body geometry directions must be finite and shaped (k, n, 3)"
            )
        reference.setflags(write=False)
        directions.setflags(write=False)
        self.reference_positions = reference
        self.directions = directions

    @property
    def size(self) -> int:
        return int(self.directions.shape[0])

    def _vector(self, value: np.ndarray, role: str) -> np.ndarray:
        try:
            array = np.asarray(value, dtype=float)
        except (TypeError, ValueError) as exc:
            raise KinematicModelError(
                f"nonlinear body geometry {role} must be finite with shape ({self.size},)"
            ) from exc
        if array.shape != (self.size,) or not np.isfinite(array).all():
            raise KinematicModelError(
                f"nonlinear body geometry {role} must be finite with shape ({self.size},)"
            )
        return array

    def value(self, coordinates: np.ndarray) -> np.ndarray:
        weights = self._vector(coordinates, "coordinates")
        weights = weights + 0.5 * weights * weights
        positions = self.reference_positions + np.einsum(
            "k,kij->ij", weights, self.directions
        )
        self.validate_positions(positions)
        return positions

    def jvp(self, coordinates: np.ndarray, tangent: np.ndarray) -> np.ndarray:
        eta = self._vector(coordinates, "coordinates")
        direction = self._vector(tangent, "tangent")
        # Chain rule through f'(eta) = 1 + eta.
        slope = (1.0 + eta) * direction
        return np.einsum("k,kij->ij", slope, self.directions)

    def vjp(self, coordinates: np.ndarray, cotangent: np.ndarray) -> np.ndarray:
        eta = self._vector(coordinates, "coordinates")
        values = _positions(cotangent)
        if values.shape != self.reference_positions.shape:
            raise KinematicModelError(
                "nonlinear body geometry cotangent has an invalid shape"
            )
        return (1.0 + eta) * np.einsum("kij,ij->k", self.directions, values)

    def validate_positions(self, positions: np.ndarray) -> None:
        if _positions(positions).shape != self.reference_positions.shape:
            raise KinematicModelError(
                "nonlinear body geometry positions have an invalid shape"
            )
