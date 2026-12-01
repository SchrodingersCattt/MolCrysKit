"""Fixed-cell adapters between path coordinates and kinematic observables.

Legacy path coordinates provide position derivatives at a fixed cell. This
adapter keeps that domain explicit; it must never silently supply a zero cell
derivative for a variable-cell problem.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ..kinematics.errors import UnsupportedStructureError
from ..kinematics.observables import GeometrySnapshot, GeometryTangent, ObservableError
from ..kinematics.tasks import ObservableTarget
from .path_constraints import (
    PathCoordinate,
    PathRestraint,
    _evaluate_coordinate,
    _schedule,
)


@dataclass(frozen=True, eq=False)
class PathCoordinateObservable:
    """Expose a legacy scalar coordinate on a declared fixed-cell domain.

    The reference snapshot fixes atom ordering, PBC and lattice, not atomic
    positions. Cell variations are refused because ``PathCoordinate`` only
    supplies position derivatives. Minimum-image branch switches remain
    nonsmooth; explicit image shifts can select a fixed branch. ``unit`` is
    caller-declared because a generic coordinate does not encode its units.
    """

    coordinate: PathCoordinate
    reference: GeometrySnapshot
    unit: str = "dimensionless"

    def __post_init__(self) -> None:
        if not callable(getattr(self.coordinate, "value_and_gradient", None)):
            raise TypeError("coordinate must provide value_and_gradient")
        if not isinstance(self.reference, GeometrySnapshot):
            raise TypeError("reference must be a GeometrySnapshot")
        if not isinstance(self.unit, str) or not self.unit:
            raise ValueError("unit must be a nonempty string")

    @property
    def units(self) -> tuple[str, ...]:
        return (self.unit,)

    def _evaluate(self, geometry: GeometrySnapshot) -> tuple[float, np.ndarray]:
        if not isinstance(geometry, GeometrySnapshot):
            raise TypeError("geometry must be a GeometrySnapshot")
        reference = self.reference
        if geometry.atom_ids != reference.atom_ids or geometry.pbc != reference.pbc:
            raise UnsupportedStructureError(
                "path coordinate requires the reference atom order and PBC"
            )
        if (geometry.lattice is None) != (reference.lattice is None) or (
            geometry.lattice is not None
            and not np.array_equal(geometry.lattice, reference.lattice)
        ):
            raise UnsupportedStructureError(
                "path coordinate adapter requires a fixed lattice"
            )
        cell = np.zeros((3, 3)) if geometry.lattice is None else geometry.lattice
        return _evaluate_coordinate(
            self.coordinate, geometry.positions, cell, np.asarray(geometry.pbc)
        )

    def value(self, geometry: GeometrySnapshot) -> np.ndarray:
        return np.array([self._evaluate(geometry)[0]])

    def residual(self, value: np.ndarray, target: np.ndarray) -> np.ndarray:
        value = np.asarray(value, dtype=float).reshape(-1)
        target = np.asarray(target, dtype=float).reshape(-1)
        if (
            value.shape != (1,)
            or target.shape != (1,)
            or not (np.isfinite(value).all() and np.isfinite(target).all())
        ):
            raise ObservableError(
                "path coordinate requires finite scalar value and target"
            )
        return value - target

    def jvp(self, geometry: GeometrySnapshot, tangent: GeometryTangent) -> np.ndarray:
        _, gradient = self._evaluate(geometry)
        if tangent.positions.shape != geometry.positions.shape:
            raise ObservableError("tangent positions do not match the geometry")
        if tangent.lattice is not None and np.any(tangent.lattice != 0):
            raise UnsupportedStructureError(
                "path coordinate adapter requires a fixed lattice tangent"
            )
        return np.array([np.sum(gradient * tangent.positions)])

    def vjp(self, geometry: GeometrySnapshot, cotangent: np.ndarray) -> GeometryTangent:
        _, gradient = self._evaluate(geometry)
        cotangent = np.asarray(cotangent, dtype=float).reshape(-1)
        if cotangent.shape != (1,) or not np.isfinite(cotangent).all():
            raise ObservableError("path coordinate cotangent must be a finite scalar")
        lattice = None if geometry.lattice is None else np.zeros((3, 3))
        return GeometryTangent(cotangent[0] * gradient, lattice)


def path_restraint_target(
    restraint: PathRestraint,
    reference: GeometrySnapshot,
    *,
    image_index: int,
    n_images: int,
    unit: str = "dimensionless",
) -> ObservableTarget:
    """Convert one image of a legacy soft restraint to an observable target.

    The factor of two preserves the legacy ``weight * residual**2`` objective.
    This function does not freeze endpoints; a planner must do so separately.
    """
    if not isinstance(restraint, PathRestraint):
        raise TypeError("restraint must be a PathRestraint")
    if isinstance(n_images, bool) or not isinstance(n_images, Integral) or n_images < 1:
        raise ValueError("n_images must be a positive integer")
    if (
        isinstance(image_index, bool)
        or not isinstance(image_index, Integral)
        or not 0 <= image_index < n_images
    ):
        raise ValueError("image_index must refer to an image in the schedule")
    targets = _schedule(restraint.targets, n_images, "restraint targets")
    weights = _schedule(
        restraint.weights, n_images, "restraint weights", nonnegative=True
    )
    return ObservableTarget(
        PathCoordinateObservable(restraint.coordinate, reference, unit),
        [targets[image_index]],
        mode="soft",
        weight=2.0 * weights[image_index],
        name=restraint.name,
    )


__all__ = ["PathCoordinateObservable", "path_restraint_target"]
