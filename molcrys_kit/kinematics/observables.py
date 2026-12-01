"""Differentiable geometric observations on a Cartesian/cell snapshot.

Observables are independent of their use as constraints, tasks or diagnostics.
All values are one-dimensional vectors. JVPs consume coordinate and lattice
tangents; VJPs return their corresponding Cartesian and lattice cotangents.
Ring coordinates must describe one contiguous, unwrapped ordered ring.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..constants.config import RING_CONFORMATION_TOLERANCE_FACTOR
from ..utils.puckering import (
    DegeneratePuckeringGeometryError,
    cartesian_cp,
    cp_jvp,
    cp_vjp,
)
from .errors import KinematicError


class ObservableError(KinematicError):
    """An observation or its target is invalid."""


class DegenerateObservableError(ObservableError):
    """An observation or its derivative is undefined at this geometry."""


@dataclass(frozen=True, eq=False)
class GeometrySnapshot:
    """Immutable atom-order, Cartesian coordinates and row-lattice snapshot."""

    atom_ids: tuple[str, ...]
    positions: np.ndarray
    lattice: np.ndarray | None = None
    pbc: tuple[bool, bool, bool] = (False, False, False)

    def __post_init__(self) -> None:
        ids = tuple(str(atom_id) for atom_id in self.atom_ids)
        positions = np.array(self.positions, dtype=float, copy=True)
        if len(set(ids)) != len(ids) or positions.shape != (len(ids), 3):
            raise ObservableError(
                "unique atom ids and positions of shape (N, 3) are required"
            )
        if not np.isfinite(positions).all():
            raise ObservableError("snapshot positions must be finite")
        pbc = tuple(bool(value) for value in self.pbc)
        if len(pbc) != 3:
            raise ObservableError("snapshot pbc must have three components")
        lattice = None
        if self.lattice is not None:
            lattice = np.array(self.lattice, dtype=float, copy=True)
            if lattice.shape != (3, 3) or not np.isfinite(lattice).all():
                raise ObservableError("snapshot lattice must be a finite (3, 3) matrix")
            lattice.setflags(write=False)
        elif any(pbc):
            raise ObservableError("periodic snapshot needs a lattice")
        positions.setflags(write=False)
        object.__setattr__(self, "atom_ids", ids)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "lattice", lattice)
        object.__setattr__(self, "pbc", pbc)

    @classmethod
    def from_state(cls, model: Any, state: Any) -> GeometrySnapshot:
        """Evaluate a model state without retaining mutable model coordinates."""
        from .forward import current_lattice

        return cls(
            tuple(model.atom_ids),
            model.forward(state),
            current_lattice(model, state),
            tuple(model.pbc),
        )

    @property
    def index_of(self) -> dict[str, int]:
        """Map stable atom ids to flat positions."""
        return {atom_id: index for index, atom_id in enumerate(self.atom_ids)}

    def index(self, atom_id: str) -> int:
        """Index one stable atom id."""
        return _index(self, atom_id)


@dataclass(frozen=True, eq=False)
class GeometryTangent:
    """Cartesian and optional lattice tangent or cotangent."""

    positions: np.ndarray
    lattice: np.ndarray | None = None

    def __post_init__(self) -> None:
        positions = np.array(self.positions, dtype=float, copy=True)
        if (
            positions.ndim != 2
            or positions.shape[1] != 3
            or not np.isfinite(positions).all()
        ):
            raise ObservableError("tangent positions must be finite with shape (N, 3)")
        positions.setflags(write=False)
        lattice = None
        if self.lattice is not None:
            lattice = np.array(self.lattice, dtype=float, copy=True)
            if lattice.shape != (3, 3) or not np.isfinite(lattice).all():
                raise ObservableError("tangent lattice must be a finite (3, 3) matrix")
            lattice.setflags(write=False)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "lattice", lattice)

    @classmethod
    def from_state_step(
        cls, model: Any, state: Any, step: np.ndarray
    ) -> GeometryTangent:
        """Push one model tangent through FK and the optional cell chart."""
        from .forward import tangent_slices

        positions = model.jvp(state, step)
        lattice = None
        if model.cell_chart is not None:
            lattice = model.cell_chart.jvp(
                state.values[model.layout.slice_for("cell")],
                np.asarray(step, dtype=float)[tangent_slices(model)["cell"]],
            )
        elif model.lattice is not None:
            lattice = np.zeros((3, 3), dtype=float)
        return cls(positions, lattice)


@runtime_checkable
class GeometryObservable(Protocol):
    """Geometry value, target residual and tangent/cotangent operations."""

    @property
    def units(self) -> tuple[str, ...]: ...
    def value(self, geometry: GeometrySnapshot) -> np.ndarray: ...
    def residual(self, value: np.ndarray, target: np.ndarray) -> np.ndarray: ...
    def jvp(
        self, geometry: GeometrySnapshot, tangent: GeometryTangent
    ) -> np.ndarray: ...
    def vjp(
        self, geometry: GeometrySnapshot, cotangent: np.ndarray
    ) -> GeometryTangent: ...


def _index(geometry: Any, atom_id: str) -> int:
    try:
        return tuple(geometry.atom_ids).index(str(atom_id))
    except ValueError:
        raise ObservableError(f"unknown atom id {atom_id!r}") from None


def _difference(value: np.ndarray, target: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=float).reshape(-1)
    target = np.asarray(target, dtype=float).reshape(-1)
    if (
        value.shape != target.shape
        or not np.isfinite(value).all()
        or not np.isfinite(target).all()
    ):
        raise ObservableError(
            "observable value and target must be finite vectors of equal shape"
        )
    return value - target


def _tangent_positions(geometry: Any, tangent: Any) -> np.ndarray:
    values = np.asarray(tangent.positions, dtype=float)
    if (
        values.shape != np.asarray(geometry.positions).shape
        or not np.isfinite(values).all()
    ):
        raise ObservableError("tangent positions do not match the geometry")
    return values


def _cotangent(value: np.ndarray, expected: int) -> np.ndarray:
    values = np.asarray(value, dtype=float).reshape(-1)
    if values.shape != (expected,) or not np.isfinite(values).all():
        raise ObservableError(
            f"observable cotangent must be finite with shape {(expected,)}"
        )
    return values


def _zero_lattice(geometry: Any) -> np.ndarray | None:
    return None if geometry.lattice is None else np.zeros((3, 3), dtype=float)


class _EuclideanResidual:
    def residual(self, value: np.ndarray, target: np.ndarray) -> np.ndarray:
        return _difference(value, target)


@dataclass(frozen=True)
class AtomPosition(_EuclideanResidual):
    """Cartesian position of one atom in Angstrom."""

    atom_id: str

    @property
    def units(self) -> tuple[str, ...]:
        return ("A", "A", "A")

    def value(self, geometry: GeometrySnapshot) -> np.ndarray:
        return np.array(
            geometry.positions[_index(geometry, self.atom_id)], dtype=float, copy=True
        )

    def jvp(self, geometry: GeometrySnapshot, tangent: GeometryTangent) -> np.ndarray:
        return np.array(
            _tangent_positions(geometry, tangent)[_index(geometry, self.atom_id)],
            copy=True,
        )

    def vjp(self, geometry: GeometrySnapshot, cotangent: np.ndarray) -> GeometryTangent:
        gradient = np.zeros_like(geometry.positions, dtype=float)
        gradient[_index(geometry, self.atom_id)] = _cotangent(cotangent, 3)
        return GeometryTangent(gradient, _zero_lattice(geometry))


@dataclass(frozen=True)
class AtomDistance(_EuclideanResidual):
    """Distance ``||x_b - x_a + image_shift @ lattice||`` in Angstrom."""

    atom_id_a: str
    atom_id_b: str
    image_shift: tuple[int, int, int] = (0, 0, 0)

    def __post_init__(self) -> None:
        if len(self.image_shift) != 3 or any(
            isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
            for value in self.image_shift
        ):
            raise ObservableError("image_shift must be an integer triple")
        object.__setattr__(
            self, "image_shift", tuple(int(value) for value in self.image_shift)
        )

    @property
    def units(self) -> tuple[str, ...]:
        return ("A",)

    def _vector(self, geometry: GeometrySnapshot) -> tuple[int, int, np.ndarray]:
        first, second = (
            _index(geometry, self.atom_id_a),
            _index(geometry, self.atom_id_b),
        )
        shift = np.asarray(self.image_shift, dtype=float)
        if any(
            value and not flag for value, flag in zip(self.image_shift, geometry.pbc)
        ):
            raise ObservableError("image_shift must be zero on non-periodic axes")
        if np.any(shift) and geometry.lattice is None:
            raise ObservableError("a nonzero image_shift needs a lattice")
        vector = np.asarray(
            geometry.positions[second] - geometry.positions[first], dtype=float
        )
        if geometry.lattice is not None:
            vector = vector + shift @ geometry.lattice
        return first, second, vector

    def value(self, geometry: GeometrySnapshot) -> np.ndarray:
        return np.array([np.linalg.norm(self._vector(geometry)[2])], dtype=float)

    def jvp(self, geometry: GeometrySnapshot, tangent: GeometryTangent) -> np.ndarray:
        first, second, vector = self._vector(geometry)
        distance = float(np.linalg.norm(vector))
        if distance == 0.0:
            raise DegenerateObservableError(
                "distance derivative is undefined for coincident atoms"
            )
        positions = _tangent_positions(geometry, tangent)
        direction = positions[second] - positions[first]
        if tangent.lattice is not None:
            direction = direction + np.asarray(self.image_shift) @ tangent.lattice
        return np.array([np.dot(vector / distance, direction)])

    def vjp(self, geometry: GeometrySnapshot, cotangent: np.ndarray) -> GeometryTangent:
        first, second, vector = self._vector(geometry)
        distance = float(np.linalg.norm(vector))
        if distance == 0.0:
            raise DegenerateObservableError(
                "distance derivative is undefined for coincident atoms"
            )
        direction = float(_cotangent(cotangent, 1)[0]) * vector / distance
        gradient = np.zeros_like(geometry.positions, dtype=float)
        gradient[first] -= direction
        gradient[second] += direction
        lattice = _zero_lattice(geometry)
        if lattice is not None:
            lattice += np.outer(np.asarray(self.image_shift, dtype=float), direction)
        return GeometryTangent(gradient, lattice)


@dataclass(frozen=True)
class BondAngle(_EuclideanResidual):
    """Angle A–B–C in radians, with B as the vertex."""

    atom_id_a: str
    atom_id_b: str
    atom_id_c: str

    @property
    def units(self) -> tuple[str, ...]:
        return ("rad",)

    def _parts(self, geometry: GeometrySnapshot):
        indices = tuple(
            _index(geometry, atom)
            for atom in (self.atom_id_a, self.atom_id_b, self.atom_id_c)
        )
        first, center, last = np.asarray(geometry.positions)[list(indices)]
        a, b = first - center, last - center
        norm_a, norm_b = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if norm_a == 0.0 or norm_b == 0.0:
            raise DegenerateObservableError(
                "bond angle is undefined for coincident atoms"
            )
        return indices, a, b, norm_a, norm_b

    def value(self, geometry: GeometrySnapshot) -> np.ndarray:
        _, a, b, _, _ = self._parts(geometry)
        return np.array([np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))])

    def _gradient(self, geometry: GeometrySnapshot) -> np.ndarray:
        indices, a, b, norm_a, norm_b = self._parts(geometry)
        sine = float(np.linalg.norm(np.cross(a, b)) / (norm_a * norm_b))
        if sine <= RING_CONFORMATION_TOLERANCE_FACTOR * np.finfo(float).eps:
            raise DegenerateObservableError(
                "bond-angle derivative is undefined for collinear atoms"
            )
        a, b = a / norm_a, b / norm_b
        cosine = float(np.clip(np.dot(a, b), -1.0, 1.0))
        first = -(b - cosine * a) / (norm_a * sine)
        last = -(a - cosine * b) / (norm_b * sine)
        gradient = np.zeros_like(geometry.positions, dtype=float)
        gradient[indices[0]] += first
        gradient[indices[2]] += last
        gradient[indices[1]] -= first + last
        return gradient

    def jvp(self, geometry: GeometrySnapshot, tangent: GeometryTangent) -> np.ndarray:
        return np.array(
            [np.sum(self._gradient(geometry) * _tangent_positions(geometry, tangent))]
        )

    def vjp(self, geometry: GeometrySnapshot, cotangent: np.ndarray) -> GeometryTangent:
        return GeometryTangent(
            self._gradient(geometry) * float(_cotangent(cotangent, 1)[0]),
            _zero_lattice(geometry),
        )


@dataclass(frozen=True)
class DihedralAngle(_EuclideanResidual):
    """Signed A–B–C–D dihedral in radians; residuals wrap at the branch cut."""

    atom_id_a: str
    atom_id_b: str
    atom_id_c: str
    atom_id_d: str

    @property
    def units(self) -> tuple[str, ...]:
        return ("rad",)

    def _parts(self, geometry: GeometrySnapshot):
        indices = tuple(
            _index(geometry, atom)
            for atom in (self.atom_id_a, self.atom_id_b, self.atom_id_c, self.atom_id_d)
        )
        points = np.asarray(geometry.positions)[list(indices)]
        b1, b2, b3 = np.diff(points, axis=0)
        n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
        length = float(np.linalg.norm(b2))
        tol = RING_CONFORMATION_TOLERANCE_FACTOR * np.finfo(float).eps
        if (
            length == 0.0
            or np.linalg.norm(n1) <= tol * np.linalg.norm(b1) * length
            or np.linalg.norm(n2) <= tol * length * np.linalg.norm(b3)
        ):
            raise DegenerateObservableError(
                "dihedral is undefined for coincident or collinear atoms"
            )
        x = float(np.dot(n1, n2))
        y = float(np.dot(n1, b3) * length)
        return indices, b1, b2, b3, n1, n2, length, x, y

    def value(self, geometry: GeometrySnapshot) -> np.ndarray:
        *_, x, y = self._parts(geometry)
        return np.array([np.arctan2(y, x)])

    def residual(self, value: np.ndarray, target: np.ndarray) -> np.ndarray:
        delta = _difference(value, target)
        return (delta + np.pi) % (2.0 * np.pi) - np.pi

    def jvp(self, geometry: GeometrySnapshot, tangent: GeometryTangent) -> np.ndarray:
        indices, b1, b2, b3, n1, n2, length, x, y = self._parts(geometry)
        db1, db2, db3 = np.diff(
            _tangent_positions(geometry, tangent)[list(indices)], axis=0
        )
        dn1 = np.cross(db1, b2) + np.cross(b1, db2)
        dn2 = np.cross(db2, b3) + np.cross(b2, db3)
        dx = float(np.dot(dn1, n2) + np.dot(n1, dn2))
        dy = float(
            (np.dot(dn1, b3) + np.dot(n1, db3)) * length
            + np.dot(n1, b3) * np.dot(b2, db2) / length
        )
        return np.array([(x * dy - y * dx) / (x * x + y * y)])

    def vjp(self, geometry: GeometrySnapshot, cotangent: np.ndarray) -> GeometryTangent:
        weight = float(_cotangent(cotangent, 1)[0])
        gradient = np.zeros_like(geometry.positions, dtype=float)
        for index in set(
            _index(geometry, atom)
            for atom in (self.atom_id_a, self.atom_id_b, self.atom_id_c, self.atom_id_d)
        ):
            for axis in range(3):
                direction = np.zeros_like(gradient)
                direction[index, axis] = 1.0
                gradient[index, axis] = (
                    weight * self.jvp(geometry, GeometryTangent(direction))[0]
                )
        return GeometryTangent(gradient, _zero_lattice(geometry))


@dataclass(frozen=True)
class SignedVolume(_EuclideanResidual):
    """Oriented triple product of three neighbours relative to a center (A^3).

    This geometric value can support a declared stereochemistry constraint;
    its sign alone does not infer chemical stereochemistry.
    """

    center: str
    atom_id_a: str
    atom_id_b: str
    atom_id_c: str

    @property
    def units(self) -> tuple[str, ...]:
        return ("A^3",)

    def _parts(self, geometry: GeometrySnapshot):
        indices = tuple(
            _index(geometry, atom)
            for atom in (self.center, self.atom_id_a, self.atom_id_b, self.atom_id_c)
        )
        center, a, b, c = np.asarray(geometry.positions)[list(indices)]
        return indices, a - center, b - center, c - center

    def value(self, geometry: GeometrySnapshot) -> np.ndarray:
        _, a, b, c = self._parts(geometry)
        return np.array([np.dot(a, np.cross(b, c))])

    def _gradient(self, geometry: GeometrySnapshot) -> np.ndarray:
        indices, a, b, c = self._parts(geometry)
        first, second, third = np.cross(b, c), np.cross(c, a), np.cross(a, b)
        gradient = np.zeros_like(geometry.positions, dtype=float)
        gradient[indices[1]] += first
        gradient[indices[2]] += second
        gradient[indices[3]] += third
        gradient[indices[0]] -= first + second + third
        return gradient

    def jvp(self, geometry: GeometrySnapshot, tangent: GeometryTangent) -> np.ndarray:
        return np.array(
            [np.sum(self._gradient(geometry) * _tangent_positions(geometry, tangent))]
        )

    def vjp(self, geometry: GeometrySnapshot, cotangent: np.ndarray) -> GeometryTangent:
        return GeometryTangent(
            self._gradient(geometry) * float(_cotangent(cotangent, 1)[0]),
            _zero_lattice(geometry),
        )


@dataclass(frozen=True)
class CremerPopleObservable(_EuclideanResidual):
    """Cartesian ``(a₂, b₂, …, signed terminal)`` CP vector in Angstrom."""

    ring_atom_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        ids = tuple(str(atom_id) for atom_id in self.ring_atom_ids)
        if len(ids) < 3 or len(set(ids)) != len(ids):
            raise ObservableError(
                "an ordered ring needs at least three unique atom ids"
            )
        object.__setattr__(self, "ring_atom_ids", ids)

    @property
    def units(self) -> tuple[str, ...]:
        return ("A",) * (len(self.ring_atom_ids) - 3)

    def _indices(self, geometry: GeometrySnapshot) -> list[int]:
        return [_index(geometry, atom_id) for atom_id in self.ring_atom_ids]

    def value(self, geometry: GeometrySnapshot) -> np.ndarray:
        try:
            return cartesian_cp(
                np.asarray(geometry.positions)[self._indices(geometry)]
            )[0]
        except DegeneratePuckeringGeometryError as exc:
            raise DegenerateObservableError(str(exc)) from exc

    def jvp(self, geometry: GeometrySnapshot, tangent: GeometryTangent) -> np.ndarray:
        indices = self._indices(geometry)
        try:
            return cp_jvp(
                np.asarray(geometry.positions)[indices],
                _tangent_positions(geometry, tangent)[indices],
            )
        except DegeneratePuckeringGeometryError as exc:
            raise DegenerateObservableError(str(exc)) from exc

    def vjp(self, geometry: GeometrySnapshot, cotangent: np.ndarray) -> GeometryTangent:
        indices = self._indices(geometry)
        try:
            ring_gradient = cp_vjp(
                np.asarray(geometry.positions)[indices],
                _cotangent(cotangent, len(self.units)),
            )
        except DegeneratePuckeringGeometryError as exc:
            raise DegenerateObservableError(str(exc)) from exc
        gradient = np.zeros_like(geometry.positions, dtype=float)
        gradient[indices] += ring_gradient
        return GeometryTangent(gradient, _zero_lattice(geometry))


__all__ = [
    "AtomDistance",
    "AtomPosition",
    "BondAngle",
    "CremerPopleObservable",
    "DegenerateObservableError",
    "DihedralAngle",
    "GeometryObservable",
    "GeometrySnapshot",
    "GeometryTangent",
    "ObservableError",
    "SignedVolume",
]
