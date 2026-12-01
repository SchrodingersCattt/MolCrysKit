"""Composition of independent geometry observables without new solver logic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .errors import KinematicError
from .observables import GeometryTangent


@dataclass(frozen=True)
class CompositeObservable:
    """Concatenate observable values, residuals and directional derivatives."""

    observables: Sequence[Any]

    def __post_init__(self) -> None:
        observables = tuple(self.observables)
        if not observables or any(
            not tuple(getattr(item, "units", ())) for item in observables
        ):
            raise KinematicError(
                "a composite needs observables with declared component units"
            )
        object.__setattr__(self, "observables", observables)

    @property
    def units(self) -> tuple[str, ...]:
        return tuple(unit for item in self.observables for unit in item.units)

    def _parts(self, value: np.ndarray) -> tuple[np.ndarray, ...]:
        array = np.asarray(value, dtype=float).reshape(-1)
        if array.size != len(self.units):
            raise KinematicError("composite observable vector has an invalid dimension")
        cuts = np.cumsum([len(item.units) for item in self.observables])[:-1]
        return tuple(np.split(array, cuts))

    def value(self, geometry: Any) -> np.ndarray:
        parts = [
            np.asarray(item.value(geometry), dtype=float).reshape(-1)
            for item in self.observables
        ]
        if any(
            len(value) != len(item.units)
            for item, value in zip(self.observables, parts)
        ):
            raise KinematicError(
                "a composite observable changed its declared dimension"
            )
        return np.concatenate(parts)

    def residual(self, value: np.ndarray, target: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(item.residual(a, b), dtype=float).reshape(-1)
                for item, a, b in zip(
                    self.observables, self._parts(value), self._parts(target)
                )
            ]
        )

    def jvp(self, geometry: Any, tangent: Any) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(item.jvp(geometry, tangent), dtype=float).reshape(-1)
                for item in self.observables
            ]
        )

    def vjp(self, geometry: Any, cotangent: np.ndarray) -> GeometryTangent:
        positions = np.zeros_like(geometry.positions, dtype=float)
        lattice = None
        for item, part in zip(self.observables, self._parts(cotangent)):
            result = item.vjp(geometry, part)
            positions += np.asarray(result.positions, dtype=float)
            if result.lattice is not None:
                if lattice is None:
                    lattice = np.zeros((3, 3), dtype=float)
                lattice += np.asarray(result.lattice, dtype=float)
        return GeometryTangent(positions, lattice)
