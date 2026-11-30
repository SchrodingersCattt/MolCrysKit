"""Small differentiable transforms composed with geometry observables."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CosineObservable:
    """Cosine of each component of an angular observable."""

    observable: Any

    @property
    def units(self) -> tuple[str, ...]:
        return tuple("dimensionless" for _ in self.observable.units)

    def value(self, geometry: Any) -> np.ndarray:
        return np.cos(np.asarray(self.observable.value(geometry), dtype=float))

    def residual(self, value: np.ndarray, target: np.ndarray) -> np.ndarray:
        return np.asarray(value, dtype=float) - np.asarray(target, dtype=float)

    def jvp(self, geometry: Any, tangent: Any) -> np.ndarray:
        value = np.asarray(self.observable.value(geometry), dtype=float)
        return -np.sin(value) * np.asarray(
            self.observable.jvp(geometry, tangent), dtype=float
        )

    def vjp(self, geometry: Any, cotangent: np.ndarray) -> Any:
        value = np.asarray(self.observable.value(geometry), dtype=float)
        return self.observable.vjp(
            geometry, -np.sin(value) * np.asarray(cotangent, dtype=float)
        )
