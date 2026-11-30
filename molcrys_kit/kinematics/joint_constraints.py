"""Joint-coordinate invariants independent of any particular application."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .constraints import ConstraintKind
from .forward import tangent_size, tangent_slices

if TYPE_CHECKING:
    from .coordinates import KinematicState
    from .model import KinematicModel


@dataclass(frozen=True)
class FixedJointConstraint:
    """Keep one lifted joint coordinate at a declared reference value."""

    joint_id: str
    value: float = 0.0
    tolerance: float = 0.0
    unit: str = "rad"
    name: str = "fixed_joint"

    @property
    def kind(self) -> ConstraintKind:
        return ConstraintKind.EQUALITY

    @property
    def units(self) -> tuple[str, ...]:
        return (self.unit,)

    @property
    def tolerances(self) -> tuple[float, ...]:
        return (float(self.tolerance),)

    def labels(self) -> Sequence[str]:
        return (f"joint({self.joint_id})",)

    def residual(self, model: "KinematicModel", state: "KinematicState") -> np.ndarray:
        return np.array(
            [
                state.values[model.layout.slice_for(f"joint:{self.joint_id}")][0]
                - self.value
            ]
        )

    def jacobian(self, model: "KinematicModel", state: "KinematicState") -> np.ndarray:
        del state
        result = np.zeros((1, tangent_size(model)))
        result[0, tangent_slices(model)[f"joint:{self.joint_id}"].start] = 1.0
        return result

    def describe(self) -> str:
        return f"fixed joint {self.joint_id} at {self.value:g} {self.unit}"
