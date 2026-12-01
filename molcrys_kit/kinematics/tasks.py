"""Observable targets for general kinematic inverse problems.

The observable supplies its own residual, so angular and other non-Euclidean
coordinates need not be subtracted as ordinary real numbers. Hard targets are
independently checked against their component tolerances; soft targets define
weighted least-squares objectives; diagnostic targets only report values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..constants.config import KINEMATICS_FIT_POSITION_TOL_A
from .errors import KinematicError


@dataclass(frozen=True, eq=False)
class ObservableTarget:
    """One hard, soft or diagnostic target for a geometry observable.

    ``tolerance`` and ``scale`` are scalar or per-residual-component arrays.
    Hard acceptance uses the absolute component tolerances. Soft objective
    contributions are ``0.5 * weight * sum((residual / scale)**2)``; the
    scale is caller-declared because observable components can use different
    physical units. Hard-target tolerances do not act as soft weights.
    """

    observable: Any
    target: Any
    tolerance: Any = KINEMATICS_FIT_POSITION_TOL_A
    mode: str = "hard"
    weight: float = 1.0
    name: str | None = None
    scale: Any = 1.0

    def __post_init__(self) -> None:
        if self.mode not in {"hard", "soft", "diagnostic"}:
            raise KinematicError("target mode must be 'hard', 'soft' or 'diagnostic'")
        if not callable(getattr(self.observable, "value", None)) or not callable(
            getattr(self.observable, "residual", None)
        ):
            raise KinematicError("observable needs value() and residual() methods")
        target = np.array(self.target, dtype=float, copy=True).reshape(-1)
        tolerance = np.array(self.tolerance, dtype=float, copy=True).reshape(-1)
        scale = np.array(self.scale, dtype=float, copy=True).reshape(-1)
        if not target.size or not np.isfinite(target).all():
            raise KinematicError("observable target must be nonempty and finite")
        if not np.isfinite(tolerance).all() or np.any(tolerance < 0):
            raise KinematicError("target tolerances must be finite and non-negative")
        if not np.isfinite(scale).all() or np.any(scale <= 0):
            raise KinematicError("target scales must be finite and positive")
        if not np.isfinite(self.weight) or self.weight < 0:
            raise KinematicError("target weight must be finite and non-negative")
        for array in (target, tolerance, scale):
            array.setflags(write=False)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "tolerance", tolerance)
        object.__setattr__(self, "scale", scale)


@dataclass(frozen=True, eq=False)
class TaskReport:
    """Independently evaluated observable target and its component residuals."""

    name: str
    mode: str
    value: np.ndarray
    target: np.ndarray
    residuals: np.ndarray
    tolerances: np.ndarray
    units: tuple[str, ...]
    objective: float
    passed: bool


__all__ = ["ObservableTarget", "TaskReport"]
