"""Schedules for geometric-observable targets along a sampled path.

The schedule operates on vectors, without assuming that they are coordinates
of a ring or a particular molecule. A spherical arc is a geometric target
schedule, not a statement about energy or a continuous feasibility proof.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .errors import KinematicError


@dataclass(frozen=True, eq=False)
class ObservableSchedule:
    """Piecewise linear or spherical-arc targets for one observable.

    Waypoints divide ``[0, 1]`` into equal progress intervals. An arc follows
    the shorter great-circle segment while interpolating endpoint magnitudes.
    Antipodal nonzero vectors require an explicit waypoint, because their
    shortest arc has no unique plane. Zero vectors are valid: the nonzero
    endpoint supplies the segment's direction.
    """

    observable: Any
    start: np.ndarray
    stop: np.ndarray
    method: str = "linear"
    waypoints: Sequence[np.ndarray] = ()

    def __post_init__(self) -> None:
        if self.method not in {"linear", "arc"}:
            raise KinematicError("schedule method must be 'linear' or 'arc'")
        raw = (self.start, *self.waypoints, self.stop)
        points = tuple(np.array(value, dtype=float, copy=True) for value in raw)
        shape = points[0].shape
        if len(shape) != 1 or not shape[0]:
            raise KinematicError("schedule targets must be nonempty vectors")
        if any(
            point.shape != shape or not np.isfinite(point).all() for point in points
        ):
            raise KinematicError("schedule targets must have matching finite shapes")
        for point in points:
            point.setflags(write=False)
        object.__setattr__(self, "start", points[0])
        object.__setattr__(self, "stop", points[-1])
        object.__setattr__(self, "waypoints", points[1:-1])
        if self.method == "arc":
            for first, second in zip(points, points[1:]):
                a, b = float(np.linalg.norm(first)), float(np.linalg.norm(second))
                if a > 0.0 and b > 0.0:
                    dot = float(np.clip(np.dot(first / a, second / b), -1.0, 1.0))
                    perpendicular = np.linalg.norm(second / b - dot * first / a)
                    if dot < 0.0 and perpendicular <= np.sqrt(np.finfo(float).eps):
                        raise KinematicError(
                            "an antipodal arc is ambiguous; supply a non-antipodal waypoint"
                        )

    def value(self, progress: float) -> np.ndarray:
        """Return the target at one progress value in the closed interval."""
        fraction = float(progress)
        if not np.isfinite(fraction) or fraction < 0.0 or fraction > 1.0:
            raise KinematicError("schedule progress must be finite and within [0, 1]")
        points = (self.start, *self.waypoints, self.stop)
        if fraction == 1.0:
            return np.array(points[-1], copy=True)
        scaled = fraction * (len(points) - 1)
        index = int(np.floor(scaled))
        local = scaled - index
        first, second = points[index], points[index + 1]
        if self.method == "linear":
            return (1.0 - local) * first + local * second
        norm_first = float(np.linalg.norm(first))
        norm_second = float(np.linalg.norm(second))
        if norm_first == 0.0 or norm_second == 0.0:
            return (1.0 - local) * first + local * second
        unit_first, unit_second = first / norm_first, second / norm_second
        cosine = float(np.clip(np.dot(unit_first, unit_second), -1.0, 1.0))
        angle = float(np.arccos(cosine))
        sine = float(np.sin(angle))
        if abs(sine) <= np.sqrt(np.finfo(float).eps):
            direction = (1.0 - local) * unit_first + local * unit_second
            direction /= np.linalg.norm(direction)
        else:
            direction = (
                np.sin((1.0 - local) * angle) * unit_first
                + np.sin(local * angle) * unit_second
            ) / sine
        radius = (1.0 - local) * norm_first + local * norm_second
        return radius * direction


@dataclass(frozen=True)
class CompositeSchedule:
    """Schedule several observables together, each with its own path shape."""

    observable: Any
    schedules: Sequence[ObservableSchedule]

    def __post_init__(self) -> None:
        schedules = tuple(self.schedules)
        items = tuple(getattr(self.observable, "observables", ()))
        if len(schedules) != len(items) or not schedules:
            raise KinematicError("composite schedules must match their observables")
        if any(
            schedule.observable is not item for schedule, item in zip(schedules, items)
        ):
            raise KinematicError("each schedule must use the corresponding observable")
        object.__setattr__(self, "schedules", schedules)

    def value(self, progress: float) -> np.ndarray:
        return np.concatenate([schedule.value(progress) for schedule in self.schedules])
