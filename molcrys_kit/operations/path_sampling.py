"""Select output frames independently of path generation and validation."""

from dataclasses import asdict, dataclass
from numbers import Integral
from typing import Sequence, TypeVar

import numpy as np

from ..kinematics.errors import KinematicError
from .kinematic_arc import ArcLengthMetric, ArcLengthSampling, ArcLengthSchedule, _arc_schedule

_Frame = TypeVar("_Frame")


def _validate_count(n_images: int) -> None:
    if isinstance(n_images, bool) or not isinstance(n_images, Integral) or n_images < 2:
        raise KinematicError("sampling n_images must be an integer >= 2")


@dataclass(frozen=True)
class UniformIndexSampling:
    """Select existing frames uniformly by index, including the first and last."""

    n_images: int

    def __post_init__(self) -> None:
        _validate_count(self.n_images)


@dataclass(frozen=True)
class UniformProgressSampling:
    """Evaluate equally spaced values over a native path's progress interval."""

    n_images: int

    def __post_init__(self) -> None:
        _validate_count(self.n_images)


PathSampling = UniformIndexSampling | UniformProgressSampling | ArcLengthSampling


def sample_path_frames(
    frames: Sequence[_Frame], *, sampling: UniformIndexSampling,
) -> list[_Frame]:
    """Select original frames in order, preserving their type and identity.

    Round ``i * (N - 1) / (M - 1)`` to the nearest index with ties toward
    the higher index, using integer arithmetic. Request at most ``N`` frames.
    To keep aligned metadata, pass a sequence of frame/metadata pairs.
    """
    if not isinstance(sampling, UniformIndexSampling):
        raise KinematicError("discrete frame sampling requires UniformIndexSampling")
    count = int(sampling.n_images)
    available = len(frames)
    if count > available:
        raise KinematicError(
            f"cannot select {count} output images from {available} eligible frames"
        )
    step = count - 1
    return [frames[(2 * i * (available - 1) + step) // (2 * step)] for i in range(count)]


def _callable_name(function) -> str:
    owner = function if hasattr(function, "__qualname__") else type(function)
    return f"{owner.__module__}.{owner.__qualname__}"


def _resolve_export_progress(path, lambdas, sampling):
    """Resolve continuous samples, serializable settings, and any arc schedule."""
    if not isinstance(sampling, (UniformProgressSampling, ArcLengthSampling, ArcLengthSchedule)):
        raise KinematicError(
            "sampling must be UniformIndexSampling, UniformProgressSampling, "
            "ArcLengthSampling, or ArcLengthSchedule"
        )
    if not callable(getattr(path, "evaluate", None)):
        raise KinematicError("progress and arc sampling require a native path evaluator")
    schedule = None
    if isinstance(sampling, UniformProgressSampling):
        grid = np.linspace(lambdas[0], lambdas[-1], sampling.n_images)
        strategy, settings = "uniform-progress", {}
    else:
        strategy, settings = "arc-length", {}
        if isinstance(sampling, ArcLengthSampling):
            schedule = _arc_schedule(path, sampling)
            settings = {
                "metric": _callable_name(sampling.metric),
                "relative_tolerance": float(sampling.relative_tolerance),
                "max_refinements": int(sampling.max_refinements),
                "chord_tolerance": None if sampling.chord_tolerance is None else float(sampling.chord_tolerance),
                "chord_contact_budget": int(sampling.chord_contact_budget),
            }
            if isinstance(sampling.metric, ArcLengthMetric):
                settings["cell_weight"] = float(sampling.metric.cell_weight)
            if sampling.chord_geometry is not None:
                settings["chord_geometry"] = _callable_name(sampling.chord_geometry)
        else:
            schedule = sampling
        grid = np.asarray(schedule.s_grid, dtype=float)
        settings["schedule"] = {
            key: value for key, value in asdict(schedule).items() if key != "s_grid"
        }
    if (
        grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all()
        or np.any(np.diff(grid) <= 0) or grid[0] != lambdas[0] or grid[-1] != lambdas[-1]
    ):
        raise KinematicError("invalid export schedule for this path's progress interval")
    return grid, strategy, settings, schedule


__all__ = ["UniformIndexSampling", "UniformProgressSampling", "PathSampling", "sample_path_frames"]
