"""Integrate and invert geometric arc length on an existing path."""

from dataclasses import dataclass
from functools import cache
from numbers import Integral
from typing import Callable

import numpy as np

from ..kinematics.errors import KinematicError
from ..kinematics.forward import current_lattice


@dataclass(frozen=True)
class ArcLengthMetric:
    """Cartesian displacement with an optional relative cell contribution."""

    cell_weight: float = 0.0

    def __post_init__(self):
        if not np.isfinite(self.cell_weight) or self.cell_weight < 0:
            raise KinematicError("cell_weight must be finite and nonnegative")

    def __call__(self, first, second):
        x0, cell0 = first
        x1, cell1 = second
        squared = np.sum((x1 - x0)**2)
        if self.cell_weight and cell0 is not None:
            change = cell1 - cell0
            relative = (np.linalg.solve(cell0, change) + np.linalg.solve(cell1, change)) / 2
            squared += np.sum((self.cell_weight * relative)**2)
        return float(np.sqrt(squared))


@dataclass(frozen=True)
class ArcLengthSampling:
    """Schedule and a metric acting on two (positions, lattice) pairs."""

    n_images: int
    metric: Callable = ArcLengthMetric()
    relative_tolerance: float = 1e-5
    max_refinements: int = 12
    chord_tolerance: float | None = None

    def __post_init__(self):
        if isinstance(self.n_images, bool) or not isinstance(self.n_images, Integral) or self.n_images < 2:
            raise KinematicError("arc sampling requires at least two images")
        if not callable(self.metric) or not 0 < self.relative_tolerance < 1:
            raise KinematicError("arc sampling requires a callable metric and tolerance in (0, 1)")
        if not isinstance(self.max_refinements, Integral) or self.max_refinements < 2:
            raise KinematicError("max_refinements must be an integer of at least two")
        if self.chord_tolerance is not None and not 0 < self.chord_tolerance < 1:
            raise KinematicError("chord_tolerance must be in (0, 1)")


@dataclass(frozen=True)
class ArcLengthSchedule:
    """Source progress, integrated length, refinement difference and chord CV."""

    s_grid: tuple[float, ...]
    total_length: float
    integration_error: float
    chord_cv: float


def _arc_schedule(path, sampling):
    if not isinstance(sampling, ArcLengthSampling):
        raise KinematicError("sampling must be ArcLengthSampling")

    @cache
    def evaluate(progress):
        state = path.evaluate(progress)
        return path.model.forward(state), current_lattice(path.model, state)

    def increments(grid):
        points = [evaluate(float(progress)) for progress in grid]
        values = np.asarray([sampling.metric(a, b) for a, b in zip(points[:-1], points[1:])])
        if values.ndim != 1 or not np.isfinite(values).all() or np.any(values < 0):
            raise KinematicError("arc metric must return a finite nonnegative scalar")
        return values

    grid = np.asarray(getattr(path, "control_progress", path.lambdas))
    previous = None
    for _ in range(sampling.max_refinements):
        refined = np.empty(2 * len(grid) - 1)
        refined[::2] = grid
        refined[1::2] = (grid[:-1] + grid[1:]) / 2
        grid = refined
        arc = np.r_[0., np.cumsum(increments(grid))]
        total = float(arc[-1])
        if total == 0:
            samples = np.linspace(grid[0], grid[-1], sampling.n_images)
        else:
            unique, indices = np.unique(arc, return_index=True)
            samples = np.interp(np.linspace(0, total, sampling.n_images), unique, grid[indices])
            samples[[0, -1]] = grid[[0, -1]]
        if previous is not None:
            error = abs(total - previous[0])
            tolerance = sampling.relative_tolerance
            if error <= tolerance * total and np.max(np.abs(samples - previous[1])) <= tolerance:
                chords = increments(samples)
                cv = _chord_cv(chords)
                if sampling.chord_tolerance is not None and cv > sampling.chord_tolerance:
                    samples, cv = _balance_chords(samples, increments, cv)
                return ArcLengthSchedule(tuple(map(float, samples)), total, error, cv)
        previous = total, samples
    raise KinematicError("arc length and inverse progress did not converge within max_refinements")


def _chord_cv(chords):
    mean = float(chords.mean())
    return float(chords.std() / mean) if mean else 0.0


def _balance_chords(samples, increments, initial_cv):
    from scipy.optimize import least_squares

    lower, upper = samples[[0, -1]]
    widths = np.diff(samples)
    if (widths <= 0).any() or len(widths) < 2:
        return samples, initial_cv

    def schedule(log_steps):
        ratios = np.exp(np.r_[log_steps, 0.]) * widths
        point = lower + (upper-lower) * np.r_[0., np.cumsum(ratios[:-1]) / ratios.sum(), 1.]
        return point

    def residual(log_steps):
        lengths = increments(schedule(log_steps))
        mean = float(lengths.mean())
        return lengths / mean - 1 if mean else np.zeros_like(lengths)

    result = least_squares(residual, np.zeros(len(widths) - 1), bounds=(-3., 3.), max_nfev=45)
    balanced = schedule(result.x)
    cv = _chord_cv(increments(balanced))
    return (balanced, cv) if cv < initial_cv else (samples, initial_cv)


__all__ = ["ArcLengthMetric", "ArcLengthSampling", "ArcLengthSchedule"]
