"""Integrate and invert geometric arc length on an existing path."""

from dataclasses import dataclass
from functools import cache
from numbers import Integral
from typing import Callable

import numpy as np

from ..constants.config import KINEMATICS_CHORD_PROGRESS_FRACTIONS
from ..kinematics._contact_objective import _cartesian_chord_contact_loss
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
    """Schedule and a metric acting on two (positions, lattice) pairs.

    A positive ``chord_contact_budget`` refines progress values against the
    declared path contact policy. ``chord_geometry`` may map each native state
    geometry into an export contact gauge before those chords are checked.
    That callable must preserve atom ordering and periodic image identity: a
    whole-body orthogonal rotation (for example a canonical cell orientation)
    is accepted, while wrapping, atom renumbering and unimodular basis changes
    are rejected. Internally the sampler keeps three roles distinct even though
    the public API stays compact: ``metric`` is the native arc-length metric,
    the same callable measured on export geometry is the export chord metric,
    and ``chord_geometry`` supplies the export contact geometry.
    """

    n_images: int
    metric: Callable = ArcLengthMetric()
    relative_tolerance: float = 1e-5
    max_refinements: int = 12
    chord_tolerance: float | None = None
    chord_contact_budget: int = 0
    chord_geometry: Callable | None = None

    def __post_init__(self):
        if isinstance(self.n_images, bool) or not isinstance(self.n_images, Integral) or self.n_images < 2:
            raise KinematicError("arc sampling requires at least two images")
        if not callable(self.metric) or not 0 < self.relative_tolerance < 1:
            raise KinematicError("arc sampling requires a callable metric and tolerance in (0, 1)")
        if not isinstance(self.max_refinements, Integral) or self.max_refinements < 2:
            raise KinematicError("max_refinements must be an integer of at least two")
        if self.chord_tolerance is not None and not 0 < self.chord_tolerance < 1:
            raise KinematicError("chord_tolerance must be in (0, 1)")
        if (isinstance(self.chord_contact_budget, bool) or not isinstance(self.chord_contact_budget, Integral)
                or self.chord_contact_budget < 0):
            raise KinematicError("chord_contact_budget must be a non-negative integer")
        if self.chord_contact_budget and self.chord_tolerance is None:
            raise KinematicError("chord contact refinement requires chord_tolerance")
        if self.chord_geometry is not None and not callable(self.chord_geometry):
            raise KinematicError("chord_geometry must be callable")


@dataclass(frozen=True)
class ArcLengthSchedule:
    """Source progress, integrated length, refinement difference and chord CV."""

    s_grid: tuple[float, ...]
    total_length: float
    integration_error: float
    chord_cv: float
    chord_contact_evaluations: int = 0
    chord_contact_loss_A2: float | None = None

    def chord_contact_status(self) -> str:
        """Classify the optional export chord-contact check.

        Returns one of ``not_checked``, ``incomplete``, ``violated`` or
        ``clear``. Refinement remains best-effort; callers that need a hard
        export gate should use the adapter ``strict`` mode.
        """
        if self.chord_contact_loss_A2 is None:
            return "incomplete" if self.chord_contact_evaluations else "not_checked"
        return "clear" if self.chord_contact_loss_A2 <= 1e-10 else "violated"


def _arc_schedule(path, sampling):
    if not isinstance(sampling, ArcLengthSampling):
        raise KinematicError("sampling must be ArcLengthSampling")
    native_arc_metric = sampling.metric

    @cache
    def evaluate(progress):
        state = path.evaluate(progress)
        return path.model.forward(state), current_lattice(path.model, state)

    def increments(grid):
        points = [evaluate(float(progress)) for progress in grid]
        values = np.asarray([native_arc_metric(a, b) for a, b in zip(points[:-1], points[1:])])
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
                checked, contact_loss = 0, None
                if sampling.chord_contact_budget:
                    samples, cv, checked, contact_loss = _adjust_contact_chords(
                        path, sampling, samples, evaluate, cv,
                    )
                return ArcLengthSchedule(tuple(map(float, samples)), total, error, cv, checked, contact_loss)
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


def _nearby_progress_moves(grid, segment):
    affected = [index for index in (segment, segment+1) if 0 < index < len(grid)-1]
    widths = {index: min(grid[index]-grid[index-1], grid[index+1]-grid[index]) for index in affected}
    for fraction in KINEMATICS_CHORD_PROGRESS_FRACTIONS:
        for index in affected:
            yield {index: -fraction*widths[index]}
            yield {index: fraction*widths[index]}
        if len(affected) == 2:
            left, right = affected
            yield {left: fraction*widths[left], right: -fraction*widths[right]}
            for direction in (-1, 1):
                yield {index: direction*fraction*widths[index] for index in affected}


def _is_orthogonal_matrix(matrix, *, atol=1e-8):
    matrix = np.asarray(matrix, dtype=float)
    return (
        matrix.shape == (3, 3)
        and np.isfinite(matrix).all()
        and np.allclose(matrix.T @ matrix, np.eye(3), atol=atol, rtol=0)
    )


def _require_image_preserving_chord_geometry(native, transformed):
    """Reject gauges that would desynchronize image-specific contact rules."""
    native_positions, native_lattice = native
    export_positions, export_lattice = transformed
    native_positions = np.asarray(native_positions, dtype=float)
    export_positions = np.asarray(export_positions, dtype=float)
    if (native_positions.shape != export_positions.shape or native_positions.ndim != 2
            or native_positions.shape[1] != 3 or not np.isfinite(native_positions).all()
            or not np.isfinite(export_positions).all()):
        raise KinematicError(
            "chord_geometry must preserve atom ordering and periodic image identity; "
            "wrapping, atom renumbering, and unimodular basis changes are rejected"
        )
    if (native_lattice is None) != (export_lattice is None):
        raise KinematicError(
            "chord_geometry must preserve atom ordering and periodic image identity; "
            "wrapping, atom renumbering, and unimodular basis changes are rejected"
        )
    if native_lattice is None:
        centered_native = native_positions - native_positions.mean(axis=0)
        centered_export = export_positions - export_positions.mean(axis=0)
        gram = centered_native.T @ centered_export
        left, _, right = np.linalg.svd(gram, full_matrices=True)
        rotation = right.T @ left.T
        if not _is_orthogonal_matrix(rotation) or not np.allclose(
            centered_export, centered_native @ rotation, atol=1e-8, rtol=0,
        ):
            raise KinematicError(
                "chord_geometry must preserve atom ordering and periodic image identity; "
                "wrapping, atom renumbering, and unimodular basis changes are rejected"
            )
        return
    native_lattice = np.asarray(native_lattice, dtype=float)
    export_lattice = np.asarray(export_lattice, dtype=float)
    if native_lattice.shape != (3, 3) or export_lattice.shape != (3, 3):
        raise KinematicError(
            "chord_geometry must preserve atom ordering and periodic image identity; "
            "wrapping, atom renumbering, and unimodular basis changes are rejected"
        )
    try:
        linear = np.linalg.solve(native_lattice, export_lattice)
    except np.linalg.LinAlgError as exc:
        raise KinematicError(
            "chord_geometry must preserve atom ordering and periodic image identity; "
            "wrapping, atom renumbering, and unimodular basis changes are rejected"
        ) from exc
    predicted = native_positions @ linear
    shift = export_positions - predicted
    if (not _is_orthogonal_matrix(linear)
            or not np.allclose(shift, shift[:1], atol=1e-8, rtol=0)):
        raise KinematicError(
            "chord_geometry must preserve atom ordering and periodic image identity; "
            "wrapping, atom renumbering, and unimodular basis changes are rejected"
        )


def _adjust_contact_chords(path, sampling, samples, evaluate, cv):
    """Try local one- and two-image progress changes within the CV bound."""
    if path.contact_policy is None:
        raise KinematicError("chord contact refinement requires a declared path contact policy")
    policy = path.contact_policy.bind(path.model)
    adjacency = {}
    checked = 0
    # Compact public API: metric + optional chord_geometry. Internal roles:
    # native frames from evaluate, export_contact_geometry via chord_geometry,
    # and export_chord_metric = metric measured on that export geometry.
    export_chord_metric = sampling.metric

    @cache
    def export_contact_geometry(progress):
        frame = evaluate(progress)
        if sampling.chord_geometry is None:
            return frame
        transformed = sampling.chord_geometry(frame)
        _require_image_preserving_chord_geometry(frame, transformed)
        return transformed

    @cache
    def contact_loss(a, b):
        nonlocal checked
        if checked == sampling.chord_contact_budget:
            return None
        checked += 1
        return _cartesian_chord_contact_loss(
            path.model, policy, export_contact_geometry(a), export_contact_geometry(b), adjacency,
        )

    def distance(a, b):
        return export_chord_metric(export_contact_geometry(a), export_contact_geometry(b))

    nodes = samples.copy()
    losses = [contact_loss(a, b) for a, b in zip(nodes[:-1], nodes[1:], strict=True)]
    if any(loss is None for loss in losses):
        return nodes, cv, checked, None
    lengths = np.array([distance(a, b) for a, b in zip(nodes[:-1], nodes[1:], strict=True)])
    cv = _chord_cv(lengths)
    if cv > sampling.chord_tolerance or not any(losses):
        return nodes, cv, checked, float(sum(losses))

    while any(losses) and checked < sampling.chord_contact_budget:
        improved = False
        for segment in [index for index, loss in enumerate(losses) if loss > 0]:
            best = None
            best_delta = 0.
            for move in _nearby_progress_moves(nodes, segment):
                trial = nodes.copy()
                for index, change in move.items():
                    trial[index] += change
                adjacent = sorted({index+side for index in move for side in (-1, 0)})
                proposed = lengths.copy()
                proposed[adjacent] = [distance(trial[k], trial[k+1]) for k in adjacent]
                trial_cv = _chord_cv(proposed)
                if trial_cv > sampling.chord_tolerance:
                    continue
                costs = [contact_loss(trial[k], trial[k+1]) for k in adjacent]
                if any(cost is None for cost in costs):
                    continue
                delta = float(sum(costs) - sum(losses[k] for k in adjacent))
                if delta < best_delta:
                    best_delta = delta
                    best = trial, proposed, trial_cv, adjacent, costs
            if best is not None:
                nodes, lengths, cv, adjacent, costs = best
                for index, cost in zip(adjacent, costs, strict=True):
                    losses[index] = cost
                improved = True
        if not improved:
            break
    return nodes, cv, checked, float(sum(losses))


__all__ = ["ArcLengthMetric", "ArcLengthSampling", "ArcLengthSchedule"]
