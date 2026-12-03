"""Bounded multi-start search and a direct, non-optimizing planner.

This module evaluates a fixed list of deterministic tangent seeds with the
existing local trajectory solver. It is a budgeted branch search over local
solves. It is not a claim of global optimality, not an energy surface, not a
nudged elastic band, and not a transition-state search. The deterministic
seeds are small coordinate steps on one path. They do not enumerate grouped
molecular motions, alternative rotation lifts, or distinct cell-breathing
corridors, and they do not implement a global planner. No random number
generator is used: the same model, states, seeds and budget produce the same
attempts, status and selected index.

Statuses
--------
* ``selected_local``: at least one attempt reached
  :attr:`~molcrys_kit.kinematics.optimize.SolverStatus.CONVERGED`, and every
  requested seed was run inside the budget. ``accepted`` is true only in this
  case. The selected attempt is the converged solve with the smallest
  ``final_value`` (earlier seeds win ties).
* ``budget_exhausted``: at least one attempt converged, but the start,
  iteration or wall-clock budget stopped the search before every requested
  seed was run. ``exhaustive`` is false. ``selected_index`` still points at
  the best converged attempt. The message states that the run is not an
  exhaustive or global search.
* ``all_failed``: no attempt converged. ``selected_index`` is ``None``.
  Local failure is not a proof that no feasible path exists. ``exhaustive``
  is true only when every requested seed was actually run.
* ``not_optimized``: the direct planner returns the supplied samples and does
  not call the optimizer.
* ``unsupported``: the planner name is unknown, or a multi-start request has
  fewer than three frames. No optimizer call is made. Failure is a result,
  not an exception and not a silent fallback to multi-start.

``states[0]`` and ``states[-1]`` are never passed through
:func:`~molcrys_kit.kinematics.forward.apply_tangent`. A path with fewer than
three frames has no interior frame; multi-start reports ``unsupported`` and
does not call the optimizer.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from numbers import Integral, Real
from typing import TYPE_CHECKING, Sequence

import numpy as np

from ._feasibility import declared_bounds
from .errors import KinematicError
from .forward import apply_tangent, tangent_size, tangent_slices, validate_state
from .optimize import (
    OptimizationResult,
    SolverBudget,
    SolverStatus,
    optimize_kinematic_states,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .coordinates import KinematicState
    from .model import KinematicModel

#: Tangent step of a deterministic interior seed, in the coordinate's own unit.
_INTERIOR_SEED_STEP = 1e-2

_STATUS_SELECTED_LOCAL = "selected_local"
_STATUS_BUDGET_EXHAUSTED = "budget_exhausted"
_STATUS_ALL_FAILED = "all_failed"
_STATUS_NOT_OPTIMIZED = "not_optimized"
_STATUS_UNSUPPORTED = "unsupported"

_SEARCH_STATUSES = frozenset(
    {
        _STATUS_SELECTED_LOCAL,
        _STATUS_BUDGET_EXHAUSTED,
        _STATUS_ALL_FAILED,
        _STATUS_NOT_OPTIMIZED,
        _STATUS_UNSUPPORTED,
    }
)

_NOT_EXHAUSTIVE = "this is not an exhaustive or global search"
_NOT_A_PROOF = "local failure is not a proof that no feasible path exists"
_DIRECT_MESSAGE = (
    "the direct planner only returns the supplied samples and is not an optimization"
)


def _is_bool(value: object) -> bool:
    return isinstance(value, (bool, np.bool_))


def _require_int(name: str, value: object, minimum: int) -> int:
    """Return ``value`` as an int, rejecting bools and values below ``minimum``."""
    if _is_bool(value) or not isinstance(value, Integral):
        raise KinematicError(f"{name} must be an integer >= {minimum}")
    number = int(value)
    if number < minimum:
        raise KinematicError(f"{name} must be an integer >= {minimum}")
    return number


def _optional_positive_finite(name: str, value: object) -> float | None:
    """Return ``None`` or a positive finite float. Bools are rejected."""
    if value is None:
        return None
    if _is_bool(value) or not isinstance(value, Real):
        raise KinematicError(f"{name} must be None or a positive finite number")
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise KinematicError(f"{name} must be None or a positive finite number")
    return number


@dataclass(frozen=True)
class SearchBudget:
    """Explicit budget for one bounded branch search.

    ``max_iterations`` is the shared iteration cap. Each local solve receives
    a :class:`~molcrys_kit.kinematics.optimize.SolverBudget` whose
    ``max_iterations`` is the number of iterations still left, so the sum of
    reported attempt iterations cannot exceed this cap. ``max_starts`` limits
    how many requested seeds are launched. ``max_wall_seconds``, when set, is
    one deadline anchored at the start of the search and is never reset
    between seeds. ``max_pair_list_rebuilds`` is forwarded unchanged as the
    per-solve rebuild cap.
    """

    max_starts: int = 4
    max_iterations: int = 50
    max_wall_seconds: float | None = None
    max_pair_list_rebuilds: int = 4

    def __post_init__(self) -> None:
        starts = _require_int("max_starts", self.max_starts, 1)
        iterations = _require_int("max_iterations", self.max_iterations, 1)
        rebuilds = _require_int(
            "max_pair_list_rebuilds", self.max_pair_list_rebuilds, 0
        )
        wall = _optional_positive_finite("max_wall_seconds", self.max_wall_seconds)
        object.__setattr__(self, "max_starts", starts)
        object.__setattr__(self, "max_iterations", iterations)
        object.__setattr__(self, "max_pair_list_rebuilds", rebuilds)
        object.__setattr__(self, "max_wall_seconds", wall)


@dataclass(frozen=True)
class SearchResult:
    """Outcome of one bounded branch search or direct-planner request.

    ``accepted`` is true only for status ``selected_local`` when the selected
    attempt itself reports :attr:`SolverStatus.CONVERGED`. A selected attempt
    under ``budget_exhausted`` is a local solve that the budget did not allow
    the search to finish comparing, and it is not accepted as exhaustive.
    """

    status: str
    attempts: tuple[OptimizationResult, ...]
    selected_index: int | None
    exhaustive: bool
    message: str

    def __post_init__(self) -> None:
        if self.status not in _SEARCH_STATUSES:
            raise KinematicError(f"unknown search status {self.status!r}")
        if not isinstance(self.attempts, tuple):
            raise KinematicError("attempts must be a tuple")
        if self.selected_index is not None:
            if _is_bool(self.selected_index) or not isinstance(
                self.selected_index, Integral
            ):
                raise KinematicError("selected_index must be an integer or None")
            object.__setattr__(self, "selected_index", int(self.selected_index))
        if _is_bool(self.exhaustive):
            object.__setattr__(self, "exhaustive", bool(self.exhaustive))
        else:
            raise KinematicError("exhaustive must be a bool")
        if not isinstance(self.message, str) or not self.message:
            raise KinematicError("message must be a non-empty string")

    @property
    def accepted(self) -> bool:
        """True only for a converged attempt selected after a finished seed list."""
        if self.status != _STATUS_SELECTED_LOCAL or self.selected_index is None:
            return False
        if not 0 <= self.selected_index < len(self.attempts):
            return False
        return self.attempts[self.selected_index].status is SolverStatus.CONVERGED


def _joint_mode_offset_box(
    model: "KinematicModel", state: "KinematicState"
) -> np.ndarray:
    """Offset box of declared joint and mode bounds, shape ``(tangent_size, 2)``.

    Root and cell coordinates stay unbounded here. Cell strain has a separate
    norm constraint enforced by the local solver, not by this seed clip.
    Bounds are read from the supplied frame, which is the first movable
    interior frame of the path.
    """
    size = tangent_size(model)
    box = np.full((size, 2), np.inf, dtype=float)
    box[:, 0] = -np.inf
    slices = tangent_slices(model)
    for key, (low, high) in declared_bounds(model).items():
        if not (key.startswith("joint:") or key.startswith("mode:")):
            continue
        block = slices[key]
        values = state.values[model.layout.slice_for(key)]
        for offset, value in enumerate(values):
            box[block.start + offset, 0] = float(low) - float(value)
            box[block.start + offset, 1] = float(high) - float(value)
    return box


def _lock(vector: np.ndarray) -> np.ndarray:
    vector.setflags(write=False)
    return vector


def _signed_step(size: int, ordinal: int, box: np.ndarray) -> np.ndarray:
    """One-coordinate seed ``ordinal`` (1-based among nonzero seeds).

    Coordinate ``(ordinal - 1) // 2`` is used, modulo ``size``. Odd ordinals
    step by ``+_INTERIOR_SEED_STEP`` and even ordinals by the same magnitude
    with a minus sign, so each tangent coordinate is probed in both
    directions before the next coordinate. The component is clipped to the
    joint/mode offset box when that coordinate has one.
    """
    coordinate = ((ordinal - 1) // 2) % size
    sign = 1.0 if ordinal % 2 == 1 else -1.0
    step = np.zeros(size, dtype=float)
    low = float(box[coordinate, 0])
    high = float(box[coordinate, 1])
    clipped = float(np.clip(sign * _INTERIOR_SEED_STEP, low, high))
    if not np.isfinite(clipped):
        raise KinematicError("a clipped interior seed is not finite")
    step[coordinate] = clipped
    return _lock(step)


def deterministic_interior_seeds(
    model: "KinematicModel",
    states: Sequence["KinematicState"],
    count: int,
) -> tuple[np.ndarray, ...]:
    """Deterministic tangent seeds for the interior of ``states``.

    Seed 0 is the zero offset, i.e. the input path. Later seeds are signed
    steps of magnitude ``1e-2`` along successive tangent coordinates of the
    first movable interior frame only. Declared joint and mode bounds on that
    frame clip the step; coordinates without such a bound are not clipped.
    ``count`` includes seed 0. The function raises :class:`KinematicError`
    when ``count`` is not an integer >= 1, including when a bool is passed.
    """
    if _is_bool(count) or not isinstance(count, Integral) or int(count) < 1:
        raise KinematicError("count must be an integer >= 1")
    resolved = int(count)
    sequence = tuple(states)
    if len(sequence) < 3:
        raise KinematicError(
            "interior seeds need at least three frames so one interior frame can move"
        )
    first = sequence[1]
    validate_state(model, first)
    size = tangent_size(model)
    if size < 1:
        raise KinematicError("the model has no tangent coordinates to seed")
    box = _joint_mode_offset_box(model, first)
    seeds = [_lock(np.zeros(size, dtype=float))]
    for ordinal in range(1, resolved):
        seeds.append(_signed_step(size, ordinal, box))
    return tuple(seeds)


def _coerce_seed(model: "KinematicModel", seed: np.ndarray) -> np.ndarray:
    array = np.asarray(seed, dtype=float)
    expected = tangent_size(model)
    if array.shape != (expected,):
        raise KinematicError(f"a seed must have shape ({expected},), got {array.shape}")
    if not np.isfinite(array).all():
        raise KinematicError("seeds must be finite")
    return np.array(array, dtype=float, copy=True)


def _apply_seed(
    model: "KinematicModel",
    states: Sequence["KinematicState"],
    seed: np.ndarray,
) -> tuple["KinematicState", ...]:
    """Apply ``seed`` to every free interior frame. Endpoints stay the same objects."""
    tangent = _coerce_seed(model, seed)
    last = len(states) - 1
    seeded: list[KinematicState] = []
    for index, state in enumerate(states):
        if index == 0 or index == last:
            seeded.append(state)
        else:
            seeded.append(apply_tangent(model, state, tangent))
    return tuple(seeded)


def _best_converged_index(attempts: Sequence[OptimizationResult]) -> int | None:
    """Index of the converged attempt with the smallest finite final value.

    Equal values keep the earlier attempt. A non-finite final value is not
    selectable.
    """
    best_index: int | None = None
    best_value = float("inf")
    for index, attempt in enumerate(attempts):
        if attempt.status is not SolverStatus.CONVERGED:
            continue
        value = float(attempt.final_value)
        if not np.isfinite(value):
            continue
        if best_index is None or value < best_value:
            best_index = index
            best_value = value
    return best_index


def _result_from_attempts(
    attempts: tuple[OptimizationResult, ...],
    requested: int,
    stop_reason: str | None,
) -> SearchResult:
    """Map finished attempts to a search status. ``requested`` is the seed-list length."""
    exhaustive = len(attempts) == requested and stop_reason is None
    best = _best_converged_index(attempts)
    if best is not None and exhaustive:
        return SearchResult(
            status=_STATUS_SELECTED_LOCAL,
            attempts=attempts,
            selected_index=best,
            exhaustive=True,
            message=(
                "selected the converged local attempt with the smallest final "
                "value; accepted is a local result only and is not a claim of "
                "global optimality"
            ),
        )
    if best is not None:
        reason = stop_reason or "budget"
        return SearchResult(
            status=_STATUS_BUDGET_EXHAUSTED,
            attempts=attempts,
            selected_index=best,
            exhaustive=False,
            message=(
                "the search budget stopped before every requested seed was run "
                f"({reason}); {_NOT_EXHAUSTIVE}"
            ),
        )
    message = f"no attempted local solve converged; {_NOT_A_PROOF}"
    if not exhaustive:
        reason = stop_reason or "budget"
        message = (
            f"{message}; the search stopped early ({reason}) and did not run "
            "every requested seed"
        )
    return SearchResult(
        status=_STATUS_ALL_FAILED,
        attempts=attempts,
        selected_index=None,
        exhaustive=exhaustive,
        message=message,
    )


def _unsupported(message: str) -> SearchResult:
    return SearchResult(
        status=_STATUS_UNSUPPORTED,
        attempts=(),
        selected_index=None,
        exhaustive=False,
        message=message,
    )


def _resolve_budget(budget: SearchBudget | None) -> SearchBudget:
    if budget is None:
        return SearchBudget()
    if not isinstance(budget, SearchBudget):
        raise KinematicError("budget must be a SearchBudget")
    return budget


def _resolve_seeds(
    model: "KinematicModel",
    states: Sequence["KinematicState"],
    budget: SearchBudget,
    seeds: Sequence[np.ndarray] | None,
) -> tuple[np.ndarray, ...]:
    if seeds is None:
        return deterministic_interior_seeds(model, states, budget.max_starts)
    requested = tuple(seeds)
    if not requested:
        raise KinematicError("seeds must contain at least one tangent")
    return requested


def bounded_branch_search(
    model: "KinematicModel",
    states: Sequence["KinematicState"],
    *,
    planner: str = "multistart",
    objective: object | None = None,
    constraints: Sequence[object] = (),
    budget: SearchBudget | None = None,
    lambdas: Sequence[float] | None = None,
    seeds: Sequence[np.ndarray] | None = None,
) -> SearchResult:
    """Run a bounded multi-start search or return the samples unchanged.

    ``planner="multistart"`` launches :func:`optimize_kinematic_states` from
    each seed. A seed is applied with :func:`apply_tangent` to every free
    interior frame; the endpoints are the original state objects. The search
    stops when ``max_starts``, the shared iteration cap, or the wall-clock
    deadline is exhausted. ``planner="direct"`` does not call the optimizer.
    Any other planner returns status ``unsupported`` and does not fall back
    to multi-start.

    A multi-start path with fewer than three frames returns ``unsupported``
    without calling the optimizer. Defaults of
    :func:`optimize_kinematic_states` are unchanged; this function passes an
    explicit solver budget drawn from :class:`SearchBudget`.
    """
    resolved_budget = _resolve_budget(budget)
    if planner == "direct":
        return SearchResult(
            status=_STATUS_NOT_OPTIMIZED,
            attempts=(),
            selected_index=None,
            exhaustive=True,
            message=_DIRECT_MESSAGE,
        )
    if planner != "multistart":
        return _unsupported(f"planner {planner!r} is unsupported; no search was run")

    state_tuple = tuple(states)
    if len(state_tuple) < 3:
        return _unsupported(
            "bounded branch search needs at least three frames; a shorter path "
            "has no interior state and the optimizer was not called"
        )

    requested = _resolve_seeds(model, state_tuple, resolved_budget, seeds)
    attempts: list[OptimizationResult] = []
    iterations_used = 0
    stop_reason: str | None = None
    started = time.monotonic()
    deadline = (
        None
        if resolved_budget.max_wall_seconds is None
        else started + float(resolved_budget.max_wall_seconds)
    )
    for index, seed in enumerate(requested):
        if index >= resolved_budget.max_starts:
            stop_reason = "max_starts"
            break
        if iterations_used >= resolved_budget.max_iterations:
            stop_reason = "max_iterations"
            break
        remaining_wall: float | None = None
        if deadline is not None:
            remaining_wall = deadline - time.monotonic()
            if remaining_wall <= 0.0:
                stop_reason = "max_wall_seconds"
                break
        remaining_iterations = resolved_budget.max_iterations - iterations_used
        seeded = _apply_seed(model, state_tuple, seed)
        attempt = optimize_kinematic_states(
            model,
            seeded,
            lambdas=lambdas,
            objective=objective,
            constraints=constraints,
            budget=SolverBudget(
                max_iterations=remaining_iterations,
                max_pair_list_rebuilds=resolved_budget.max_pair_list_rebuilds,
                max_wall_seconds=remaining_wall,
            ),
        )
        attempts.append(attempt)
        iterations_used += max(int(attempt.iterations), 0)
    return _result_from_attempts(tuple(attempts), len(requested), stop_reason)


__all__ = [
    "SearchBudget",
    "SearchResult",
    "bounded_branch_search",
    "deterministic_interior_seeds",
]
