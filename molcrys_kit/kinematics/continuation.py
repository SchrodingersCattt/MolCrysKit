"""Predictor-corrector continuation of a generic observable task.

Every stored sample is produced by the shared constrained IK solver. Queries
between samples are corrected by the same solver, rather than treating a
chart-interpolated prediction as a constraint-preserving state. A path's
certificate applies to its stored samples only.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from .coordinates import KinematicState, interpolate_states
from .errors import KinematicError
from .forward import apply_tangent
from .model import _path_is_approximate
from .schedules import ObservableSchedule

if TYPE_CHECKING:
    from .solver import IKProblem, IKResult


class ContinuationError(KinematicError):
    """A requested sample could not be corrected to its declared task."""

    def __init__(self, progress: float, result: "IKResult") -> None:
        self.progress = float(progress)
        self.result = result
        super().__init__(
            f"continuation correction failed at progress {progress:g}: "
            f"{getattr(result, 'status', 'unknown')} {getattr(result, 'message', '')}"
        )


def _task_index(
    problem: "IKProblem", schedule: ObservableSchedule, index: int | None
) -> int:
    tasks = tuple(problem.tasks)
    if index is not None:
        resolved = int(index)
        if resolved < 0 or resolved >= len(tasks):
            raise KinematicError("continuation task_index is outside the problem tasks")
        if tasks[resolved].observable is not schedule.observable:
            raise KinematicError(
                "scheduled observable does not match the selected task"
            )
        if tasks[resolved].mode != "hard":
            raise KinematicError("the scheduled continuation task must be hard")
        return resolved
    matches = [
        i for i, task in enumerate(tasks) if task.observable is schedule.observable
    ]
    if len(matches) != 1:
        raise KinematicError(
            "the problem must contain exactly one task for the scheduled observable"
        )
    resolved = matches[0]
    if tasks[resolved].mode != "hard":
        raise KinematicError("the scheduled continuation task must be hard")
    return resolved


def _problem_at(
    problem: "IKProblem",
    schedule: ObservableSchedule,
    index: int,
    progress: float,
    initial: KinematicState,
) -> "IKProblem":
    tasks = list(problem.tasks)
    tasks[index] = replace(tasks[index], target=schedule.value(progress))
    return replace(problem, initial_state=initial, tasks=tuple(tasks))


def _constraints(problem: "IKProblem", *additional: Sequence[Any]) -> tuple[Any, ...]:
    from ._feasibility import merge_model_constraints

    return merge_model_constraints(problem.model, problem.constraints, *additional)


def _verify_stored(path: "ContinuationPath", index: int) -> None:
    """Recheck a cached node against current invariants and every hard task."""
    from ._feasibility import merge_model_constraints, state_bound_violations
    from ._task_contracts import missing_scheduled_bond_tasks
    from .constraints import constraint_residuals
    from .observables import GeometrySnapshot

    state = path.states[index]
    if path.problem.model is not path.model or not path.reports[index].accepted:
        raise KinematicError("stored continuation report does not certify this model")
    if (
        path.task_index < 0
        or path.task_index >= len(path.problem.tasks)
        or path.problem.tasks[path.task_index].mode != "hard"
        or path.problem.tasks[path.task_index].observable
        is not path.schedule.observable
    ):
        raise KinematicError("stored continuation has an invalid scheduled task")
    if missing_scheduled_bond_tasks(path.model, path.problem.tasks):
        raise KinematicError(
            "stored continuation is missing hard scheduled bond targets"
        )
    if state_bound_violations(path.model, state):
        raise KinematicError("stored continuation state violates declared bounds")
    constraints = merge_model_constraints(
        path.model, path.constraints, path.problem.constraints
    )
    if any(
        report.violated()
        for report in constraint_residuals(path.model, state, constraints)
    ):
        raise KinematicError("stored continuation state violates a hard constraint")
    geometry = GeometrySnapshot.from_state(path.model, state)
    for task_index, task in enumerate(path.problem.tasks):
        if task.mode != "hard":
            continue
        target = (
            path.schedule.value(float(path.lambdas[index]))
            if task_index == path.task_index
            else task.target
        )
        value = np.asarray(task.observable.value(geometry), dtype=float).reshape(-1)
        residual = np.asarray(
            task.observable.residual(value, target), dtype=float
        ).reshape(-1)
        tolerance = np.broadcast_to(
            np.asarray(task.tolerance, dtype=float).reshape(-1), residual.shape
        )
        if (
            not residual.size
            or not np.isfinite(residual).all()
            or not np.isfinite(tolerance).all()
            or np.any(tolerance < 0)
            or np.any(np.abs(residual) > tolerance)
        ):
            raise KinematicError(
                "stored continuation state violates a hard observable target"
            )


def _progress_values(
    n_images: int | None, values: Sequence[float] | None = None
) -> np.ndarray:
    if values is None:
        if n_images is None:
            n_images = 21
        if isinstance(n_images, bool) or int(n_images) != n_images or int(n_images) < 2:
            raise KinematicError("n_images must be an integer of at least two")
        result = np.linspace(0.0, 1.0, int(n_images))
    else:
        result = np.asarray(values, dtype=float)
        if result.ndim != 1 or result.size < 2:
            raise KinematicError(
                "continuation schedule needs at least two progress values"
            )
        if n_images is not None and (
            isinstance(n_images, bool)
            or int(n_images) != n_images
            or int(n_images) != result.size
        ):
            raise KinematicError("n_images must match the explicit progress count")
    if not np.isfinite(result).all() or not np.all(np.diff(result) > 0.0):
        raise KinematicError(
            "continuation progress values must be finite and strictly increasing"
        )
    if result[0] != 0.0 or result[-1] != 1.0:
        raise KinematicError(
            "continuation progress values must start at 0 and end at 1"
        )
    return np.array(result, dtype=float, copy=True)


@dataclass(frozen=True, eq=False)
class ContinuationPath:
    """A sampled path whose off-grid queries are re-solved, not interpolated."""

    model: Any
    states: tuple[KinematicState, ...]
    lambdas: np.ndarray
    problem: "IKProblem"
    schedule: ObservableSchedule
    task_index: int
    reports: tuple["IKResult", ...]
    constraints: tuple[Any, ...] = ()
    source: str = "constrained_sampled"
    branch_policy: str = "shortest"
    approximate: bool = False
    actual_endpoints: Mapping[str, np.ndarray] = field(default_factory=dict)
    endpoint_residuals: Mapping[str, float] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    contact_policy: Any = None

    def __post_init__(self) -> None:
        if self.contact_policy is not None:
            from .contact_policy import ContactPolicy

            if not isinstance(self.contact_policy, ContactPolicy):
                raise KinematicError("path contact_policy must be a ContactPolicy")
            self.contact_policy.bind(self.model)
        values = _progress_values(len(self.states), self.lambdas)
        if len(self.states) != len(values) or len(self.reports) != len(values):
            raise KinematicError("continuation states, reports and progress must align")
        values.setflags(write=False)
        object.__setattr__(self, "lambdas", values)
        object.__setattr__(self, "states", tuple(self.states))
        object.__setattr__(self, "reports", tuple(self.reports))
        object.__setattr__(self, "constraints", tuple(self.constraints))
        object.__setattr__(
            self, "approximate", _path_is_approximate(self.model, self.approximate)
        )
        if _path_is_approximate(self.model):
            from ._path_metadata import approximate_endpoints

            actual, residuals = approximate_endpoints(
                self.model, self.states, values, progress_tolerance=0.0
            )
            object.__setattr__(self, "actual_endpoints", actual)
            object.__setattr__(self, "endpoint_residuals", residuals)

    @property
    def n_frames(self) -> int:
        return len(self.states)

    def evaluate_result(self, progress: float) -> "IKResult":
        """Correct an off-grid prediction and return its full solver report."""
        from .solver import solve_kinematic_ik

        progress = float(progress)
        if not np.isfinite(progress) or progress < 0.0 or progress > 1.0:
            raise KinematicError("continuation query must be finite and within [0, 1]")
        index = int(np.searchsorted(self.lambdas, progress))
        if index < len(self.lambdas) and self.lambdas[index] == progress:
            if not np.array_equal(
                self.states[index].values, self.reports[index].state.values
            ):
                raise KinematicError(
                    "stored continuation state differs from its solver report"
                )
            _verify_stored(self, index)
            return self.reports[index]
        left, right = index - 1, index
        fraction = (progress - self.lambdas[left]) / (
            self.lambdas[right] - self.lambdas[left]
        )
        guess = interpolate_states(
            self.model.layout,
            self.states[left],
            self.states[right],
            fraction,
            branch_policy=self.branch_policy,
        )
        corrected = _problem_at(
            self.problem, self.schedule, self.task_index, progress, guess
        )
        corrected = replace(
            corrected, constraints=_constraints(corrected, self.constraints)
        )
        return solve_kinematic_ik(corrected)

    def evaluate(self, progress: float) -> KinematicState:
        """Return an independently checked sample or raise a typed failure."""
        result = self.evaluate_result(progress)
        if not result.accepted:
            raise ContinuationError(progress, result)
        return result.state


@dataclass(frozen=True)
class ContinuationResult:
    """Continuation outcome; an incomplete solve never carries an accepted path."""

    path: ContinuationPath | None
    reports: tuple["IKResult", ...]
    failed_index: int | None = None
    message: str = ""

    @property
    def accepted(self) -> bool:
        return self.path is not None and all(report.accepted for report in self.reports)


def plan_kinematic_continuation(
    problem: "IKProblem",
    schedule: ObservableSchedule,
    *,
    n_images: int | None = None,
    progress: Sequence[float] | None = None,
    task_index: int | None = None,
    contact_policy: Any = None,
) -> ContinuationResult:
    """Predict and correct each requested target; return failure at its first bad sample.

    ``n_images`` counts the output samples, not hidden continuation nodes. A
    tangent extrapolation is the predictor after the first two samples. If it
    fails, one correction from the preceding accepted sample is attempted.
    Full-structure endpoint identity is a separate validation contract; a
    matching observable target alone does not establish an exact endpoint.
    """
    from .optimize import tangent_increment
    from .solver import solve_kinematic_ik

    if contact_policy is not None:
        from .contact_policy import ContactPolicy

        if not isinstance(contact_policy, ContactPolicy):
            raise KinematicError("contact_policy must be a ContactPolicy")
        contact_policy.bind(problem.model)
    values = _progress_values(n_images, progress)
    selected = _task_index(problem, schedule, task_index)
    states: list[KinematicState] = []
    reports: list["IKResult"] = []
    for index, value in enumerate(values):
        guess = problem.initial_state if not states else states[-1]
        if len(states) >= 2:
            step = tangent_increment(problem.model, states[-2], states[-1])
            scale = float(
                (value - values[index - 1]) / (values[index - 1] - values[index - 2])
            )
            guess = apply_tangent(problem.model, states[-1], step, scale=scale)
        result = solve_kinematic_ik(
            _problem_at(problem, schedule, selected, float(value), guess)
        )
        if not result.accepted and len(states) >= 2:
            result = solve_kinematic_ik(
                _problem_at(problem, schedule, selected, float(value), states[-1])
            )
        reports.append(result)
        if not result.accepted:
            return ContinuationResult(
                None,
                tuple(reports),
                index,
                f"sample {index} at {value:g} did not converge: {result.message}",
            )
        states.append(result.state)
    path = ContinuationPath(
        model=problem.model,
        states=tuple(states),
        lambdas=values,
        problem=problem,
        schedule=schedule,
        task_index=selected,
        reports=tuple(reports),
        constraints=_constraints(problem),
        provenance={
            "certificate": "sampled",
            "requested_frame_count": len(values),
            "endpoint_scope": "observable_targets",
            "method": "predictor_corrector",
        },
        contact_policy=contact_policy,
    )
    return ContinuationResult(
        path, tuple(reports), message="all requested samples were corrected"
    )


def resample_continuation(
    path: ContinuationPath,
    *,
    n_images: int | None = None,
    progress: Sequence[float] | None = None,
    preserve_knots: bool = True,
) -> ContinuationPath:
    """Re-solve new samples; optionally keep original knots or request an exact count."""
    requested = _progress_values(n_images, progress)
    values = (
        np.unique(np.concatenate((requested, path.lambdas)))
        if preserve_knots
        else requested
    )
    reports = tuple(path.evaluate_result(float(value)) for value in values)
    for value, report in zip(values, reports):
        if not report.accepted:
            raise ContinuationError(float(value), report)
    return replace(
        path,
        states=tuple(report.state for report in reports),
        lambdas=values,
        reports=reports,
        source="projected",
        provenance={
            **path.provenance,
            "requested_frame_count": len(requested),
            "preserve_knots": bool(preserve_knots),
            "stored_frame_count": len(values),
        },
    )
