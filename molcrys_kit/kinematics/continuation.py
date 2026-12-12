"""Predictor-corrector continuation of a generic observable task.

Every stored sample is produced by the shared constrained IK solver. Queries
between samples are corrected by the same solver, rather than treating a
chart-interpolated prediction as a constraint-preserving state. A path's
certificate applies to its stored samples only. Adaptive subdivision may
insert internal solve nodes under an explicit budget; that budget is not a
continuous clearance certificate.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ..constants.config import KINEMATICS_CONTINUATION_MAX_SUBDIVISIONS
from .coordinates import KinematicState, interpolate_states
from .errors import KinematicError
from .forward import apply_tangent
from .model import _path_is_approximate
from .schedules import ObservableSchedule

_NODE_ROLES = frozenset({"output", "waypoint", "internal", "resampled"})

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


def _waypoint_values(waypoints: Sequence[float]) -> np.ndarray:
    """Return unique finite waypoints strictly inside (0, 1)."""
    if isinstance(waypoints, (str, bytes)) or not hasattr(waypoints, "__iter__"):
        raise KinematicError(
            "waypoints must be a sequence of finite progress values "
            "strictly inside (0, 1)"
        )
    cleaned: list[float] = []
    for item in waypoints:
        if isinstance(item, (bool, np.bool_)):
            raise KinematicError(
                "waypoints must be finite progress values strictly inside (0, 1), "
                "not booleans"
            )
        try:
            value = float(item)
        except (TypeError, ValueError) as exc:
            raise KinematicError(
                "waypoints must be finite progress values strictly inside (0, 1)"
            ) from exc
        if not np.isfinite(value) or value <= 0.0 or value >= 1.0:
            raise KinematicError("waypoints must be finite and strictly inside (0, 1)")
        cleaned.append(value)
    if not cleaned:
        return np.zeros(0, dtype=float)
    return np.unique(np.asarray(cleaned, dtype=float))


def _output_nodes(
    requested: np.ndarray, waypoints: np.ndarray
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Sorted output grid and the role of each requested node."""
    if waypoints.size:
        values = np.unique(np.concatenate((requested, waypoints)))
    else:
        values = np.array(requested, dtype=float, copy=True)
    roles = tuple(
        "waypoint" if waypoints.size and np.any(waypoints == value) else "output"
        for value in values
    )
    return values, roles


def _subdivision_budget(adaptive: bool, max_subdivisions: int | None) -> int:
    """Resolve the internal-node budget. It does not certify the continuum."""
    if not isinstance(adaptive, bool):
        raise KinematicError("adaptive must be a bool")
    if max_subdivisions is None:
        return int(KINEMATICS_CONTINUATION_MAX_SUBDIVISIONS)
    if isinstance(max_subdivisions, bool) or not isinstance(
        max_subdivisions, (int, np.integer)
    ):
        raise KinematicError("max_subdivisions must be an integer >= 0")
    if int(max_subdivisions) < 0:
        raise KinematicError("max_subdivisions must be an integer >= 0")
    return int(max_subdivisions)


def _node_roles(roles: tuple[str, ...] | None, count: int) -> tuple[str, ...]:
    """Default omitted roles to output and reject unknown or misaligned roles."""
    if roles is None:
        return tuple("output" for _ in range(count))
    if isinstance(roles, (str, bytes)) or not isinstance(roles, Sequence):
        raise KinematicError("continuation node_roles must be a sequence of role names")
    resolved = tuple(roles)
    if len(resolved) != count:
        raise KinematicError(
            "continuation node_roles must align with continuation states"
        )
    unknown = [role for role in resolved if role not in _NODE_ROLES]
    if unknown:
        raise KinematicError(
            "continuation node_roles must be output, waypoint, internal, or "
            f"resampled; unknown role {unknown[0]!r}"
        )
    return resolved


def _progress_groups(
    values: Sequence[float], roles: Sequence[str]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Split stored progress into output nodes and internal solve nodes."""
    output = tuple(
        float(value) for value, role in zip(values, roles) if role != "internal"
    )
    internal = tuple(
        float(value) for value, role in zip(values, roles) if role == "internal"
    )
    return output, internal


def _budget_failure_message(progress: float, result: "IKResult", budget: int) -> str:
    """Name the solve-node budget and refuse a continuous-certificate reading."""
    return (
        f"sample at {float(progress):g} did not converge within subdivision "
        f"budget {int(budget)}: {result.message}. This failure is not a proof "
        "of infeasibility and no continuous clearance certificate was issued."
    )


def _correct_progress(
    problem: "IKProblem",
    schedule: ObservableSchedule,
    selected: int,
    value: float,
    states: Sequence[KinematicState],
    progresses: Sequence[float],
) -> "IKResult":
    """Predict one sample and, if needed, retry once from the previous sample."""
    from .optimize import tangent_increment
    from .solver import solve_kinematic_ik

    guess = problem.initial_state if not states else states[-1]
    if len(states) >= 2:
        step = tangent_increment(problem.model, states[-2], states[-1])
        previous = float(progresses[-1])
        earlier = float(progresses[-2])
        scale = float((float(value) - previous) / (previous - earlier))
        guess = apply_tangent(problem.model, states[-1], step, scale=scale)
    result = solve_kinematic_ik(
        _problem_at(problem, schedule, selected, float(value), guess)
    )
    if not result.accepted and len(states) >= 2:
        result = solve_kinematic_ik(
            _problem_at(problem, schedule, selected, float(value), states[-1])
        )
    return result


@dataclass(frozen=True, eq=False)
class ContinuationPath:
    """A sampled path whose off-grid queries are re-solved, not interpolated.

    ``node_roles`` aligns with ``states``. Requested samples are ``output``
    or ``waypoint``. Adaptive solve nodes are ``internal``: they are checked
    like other samples and are not output nodes. ``resampled`` marks a knot
    solved during resampling that was not on the source path.
    """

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
    node_roles: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.contact_policy is not None:
            from .contact_policy import ContactPolicy

            if not isinstance(self.contact_policy, ContactPolicy):
                raise KinematicError("path contact_policy must be a ContactPolicy")
            self.contact_policy.bind(self.model)
        values = _progress_values(len(self.states), self.lambdas)
        if len(self.states) != len(values) or len(self.reports) != len(values):
            raise KinematicError("continuation states, reports and progress must align")
        roles = _node_roles(self.node_roles, len(self.states))
        values.setflags(write=False)
        object.__setattr__(self, "lambdas", values)
        object.__setattr__(self, "states", tuple(self.states))
        object.__setattr__(self, "reports", tuple(self.reports))
        object.__setattr__(self, "node_roles", roles)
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


def _solved_continuation(
    problem: "IKProblem",
    schedule: ObservableSchedule,
    selected: int,
    states: Sequence[KinematicState],
    reports: Sequence["IKResult"],
    lambdas: np.ndarray | Sequence[float],
    roles: Sequence[str],
    *,
    requested_progress_count: int,
    adaptive: bool,
    subdivisions_used: int,
    budget: int,
) -> ContinuationResult:
    """Store an accepted sampled path. Internal nodes stay in the certificate."""
    output_progress, internal_progress = _progress_groups(lambdas, roles)
    provenance: dict[str, Any] = {
        "certificate": "sampled",
        "continuous_certificate": False,
        "requested_frame_count": len(output_progress),
        "requested_progress_count": requested_progress_count,
        "endpoint_scope": "observable_targets",
        "method": "adaptive_predictor_corrector" if adaptive else "predictor_corrector",
        "output_progress": output_progress,
        "internal_progress": internal_progress,
    }
    if adaptive:
        provenance["adaptive"] = True
        provenance["subdivisions_used"] = int(subdivisions_used)
        provenance["subdivision_budget"] = int(budget)
    path = ContinuationPath(
        model=problem.model,
        states=tuple(states),
        lambdas=np.asarray(lambdas, dtype=float),
        problem=problem,
        schedule=schedule,
        task_index=selected,
        reports=tuple(reports),
        constraints=_constraints(problem),
        provenance=provenance,
        contact_policy=problem.contact_policy,
        node_roles=tuple(roles),
    )
    return ContinuationResult(
        path, tuple(reports), message="all requested samples were corrected"
    )


def plan_kinematic_continuation(
    problem: "IKProblem",
    schedule: ObservableSchedule,
    *,
    n_images: int | None = None,
    progress: Sequence[float] | None = None,
    task_index: int | None = None,
    contact_policy: Any = None,
    waypoints: Sequence[float] = (),
    adaptive: bool = False,
    max_subdivisions: int | None = None,
) -> ContinuationResult:
    """Predict and correct each requested target; return failure at its first bad sample.

    ``n_images`` counts the caller's progress grid, not hidden continuation
    nodes. Waypoints are extra output nodes strictly inside (0, 1). A tangent
    extrapolation is the predictor after the first two accepted samples. If it
    fails, one correction from the preceding accepted sample is attempted.
    With ``adaptive=True``, a still-failing correction inserts the midpoint as
    an internal node while ``max_subdivisions`` remain. That limit is a
    solve-node budget, not a continuous clearance certificate. An exhausted
    budget or a sample that still fails returns no path: the failure is not a
    proof of infeasibility. Full-structure endpoint identity is a separate
    validation contract; a matching observable target alone does not establish
    an exact endpoint.
    """
    from .optimize import tangent_increment
    from .solver import solve_kinematic_ik

    budget = _subdivision_budget(adaptive, max_subdivisions)
    if contact_policy is not None:
        from .contact_policy import ContactPolicy

        if not isinstance(contact_policy, ContactPolicy):
            raise KinematicError("contact_policy must be a ContactPolicy")
        contact_policy.bind(problem.model)
        problem = replace(problem, contact_policy=contact_policy)
    requested = _progress_values(n_images, progress)
    waypoint_values = _waypoint_values(waypoints)
    values, roles = _output_nodes(requested, waypoint_values)
    selected = _task_index(problem, schedule, task_index)
    if not adaptive:
        states: list[KinematicState] = []
        reports: list["IKResult"] = []
        for index, value in enumerate(values):
            guess = problem.initial_state if not states else states[-1]
            if len(states) >= 2:
                step = tangent_increment(problem.model, states[-2], states[-1])
                scale = float(
                    (value - values[index - 1])
                    / (values[index - 1] - values[index - 2])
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
        return _solved_continuation(
            problem,
            schedule,
            selected,
            states,
            reports,
            values,
            roles,
            requested_progress_count=len(requested),
            adaptive=False,
            subdivisions_used=0,
            budget=budget,
        )

    solved_states: list[KinematicState] = []
    solved_reports: list["IKResult"] = []
    accepted_progress: list[float] = []
    accepted_roles: list[str] = []
    pending: deque[tuple[float, str]] = deque(
        (float(value), role) for value, role in zip(values, roles)
    )
    subdivisions_used = 0
    while pending:
        value, role = pending.popleft()
        result = _correct_progress(
            problem,
            schedule,
            selected,
            value,
            solved_states,
            accepted_progress,
        )
        if result.accepted:
            solved_states.append(result.state)
            solved_reports.append(result)
            accepted_progress.append(float(value))
            accepted_roles.append(role)
            continue
        midpoint = None
        if accepted_progress:
            candidate = 0.5 * (accepted_progress[-1] + float(value))
            if accepted_progress[-1] < candidate < float(value):
                midpoint = float(candidate)
        if subdivisions_used < budget and midpoint is not None:
            subdivisions_used += 1
            pending.appendleft((float(value), role))
            pending.appendleft((midpoint, "internal"))
            continue
        solved_reports.append(result)
        return ContinuationResult(
            None,
            tuple(solved_reports),
            len(solved_reports) - 1,
            _budget_failure_message(value, result, budget),
        )
    return _solved_continuation(
        problem,
        schedule,
        selected,
        solved_states,
        solved_reports,
        accepted_progress,
        accepted_roles,
        requested_progress_count=len(requested),
        adaptive=True,
        subdivisions_used=subdivisions_used,
        budget=budget,
    )


def _resample_role(
    value: float,
    original: np.ndarray,
    original_roles: Sequence[str],
    requested: np.ndarray,
) -> tuple[str, bool]:
    """Role of one resampled node, and whether a requested internal knot was promoted.

    A progress value the caller asked for is an output sample even when it
    lands on a former internal knot. An internal knot that was not requested
    keeps that role when ``preserve_knots`` retains it.
    """
    stored = np.flatnonzero(original == value)
    asked = bool(np.any(requested == value))
    if stored.size and not asked:
        return original_roles[int(stored[0])], False
    if not stored.size:
        return "resampled", False
    historical = original_roles[int(stored[0])]
    if historical == "internal":
        return "resampled", True
    return historical, False


def resample_continuation(
    path: ContinuationPath,
    *,
    n_images: int | None = None,
    progress: Sequence[float] | None = None,
    preserve_knots: bool = True,
) -> ContinuationPath:
    """Re-solve new samples; optionally keep original knots or request an exact count.

    A knot that the caller did not request retains its role, including
    ``internal``. A requested progress value is an output sample: a new value
    is ``resampled``, and a requested value that coincides with a former
    internal knot is promoted to ``resampled`` so default export keeps it.
    Resampling keeps the sampled certificate and does not issue a continuous
    clearance certificate.
    """
    requested = _progress_values(n_images, progress)
    values = (
        np.unique(np.concatenate((requested, path.lambdas)))
        if preserve_knots
        else requested
    )
    original = np.asarray(path.lambdas, dtype=float)
    roles: list[str] = []
    promoted: list[float] = []
    for value in values:
        role, was_internal = _resample_role(
            float(value), original, path.node_roles, requested
        )
        roles.append(role)
        if was_internal:
            promoted.append(float(value))
    reports = tuple(path.evaluate_result(float(value)) for value in values)
    for value, report in zip(values, reports):
        if not report.accepted:
            raise ContinuationError(float(value), report)
    output_progress, internal_progress = _progress_groups(values, roles)
    return replace(
        path,
        states=tuple(report.state for report in reports),
        lambdas=values,
        reports=reports,
        node_roles=tuple(roles),
        source="projected",
        provenance={
            **path.provenance,
            "certificate": "sampled",
            "continuous_certificate": False,
            "requested_frame_count": len(requested),
            "requested_progress_count": len(requested),
            "preserve_knots": bool(preserve_knots),
            "stored_frame_count": len(values),
            "output_progress": output_progress,
            "internal_progress": internal_progress,
            "promoted_internal_progress": tuple(promoted),
        },
    )
