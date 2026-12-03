"""General task-space inverse kinematics on the existing kinematic state.

Hard observable targets and model/problem constraints are checked independently
on the returned state. After the feasibility stage, positive-weight soft
observables, contact and reference torsion terms share one objective.
Numerical non-convergence is never presented as a proof of infeasibility.

SciPy is imported only when solving. Positions and lattice are always obtained
from the same state, and root rotations use the existing spatial retraction.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from numbers import Real
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ..constants.config import (
    KINEMATICS_POSITION_TOL_A,
    KINEMATICS_REFERENCE_TORSION_WEIGHT,
)
from ..utils.geometry import _left_jacobian_so3
from ._contact_objective import _screen_pairs, contact_energy_gradient
from ._feasibility import (
    declared_bounds,
    merge_model_constraints,
    state_bound_violations,
)
from ._observable_derivatives import residual_jvp
from .constraints import ConstraintKind, constraint_jacobian, constraint_residuals
from .contact_policy import ContactPolicy
from .coordinates import KinematicState
from .errors import KinematicError
from .forward import (
    apply_tangent,
    current_lattice,
    tangent_size,
    tangent_slices,
    validate_state,
)
from .observables import GeometrySnapshot, GeometryTangent
from .tasks import ObservableTarget, TaskReport

if TYPE_CHECKING:
    from .model import KinematicModel


class IKStatus(str, Enum):
    """Outcome of a local constrained inverse-kinematics solve."""

    CONVERGED = "converged"
    BUDGET_EXHAUSTED = "budget_exhausted"
    TARGET_NOT_REACHED = "target_not_reached"
    CONSTRAINT_VIOLATION = "constraint_violation"
    DEGENERATE_GEOMETRY = "degenerate_geometry"
    UNSUPPORTED = "unsupported"
    SOLVER_FAILED = "solver_failed"


@dataclass(frozen=True, eq=False)
class IKProblem:
    """A model, initial state, observable tasks and additional hard constraints.

    ``active_dofs`` selects flat tangent indices, not quaternion-storage
    indices. ``None`` activates all tangent coordinates; an empty sequence
    freezes them all. Model invariants are always combined with ``constraints``.
    Targets in ``objectives`` must explicitly use ``mode='soft'``. An optional
    contact policy or positive reference-torsion weight adds its own term
    to the constrained optimization, including problems with only hard targets.
    """

    model: KinematicModel
    initial_state: KinematicState
    tasks: Sequence[ObservableTarget] = ()
    constraints: Sequence[Any] = ()
    objectives: Sequence[ObservableTarget] = ()
    active_dofs: Sequence[int] | None = None
    max_iterations: int = 200
    max_wall_seconds: float | None = None
    contact_policy: ContactPolicy | None = None
    reference_torsion_weight: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "tasks", tuple(self.tasks))
        object.__setattr__(self, "constraints", tuple(self.constraints))
        object.__setattr__(self, "objectives", tuple(self.objectives))
        if self.active_dofs is not None:
            object.__setattr__(self, "active_dofs", tuple(self.active_dofs))


@dataclass(frozen=True, eq=False)
class IKResult:
    """Independently verified result, with final costs in ``objective_values``."""

    model: KinematicModel
    state: KinematicState
    status: IKStatus
    constraint_reports: tuple[Any, ...] = ()
    task_reports: tuple[TaskReport, ...] = ()
    objective_values: Mapping[str, float] = field(default_factory=dict)
    iterations: int = 0
    evaluation_counts: Mapping[str, int] = field(default_factory=dict)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    message: str = ""

    @property
    def accepted(self) -> bool:
        """True only for a converged solve that passed independent checks."""
        return self.status is IKStatus.CONVERGED


class _BudgetExceeded(Exception):
    pass


def _evaluation_error_status(error: Exception) -> IKStatus:
    """Keep unsupported observable declarations distinct from degeneracies."""
    try:
        from .observables import DegenerateObservableError, ObservableError
    except ImportError:
        DegenerateObservableError = ObservableError = ()
    if isinstance(error, DegenerateObservableError):
        return IKStatus.DEGENERATE_GEOMETRY
    if isinstance(error, (ObservableError, KinematicError)):
        return IKStatus.UNSUPPORTED
    return IKStatus.DEGENERATE_GEOMETRY


def _broadcast(value: np.ndarray, size: int, label: str) -> np.ndarray:
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size == 1:
        return np.full(size, float(array[0]))
    if array.size != size:
        raise KinematicError(f"{label} has {array.size} components; expected {size}")
    return array


def _merge_constraints(model: KinematicModel, extra: Sequence[Any]) -> tuple[Any, ...]:
    return merge_model_constraints(model, extra)


def _active_indices(problem: IKProblem) -> np.ndarray:
    size = tangent_size(problem.model)
    if problem.active_dofs is None:
        return np.arange(size, dtype=int)
    values = tuple(problem.active_dofs)
    if any(
        isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer))
        for item in values
    ):
        raise KinematicError("active_dofs must contain integer tangent indices")
    indices = np.asarray(values, dtype=int)
    if (
        np.any(indices < 0)
        or np.any(indices >= size)
        or len(set(values)) != len(values)
    ):
        raise KinematicError(
            "active_dofs contains a duplicate or out-of-range tangent index"
        )
    return indices


def _offset_box(
    model: KinematicModel, initial: KinematicState, active: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    size = tangent_size(model)
    lower = np.full(size, -np.inf)
    upper = np.full(size, np.inf)
    slices = tangent_slices(model)
    for key, (low, high) in declared_bounds(model).items():
        current = initial.values[model.layout.slice_for(key)]
        lower[slices[key]] = low - current
        upper[slices[key]] = high - current
    return lower[active], upper[active]


def _chart_directions(
    model: KinematicModel, full_step: np.ndarray, active: np.ndarray
) -> np.ndarray:
    """Map increments of the initial exponential chart to current tangents."""
    matrix = np.eye(tangent_size(model), dtype=float)
    for root in model.layout.roots:
        block = tangent_slices(model)[f"root:{root.body_id}"]
        rotation = slice(block.start, block.start + 3)
        matrix[rotation, rotation] = _left_jacobian_so3(full_step[rotation])
    return matrix[:, active]


class _Regularizers:
    """Bind model-specific objective terms once for a single IK solve."""

    def __init__(self, problem: IKProblem):
        model = problem.model
        policy = problem.contact_policy
        if policy is not None and not isinstance(policy, ContactPolicy):
            raise KinematicError("contact_policy must be a ContactPolicy")
        self.contact = policy.bind(model) if policy is not None else None
        weight = problem.reference_torsion_weight
        if weight is None:
            weight = KINEMATICS_REFERENCE_TORSION_WEIGHT if policy is not None else 0.0
        if (
            isinstance(weight, (bool, np.bool_))
            or not isinstance(weight, Real)
            or not np.isfinite(weight)
            or weight < 0
        ):
            raise KinematicError(
                "reference_torsion_weight must be finite and non-negative"
            )
        self.torsion_weight = float(weight)
        fixed = set(model.provenance.get("fixed_joint_ids", ()))
        keys = [
            f"joint:{joint.joint_id}"
            for joint in model.joints
            if weight and joint.kind == "torsion" and joint.joint_id not in fixed
        ]
        self.coordinates = [model.layout.slice_for(key).start for key in keys]
        slices = tangent_slices(model)
        self.tangents = [slices[key].start for key in keys]
        self.problem = problem
        self.graph_distances: dict[tuple[int, int], bool] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.coordinates) or (
            self.contact is not None and self.contact.policy.max_threshold_A > 0
        )

    def evaluate(self, state: KinematicState, snapshot: GeometrySnapshot):
        model = self.problem.model
        values = {}
        tangent = np.zeros(tangent_size(model))
        if self.contact is not None:
            pairs = _screen_pairs(
                model,
                self.contact,
                snapshot.lattice,
                snapshot.positions,
                radius=self.contact.policy.max_threshold_A,
                declared=(),
                cache=self.graph_distances,
            )
            values["regularizer:contact"], tangent = contact_energy_gradient(
                model,
                state,
                snapshot.positions,
                snapshot.lattice,
                self.contact,
                pairs,
                variable_cell=model.cell_chart is not None,
            )
        if self.coordinates:
            reference = self.problem.initial_state.values[self.coordinates]
            delta = state.values[self.coordinates] - reference
            values["regularizer:reference_torsion"] = (
                0.5 * self.torsion_weight * float(delta @ delta)
            )
            tangent[self.tangents] += self.torsion_weight * delta
        return values, tangent


class _Evaluator:
    def __init__(
        self,
        problem: IKProblem,
        tasks: tuple[ObservableTarget, ...],
        constraints: tuple[Any, ...],
        active: np.ndarray,
    ):
        self.problem = problem
        self.tasks = tasks
        self.soft_indices = tuple(
            i for i, task in enumerate(tasks) if task.mode == "soft"
        )
        self.regularizers = _Regularizers(problem)
        self.has_objective = self.regularizers.enabled or any(
            tasks[i].weight > 0 for i in self.soft_indices
        )
        self.regularizer_state: KinematicState | None = None
        self.constraints = constraints
        self.active = active
        self.deadline = (
            None
            if problem.max_wall_seconds is None
            else time.monotonic() + float(problem.max_wall_seconds)
        )
        self.counts = {
            "state": 0,
            "task_jacobian": 0,
            "constraint_jacobian": 0,
            "task_fd": 0,
            "constraint_fd": 0,
        }
        self.last_x = np.zeros(len(active), dtype=float)
        self.cache_x: np.ndarray | None = None
        self.cache: tuple[Any, ...] | None = None

    def check_budget(self) -> None:
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise _BudgetExceeded("wall-clock budget exhausted")

    def state(self, x: np.ndarray) -> KinematicState:
        full = np.zeros(tangent_size(self.problem.model))
        full[self.active] = x
        return apply_tangent(self.problem.model, self.problem.initial_state, full)

    def evaluate(self, x: np.ndarray) -> tuple[Any, ...]:
        self.check_budget()
        x = np.asarray(x, dtype=float)
        if self.cache_x is not None and np.array_equal(x, self.cache_x):
            return self.cache
        model = self.problem.model
        state = self.state(x)
        positions = np.asarray(model.forward(state), dtype=float)
        if not np.isfinite(positions).all():
            raise ValueError("forward positions are non-finite")
        snapshot = GeometrySnapshot(
            tuple(model.atom_ids),
            positions,
            current_lattice(model, state),
            tuple(bool(x) for x in model.pbc),
        )
        reports = constraint_residuals(model, state, self.constraints)
        task_reports = []
        for index, task in enumerate(self.tasks):
            value = np.asarray(task.observable.value(snapshot), dtype=float).reshape(-1)
            residual = np.asarray(
                task.observable.residual(value, task.target), dtype=float
            ).reshape(-1)
            if not value.size or value.shape != task.target.shape or not residual.size:
                raise KinematicError(
                    "observable value and target must match and residual must be nonempty"
                )
            if not np.isfinite(value).all() or not np.isfinite(residual).all():
                raise ValueError("observable returned non-finite values")
            tolerance = _broadcast(task.tolerance, residual.size, "target tolerance")
            scale = _broadcast(task.scale, residual.size, "target scale")
            units = tuple(
                getattr(task.observable, "units", ("dimensionless",) * residual.size)
            )
            if len(units) != residual.size:
                raise KinematicError(
                    "observable units must match the residual dimension"
                )
            name = task.name or f"{type(task.observable).__name__}[{index}]"
            objective = (
                0.5 * float(task.weight) * float(np.sum((residual / scale) ** 2))
            )
            task_reports.append(
                TaskReport(
                    name,
                    task.mode,
                    value,
                    task.target,
                    residual,
                    tolerance,
                    units,
                    objective,
                    bool(np.all(np.abs(residual) <= tolerance)),
                )
            )
        self.counts["state"] += 1
        self.last_x = x.copy()
        self.cache_x = x.copy()
        self.cache = (state, snapshot, reports, tuple(task_reports))
        return self.cache

    def chart(self, x: np.ndarray) -> np.ndarray:
        full = np.zeros(tangent_size(self.problem.model))
        full[self.active] = x
        return _chart_directions(self.problem.model, full, self.active)

    def task_jacobian(self, x: np.ndarray, index: int) -> np.ndarray:
        state, snapshot, _reports, task_reports = self.evaluate(x)
        task = self.tasks[index]
        method = getattr(task.observable, "jvp", None)
        if not callable(method):
            return self._task_fd(x, index)
        directions = self.chart(x)
        model = self.problem.model
        result = []
        try:
            for direction in directions.T:
                value_step = np.asarray(
                    method(
                        snapshot,
                        GeometryTangent.from_state_step(model, state, direction),
                    ),
                    dtype=float,
                ).reshape(-1)
                value = task_reports[index].value
                result.append(
                    residual_jvp(task.observable, value, task.target, value_step)
                )
        except NotImplementedError:
            return self._task_fd(x, index)
        self.counts["task_jacobian"] += 1
        return (
            np.column_stack(result)
            if result
            else np.zeros((task_reports[index].residuals.size, 0))
        )

    def _task_fd(self, x: np.ndarray, index: int) -> np.ndarray:
        state = self.evaluate(x)
        columns = []
        step = max(KINEMATICS_POSITION_TOL_A, np.sqrt(np.finfo(float).eps))
        for direction in np.eye(len(x)):
            plus = self.evaluate(x + step * direction)[3][index].residuals
            minus = self.evaluate(x - step * direction)[3][index].residuals
            columns.append((plus - minus) / (2 * step))
        self.counts["task_fd"] += 1
        return (
            np.column_stack(columns)
            if columns
            else np.zeros((state[3][index].residuals.size, 0))
        )

    def constraint_jacobian(self, x: np.ndarray, index: int) -> np.ndarray:
        state = self.evaluate(x)[0]
        constraint = self.constraints[index]
        if constraint.jacobian(self.problem.model, state) is None:
            self.counts["constraint_fd"] += 1
        self.counts["constraint_jacobian"] += 1
        return constraint_jacobian(self.problem.model, state, constraint) @ self.chart(
            x
        )

    def components(
        self, x: np.ndarray, *, jacobian: bool = False, normalized: bool = True
    ):
        state, _geometry, reports, task_reports = self.evaluate(x)
        eq, ineq, eq_jac, ineq_jac = [], [], [], []
        for index, (task, report) in enumerate(zip(self.tasks, task_reports)):
            if task.mode != "hard":
                continue
            scale = (
                np.maximum(report.tolerances, KINEMATICS_POSITION_TOL_A)
                if normalized
                else np.ones(report.residuals.size)
            )
            eq.append(report.residuals / scale)
            if jacobian:
                eq_jac.append(self.task_jacobian(x, index) / scale[:, None])
        for index, report in enumerate(reports):
            if report.kind is ConstraintKind.DIAGNOSTIC:
                continue
            scale = (
                np.maximum(np.asarray(report.tolerances), KINEMATICS_POSITION_TOL_A)
                if normalized
                else np.ones(report.residuals.size)
            )
            if report.kind is ConstraintKind.EQUALITY:
                eq.append(report.residuals / scale)
                if jacobian:
                    eq_jac.append(self.constraint_jacobian(x, index) / scale[:, None])
            else:
                # Optimize on the declared boundary g >= 0. Tolerance remains a
                # verification allowance, not an invitation to sit just outside
                # the domain where round-off can turn a valid result invalid.
                ineq.append(report.residuals / scale)
                if jacobian:
                    ineq_jac.append(self.constraint_jacobian(x, index) / scale[:, None])
        model = self.problem.model
        if model.cell_chart is not None and any(
            tangent_slices(model)["cell"].start
            <= index
            < tangent_slices(model)["cell"].stop
            for index in self.active
        ):
            strain = state.values[model.layout.slice_for("cell")]
            limit = float(model.cell_chart.max_strain)
            norm = model.cell_chart.strain_norm(strain)
            ineq.append(np.array([limit * limit - norm * norm]))
            if jacobian:
                cell = tangent_slices(model)["cell"]
                gradient = model.cell_chart.strain_norm_squared_gradient(strain)
                ineq_jac.append((-gradient @ self.chart(x)[cell, :]).reshape(1, -1))

        def vector(parts):
            return np.concatenate(parts) if parts else np.zeros(0)

        if not jacobian:
            return vector(eq), vector(ineq)

        def matrix(parts):
            return np.vstack(parts) if parts else np.zeros((0, len(x)))

        return matrix(eq_jac), matrix(ineq_jac)

    def regularizer_terms(self, state: KinematicState, snapshot: GeometrySnapshot):
        if self.regularizer_state is not state:
            self.regularizer_result = self.regularizers.evaluate(state, snapshot)
            self.regularizer_state = state
        return self.regularizer_result

    def objective_values(self, x: np.ndarray) -> dict[str, float]:
        state, snapshot, _reports, task_reports = self.evaluate(x)
        regularizers, _ = self.regularizer_terms(state, snapshot)
        values = dict(regularizers)
        for index in self.soft_indices:
            report = task_reports[index]
            name = report.name
            if regularizers and name.startswith(("regularizer:", "observable:")):
                name = "observable:" + name
            values[name] = values.get(name, 0.0) + report.objective
        return values

    def objective(self, x: np.ndarray) -> float:
        return sum(self.objective_values(x).values())

    def frozen_objectives_satisfied(self, x: np.ndarray) -> bool:
        """Check a frozen sample in physical tolerances, independently of cost scaling."""
        state, snapshot, _, task_reports = self.evaluate(x)
        if any(
            self.tasks[i].weight > 0 and not task_reports[i].passed
            for i in self.soft_indices
        ):
            return False
        # The reference torsions equal their initial values on a frozen sample.
        # The unweighted contact cost is the squared norm of the overlaps in Å.
        regularizers, _ = self.regularizer_terms(state, snapshot)
        return (
            regularizers.get("regularizer:contact", 0.0) <= KINEMATICS_POSITION_TOL_A**2
        )

    def objective_jacobian(self, x: np.ndarray) -> np.ndarray:
        state, snapshot, _reports, task_reports = self.evaluate(x)
        gradient = np.zeros(len(x))
        for index in self.soft_indices:
            task, report = self.tasks[index], task_reports[index]
            if task.weight == 0:
                continue
            scale = _broadcast(task.scale, report.residuals.size, "target scale")
            gradient += float(task.weight) * (
                self.task_jacobian(x, index).T @ (report.residuals / scale**2)
            )
        _, tangent = self.regularizer_terms(state, snapshot)
        if np.any(tangent):
            gradient += tangent @ self.chart(x)
        return gradient


def solve_kinematic_ik(problem: IKProblem) -> IKResult:
    """Solve a generic task-space problem and verify all returned conditions.

    The first phase reduces hard-target and hard-constraint residuals in the
    permitted tangent coordinates. If soft objectives exist, SLSQP then
    minimizes them subject to the independently stated hard conditions. A local
    rank-revealing equality subset prevents redundant equality rows from
    singularizing SLSQP; all original rows are nevertheless rechecked afterward.
    """
    model = problem.model
    try:
        validate_state(model, problem.initial_state)
        active = _active_indices(problem)
        if int(problem.max_iterations) < 0:
            raise KinematicError("max_iterations must be non-negative")
        if problem.max_wall_seconds is not None and (
            not np.isfinite(problem.max_wall_seconds) or problem.max_wall_seconds < 0
        ):
            raise KinematicError("max_wall_seconds must be finite and non-negative")
        default_objectives = tuple(getattr(model, "default_objectives", ()) or ())
        all_objectives = []
        for objective in (*default_objectives, *tuple(problem.objectives)):
            if not any(
                objective is existing for existing in (*problem.tasks, *all_objectives)
            ):
                all_objectives.append(objective)
        tasks = tuple(problem.tasks) + tuple(all_objectives)
        if any(not isinstance(task, ObservableTarget) for task in tasks):
            raise KinematicError(
                "all tasks and objectives must be ObservableTarget instances"
            )
        if any(
            task.mode != "soft" for task in (*default_objectives, *problem.objectives)
        ):
            raise KinematicError("model and problem objectives must use mode='soft'")
        from ._task_contracts import missing_scheduled_bond_tasks

        missing = missing_scheduled_bond_tasks(model, tasks)
        if missing:
            raise KinematicError(
                f"scheduled ring needs a hard target for every bond; missing {missing}"
            )
        constraints = _merge_constraints(model, problem.constraints)
        violations = state_bound_violations(model, problem.initial_state)
        if violations:
            raise KinematicError(
                f"initial state violates declared bounds: {violations}"
            )
        lower, upper = _offset_box(model, problem.initial_state, active)
        fixed = np.isfinite(lower) & np.isfinite(upper) & (lower == upper)
        if np.any(fixed):
            active, lower, upper = active[~fixed], lower[~fixed], upper[~fixed]
        evaluator = _Evaluator(problem, tasks, constraints, active)
    except (KinematicError, ValueError, TypeError) as exc:
        return IKResult(
            model, problem.initial_state, IKStatus.UNSUPPORTED, message=str(exc)
        )

    x = np.zeros(len(active), dtype=float)
    iterations = 0
    termination = ""
    soft_success = True
    numerical_failure = False
    try:
        from scipy.linalg import qr
        from scipy.optimize import least_squares, minimize

        initial = evaluator.evaluate(x)
        hard_ok = all(
            report.passed for report in initial[3] if report.mode == "hard"
        ) and all(not report.violated() for report in initial[2])
        if not hard_ok and len(active) and not problem.max_iterations:
            termination = "iteration budget exhausted before feasibility stage"
        if not hard_ok and len(active) and problem.max_iterations:

            def feasibility(v):
                eq, inequality = evaluator.components(v)
                return np.concatenate((eq, np.minimum(inequality, 0.0)))

            def feasibility_jac(v):
                _, inequality = evaluator.components(v)
                eq_jac, inequality_jac = evaluator.components(v, jacobian=True)
                return np.vstack((eq_jac, inequality_jac * (inequality < 0)[:, None]))

            outcome = least_squares(
                feasibility,
                x,
                jac=feasibility_jac,
                bounds=(lower, upper),
                max_nfev=int(problem.max_iterations),
                xtol=1e-12,
                ftol=1e-12,
                gtol=1e-12,
            )
            x = np.asarray(outcome.x, dtype=float)
            iterations += int(outcome.nfev)
            if not outcome.success and iterations >= problem.max_iterations:
                termination = "iteration budget exhausted in feasibility stage"
        if evaluator.has_objective and len(active) and not termination:
            remaining = int(problem.max_iterations) - iterations
            if remaining <= 0:
                termination = "iteration budget exhausted before soft-objective stage"
            else:
                equality, inequality = evaluator.components(x, normalized=False)
                equality_jac, _ = evaluator.components(
                    x, jacobian=True, normalized=False
                )
                selected = np.zeros(0, dtype=int)
                if equality.size:
                    _q, r, pivots = qr(equality_jac.T, mode="economic", pivoting=True)
                    rank = int(np.linalg.matrix_rank(r))
                    selected = np.asarray(pivots[:rank], dtype=int)
                scipy_constraints = []
                if selected.size:
                    scipy_constraints.append(
                        {
                            "type": "eq",
                            "fun": lambda v: evaluator.components(v, normalized=False)[
                                0
                            ][selected],
                            "jac": lambda v: evaluator.components(
                                v, jacobian=True, normalized=False
                            )[0][selected],
                        }
                    )
                if inequality.size:
                    scipy_constraints.append(
                        {
                            "type": "ineq",
                            "fun": lambda v: evaluator.components(v, normalized=False)[
                                1
                            ],
                            "jac": lambda v: evaluator.components(
                                v, jacobian=True, normalized=False
                            )[1],
                        }
                    )
                result = minimize(
                    evaluator.objective,
                    x,
                    method="SLSQP",
                    jac=evaluator.objective_jacobian,
                    bounds=list(zip(lower, upper)),
                    constraints=scipy_constraints,
                    options={"maxiter": remaining, "ftol": 1e-12},
                )
                x = np.asarray(result.x, dtype=float)
                iterations += int(getattr(result, "nit", 0))
                soft_success = bool(result.success)
                if not soft_success:
                    termination = str(result.message)
                    numerical_failure = iterations < problem.max_iterations
        elif not len(active) and not hard_ok:
            if any(
                report.mode == "hard" and not report.passed for report in initial[3]
            ):
                termination = "hard target cannot be reached because there are no active degrees of freedom"
            else:
                termination = "hard constraints cannot be satisfied because there are no active degrees of freedom"
            soft_success = False
            numerical_failure = True
        elif (
            not len(active)
            and evaluator.has_objective
            and not evaluator.frozen_objectives_satisfied(x)
        ):
            termination = "no active degrees of freedom for soft-objective minimization"
            soft_success = False
            numerical_failure = True
    except _BudgetExceeded as exc:
        x = evaluator.last_x.copy()
        termination = str(exc)
        soft_success = False
    except (ValueError, np.linalg.LinAlgError, KinematicError) as exc:
        return IKResult(
            model,
            evaluator.state(evaluator.last_x),
            _evaluation_error_status(exc),
            iterations=iterations,
            evaluation_counts=dict(evaluator.counts),
            message=f"geometry evaluation failed: {exc}",
        )
    except ImportError as exc:
        return IKResult(
            model,
            problem.initial_state,
            IKStatus.UNSUPPORTED,
            message=f"SciPy is required: {exc}",
        )

    # Verification is outside the deadline and does not trust the solver's flags.
    evaluator.deadline = None
    evaluator.cache_x = None
    evaluator.cache = None
    try:
        state, _snapshot, reports, task_reports = evaluator.evaluate(x)
        bound_violations = state_bound_violations(model, state)
        objectives = evaluator.objective_values(x)
    except (ValueError, np.linalg.LinAlgError, KinematicError) as exc:
        return IKResult(
            model,
            evaluator.state(x),
            _evaluation_error_status(exc),
            iterations=iterations,
            evaluation_counts=dict(evaluator.counts),
            message=f"independent verification failed: {exc}",
        )
    invalid_constraints = bool(bound_violations) or any(
        report.violated() for report in reports
    )
    invalid_targets = any(
        not report.passed for report in task_reports if report.mode == "hard"
    )
    if termination and not numerical_failure:
        status = IKStatus.BUDGET_EXHAUSTED
    elif invalid_constraints:
        status = IKStatus.CONSTRAINT_VIOLATION
    elif invalid_targets:
        status = IKStatus.TARGET_NOT_REACHED
    elif not soft_success:
        status = IKStatus.SOLVER_FAILED
    else:
        status = IKStatus.CONVERGED
    return IKResult(
        model,
        state,
        status,
        tuple(reports),
        tuple(task_reports),
        objectives,
        iterations,
        dict(evaluator.counts),
        {
            "active_dofs": tuple(int(index) for index in active),
            "model_invariant_count": len(tuple(getattr(model, "invariants", ()) or ())),
            "bound_violations": tuple(bound_violations),
            "derivative_note": "observable JVP and constraint Jacobian when provided; central differences otherwise",
        },
        termination or status.value,
    )


__all__ = ["IKProblem", "IKResult", "IKStatus", "solve_kinematic_ik"]
