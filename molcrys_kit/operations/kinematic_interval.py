"""Incremental contact witnesses and analytic gradient transfer to path knots."""

from dataclasses import dataclass, replace
from numbers import Integral
import time
from typing import TYPE_CHECKING, Callable, NamedTuple

import numpy as np

from ..constants.config import (
    KINEMATICS_RESTORATION_GRADIENT_BATCH,
    KINEMATICS_RESTORATION_LINEAR_ITERATIONS,
    KINEMATICS_RESTORATION_REGULARIZATION,
    KINEMATICS_RESTORATION_TANGENT_LIMIT,
)
from ..kinematics._contact_objective import (
    _COINCIDENCE_TOLERANCE_A,
    _Pair,
    _cartesian_chord_minima,
    _chord_gauge,
    _chord_gradient_rows,
    _distance_gradient_rows,
    _pair_displacement,
    _pair_energy,
    _screen_pairs,
    contact_energy_gradient,
)
from ..kinematics._feasibility import BOUND_TOLERANCE
from ..kinematics.coordinates import KinematicState, clip_state, root_rotation
from ..kinematics.constraints import DistanceConstraint, _DEGENERATE_LENGTH_A, constraint_residuals, evaluate_constraint
from ..kinematics.errors import KinematicError
from ..kinematics.forward import _build_context, apply_tangent, current_lattice, tangent_size, tangent_slices
from ..kinematics.optimize import (
    OptimizationResult, SolverBudget, SolverStatus, TrajectoryObjective,
    _BudgetExhausted, _contact_policy, _offset_bounds, _resolve_free_indices, optimize_kinematic_states,
)
from ..utils.geometry import _left_jacobian_so3, _left_jacobian_so3_inverse, rotation_exp_vector, rotation_log_vector
from .kinematic_path import _interpolate_slots, _smooth_mode_keys

if TYPE_CHECKING:
    from .kinematic_path import KinematicPath


@dataclass(frozen=True)
class IntervalContactOptions:
    """Budgets and sample spacing for the contact active set.

    An optional displacement bound receives ``(path, interval, left, right)``.
    It must bound the change of every pair/image distance from the midpoint
    to anywhere in that subinterval, including the change of the lattice.
    ``feasibility_only`` seeks clearance with minimum local corrections before
    any shape or length optimisation. Its objective history is contact loss.
    Set ``volume_ratio_bounds`` to constrain that search's cell volume relative
    to the model reference lattice. Fixed knots must satisfy these bounds.
    ``trial_probe_stride`` can thin additional progress probes during early
    correction and still run a complete scan before reporting acceptance.
    ``witness_skin_A`` retains near contacts when predicting a trial correction.
    A declared ``chord_gauge`` also guards the Cartesian chords between the
    output knots while changing the knots themselves.
    """

    max_step: float
    max_evaluations: int = 2000
    max_cycles: int = 6
    clearance_A: float = 0.005
    penalty_weight: float = 25.0
    displacement_bound: Callable[["KinematicPath", int, float, float], float | None] | None = None
    feasibility_only: bool = False
    probe_progress: tuple[float, ...] = ()
    volume_ratio_bounds: tuple[float, float] | None = None
    trial_probe_stride: int = 1
    witness_skin_A: float = 0.
    chord_gauge: str | None = None

    def __post_init__(self):
        if not 0 < self.max_step <= 1 or not np.isfinite(self.clearance_A) or self.clearance_A <= 0:
            raise KinematicError("interval contacts need positive spacing and clearance")
        if not np.isfinite(self.penalty_weight) or self.penalty_weight <= 0:
            raise KinematicError("interval penalty_weight must be finite and positive")
        for limit in (self.max_evaluations, self.max_cycles):
            if isinstance(limit, bool) or not isinstance(limit, Integral) or limit < 1:
                raise KinematicError("interval budgets must be positive integers")
        if self.displacement_bound is not None and not callable(self.displacement_bound):
            raise KinematicError("displacement_bound must be callable")
        probes = np.asarray(self.probe_progress, dtype=float)
        if probes.ndim != 1 or not np.isfinite(probes).all() or np.any((probes < 0) | (probes > 1)):
            raise KinematicError("probe_progress must contain finite progress values in [0, 1]")
        object.__setattr__(self, "probe_progress", tuple(np.unique(probes)))
        if (isinstance(self.trial_probe_stride, bool) or not isinstance(self.trial_probe_stride, Integral)
                or self.trial_probe_stride < 1):
            raise KinematicError("trial_probe_stride must be a positive integer")
        if self.trial_probe_stride > 1 and not self.feasibility_only:
            raise KinematicError("trial_probe_stride requires feasibility_only")
        if not np.isfinite(self.witness_skin_A) or self.witness_skin_A < 0.:
            raise KinematicError("witness_skin_A must be finite and non-negative")
        if self.witness_skin_A and not self.feasibility_only:
            raise KinematicError("witness_skin_A requires feasibility_only")
        if self.chord_gauge not in (None, "model", "canonical_lower"):
            raise KinematicError("chord_gauge must be 'model' or 'canonical_lower'")
        if self.chord_gauge is not None and not self.feasibility_only:
            raise KinematicError("chord_gauge requires feasibility_only")
        if self.volume_ratio_bounds is not None:
            try:
                bounds = np.asarray(self.volume_ratio_bounds, dtype=float)
            except (TypeError, ValueError) as exc:
                raise KinematicError("volume_ratio_bounds requires two numbers") from exc
            if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 < bounds[0] < bounds[1]:
                raise KinematicError("volume_ratio_bounds must be positive, finite and increasing")
            if not self.feasibility_only:
                raise KinematicError("volume_ratio_bounds requires feasibility_only")
            object.__setattr__(self, "volume_ratio_bounds", tuple(map(float, bounds)))


def _pullback(model, first, second, u, upstream):
    """Adjoint of interpolation in the spatial tangent convention."""
    left = (1-u) * upstream
    right = u * upstream
    slices = tangent_slices(model)
    t = u*u*(3 - 2*u)
    for key in _smooth_mode_keys(model):
        block = slices[key]
        left[..., block] = (1-t) * upstream[..., block]
        right[..., block] = t * upstream[..., block]
    for slot in model.layout.roots:
        body = slot.body_id
        block = slices[f"root:{body}"]
        rotation = slice(block.start, block.start + 3)
        relative = root_rotation(second, model.layout, body) @ root_rotation(first, model.layout, body).T
        phi = rotation_log_vector(relative)
        theta = np.linalg.norm(phi) / 2
        if theta >= (np.pi - 1e-6) / 2:
            raise KinematicError("interval rotation is too close to the half-turn branch")
        coefficient = u
        derivative = u * np.eye(3)
        if 1e-6 < theta and np.cos(theta) > 0.9995:
            x = 1-u+u*np.cos(theta)
            y = u*np.sin(theta)
            angle = np.arctan2(y, x)
            coefficient = angle/theta
            angle_prime = u*(u+(1-u)*np.cos(theta))/(x*x+y*y)
            coefficient_prime = (theta*angle_prime-angle)/(theta*theta)
            derivative = coefficient*np.eye(3) + coefficient_prime*np.outer(phi, phi)/(4*theta)
        partial = _left_jacobian_so3(coefficient*phi) @ derivative @ _left_jacobian_so3_inverse(phi)
        angular = upstream[..., rotation]
        left[..., rotation] = angular @ (rotation_exp_vector(coefficient*phi) - partial @ relative)
        right[..., rotation] = angular @ partial
    return left, right


class _SampledDistanceGuards:
    """Use the same declared distance bounds at nodes and interval samples."""

    def __init__(self, model, constraints):
        self.model = model
        self.stereocenters = (
            tuple(item for item in constraints if str(getattr(item, "name", "")).startswith("stereo_"))
            if getattr(model, "reactive_topology", None) is not None else ()
        )
        distances = [item for item in constraints if type(item) is DistanceConstraint]
        self.first = np.array([model.view.index(item.atom_id_a) for item in distances], dtype=np.intp)
        self.second = np.array([model.view.index(item.atom_id_b) for item in distances], dtype=np.intp)
        self.shifts = np.array([item.image_shift for item in distances], dtype=int).reshape(-1, 3)
        self.names = [item.name for item in distances]
        bounds = [item.bounds if item.bounds is not None else (item.target, item.target) for item in distances]
        self.bounds = np.array(bounds, dtype=float).reshape(-1, 2)
        self.tolerances = np.array([item.tolerance for item in distances], dtype=float)

    def violation(self, positions, lattice, progress, state):
        displacements = positions[self.second] - positions[self.first]
        if lattice is not None:
            displacements += self.shifts @ lattice
        values = np.linalg.norm(displacements, axis=1)
        lower, upper = self.bounds.T
        failed = np.flatnonzero((values <= _DEGENERATE_LENGTH_A) | (values < lower - self.tolerances)
                                | (values > upper + self.tolerances))
        if failed.size:
            index = failed[0]
            return {"name": self.names[index], "progress": progress, "distance_A": float(values[index]),
                    "bounds_A": self.bounds[index].tolist()}
        for item in self.stereocenters:
            report = evaluate_constraint(self.model, state, item)
            if report.violated():
                return {"name": report.name, "progress": progress, "residual": report.residuals.tolist()}
        return None


class _VolumeGuard:
    """Restrict the log-cell trace and leave the shear/shape directions free."""

    # Columns are the isotropic and two traceless orthonormal stretch axes.
    _STRETCH_AXES = np.column_stack((
        np.array([1., 1., 1.])/np.sqrt(3.),
        np.array([1., -1., 0.])/np.sqrt(2.),
        np.array([1., 1., -2.])/np.sqrt(6.),
    ))

    def __init__(self, model, bounds):
        if model.view.lattice is None or np.linalg.det(model.view.lattice) <= 0.:
            raise KinematicError("volume_ratio_bounds requires a positive-volume model lattice")
        self.model = model
        self.bounds = bounds
        self.log_bounds = np.log(bounds)
        self.chart = model.cell_chart if model.cell_chart and model.cell_chart.max_strain else None
        self.cell = model.layout.slice_for("cell") if self.chart is not None else None

    def trace(self, state):
        return 0. if self.cell is None else float(np.sum(state.values[self.cell.start:self.cell.start + 3]))

    def accepts(self, state):
        lo, hi = self.log_bounds
        return lo - BOUND_TOLERANCE <= self.trace(state) <= hi + BOUND_TOLERANCE

    def retract(self, original, clipped):
        if self.cell is None or self.accepts(clipped):
            return clipped
        # The trace is orthogonal to all traceless strain, including shear.
        # When the strain-ball projection leaves the trace slab, project onto
        # the ball's cross-section on the nearer boundary plane.
        trace = float(np.clip(self.trace(clipped), *self.log_bounds))
        values = clipped.as_array()
        strain = original.values[self.cell].copy()
        strain[:3] -= np.mean(strain[:3])
        transverse_limit = np.sqrt(max(0., self.chart.max_strain**2 - trace**2/3.))
        norm = self.chart.strain_norm(strain)
        if norm > transverse_limit:
            strain *= transverse_limit/norm
        strain[:3] += trace/3.
        values[self.cell] = strain
        return KinematicState(values)

    def initial_states(self, path, free):
        states = list(path.states)
        movable = frozenset(free)
        for index, state in enumerate(states):
            if self.accepts(state):
                continue
            if index not in movable:
                raise KinematicError(f"fixed knot {index} violates volume_ratio_bounds")
            states[index] = self.retract(state, state)
        return tuple(states)

    def step_coordinates(self, matrix, bounds, path, free):
        from scipy.sparse import eye

        if self.cell is None:
            return matrix, bounds, None
        size = tangent_size(self.model)
        cell = tangent_slices(self.model)["cell"].start
        transform = eye(matrix.shape[1], format="lil")
        limit = self.chart.max_strain
        scaled_volume_bounds = self.log_bounds/np.sqrt(3.)
        for slot, index in enumerate(free):
            start = slot*size + cell
            stretch = slice(start, start + 3)
            transform[stretch, stretch] = self._STRETCH_AXES
            current = path.states[index].values[self.cell.start:self.cell.start + 3] @ self._STRETCH_AXES
            bounds[stretch] = np.column_stack((-limit-current, limit-current))
            bounds[start] = np.clip(scaled_volume_bounds, -limit, limit) - current[0]
        transform = transform.tocsr()
        return matrix @ transform, bounds, transform

    def report(self, states):
        traces = [self.trace(state) for state in states]
        return {"bounds_ratio": list(self.bounds),
                "curve_ratio_range": [float(np.exp(min(traces))), float(np.exp(max(traces)))],
                "scope": "interpolated_log_cell"}


class _IntervalScan:
    def __init__(self, policy, options, deadline, distance_guards=None):
        self.policy = policy
        self.options = options
        self.deadline = deadline
        self.evaluations = 0
        self.cache = {}
        self.adjacency = {}
        self.rescanned = []
        self.witnesses = {}
        self.chord_witnesses = {}
        self.free_frames = frozenset()
        self.wall_seconds = 0.
        self.distance_guards = distance_guards
        self.volume_guard = None
        self.probe_stride = 1
        self.evaluation_limit = options.max_evaluations

    def begin_probe_phase(self, stride, evaluation_limit):
        self.probe_stride = stride
        self.evaluation_limit = evaluation_limit
        self.cache.clear()
        self.witnesses.clear()
        self.chord_witnesses.clear()

    def full_scan_upper_bound(self, path):
        """Bound the work of one complete feasibility-only scan."""
        log_ratio = np.log2(np.diff(path.lambdas)) - np.log2(2*self.options.max_step)
        levels = np.ceil(np.maximum(log_ratio, 0.)).astype(int)
        chord_scans = path.n_frames-1 if self.options.chord_gauge is not None else 0
        return path.n_frames + len(self.options.probe_progress) + chord_scans + sum(
            (1 << (int(level)+1)) - 1 for level in levels
        )

    def scan(self, path):
        started = time.monotonic()
        pending = []
        shared_nodes = {}
        for index in range(path.n_frames - 1):
            first, second = path.states[index:index+2]
            stamp = (first.values.tobytes(), second.values.tobytes(),
                     tuple(path.lambdas[index:index+2]))
            if index in self.cache and self.cache[index][0] == stamp:
                continue
            pending.append(index)
            result = self._scan_one(path, index, shared_nodes)
            self.cache[index] = stamp, result
        self.rescanned.append(tuple(pending))
        self.wall_seconds += time.monotonic() - started
        return [self.cache[index][1] for index in range(path.n_frames - 1)]

    def limit_reason(self):
        if time.monotonic() >= self.deadline:
            return "wall_clock"
        if self.evaluations >= self.evaluation_limit:
            return "sample_budget"
        return None

    def _scan_one(self, path, index, shared_nodes):
        model = path.model
        left, right = path.lambdas[index:index+2]
        stack = [(float(left), float(right))]
        best = None
        chord_worst = None
        coincidence = None
        distance_violation = None
        certified = True
        witnesses = {}
        self.witnesses[index] = witnesses
        self.chord_witnesses[index] = ()
        observed = {}

        def finish(reason=None):
            samples = sorted({left, *observed, right})
            return _IntervalResult(best, reason is None, reason is None and certified,
                                   float(np.max(np.diff(samples))), reason, coincidence,
                                   distance_violation, chord_worst)

        def check_deadline():
            if time.monotonic() >= self.deadline:
                raise _BudgetExhausted("wall-clock budget exhausted enumerating interval contacts")

        def observe(s, bound):
            nonlocal best, coincidence, distance_violation
            if s in observed and bound is None:
                return observed[s]
            shared = shared_nodes.get(s) if s == left or s == right else None
            witness_margin = self.options.clearance_A + self.options.witness_skin_A
            radius = self.policy.policy.max_threshold_A + max(witness_margin, bound or 0.)
            if shared is None:
                self.evaluations += 1
                state = path.evaluate(s)
                positions, lattice = model.forward(state), current_lattice(model, state)
                violation = (self.distance_guards.violation(positions, lattice, float(s), state)
                             if self.distance_guards is not None else None)
                try:
                    check_deadline()
                    pairs = _screen_pairs(model, self.policy, lattice, positions, radius=radius,
                                          declared=(), cache=self.adjacency, check_deadline=check_deadline)
                except _BudgetExhausted:
                    return None
                if s == left or s == right:
                    shared_nodes[s] = positions, lattice, pairs, violation
            else:
                positions, lattice, pairs, violation = shared
            distance_violation = distance_violation or violation
            separation = radius - self.policy.policy.max_threshold_A
            for pair in pairs:
                if time.monotonic() >= self.deadline:
                    return None
                distance = float(np.linalg.norm(_pair_displacement(pair, positions, lattice)))
                margin = distance - self.policy.threshold(*pair.key)
                separation = min(margin, separation)
                if margin < witness_margin:
                    u = float((s-left)/(right-left))
                    item = margin, index, u, pair, distance
                    movable = ((u < 1 and index in self.free_frames)
                               or (u > 0 and index + 1 in self.free_frames))
                    if movable and (pair not in witnesses or item[0] < witnesses[pair][0]):
                        witnesses[pair] = item
                    if margin < 0 and (best is None or margin < best[0]):
                        best = item
                    if distance <= _COINCIDENCE_TOLERANCE_A:
                        coincidence = item
            observed[s] = separation
            return separation

        for s in (left, right):
            if reason := self.limit_reason():
                return finish(reason)
            if observe(s, None) is None:
                return finish("wall_clock")
        while stack:
            if reason := self.limit_reason():
                return finish(reason)
            a, b = stack.pop()
            s = a + (b-a)/2
            if not a < s < b:
                return finish("progress_resolution")
            certificate = self.options.displacement_bound
            bound = certificate(path, index, a, b) if certificate else None
            static = np.array_equal(path.states[index].values, path.states[index+1].values)
            if static:
                bound = 0.
            if bound is not None and (not np.isfinite(bound) or bound < 0):
                raise KinematicError("interval displacement bound must be finite and nonnegative")
            separation = observe(s, bound)
            if separation is None:
                return finish("wall_clock")
            if bound is not None and separation >= bound:
                continue
            near = separation < 0. and not self.options.feasibility_only
            target_step = self.options.max_step / (4 if near else 1)
            spacing = (b-a)/2 if self.options.feasibility_only else b-a
            if spacing > target_step * (1 + 1e-12):
                stack.extend(((s, b), (a, s)))
            else:
                certified = False
        for s in self.options.probe_progress[::self.probe_stride]:
            if left < s < right and s not in observed:
                if reason := self.limit_reason():
                    return finish(reason)
                if observe(s, None) is None:
                    return finish("wall_clock")
        convention = self.options.chord_gauge
        if convention is not None:
            if reason := self.limit_reason():
                return finish(reason)
            self.evaluations += 1
            first, second = (_chord_gauge(*shared_nodes[s][:2], convention)[0] for s in (left, right))
            try:
                minima = _cartesian_chord_minima(
                    model, self.policy, first, second, self.adjacency,
                    buffer=self.options.clearance_A + self.options.witness_skin_A,
                    check_deadline=check_deadline,
                )
            except _BudgetExhausted:
                return finish("wall_clock")
            if minima is None:
                return finish("chord_cell_bound")
            active = []
            for item in minima:
                witness = item.margin, index, item.fraction, item.pair, item.distance
                if item.margin < 0. and (chord_worst is None or item.margin < chord_worst[0]):
                    chord_worst = witness
                if item.distance <= _COINCIDENCE_TOLERANCE_A:
                    coincidence = witness
                if ((item.fraction < 1 and index in self.free_frames)
                        or (item.fraction > 0 and index+1 in self.free_frames)):
                    active.append(item)
            self.chord_witnesses[index] = tuple(active)
        return finish()


_Witness = tuple[float, int, float, _Pair, float]


class _IntervalResult(NamedTuple):
    worst: _Witness | None
    complete: bool
    certified: bool
    max_sample_gap: float
    stop_reason: str | None
    coincidence: _Witness | None
    distance_violation: dict | None
    chord_worst: _Witness | None


def _contact_witness(model, witness):
    margin, index, fraction, pair, distance = witness
    return {"interval_index": index, "fraction": fraction,
            "atom_ids": [model.atom_ids[pair.first], model.atom_ids[pair.second]],
            "image": pair.offset, "margin_A": margin, "distance_A": distance}


def _scan_detail(model, scanner, reports):
    complete = all(report.complete for report in reports)
    certified = complete and all(report.certified for report in reports)
    worst = min((report.worst for report in reports if report.worst is not None),
                key=lambda row: row[0], default=None)
    coincidence = next((report.coincidence for report in reports if report.coincidence is not None), None)
    chord_worst = min((report.chord_worst for report in reports if report.chord_worst is not None),
                      key=lambda row: row[0], default=None)
    status = ("coincident_contact" if coincidence is not None else "violated" if worst is not None or chord_worst is not None
              else "incomplete" if not complete else "certified" if certified else "sampled")
    detail = {
        "status": status,
        "coverage_complete": complete,
        "certificate_scope": ("interval_contact_only" if certified and worst is None and coincidence is None
                              else "sampled_contacts_only"),
        "max_step": scanner.options.max_step,
        "max_sample_gap": max((report.max_sample_gap for report in reports), default=0.),
        "interval_max_sample_gaps": [report.max_sample_gap for report in reports],
        "unfinished_intervals": {index: report.stop_reason for index, report in enumerate(reports)
                                 if not report.complete},
        "certified_intervals": [index for index, report in enumerate(reports) if report.certified],
        "evaluations": scanner.evaluations,
        "max_evaluations": scanner.options.max_evaluations,
        "rescanned_intervals": scanner.rescanned,
        "scan_wall_seconds": scanner.wall_seconds,
    }
    if worst is not None:
        detail["worst_contact"] = _contact_witness(model, worst)
    if coincidence is not None:
        detail["coincident_contact"] = _contact_witness(model, coincidence)
    if scanner.options.chord_gauge is not None:
        detail["cartesian_chords"] = {
            "gauge": scanner.options.chord_gauge,
            "violating_intervals": sum(report.chord_worst is not None for report in reports),
            "worst_contact": _contact_witness(model, chord_worst) if chord_worst is not None else None,
        }
    if scanner.distance_guards is not None:
        failures = [report.distance_violation for report in reports if report.distance_violation is not None]
        detail["sampled_distance_guards"] = {"checked": len(scanner.distance_guards.names),
                                             "failures": failures}
        if scanner.distance_guards.stereocenters:
            detail["sampled_distance_guards"]["stereo_checks"] = len(scanner.distance_guards.stereocenters)
    return detail


def _linear_contact_system(path, free, scanner):
    """Linearized contact distances in the movable knot tangents."""
    from scipy.sparse import csr_matrix

    model = path.model
    size = tangent_size(model)
    columns = {index: position for position, index in enumerate(free)}
    row_indices = [0]
    column_indices = []
    values = []
    gaps = []

    def append_rows(index, left, right, batch_gaps):
        for gap, left_row, right_row in zip(batch_gaps, left, right, strict=True):
            for frame, block in ((index, left_row), (index+1, right_row)):
                if frame in columns:
                    nonzero = np.flatnonzero(block)
                    column_indices.extend(columns[frame]*size + nonzero)
                    values.extend(block[nonzero])
            if row_indices[-1] != len(values):
                row_indices.append(len(values))
                gaps.append(gap)

    observations = {}
    for group in scanner.witnesses.values():
        for margin, index, u, pair, _ in group.values():
            observations.setdefault((index, u), []).append((pair, scanner.options.clearance_A - margin))
    for (index, u), pairs_and_gaps in observations.items():
        first, second = path.states[index:index+2]
        state, _ = _interpolate_slots(model, first, second, u, path.branch_policy)
        context = _build_context(model, state)
        batch_size = KINEMATICS_RESTORATION_GRADIENT_BATCH
        for start in range(0, len(pairs_and_gaps), batch_size):
            if time.monotonic() >= scanner.deadline:
                return None
            pairs, batch_gaps = zip(*pairs_and_gaps[start:start+batch_size])
            gradient = _distance_gradient_rows(model, state, context, pairs)
            left, right = _pullback(model, first, second, u, gradient)
            append_rows(index, left, right, batch_gaps)
    contexts = {}
    for index, minima in scanner.chord_witnesses.items():
        if not minima:
            continue
        for node in (index, index+1):
            if node not in contexts:
                contexts[node] = _build_context(model, path.states[node])
        for start in range(0, len(minima), KINEMATICS_RESTORATION_GRADIENT_BATCH):
            if time.monotonic() >= scanner.deadline:
                return None
            batch = minima[start:start+KINEMATICS_RESTORATION_GRADIENT_BATCH]
            fractions = np.asarray([item.fraction for item in batch])[:, None]
            left, right = (_chord_gradient_rows(
                model, path.states[node], contexts[node], batch, scanner.options.chord_gauge
            ) for node in (index, index+1))
            append_rows(index, (1-fractions)*left, fractions*right,
                        (scanner.options.clearance_A - item.margin for item in batch))
    if not gaps:
        return None
    width = len(free) * size
    return csr_matrix((values, column_indices, row_indices), shape=(len(gaps), width)), np.asarray(gaps)


def _hinge_step(matrix, gaps, path, free, scanner):
    """Minimize the diagonally preconditioned contact hinge in the trust box."""
    from scipy.optimize import minimize

    width = matrix.shape[1]
    transform = None
    offsets = _offset_bounds(path.model, path.states, free)
    if scanner.volume_guard is not None:
        matrix, offsets, transform = scanner.volume_guard.step_coordinates(matrix, offsets, path, free)
    regularization = KINEMATICS_RESTORATION_REGULARIZATION
    scale = np.sqrt(np.asarray(matrix.power(2).sum(axis=0)).ravel() + regularization)
    inverse_scale = 1/scale
    matrix = matrix.multiply(inverse_scale).tocsr()
    transpose = matrix.T
    ridge = regularization * inverse_scale**2

    def hinge(scaled):
        if time.monotonic() >= scanner.deadline:
            raise _BudgetExhausted("wall-clock budget exhausted solving contact correction")
        residual = np.maximum(gaps - matrix @ scaled, 0.)
        ridge_gradient = ridge * scaled
        return (0.5*(residual @ residual + scaled @ ridge_gradient),
                ridge_gradient - transpose @ residual)

    limit = KINEMATICS_RESTORATION_TANGENT_LIMIT
    bounds = np.clip(offsets, -limit, limit) * scale[:, None]
    solution = minimize(
        hinge, np.zeros(width), method="L-BFGS-B", jac=True,
        bounds=bounds, options={"maxiter": KINEMATICS_RESTORATION_LINEAR_ITERATIONS},
    )
    step = solution.x * inverse_scale
    return transform @ step if transform is not None else step


def _target_step(matrix, gaps, path, free, scanner):
    """Try a regularized move towards all active distance targets."""
    from scipy.optimize import lsq_linear
    from scipy.sparse import eye, vstack
    from scipy.sparse.linalg import LinearOperator

    width = matrix.shape[1]
    # An inactive hinge row guards against a new collision. Its signed
    # clearance slack is not a target for the equality fallback.
    active = gaps > 0.
    if not np.all(active):
        matrix, gaps = matrix[active], gaps[active]
    limit = KINEMATICS_RESTORATION_TANGENT_LIMIT
    box = (-limit, limit)
    transform = None
    movable = None
    if scanner.volume_guard is not None:
        offsets = np.tile(box, (width, 1))
        matrix, offsets, transform = scanner.volume_guard.step_coordinates(matrix, offsets, path, free)
        bounds = np.clip(offsets, -limit, limit)
        movable = bounds[:, 1] > bounds[:, 0]
        if not movable.any():
            return np.zeros(width)
        box = bounds[movable].T
        matrix = matrix[:, movable]
    dofs = matrix.shape[1]
    ridge = np.sqrt(KINEMATICS_RESTORATION_REGULARIZATION)
    augmented = vstack([matrix, ridge*eye(dofs, format="csr")], format="csr")
    transpose = augmented.T

    def multiply(operator, vector):
        if time.monotonic() >= scanner.deadline:
            raise _BudgetExhausted("wall-clock budget exhausted solving contact targets")
        return operator @ vector

    operator = LinearOperator(augmented.shape, dtype=float,
                              matvec=lambda v: multiply(augmented, v),
                              rmatvec=lambda v: multiply(transpose, v))
    solution = lsq_linear(operator, np.r_[gaps, np.zeros(dofs)], bounds=box,
                          lsmr_tol="auto", max_iter=KINEMATICS_RESTORATION_LINEAR_ITERATIONS)
    if movable is None:
        return solution.x
    step = np.zeros(width)
    step[movable] = solution.x
    return transform @ step if transform is not None else step


def _stable_geometry(model, states, constraints, deadline, previous=None):
    previous = {} if previous is None else previous
    reports = []
    current = {}
    for state in states:
        if time.monotonic() >= deadline:
            return None, tuple(reports), current
        key = state.values.tobytes()
        if key not in current:
            cached = previous.get(key)
            current[key] = constraint_residuals(model, state, constraints) if cached is None else cached
        reports.extend(current[key])
    return not any(report.violated() for report in reports), tuple(reports), current


def _restoration_loss(scanner):
    clearance = scanner.options.clearance_A
    native_loss = sum(max(0., clearance - row[0])**2 for group in scanner.witnesses.values() for row in group.values())
    chord_loss = sum(max(0., clearance - item.margin)**2 for group in scanner.chord_witnesses.values() for item in group)
    return native_loss + chord_loss


def _known_witnesses_can_improve(path, scanner, loss_before):
    """Check a lower bound on trial loss without enumerating any periodic shell."""
    observations = {}
    for group in scanner.witnesses.values():
        for _, index, fraction, pair, _ in group.values():
            observations.setdefault((index, fraction), []).append(pair)
    accumulated = 0.
    for (index, fraction), pairs in observations.items():
        if time.monotonic() >= scanner.deadline:
            return None
        state, _ = _interpolate_slots(
            path.model, *path.states[index:index+2], fraction, path.branch_policy
        )
        context = _build_context(path.model, state)
        first = np.asarray([pair.first for pair in pairs], dtype=np.intp)
        second = np.asarray([pair.second for pair in pairs], dtype=np.intp)
        vectors = context.positions[first] - context.positions[second]
        if context.lattice is not None:
            images = np.asarray([pair.offset for pair in pairs], dtype=int)
            vectors += images @ context.lattice
        distances = np.linalg.norm(vectors, axis=1)
        targets = np.asarray([scanner.policy.threshold(*pair.key) for pair in pairs]) + scanner.options.clearance_A
        deficits = np.maximum(targets - distances, 0.)
        accumulated += float(deficits @ deficits)
        # A full scan can only increase the worst deficit for each pair and
        # interval. Keep a roundoff allowance near an exact tie.
        if accumulated > loss_before + BOUND_TOLERANCE*max(1., loss_before):
            return False
    return True


def _try_restoration_step(path, free, direction, constraints, scanner, loss_before, guard_cache, counts):
    model = path.model
    saved_cache, saved_witnesses = scanner.cache.copy(), scanner.witnesses.copy()
    saved_chords = scanner.chord_witnesses.copy()
    guard_wall_seconds = 0.
    use_witness_bound = (scanner.volume_guard is not None or scanner.probe_stride > 1
                         or scanner.options.witness_skin_A)
    for scale in (1., .5, .25, .125):
        if scanner.limit_reason() is not None:
            break
        states = list(path.states)
        for index, delta in zip(free, direction.reshape(len(free), -1), strict=True):
            if np.any(delta):
                unretracted = apply_tangent(model, states[index], scale*delta)
                clipped, _ = clip_state(unretracted, model.layout)
                states[index] = (scanner.volume_guard.retract(unretracted, clipped)
                                 if scanner.volume_guard is not None else clipped)
        guard_started = time.monotonic()
        good, guards, trial_cache = _stable_geometry(model, states, constraints, scanner.deadline, guard_cache)
        guard_wall_seconds += time.monotonic() - guard_started
        if not good:
            counts["knot_constraints"] += 1
            continue
        trial = replace(path, states=tuple(states))
        if use_witness_bound and scanner.options.displacement_bound is None:
            possible = _known_witnesses_can_improve(trial, scanner, loss_before)
            if possible is None:
                break
            if not possible:
                counts["known_contact_lower_bound"] += 1
                continue
        reports = scanner.scan(trial)
        loss = _restoration_loss(scanner)
        if any(not row.complete for row in reports):
            counts["incomplete_contact_scan"] += 1
        elif any(row.coincidence is not None for row in reports):
            counts["coincident_contact"] += 1
        elif any(row.distance_violation is not None for row in reports):
            counts["interval_distance"] += 1
        elif loss >= loss_before:
            counts["contact_loss"] += 1
        else:
            return (trial, reports, loss, guards, trial_cache), guard_wall_seconds
        scanner.cache, scanner.witnesses = saved_cache.copy(), saved_witnesses.copy()
        scanner.chord_witnesses = saved_chords.copy()
    return None, guard_wall_seconds


@dataclass
class _RestorationPhase:
    path: "KinematicPath"
    reports: list[_IntervalResult]
    history: list[float]
    initial_witnesses: int
    cycles: int
    guard_reports: tuple
    geometry_stable: bool | None
    stop_reason: str | None
    accepted_models: list[str]
    rejected: dict[str, int]
    linear_seconds: float
    guard_seconds: float


def _restore_phase(current, constraints, free, scanner, cycle_limit, *, stop_when_sampled_clear=False):
    model = current.model
    results = scanner.scan(current)
    history = [_restoration_loss(scanner)]
    witnesses = sum(len(group) for group in scanner.witnesses.values()) + sum(
        len(group) for group in scanner.chord_witnesses.values()
    )
    cycles = 0
    linear_solve_wall_seconds = 0.
    guard_wall_seconds = 0.
    stable, guards, guard_cache = None, (), {}
    stop_reason = None
    methods = (_hinge_step, _target_step)
    accepted_methods = []
    rejected = dict.fromkeys(("knot_constraints", "incomplete_contact_scan", "coincident_contact",
                              "interval_distance", "contact_loss", "known_contact_lower_bound"), 0)
    if all(row.complete and row.coincidence is None for row in results):
        guard_started = time.monotonic()
        stable, guards, guard_cache = _stable_geometry(model, current.states, constraints, scanner.deadline)
        guard_wall_seconds += time.monotonic() - guard_started
    for _ in range(cycle_limit):
        if (history[-1] <= 1e-10 or not all(row.complete for row in results) or not free
                or any(row.coincidence is not None for row in results) or scanner.limit_reason() is not None
                or (stop_when_sampled_clear and not any(row.worst is not None or row.chord_worst is not None
                                                       for row in results))):
            break
        cycles += 1
        solve_started = time.monotonic()
        try:
            system = _linear_contact_system(current, free, scanner)
        except (KinematicError, _BudgetExhausted):
            stop_reason = scanner.limit_reason() or "no_linear_direction"
            break
        finally:
            linear_solve_wall_seconds += time.monotonic() - solve_started
        if system is None:
            stop_reason = scanner.limit_reason() or "no_linear_direction"
            break
        candidate = None
        for method in methods:
            if scanner.limit_reason() is not None:
                break
            solve_started = time.monotonic()
            try:
                direction = method(*system, current, free, scanner)
            except _BudgetExhausted:
                break
            finally:
                linear_solve_wall_seconds += time.monotonic() - solve_started
            if not np.isfinite(direction).all():
                continue
            candidate, guard_cost = _try_restoration_step(
                current, free, direction, constraints, scanner, history[-1], guard_cache, rejected
            )
            guard_wall_seconds += guard_cost
            if candidate is not None:
                current, results, loss, guards, guard_cache = candidate
                stable = True
                history.append(loss)
                accepted_methods.append("hinge" if method is _hinge_step else "target")
                if method is methods[1]:
                    methods = methods[::-1]
                break
        if candidate is None:
            stop_reason = scanner.limit_reason() or "no_feasible_decreasing_step"
            break
    return _RestorationPhase(
        current, results, history, witnesses, cycles, guards, stable, stop_reason,
        accepted_methods, rejected, linear_solve_wall_seconds, guard_wall_seconds,
    )


def _restore_contacts(path, objective, constraints, budget, free, scanner):
    started = time.monotonic()
    model = path.model
    free = _resolve_free_indices(path.n_frames, free)
    scanner.free_frames = frozenset(free)
    current = path
    if scanner.options.volume_ratio_bounds is not None:
        scanner.volume_guard = _VolumeGuard(model, scanner.options.volume_ratio_bounds)
        current = replace(path, states=scanner.volume_guard.initial_states(path, free))
    cycle_limit = min(scanner.options.max_cycles, budget.max_iterations)
    stride = scanner.options.trial_probe_stride
    phases = []
    probe_phases = []
    if stride > 1 and scanner.options.probe_progress and cycle_limit >= 2 and free:
        reserve = scanner.full_scan_upper_bound(current)
        if reserve < scanner.options.max_evaluations:
            scanner.begin_probe_phase(stride, scanner.options.max_evaluations - reserve)
            # The coarse route uses at most two thirds of the outer cycles.
            coarse = _restore_phase(
                current, constraints, free, scanner, max(1, 2*cycle_limit//3),
                stop_when_sampled_clear=True,
            )
            current = coarse.path
            phases.append(coarse)
            probe_phases.append({
                "stride": stride, "cycles": coarse.cycles, "evaluations": scanner.evaluations,
                "loss_A2": coarse.history, "objective_regime": "coarse_probes",
                "reserved_full_scan_evaluations": reserve,
            })
            scanner.begin_probe_phase(1, scanner.options.max_evaluations)

    completed_cycles = sum(phase.cycles for phase in phases)
    full = _restore_phase(current, constraints, free, scanner, cycle_limit - completed_cycles)
    phases.append(full)
    if probe_phases:
        probe_phases.append({
            "stride": 1, "cycles": full.cycles,
            "evaluations": scanner.evaluations - probe_phases[0]["evaluations"],
            "loss_A2": full.history, "objective_regime": "full_probes",
        })
    current, reports = full.path, full.reports
    history = []
    for phase in phases:
        series = phase.history
        if history and series and history[-1] == series[0]:
            series = series[1:]
        history.extend(series)
    cycles = sum(phase.cycles for phase in phases)
    detail = _scan_detail(model, scanner, reports)
    label = detail["status"]
    if label == "coincident_contact":
        state = SolverStatus.MODEL_INADEQUATE
    elif full.geometry_stable is None:
        state = SolverStatus.BUDGET_EXHAUSTED
    elif not full.geometry_stable or any(row.distance_violation is not None for row in reports):
        state = SolverStatus.INFEASIBLE_CONSTRAINTS
    elif label in {"sampled", "certified"}:
        state = SolverStatus.CONVERGED
    else:
        state = SolverStatus.BUDGET_EXHAUSTED
    rejected = {key: sum(phase.rejected[key] for phase in phases) for key in full.rejected}
    detail.update(
        active_contacts=phases[0].initial_witnesses, clearance_target_reached=history[-1] <= 1e-10,
        restoration_loss_A2=history, restoration_cycles=cycles,
        accepted_step_models=[method for phase in phases for method in phase.accepted_models],
        rejected_trials=rejected, linear_solve_wall_seconds=sum(phase.linear_seconds for phase in phases),
        guard_wall_seconds=sum(phase.guard_seconds for phase in phases),
        restoration_wall_seconds=time.monotonic()-started,
    )
    if state is SolverStatus.BUDGET_EXHAUSTED:
        detail["stop_reason"] = (
            full.stop_reason or scanner.limit_reason()
            or ("no_movable_knots" if not free else "iteration_budget"
                if cycles >= budget.max_iterations else "cycle_budget")
        )
    if scanner.volume_guard is not None:
        detail["volume_guard"] = scanner.volume_guard.report(current.states)
    if probe_phases:
        detail["restoration_probe_phases"] = probe_phases
    return OptimizationResult(
        model, current.states, current.lambdas, state, objective, history[0], history[-1],
        iterations=cycles, objective_history=tuple(history), constraint_reports=full.guard_reports,
        contact_report={"interval_contacts": detail}, message=f"Contact feasibility only: {label}",
    )


def _interval_optimize(path, objective, constraints, budget, free, options):
    if not isinstance(options, IntervalContactOptions):
        raise KinematicError("interval_contacts must be IntervalContactOptions")
    objective = objective if objective is not None else TrajectoryObjective()
    budget = budget if budget is not None else SolverBudget()
    started = time.monotonic()
    deadline = np.inf if budget.max_wall_seconds is None else started + budget.max_wall_seconds
    policy = _contact_policy(objective).bind(path.model)
    guards = _SampledDistanceGuards(path.model, constraints) if options.feasibility_only and constraints else None
    scanner = _IntervalScan(policy, options, deadline, guards)
    if options.feasibility_only:
        return _restore_contacts(path, objective, constraints, budget, free, scanner)
    model = path.model
    active = {}
    iterations = rebuilds = 0
    cycles = []
    current = path
    solver = None
    latest_term = None
    frozen = ()

    def independent_interval_value(states):
        energy = 0.0
        for (index, u, pair), weight in frozen:
            if time.monotonic() >= deadline:
                raise _BudgetExhausted("wall-clock budget exhausted verifying contact witnesses")
            state, _ = _interpolate_slots(model, *states[index:index+2], u, path.branch_policy)
            positions = model.forward(state)
            lattice = current_lattice(model, state)
            distance = float(np.linalg.norm(_pair_displacement(pair, positions, lattice)))
            threshold = policy.threshold(*pair.key) + options.clearance_A
            energy += weight * _pair_energy(distance, threshold)
        return energy

    def term(states, free_indices):
        nonlocal latest_term
        key = tuple(state.values.tobytes() for state in states)
        if latest_term is not None and latest_term[0] == key:
            return latest_term[1]
        gradient = np.zeros((len(free_indices), tangent_size(model)))
        indices = {frame: row for row, frame in enumerate(free_indices)}
        energy = 0.
        for (index, u, pair), weight in frozen:
            if time.monotonic() >= deadline:
                raise _BudgetExhausted("wall-clock budget exhausted evaluating contact witnesses")
            first, second = states[index:index+2]
            state, _ = _interpolate_slots(model, first, second, u, path.branch_policy)
            contribution, derivative = contact_energy_gradient(
                model, state, model.forward(state), current_lattice(model, state), policy, [pair],
                variable_cell=model.cell_chart is not None, clearance_A=options.clearance_A,
            )
            energy += weight * contribution
            if not np.any(derivative):
                continue
            left, right = _pullback(model, first, second, u, derivative)
            for frame, value in ((index, left), (index+1, right)):
                if frame in indices:
                    gradient[indices[frame]] += weight * value
        answer = energy, gradient.ravel()
        latest_term = key, answer
        return answer

    reports = scanner.scan(current)
    first_detail = _scan_detail(model, scanner, reports)
    if (first_detail["status"] == "coincident_contact" or not first_detail["coverage_complete"]
            or scanner.limit_reason() is not None or budget.max_iterations <= 0):
        coincident = first_detail["status"] == "coincident_contact"
        status = SolverStatus.MODEL_INADEQUATE if coincident else SolverStatus.BUDGET_EXHAUSTED
        reason = ("coincidence" if coincident else scanner.limit_reason()
                  or next(iter(first_detail["unfinished_intervals"].values()), "iteration_budget"))
        first_detail.update(active_contacts=0, elapsed_wall_seconds=time.monotonic()-started,
                            stop_reason=reason)
        return OptimizationResult(model, path.states, path.lambdas, status, objective, np.nan, np.nan,
                                  contact_report={"interval_contacts": first_detail},
                                  message=f"Interval scan stopped before optimisation: {reason}")
    for cycle in range(options.max_cycles):
        violations = [row[0] for row in reports if row[0] is not None]
        available = budget.max_iterations - iterations
        remaining_time = deadline - time.monotonic()
        if solver is not None and (available <= 0 or remaining_time <= 0 or not all(row.complete for row in reports)
                                   or any(row.coincidence is not None for row in reports)
                                   or scanner.limit_reason() is not None):
            break
        if solver is not None and not violations and solver.converged:
            break
        for _, index, u, pair, _ in violations:
            key = index, u, pair
            active[key] = active[key] * 5 if key in active else options.penalty_weight
        frozen = tuple(active.items())
        latest_term = None
        max_iterations = available if not active else max(1, available // (options.max_cycles - cycle))
        inner_budget = replace(budget, max_iterations=min(available, max_iterations),
                               max_pair_list_rebuilds=max(0, budget.max_pair_list_rebuilds - rebuilds),
                               max_wall_seconds=None if np.isinf(deadline) else max(0., remaining_time))
        solver = optimize_kinematic_states(model, current.states, lambdas=current.lambdas, objective=objective,
                                           constraints=constraints, budget=inner_budget, free_indices=free,
                                           _interval_term=term if frozen else None,
                                           _independent_interval_value=independent_interval_value if frozen else None)
        iterations += solver.iterations
        rebuilds += solver.pair_list_rebuilds
        cycles.append({"cycle": cycle, "iterations": solver.iterations,
                       "pair_list_rebuilds": solver.pair_list_rebuilds, "active_contacts": len(frozen),
                       "penalty_weights": tuple(weight for _, weight in frozen),
                       "initial_value": solver.initial_value if np.isfinite(solver.initial_value) else None,
                       "final_value": solver.final_value if np.isfinite(solver.final_value) else None,
                       "objective_history": solver.objective_history})
        current = replace(current, states=solver.states)
        reports = scanner.scan(current)
        if solver.status in {SolverStatus.INFEASIBLE_CONSTRAINTS, SolverStatus.UNSUPPORTED}:
            break
    detail = _scan_detail(model, scanner, reports)
    detail.update(active_contacts=len(active), elapsed_wall_seconds=time.monotonic()-started, objective_cycles=cycles)
    status = detail["status"]
    outcome = solver.status
    if status == "coincident_contact":
        outcome = SolverStatus.MODEL_INADEQUATE
    elif outcome is SolverStatus.CONVERGED and status not in {"sampled", "certified"}:
        outcome = SolverStatus.BUDGET_EXHAUSTED
    return replace(solver, status=outcome, iterations=iterations, pair_list_rebuilds=rebuilds,
                   contact_report={**solver.contact_report, "interval_contacts": detail},
                   message=f"{solver.message}; interval contact search: {status}")


__all__ = ["IntervalContactOptions"]
