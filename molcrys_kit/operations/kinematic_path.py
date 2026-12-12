"""Continuous kinematic paths: direct interpolation, resampling, optimisation.

A path is ``q: [0, 1] -> Q`` with exact mapped endpoints representable by the
model, or an explicitly labelled approximate result that reports its actual
reconstructed endpoints and residual targets. A list of independently optimised
Cartesian frames is not a continuous path; :class:`KinematicPath` therefore
stores generalized-coordinate states, their parameter values and the
provenance of the branch/embedding choices.

Resampling evaluates the continuous path at new progress values. Because a path
is only piecewise-chart smooth, a *downsampled* schedule that drops a stored
knot returns a curve that is equal to the original only at the new samples;
:func:`resample_kinematic_path` therefore preserves the stored knots by default
(``preserve_knots=True``) and reports how many knots a non-preserving call
dropped.

This module is a workflow adapter: it may import ``kinematics`` and the
structure/IO helpers, and it materialises ASE or crystal frames only through
:mod:`molcrys_kit.operations.kinematic_bridge`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

import numpy as np

from ..kinematics.coordinates import (
    KinematicState,
    coerce_branch_policy,
    interpolate_rotation,
    interpolate_scalar,
    interpolate_states,
    root_rotation,
)
from ..kinematics.errors import KinematicError
from ..kinematics.model import _path_is_approximate
from ..utils.geometry import rotation_log_vector, rotation_matrix_to_quaternion

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ase import Atoms

    from ..kinematics.constraints import KinematicConstraint
    from ..kinematics.contact_policy import ContactPolicy
    from ..kinematics.model import KinematicModel
    from ..kinematics.optimize import (
        OptimizationResult,
        SolverBudget,
        TrajectoryObjective,
    )
    from ..structures.crystal import MolecularCrystal
    from .kinematic_arc import ArcLengthSampling, ArcLengthSchedule
    from .kinematic_interval import IntervalContactOptions
    from .path_sampling import PathSampling

#: Absolute progress tolerance of :meth:`KinematicPath.evaluate`. A progress
#: value inside ``[lambdas[0] - LAMBDA_TOLERANCE, lambdas[-1] + LAMBDA_TOLERANCE]``
#: is clamped onto the stored range (so ``evaluate(lambdas[i])`` hits the stored
#: sample bit-identically); anything further outside is a typed failure.
LAMBDA_TOLERANCE = 1e-12


class _DefaultImageCount:
    def __repr__(self) -> str:
        return "21"


_DEFAULT_IMAGE_COUNT = _DefaultImageCount()


@dataclass(frozen=True)
class _ControlMesh:
    states: tuple[KinematicState, ...]
    progress: tuple[float, ...]


@dataclass(frozen=True)
class KinematicPath:
    """Sampled continuous path in generalized coordinates.

    ``lambdas`` is strictly increasing in ``[0, 1]`` with ``lambdas[0] == 0``
    and ``lambdas[-1] == 1`` unless the path is explicitly partial
    (``provenance["partial"]``). ``source`` records how the path was produced
    (``"direct"``, ``"resampled"``, ``"optimized"``); ``approximate`` marks a
    bounded-approximation endpoint pair whose actual reconstructed endpoints
    and target residuals live in ``actual_endpoints`` / ``endpoint_residuals``.
    """

    model: "KinematicModel"
    states: tuple[KinematicState, ...]
    lambdas: np.ndarray
    source: str = "direct"
    constraints: tuple["KinematicConstraint", ...] = ()
    branch_policy: str = "shortest"
    approximate: bool = False
    actual_endpoints: Mapping[str, np.ndarray] = field(default_factory=dict)
    endpoint_residuals: Mapping[str, float] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    contact_policy: ContactPolicy | None = None
    _curve: _ControlMesh | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        topology = getattr(self.model, "reactive_topology", None)
        if self.contact_policy is None and topology is not None:
            object.__setattr__(self, "contact_policy", topology.contact_policy())
        if self.contact_policy is not None:
            from ..kinematics.contact_policy import ContactPolicy

            if not isinstance(self.contact_policy, ContactPolicy):
                raise KinematicError("path contact_policy must be a ContactPolicy")
            if topology is not None:
                topology.validate_contact_policy(self.contact_policy)
            self.contact_policy.bind(self.model)
        lambdas = np.array(self.lambdas, dtype=float, copy=True)
        if lambdas.ndim != 1:
            raise KinematicError("path lambdas must be one-dimensional")
        if lambdas.size != len(self.states):
            raise KinematicError("path lambdas and states must have equal length")
        if lambdas.size < 2:
            raise KinematicError("a path needs at least two samples")
        if not np.all(np.diff(lambdas) > 0.0):
            raise KinematicError("path lambdas must be strictly increasing")
        lambdas.setflags(write=False)
        object.__setattr__(self, "lambdas", lambdas)
        object.__setattr__(self, "states", tuple(self.states))
        approximate = _path_is_approximate(self.model, self.approximate)
        object.__setattr__(self, "approximate", approximate)
        if _path_is_approximate(self.model):
            from ..kinematics._path_metadata import approximate_endpoints

            actual, residuals = approximate_endpoints(
                self.model, self.states, lambdas, progress_tolerance=LAMBDA_TOLERANCE
            )
            object.__setattr__(self, "actual_endpoints", actual)
            object.__setattr__(self, "endpoint_residuals", residuals)

    @property
    def n_frames(self) -> int:
        """Number of stored samples."""
        return len(self.states)

    @property
    def start(self) -> KinematicState:
        """First stored state."""
        return self.states[0]

    @property
    def stop(self) -> KinematicState:
        """Last stored state."""
        return self.states[-1]

    def frame(self, index: int) -> KinematicState:
        """Return one stored sample."""
        return self.states[index]

    def positions(self, index: int) -> np.ndarray:
        """Cartesian positions of one stored sample, shaped ``(N, 3)``."""
        return self.model.forward(self.states[index])

    @property
    def control_progress(self) -> tuple[float, ...]:
        """Progress values defining the curve's interpolation segments."""
        return self._control_mesh().progress

    def _control_mesh(self) -> _ControlMesh:
        return self._curve or _ControlMesh(self.states, tuple(map(float, self.lambdas)))

    def evaluate(self, lam: float) -> KinematicState:
        """Evaluate the continuous path at arbitrary progress ``lam``.

        Values are interpolated on their own charts between the two enclosing
        control states. Stored samples are evaluated on the same mesh, and
        no branch change is introduced by resampling. A progress value within
        :data:`LAMBDA_TOLERANCE` of a stored endpoint is clamped onto it;
        values further outside ``[lambdas[0], lambdas[-1]]`` raise
        :class:`~molcrys_kit.kinematics.errors.KinematicError`.
        """
        progress = _scalar_progress(lam)
        index = int(np.searchsorted(self.lambdas, progress))
        if index < self.n_frames and progress == self.lambdas[index]:
            return self.states[index]
        mesh = self._control_mesh()
        return _evaluate_continuous(
            self.model,
            mesh.states,
            mesh.progress,
            self.branch_policy,
            progress,
        )

    def positions_at(self, lam: float) -> np.ndarray:
        """Cartesian positions at arbitrary progress ``lam``."""
        return self.model.forward(self.evaluate(lam))

    def positions_derivative_at(self, lam: float) -> np.ndarray:
        """Cartesian progress derivative, using the right segment at an interior knot."""
        from ..kinematics.forward import jvp, tangent_slices, tangent_size

        state = self.evaluate(lam)
        mesh = self._control_mesh()
        knots = mesh.progress
        progress = np.clip(_scalar_progress(lam), knots[0], knots[-1])
        index = min(np.searchsorted(knots, progress, side="right") - 1, len(knots) - 2)
        span = knots[index + 1] - knots[index]
        u = float((progress - knots[index]) / span)
        start, stop = mesh.states[index:index + 2]
        change = stop.values - start.values
        model = self.model
        tangent = np.zeros(tangent_size(model))
        for name, target in tangent_slices(model).items():
            block = model.layout.slice_for(name)
            if name.startswith("root:"):
                body = name.split(":", 1)[1]
                relative = root_rotation(stop, model.layout, body) @ root_rotation(start, model.layout, body).T
                phi = rotation_log_vector(relative)
                theta = np.linalg.norm(phi) / 2
                dot = np.cos(theta)
                scale = (np.sinc(theta/np.pi) / (1 - 2*u*(1-u)*(1-dot))) if dot > 0.9995 else 1.
                tangent[target] = np.r_[scale * phi, change[block][4:]]
            else:
                blend_rate = 6*u*(1-u) if name in _smooth_mode_keys(model) else 1.
                tangent[target] = change[block] * blend_rate
        return jvp(model, state, tangent / span)

    def resampled(
        self,
        n_images: int,
        *,
        schedule: Sequence[float] | None = None,
        preserve_knots: bool = True,
    ) -> "KinematicPath":
        """Return a reproducible resampling of this path.

        ``preserve_knots`` (default) keeps every stored sample in the returned
        schedule, so the returned curve is the *same* curve; with
        ``preserve_knots=False`` the returned path is equal to this path only at
        the requested samples. See :func:`resample_kinematic_path`.
        """
        return resample_kinematic_path(
            self,
            n_images=n_images,
            schedule=schedule,
            preserve_knots=preserve_knots,
        )

    def arc_length_schedule(self, sampling: ArcLengthSampling) -> ArcLengthSchedule:
        """Integrate this curve and return its progress at equal arc intervals."""
        from .kinematic_arc import _arc_schedule

        return _arc_schedule(self, sampling)

    def to_ase_images(
        self,
        *,
        template: "Atoms | None" = None,
        nodes: str = "output",
        sampling: PathSampling | ArcLengthSchedule | None = None,
        require_waypoints: bool = False,
        contact_policy_storage: Literal["frame", "trajectory"] | None = None,
        strict: bool = False,
    ) -> list["Atoms"]:
        """Optional ASE adapter; see :mod:`molcrys_kit.operations.kinematic_bridge`."""
        from .kinematic_bridge import path_to_ase_images

        return path_to_ase_images(
            self, template=template, nodes=nodes, sampling=sampling,
            require_waypoints=require_waypoints, contact_policy_storage=contact_policy_storage,
            strict=strict,
        )

    def to_crystal_frames(
        self,
        *,
        template: "MolecularCrystal | None" = None,
        nodes: str = "output",
        sampling: PathSampling | ArcLengthSchedule | None = None,
        require_waypoints: bool = False,
        strict: bool = False,
    ) -> list["MolecularCrystal"]:
        """Optional crystal adapter; preserves ids, order, cell and pbc."""
        from .kinematic_bridge import crystal_frames_from_path

        return crystal_frames_from_path(
            self, template=template, nodes=nodes, sampling=sampling,
            require_waypoints=require_waypoints, strict=strict,
        )

    def describe(self) -> str:
        """Multi-line summary of the path and its provenance."""
        return (
            f"KinematicPath(source={self.source}, frames={self.n_frames}, "
            f"lambda=[{self.lambdas[0]:.3f}, {self.lambdas[-1]:.3f}], "
            f"approximate={self.approximate}, "
            f"coordinates={self.model.layout.size}, "
            f"constraints={[getattr(c, 'name', '?') for c in self.constraints]})"
        )


def _scalar_progress(lam: Any) -> float:
    """Return one finite scalar progress value."""
    raw = np.asarray(lam, dtype=float)
    if raw.ndim != 0:
        raise KinematicError(f"path progress must be a scalar, got shape {raw.shape}")
    value = float(raw)
    if not np.isfinite(value):
        raise KinematicError("path progress must be finite")
    return value


def _interpolate_slots(
    model: "KinematicModel",
    start: KinematicState,
    stop: KinematicState,
    fraction: float,
    branch_policy: str,
) -> tuple[KinematicState, str]:
    """Interpolate two states on the charts of the coordinate layer.

    :func:`~molcrys_kit.kinematics.coordinates.interpolate_states` is the
    authoritative per-chart interpolation and is used whenever the states are
    accepted by it. Size-one joint slots are rejected by it on NumPy versions
    that no longer convert a length-1 array to a scalar (a kinematic layer fix
    is out of scope here), so in that case every slot is interpolated with the
    same coordinate-layer primitives in the same order and the route is
    reported as ``"chart-primitives"``. Rotations, lifted torsions, unwrapped
    fractional translations, modes and cell strain are interpolated
    identically either way.
    """
    try:
        state = interpolate_states(
            model.layout,
            start,
            stop,
            fraction,
            branch_policy=branch_policy,
        )
    except TypeError:
        if not model.layout.joints:
            raise
        state = _interpolate_slots_fallback(model, start, stop, fraction, branch_policy)
        source = "chart-primitives"
    else:
        source = "interpolate_states"
    keys = _smooth_mode_keys(model)
    if keys:
        values = state.as_array()
        blend = fraction**2 * (3 - 2*fraction)
        for key in keys:
            block = model.layout.slice_for(key)
            values[block] = (1-blend)*start.values[block] + blend*stop.values[block]
        state = KinematicState(values)
    return state, source


def _smooth_mode_keys(model):
    return {f"mode:{mode.mode_id}" for mode in getattr(model, "modes", ()) if mode.interpolation == "smoothstep"}


def _interpolate_slots_fallback(
    model: "KinematicModel",
    start: KinematicState,
    stop: KinematicState,
    fraction: float,
    branch_policy: str,
) -> KinematicState:
    """Per-chart interpolation used while the layer helper rejects joint slots.

    The slot order, the charts and the primitives are the ones
    ``coordinates.interpolate_states`` documents; the helper refuses size-one
    joint blocks on NumPy releases that no longer convert a length-1 array to a
    scalar, because it passes the sliced block to ``interpolate_scalar``.
    """
    layout = model.layout
    result = start.as_array()
    for slot in layout.roots:
        block = layout.slice_for(f"root:{slot.body_id}")
        rotation = interpolate_rotation(
            root_rotation(start, layout, slot.body_id),
            root_rotation(stop, layout, slot.body_id),
            fraction,
            policy=branch_policy,
        )
        result[block.start : block.start + 4] = rotation_matrix_to_quaternion(rotation)
        result[block.start + 4 : block.start + 7] = start.values[
            block.start + 4 : block.start + 7
        ] + fraction * (
            stop.values[block.start + 4 : block.start + 7]
            - start.values[block.start + 4 : block.start + 7]
        )
    for slot in layout.joints:
        block = layout.slice_for(f"joint:{slot.joint_id}")
        for offset in range(block.start, block.stop):
            result[offset] = interpolate_scalar(
                float(start.values[offset]),
                float(stop.values[offset]),
                fraction,
                period=slot.period,
            )
    for slot in layout.local_modes:
        block = layout.slice_for(f"mode:{slot.mode_id}")
        result[block] = start.values[block] + fraction * (
            stop.values[block] - start.values[block]
        )
    if layout.cell is not None:
        block = layout.slice_for("cell")
        result[block] = start.values[block] + fraction * (
            stop.values[block] - start.values[block]
        )
    return KinematicState(result)


def _evaluate_continuous(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    lambdas: Sequence[float] | np.ndarray,
    branch_policy: str,
    lam: Any,
) -> KinematicState:
    """Evaluate an already-sampled path on its own charts.

    Shared by :meth:`KinematicPath.evaluate` and by resampling, so a resampled
    path is always produced by evaluating the continuous path and never by
    re-interpolating fitted frames. ``lambdas`` must be strictly increasing.
    """
    values = np.asarray(lambdas, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise KinematicError("path lambdas must be a non-empty 1D array")
    stored = tuple(states)
    if len(stored) != values.size:
        raise KinematicError(f"path has {len(stored)} states for {values.size} lambdas")
    progress = _scalar_progress(lam)
    lower = float(values[0])
    upper = float(values[-1])
    if progress < lower - LAMBDA_TOLERANCE or progress > upper + LAMBDA_TOLERANCE:
        raise KinematicError(
            f"progress {progress!r} is outside the stored path range "
            f"[{lower!r}, {upper!r}] (tolerance {LAMBDA_TOLERANCE:g})"
        )
    progress = min(max(progress, lower), upper)
    position = int(np.searchsorted(values, progress, side="left"))
    if position < values.size and float(values[position]) == progress:
        return stored[position]
    upper_index = int(np.searchsorted(values, progress, side="right"))
    lower_index = upper_index - 1
    span = float(values[upper_index]) - float(values[lower_index])
    fraction = (progress - float(values[lower_index])) / span
    return _interpolate_slots(
        model,
        stored[lower_index],
        stored[upper_index],
        fraction,
        branch_policy,
    )[0]


def _resolve_n_images(n_images: Any) -> int:
    """Validate a frame count and return it as an ``int``."""
    if isinstance(n_images, bool) or not isinstance(n_images, (int, np.integer)):
        raise KinematicError(
            f"n_images must be an integer >= 2 (endpoints included), got {n_images!r}"
        )
    count = int(n_images)
    if count < 2:
        raise KinematicError(
            f"n_images must be at least 2 (endpoints included), got {count}"
        )
    return count


def _resolve_schedule(
    n_images: Any,
    schedule: Sequence[float] | None,
) -> tuple[np.ndarray, str]:
    """Validate ``n_images`` or an explicit ``schedule``.

    Returns the progress array (always starting at exactly ``0.0`` and ending
    at exactly ``1.0``) and the schedule class for provenance.
    """
    if schedule is None:
        count = 21 if n_images is _DEFAULT_IMAGE_COUNT else _resolve_n_images(n_images)
        return np.linspace(0.0, 1.0, count), "uniform"
    values = np.asarray(schedule, dtype=float)
    if values.ndim != 1:
        raise KinematicError("schedule must be one-dimensional")
    if values.size < 2:
        raise KinematicError("schedule needs at least two values")
    if (
        n_images is not _DEFAULT_IMAGE_COUNT
        and _resolve_n_images(n_images) != values.size
    ):
        raise KinematicError("n_images must match the explicit schedule count")
    if not np.isfinite(values).all():
        raise KinematicError("schedule values must be finite")
    if not np.all(np.diff(values) > 0.0):
        raise KinematicError("schedule must be strictly increasing")
    if values[0] < -LAMBDA_TOLERANCE or values[-1] > 1.0 + LAMBDA_TOLERANCE:
        raise KinematicError("schedule values must lie inside [0, 1]")
    if (
        abs(float(values[0])) > LAMBDA_TOLERANCE
        or abs(float(values[-1]) - 1.0) > LAMBDA_TOLERANCE
    ):
        raise KinematicError("schedule must start at 0 and end at 1")
    resolved = np.array(values, dtype=float, copy=True)
    resolved[0] = 0.0
    resolved[-1] = 1.0
    return resolved, "explicit"


def _checked_state(state: Any, model: "KinematicModel", label: str) -> KinematicState:
    """Return ``state`` after validating it against the model layout."""
    array = getattr(state, "values", None)
    if array is None:
        array = np.asarray(state, dtype=float)
    array = np.asarray(array, dtype=float)
    expected = model.layout.size
    if array.shape != (expected,):
        raise KinematicError(
            f"{label} state has {array.shape} coordinates; the model layout "
            f"expects ({expected},)"
        )
    return state if isinstance(state, KinematicState) else KinematicState(array)


def interpolate_kinematic(
    model: "KinematicModel",
    start: KinematicState,
    stop: KinematicState,
    *,
    n_images: int = _DEFAULT_IMAGE_COUNT,
    constraints: Sequence["KinematicConstraint"] = (),
    branch_policy: str | None = None,
    schedule: Sequence[float] | None = None,
    source: str = "direct",
    provenance: Mapping[str, Any] | None = None,
    contact_policy: Any = None,
) -> KinematicPath:
    """Direct manifold interpolation between two states of one model.

    ``n_images`` counts the sampled frames including the endpoints
    (``n_images >= 2``). ``schedule`` optionally supplies the progress values
    explicitly (strictly increasing, within ``[0, 1]``, first ``0`` and last
    ``1``). Endpoints are stored exactly as supplied: the planner never
    re-fits or snaps them. Interior samples interpolate each slot on its own
    chart with ``SO(3)`` interpolation for root rotations, lifted torsions and
    unwrapped fractional translations. Local modes may declare smoothstep
    interpolation. Endpoints are the only control knots at every sample count.
    """
    if getattr(model, "layout", None) is None:
        raise KinematicError("interpolate_kinematic requires a kinematic model")
    from ..kinematics._feasibility import merge_model_constraints

    constraints = merge_model_constraints(model, constraints)
    resolved_start = _checked_state(start, model, "start")
    resolved_stop = _checked_state(stop, model, "stop")
    policy = coerce_branch_policy(branch_policy)
    values, schedule_class = _resolve_schedule(n_images, schedule)
    routes: set[str] = set()
    samples = []
    for fraction in values[1:-1]:
        sample, route = _interpolate_slots(
            model,
            resolved_start,
            resolved_stop,
            float(fraction),
            policy.value,
        )
        routes.add(route)
        samples.append(sample)
    states = (resolved_start, *samples, resolved_stop)
    recorded: dict[str, Any] = dict(provenance or {})
    recorded.update(
        {
            "model_policy": getattr(
                model.endpoint_policy, "value", str(model.endpoint_policy)
            ),
            "coordinates": model.layout.size,
            "branch_policy": policy.value,
            "source": source,
            "interpolation": "per-chart",
            "interpolation_helper": (
                "coordinates.interpolate_states"
                if not routes
                else "|".join(sorted(routes))
            ),
            "n_images": int(values.size),
            "schedule": schedule_class,
            "constraints": [getattr(item, "name", "?") for item in tuple(constraints)],
        }
    )
    return KinematicPath(
        model=model,
        states=states,
        lambdas=values,
        source=source,
        constraints=tuple(constraints),
        branch_policy=policy.value,
        provenance=recorded,
        contact_policy=contact_policy,
        _curve=_ControlMesh((resolved_start, resolved_stop), (0.0, 1.0)),
    )


def resample_kinematic_path(
    path: KinematicPath,
    *,
    n_images: int | None = None,
    schedule: Sequence[float] | None = None,
    preserve_knots: bool = True,
) -> KinematicPath:
    """Resample a path at a uniform or explicitly supplied progress schedule.

    Samples come from evaluating the continuous path (:meth:`KinematicPath.evaluate`)
    at the new progress values, so resampling is reproducible, identical for
    identical arguments and can never introduce a branch change. The model,
    constraints, branch policy, approximation label, actual endpoints,
    endpoint residuals and provenance are preserved; ``source`` becomes
    ``"resampled"`` and the previous frame count is recorded.

    ``preserve_knots`` controls whether the *curve* or only the *sampling* is
    preserved. When it is ``True`` (default) the returned schedule is the sorted
    union of the requested schedule and every stored lambda, so the returned path
    reproduces the original curve exactly - ``evaluate`` at every stored lambda
    returns the original state - and the returned frame count can therefore
    exceed ``n_images``. When it is ``False`` the requested schedule is used
    as-is and the number of stored knots it omitted is recorded as
    ``provenance["knots_dropped"]``: the returned path then equals the original
    curve **only at the new samples**, because a path piece that lived between
    two consecutive stored knots is no longer sampled - the returned curve is a
    resampling of the original at those samples, not the original curve.
    Upsampling is unaffected by the flag. ``provenance["n_images"]`` is the
    resulting frame count and ``provenance["requested_frame_count"]`` the
    requested one.
    """
    from ..kinematics.continuation import ContinuationPath, resample_continuation

    if isinstance(path, ContinuationPath):
        return resample_continuation(
            path, n_images=n_images, progress=schedule, preserve_knots=preserve_knots
        )
    if (getattr(getattr(path, "model", None), "provenance", {}) or {}).get(
        "ring_bond_policy"
    ) == "scheduled":
        raise KinematicError(
            "cannot resample a scheduled ring without its per-bond schedule"
        )
    model = getattr(path, "model", None)
    states = getattr(path, "states", None)
    lambdas = getattr(path, "lambdas", None)
    if model is None or states is None or lambdas is None:
        raise KinematicError(
            "resample_kinematic_path expects a path with model, states and lambdas"
        )
    if getattr(model, "layout", None) is None:
        raise KinematicError("resample_kinematic_path requires a kinematic model")
    stored = tuple(states)
    values = np.asarray(lambdas, dtype=float)
    if values.ndim != 1 or values.size != len(stored):
        raise KinematicError(f"path has {len(stored)} states for {values.size} lambdas")
    if values.size < 2 or not np.isfinite(values).all():
        raise KinematicError("path lambdas must be finite with at least two samples")
    if not np.all(np.diff(values) > 0.0):
        raise KinematicError("path lambdas must be strictly increasing")
    policy = coerce_branch_policy(getattr(path, "branch_policy", None))
    schedule_values, schedule_class = _resolve_schedule(
        _DEFAULT_IMAGE_COUNT if n_images is None else n_images, schedule
    )
    requested = np.array(schedule_values, dtype=float, copy=True)
    if preserve_knots:
        # The sorted union of the requested schedule and the stored knots: the
        # curve is reproduced exactly (and the frame count can exceed n_images).
        schedule_values = np.unique(np.concatenate((values, requested)))
        dropped = 0
    else:
        # A sample that is not a stored knot is a sample of a piecewise-chart
        # path: the returned curve is only equal at the new samples.
        dropped = int(np.count_nonzero(~np.isin(values, requested, assume_unique=True)))
    if isinstance(path, KinematicPath):
        mesh = path._control_mesh()
    else:
        mesh = _ControlMesh(stored, tuple(map(float, values)))
    resampled = tuple(_evaluate_continuous(model, mesh.states, mesh.progress, policy.value, float(progress))
                      for progress in schedule_values)
    recorded: dict[str, Any] = dict(getattr(path, "provenance", None) or {})
    recorded.update(
        {
            "model_policy": getattr(
                model.endpoint_policy, "value", str(model.endpoint_policy)
            ),
            "coordinates": model.layout.size,
            "branch_policy": policy.value,
            "source": "resampled",
            "resampled_from": getattr(path, "source", "unknown"),
            "original_frame_count": len(stored),
            "requested_frame_count": int(requested.size),
            "n_images": int(schedule_values.size),
            "schedule": schedule_class,
            "preserve_knots": bool(preserve_knots),
            "knots_dropped": dropped,
        }
    )
    return KinematicPath(
        model=model,
        states=resampled,
        lambdas=schedule_values,
        source="resampled",
        constraints=tuple(getattr(path, "constraints", ()) or ()),
        branch_policy=policy.value,
        approximate=bool(getattr(path, "approximate", False)),
        actual_endpoints=dict(getattr(path, "actual_endpoints", None) or {}),
        endpoint_residuals=dict(getattr(path, "endpoint_residuals", None) or {}),
        provenance=recorded,
        contact_policy=getattr(path, "contact_policy", None),
        _curve=mesh if preserve_knots else None,
    )


@dataclass(frozen=True)
class KinematicOptimizationResult:
    """Optional M4 solve wrapped with its resulting kinematic path."""

    path: KinematicPath
    solver: "OptimizationResult"

    @property
    def status(self):
        """Solver status of the underlying solve."""
        return self.solver.status

    @property
    def converged(self) -> bool:
        """True only for a converged, independently re-validated solve."""
        return self.solver.converged

    @property
    def iterations(self) -> int:
        """Inner solver iterations."""
        return self.solver.iterations

    @property
    def objective_history(self) -> tuple[float, ...]:
        """Objective value per iteration."""
        return self.solver.objective_history

    @property
    def pair_list_rebuilds(self) -> int:
        """Number of frozen pair-list rebuild/restart events."""
        return self.solver.pair_list_rebuilds

    @property
    def message(self) -> str:
        """Human-readable solver message."""
        return self.solver.message

    def describe(self) -> str:
        """One-line summary of the solve and the resulting path."""
        return f"KinematicOptimizationResult({self.solver.summary()}) -> {self.path.describe()}"


def optimize_kinematic_path(
    path: KinematicPath,
    *,
    objective: "TrajectoryObjective | None" = None,
    constraints: Sequence["KinematicConstraint"] = (),
    budget: "SolverBudget | None" = None,
    free_frames: Sequence[int] | None = None,
    interval_contacts: IntervalContactOptions | None = None,
) -> KinematicOptimizationResult:
    """Optional trajectory optimisation of a fixed-topology path (milestone M4).

    Frozen endpoints, declared constraints and an explicit budget; the solver
    reports convergence, budget exhaustion, model inadequacy and unsupported
    input distinctly. The returned path is re-validated by the caller through
    :func:`~molcrys_kit.analysis.path_diagnostics.validate_kinematic_path`.
    Stored samples become control knots for the solve. If ``interval_contacts``
    is supplied, the active set checks the resulting continuous curve at its
    declared progress resolution and reports any uncovered intervals.
    """
    from ..kinematics.optimize import (
        TrajectoryObjective,
        _contact_policy,
        optimize_kinematic_states,
    )
    from ..kinematics.continuation import ContinuationPath

    if (
        isinstance(path, ContinuationPath)
        or (getattr(path.model, "provenance", {}) or {}).get("ring_bond_policy")
        == "scheduled"
    ):
        raise KinematicError(
            "trajectory optimization of a scheduled continuation is unsupported: "
            "the optimizer cannot enforce its per-sample target schedule"
        )

    from ..kinematics._feasibility import merge_model_constraints

    merged_constraints = merge_model_constraints(
        path.model, path.constraints, constraints
    )
    if objective is None and getattr(path, "contact_policy", None) is not None:
        objective = TrajectoryObjective(contact_policy=path.contact_policy)
    topology = getattr(path.model, "reactive_topology", None)
    if objective is not None and topology is not None:
        topology.validate_contact_policy(_contact_policy(objective))
    if interval_contacts is None:
        solver = optimize_kinematic_states(
            path.model, path.states, lambdas=path.lambdas, objective=objective,
            constraints=merged_constraints, budget=budget, free_indices=free_frames,
        )
    else:
        from .kinematic_interval import _interval_optimize

        solver = _interval_optimize(replace(path, _curve=None), objective, merged_constraints, budget, free_frames, interval_contacts)
    optimised = KinematicPath(
        model=path.model,
        states=tuple(solver.states),
        lambdas=solver.lambdas,
        source="optimized",
        constraints=merged_constraints,
        branch_policy=path.branch_policy,
        approximate=path.approximate,
        actual_endpoints=path.actual_endpoints,
        endpoint_residuals=path.endpoint_residuals,
        provenance=dict(path.provenance),
        contact_policy=_contact_policy(solver.objective),
    )
    return KinematicOptimizationResult(path=optimised, solver=solver)


def path_from_states(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    *,
    lambdas: Sequence[float] | None = None,
    source: str = "direct",
    **kwargs: Any,
) -> KinematicPath:
    """Build a path from explicit states (used by adapters and tests)."""
    state_tuple = tuple(states)
    if lambdas is None:
        values = (
            np.linspace(0.0, 1.0, len(state_tuple))
            if len(state_tuple) > 1
            else np.array([0.0])
        )
    else:
        values = np.asarray(lambdas, dtype=float)
    return KinematicPath(
        model=model,
        states=state_tuple,
        lambdas=values,
        source=source,
        **kwargs,
    )


__all__ = [
    "KinematicOptimizationResult",
    "KinematicPath",
    "LAMBDA_TOLERANCE",
    "interpolate_kinematic",
    "optimize_kinematic_path",
    "path_from_states",
    "resample_kinematic_path",
]
