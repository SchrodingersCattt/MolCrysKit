"""Composable cell-deformation constraints with explicit acceptance scopes.

Every constraint here is a bound on a function of the cell strain of
:class:`~molcrys_kit.kinematics.coordinates.CellChart`, the six Cartesian
logarithmic strain coordinates ``s`` with ``L(s) = L_ref @ expm(S(s))``. The
family shares one interface:

* **check** - given a cell state, is the constraint met and by how much
  (:meth:`CellConstraintSet.check`, :class:`CellStateReport`);
* **project** - pull a state back into the feasible set and say whether a
  feasible point was reached (:meth:`CellConstraintSet.project`);
* **optimizer constraint** - a :class:`KinematicConstraint` with analytic
  derivatives for the existing optimizers and the IK solver
  (:class:`CellKinematicConstraint`);
* **diagnostics** - per component value, bounds, margin and violation, all
  serializable (``to_dict``).

Canonical owners (nothing below re-implements them): the chart, its Frobenius
ball and the ball projection stay in ``coordinates`` (:class:`CellChart`,
:func:`clip_state`); the constraint protocol, residual report and the
optimizers stay in ``constraints``/``optimize``; the bound tolerance stays in
``_feasibility``. This module adds only the constraint family, the shared
volume bound that ``IntervalContactOptions.volume_ratio_bounds`` used to hold
privately, and the scoped path acceptance below.

Members
-------
:class:`VolumeRatioBound`
    ``V / V_ref`` within ``[lower, upper]``; ``ln(V / V_ref) = s_0 + s_1 + s_2``.
:class:`TotalLogStrainBound`
    Frobenius norm of the log strain ``||S||_F`` at most ``max_norm``
    (default: the chart's declared ``max_strain``).
:class:`PrincipalStrainBound`
    Every principal log strain (eigenvalue of ``S``) within ``[lower, upper]``.
:class:`ReferenceAxisShear`
    Engineering shear ``2 S'_pq`` in a declared orthonormal axis frame (the
    Cartesian frame of the reference lattice by default) within bounds.
:class:`ReferencePathDeviation`
    ``||S - S_ref(progress)||_F`` at most ``max_norm`` against a
    :class:`ReferenceCellPath`.

Three acceptance scopes, never merged
-------------------------------------
A constraint can hold in three different senses, and a result always names the
one it verified (:class:`AcceptanceScope`):

``CONTROL_NODES``
    Only at the stored control nodes. Nothing follows between them.
``CONTINUOUS_CURVE``
    On the whole curve. Established only analytically or by a *declared*
    sampling (progress gap and tolerance are recorded); a sampled verdict says
    nothing between its samples.
``DERIVED_CHORDS``
    On the straight segments between consecutive nodes **in a chosen chart**
    (:class:`ChordChart`): the chord is linear in log strain, or linear in the
    lattice (fractional-cell space). The two chords differ, and a verdict on one
    implies nothing about the other chart's chords or about the curve.

Analytic evidence rests on concavity: for every constraint the margin
``min(value - lower, upper - value)`` is a concave function of the log strain
``s`` (an affine, norm, or extreme-eigenvalue function of ``S``). A curve that
is linear in ``s`` between breakpoints therefore attains its minimum margin at a
breakpoint, so evaluating the breakpoints decides the whole curve. This is the
case for the native curve of a :class:`~molcrys_kit.operations.KinematicPath`
and for log-strain chords. A lattice chord has no such structure except for the
volume, whose determinant is a cubic in the chord parameter and is bounded
exactly here; every other lattice-chord verdict is sampled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Mapping, NamedTuple, Sequence

import numpy as np

from ..constants.config import (
    KINEMATICS_CELL_AXES_TOL,
    KINEMATICS_CELL_CONSTRAINT_TOL,
    KINEMATICS_CELL_CURVE_NODE_TOL,
    KINEMATICS_CELL_PROJECTION_MAX_ITERATIONS,
    KINEMATICS_CELL_PROJECTION_TOL,
    KINEMATICS_CELL_SAMPLING_MAX_GAP,
    KINEMATICS_CELL_SAMPLING_MAX_POINTS,
)
from ._feasibility import BOUND_TOLERANCE
from .constraints import ConstraintKind
from .coordinates import (
    _SHEAR_COMPONENTS,
    STRAIN_GENERATORS,
    CellChart,
    CellSlot,
    KinematicState,
    build_layout,
    clip_state,
)
from .errors import ConstraintError

_DIMENSIONLESS = "dimensionless"
_AXIS_LETTERS = "xyz"

#: Columns are the isotropic and two traceless orthonormal stretch axes. A
#: stretch step in these coordinates separates the log volume (first column)
#: from the shape directions, which is how the volume-constrained interval
#: restoration keeps shear and shape free.
VOLUME_STRETCH_AXES = np.column_stack(
    (
        np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0),
        np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0),
        np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0),
    )
)


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------


class AcceptanceScope(str, Enum):
    """What a verdict was verified over; the three scopes never imply one another."""

    CONTINUOUS_CURVE = "continuous_curve"
    CONTROL_NODES = "control_nodes"
    DERIVED_CHORDS = "derived_chords"


class ChordChart(str, Enum):
    """Chart in which consecutive nodes are joined by a straight segment."""

    #: Linear in the Cartesian log strain ``s``; the chord of the native
    #: :class:`KinematicPath` cell curve.
    LOG_STRAIN = "log_strain"
    #: Lattice vectors linear in progress at fixed fractional coordinates, the
    #: segment an exporter that interpolates cells draws between node cells.
    LATTICE = "lattice"


class EvidenceKind(str, Enum):
    """How a verdict was established."""

    #: Exhaustive evaluation of a finite scope (the control nodes).
    NODES = "nodes"
    #: A bound that holds on the whole scope.
    ANALYTIC = "analytic"
    #: Evaluation at declared points; nothing is established between them.
    SAMPLED = "sampled"


class VerdictStatus(str, Enum):
    """Outcome of one scoped check."""

    #: Established on the whole scope (nodes exhaustively, or analytically).
    SATISFIED = "satisfied"
    #: No violation at the declared samples; nothing is claimed between them.
    SAMPLED_SATISFIED = "sampled_satisfied"
    #: A witness inside the scope violates the constraint beyond the tolerance.
    VIOLATED = "violated"


class ProjectionStatus(str, Enum):
    """Outcome of one projection."""

    #: The state already satisfied every constraint and was returned as is.
    UNCHANGED = "unchanged"
    #: A feasible point that is the Frobenius-nearest one (one closed-form set).
    EXACT = "exact"
    #: A feasible point from alternating projection whose last sweep changed the
    #: strain by at most the tolerance; it is not certified to be the nearest.
    CONVERGED = "converged"
    #: No feasible point was reached inside the iteration budget; the returned
    #: strain still violates. This is not a proof that the feasible set is empty.
    UNREACHED = "unreached"


_NOT_IMPLIED = {
    AcceptanceScope.CONTROL_NODES: ("continuous_curve", "derived_chords"),
    AcceptanceScope.CONTINUOUS_CURVE: ("derived_chords",),
    AcceptanceScope.DERIVED_CHORDS: (
        "continuous_curve",
        "derived_chords_in_other_charts",
    ),
}


@dataclass(frozen=True)
class SamplingSpec:
    """Declared sampling of a curve or chord: a progress gap and a tolerance.

    ``max_gap`` is the largest progress distance between neighbouring samples
    inside one node interval; ``tolerance`` is the violation (in the component's
    own unit) accepted at a sample. A sampled verdict records both and claims
    nothing between its samples.
    """

    max_gap: float = KINEMATICS_CELL_SAMPLING_MAX_GAP
    tolerance: float = BOUND_TOLERANCE

    def __post_init__(self) -> None:
        message = "sampling max_gap must be finite and positive"
        max_gap = _real_scalar(self.max_gap, message)
        if max_gap <= 0.0:
            raise ConstraintError(message)
        message = "sampling tolerance must be finite and non-negative"
        tolerance = _real_scalar(self.tolerance, message)
        if tolerance < 0.0:
            raise ConstraintError(message)
        object.__setattr__(self, "max_gap", max_gap)
        object.__setattr__(self, "tolerance", tolerance)


class _Component(NamedTuple):
    label: str
    unit: str
    lower: float
    upper: float


# ---------------------------------------------------------------------------
# Small chart helpers (all of them wrap an existing canonical operation)
# ---------------------------------------------------------------------------


def _real_scalar(value: Any, message: str) -> float:
    """A finite real number as ``float``; booleans and non-numbers are refused.

    ``float(True)`` is 1.0, so a boolean would silently become a tolerance or a
    bound of one unit and could report a violated state as satisfied. NumPy
    scalars are converted, which also keeps ``to_dict`` output JSON-serializable.
    """
    if np.ndim(value) != 0 or np.asarray(value).dtype.kind not in "iuf":
        raise ConstraintError(message)
    result = float(value)
    if not np.isfinite(result):
        raise ConstraintError(message)
    return result


def _optional_progress(progress: Any) -> float | None:
    if progress is None:
        return None
    return _real_scalar(progress, "progress must be a finite number")


def _strain_vector(strain: Any) -> np.ndarray:
    values = np.asarray(strain, dtype=float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ConstraintError("a cell strain must be finite with shape (6,)")
    return values


def _strain_from_tensor(tensor: np.ndarray) -> np.ndarray:
    """Chart coordinates of a symmetric strain tensor (inverse of ``strain_tensor``)."""
    strain = np.empty(6, dtype=float)
    strain[:3] = np.diag(tensor)
    for index, (row, column) in enumerate(_SHEAR_COMPONENTS, start=3):
        strain[index] = tensor[row, column] + tensor[column, row]
    return strain


def _ball_clip(
    chart: CellChart, radius: float, center: np.ndarray, strain: np.ndarray
) -> np.ndarray:
    """Radial projection onto ``||S - S_center||_F <= radius`` through ``clip_state``."""
    ball = CellChart(chart.reference_lattice, float(radius))
    clipped, _ = clip_state(
        KinematicState(strain - center), build_layout(cell=CellSlot(ball))
    )
    return clipped.as_array() + center


def _norm_gradient(chart: CellChart, offset: np.ndarray) -> np.ndarray:
    """Gradient of ``||S(offset)||_F`` in chart coordinates (zero at the origin)."""
    norm = chart.strain_norm(offset)
    if norm == 0.0:
        return np.zeros(6, dtype=float)
    return chart.strain_norm_squared_gradient(offset) / (2.0 * norm)


def _linear_strain(
    knots: np.ndarray, values: np.ndarray, progress: float
) -> np.ndarray:
    """Chart-linear interpolation; the expression of ``interpolate_states`` for the cell."""
    position = int(np.searchsorted(knots, progress, side="left"))
    if position < knots.size and float(knots[position]) == progress:
        return np.array(values[position], dtype=float, copy=True)
    upper = int(np.searchsorted(knots, progress, side="right"))
    lower = upper - 1
    fraction = (progress - float(knots[lower])) / (
        float(knots[upper]) - float(knots[lower])
    )
    return values[lower] + fraction * (values[upper] - values[lower])


def _knot_array(progress: Any) -> np.ndarray:
    knots = np.array(progress, dtype=float, copy=True).reshape(-1)
    if knots.size < 2 or not np.isfinite(knots).all() or not np.all(np.diff(knots) > 0):
        raise ConstraintError(
            "progress knots must be at least two finite, strictly increasing values"
        )
    knots.setflags(write=False)
    return knots


def _quadratic_roots(a: float, b: float, c: float) -> tuple[float, ...]:
    """Real roots of ``a x^2 + b x + c``, stable when ``a`` is negligible.

    A determinant along a chord is a cubic whose leading coefficient vanishes for
    symmetric node pairs; the companion-matrix root of the derivative then loses
    digits, so the roots are taken from the stable quadratic formula instead.
    """
    scale = max(abs(a), abs(b), abs(c))
    if scale == 0.0:
        return ()
    if abs(a) <= KINEMATICS_CELL_PROJECTION_TOL * scale:
        return () if b == 0.0 else (-c / b,)
    discriminant = b * b - 4.0 * a * c
    if discriminant < 0.0:
        return ()
    root = math.sqrt(discriminant)
    q = -0.5 * (b + math.copysign(root, b if b != 0.0 else 1.0))
    roots = [q / a]
    if q != 0.0:
        roots.append(c / q)
    return tuple(roots)


def _json_number(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


# ---------------------------------------------------------------------------
# Reference cell path and cell curve
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ReferenceCellPath:
    """Strain of a reference path as a function of progress.

    ``knots`` lists the progress values between which the strain is linear in
    the log-strain chart. It makes a deviation bound against this path
    analytically certifiable on chart-linear curves. A reference built any other
    way has ``knots=None``; checks against it can only be sampled.
    """

    function: Callable[[float], np.ndarray]
    span: tuple[float, float]
    knots: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not callable(self.function):
            raise ConstraintError(
                "a reference cell path needs a callable strain function"
            )
        low, high = (float(self.span[0]), float(self.span[1]))
        if not (np.isfinite(low) and np.isfinite(high) and low < high):
            raise ConstraintError(
                "a reference cell path needs a finite increasing span"
            )
        object.__setattr__(self, "span", (low, high))
        if self.knots is not None:
            object.__setattr__(self, "knots", tuple(float(k) for k in self.knots))

    @classmethod
    def piecewise_linear(
        cls, progress: Sequence[float], strains: Any
    ) -> "ReferenceCellPath":
        """Reference linear in the log-strain chart between the given knots."""
        knots = _knot_array(progress)
        values = np.array(strains, dtype=float, copy=True)
        if values.shape != (knots.size, 6) or not np.isfinite(values).all():
            raise ConstraintError("reference strains must have shape (n_knots, 6)")
        return cls(
            lambda value: _linear_strain(knots, values, float(value)),
            (float(knots[0]), float(knots[-1])),
            tuple(float(k) for k in knots),
        )

    @classmethod
    def lattice_chords(
        cls, chart: CellChart, progress: Sequence[float], lattices: Any
    ) -> "ReferenceCellPath":
        """Reference whose cell is linear in the lattice between the given cells.

        The strain of each interpolated lattice comes from
        :meth:`CellChart.strain_from_lattice`. Such a reference is not linear in
        log strain, so it carries no analytic knots.
        """
        knots = _knot_array(progress)
        cells = np.array(lattices, dtype=float, copy=True)
        if cells.shape != (knots.size, 3, 3) or not np.isfinite(cells).all():
            raise ConstraintError("reference lattices must have shape (n_knots, 3, 3)")

        def function(value: float) -> np.ndarray:
            upper = int(
                np.clip(np.searchsorted(knots, value, side="right"), 1, knots.size - 1)
            )
            lower = upper - 1
            fraction = (value - float(knots[lower])) / (
                float(knots[upper]) - float(knots[lower])
            )
            return chart.strain_from_lattice(
                cells[lower] + fraction * (cells[upper] - cells[lower])
            )

        return cls(function, (float(knots[0]), float(knots[-1])), None)

    @classmethod
    def from_curve(cls, curve: "CellCurve") -> "ReferenceCellPath":
        """Reference equal to the native (chart-linear) curve through ``curve``'s nodes."""
        return cls.piecewise_linear(curve.progress, curve.strains)

    @property
    def breakpoints(self) -> tuple[float, ...] | None:
        return self.knots

    def strain_at(self, progress: float) -> np.ndarray:
        value = float(progress)
        low, high = self.span
        if (
            not np.isfinite(value)
            or value < low - BOUND_TOLERANCE
            or value > high + BOUND_TOLERANCE
        ):
            raise ConstraintError(
                f"progress {value!r} is outside the reference path span [{low!r}, {high!r}]"
            )
        return _strain_vector(self.function(min(max(value, low), high)))


@dataclass(frozen=True, eq=False)
class CellCurve:
    """A cell curve through control nodes, with its chart.

    ``strains`` are the log-strain coordinates at the strictly increasing
    ``progress`` knots. Without ``function`` the curve is the native one of a
    :class:`~molcrys_kit.operations.KinematicPath`: linear in log strain between
    consecutive nodes. A ``function`` declares some other continuous curve
    through the same nodes; it can then only be checked by sampling.
    """

    chart: CellChart
    progress: np.ndarray
    strains: np.ndarray
    function: Callable[[float], np.ndarray] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.chart, CellChart):
            raise ConstraintError("a cell curve needs a CellChart")
        knots = _knot_array(self.progress)
        strains = np.array(self.strains, dtype=float, copy=True)
        if strains.shape != (knots.size, 6) or not np.isfinite(strains).all():
            raise ConstraintError("curve strains must have shape (n_nodes, 6)")
        strains.setflags(write=False)
        object.__setattr__(self, "progress", knots)
        object.__setattr__(self, "strains", strains)
        if self.function is None:
            return
        if not callable(self.function):
            raise ConstraintError("a curve function must be callable")
        # The node and chord verdicts read ``strains``; they speak for this curve
        # only if the function really passes through them.
        for knot, node in zip(knots, strains):
            value = _strain_vector(self.function(float(knot)))
            if np.abs(value - node).max() > KINEMATICS_CELL_CURVE_NODE_TOL:
                raise ConstraintError(
                    "the curve function does not pass through the control node "
                    f"at progress {knot:g}"
                )

    @property
    def is_native(self) -> bool:
        """True for the chart-linear curve through the nodes."""
        return self.function is None

    @classmethod
    def from_path(cls, path: Any) -> "CellCurve":
        """Native curve of a path with a variable cell, at its control knots.

        The control knots are ``path.control_progress``; a resampled path keeps
        the knots of the curve it was sampled from, so the curve is never rebuilt
        from output samples.
        """
        model = getattr(path, "model", None)
        chart = getattr(model, "cell_chart", None)
        if chart is None:
            raise ConstraintError("the path's model has no variable cell")
        knots = np.array([float(value) for value in path.control_progress])
        block = model.layout.slice_for("cell")
        strains = np.array([path.evaluate(value).values[block] for value in knots])
        return cls(chart, knots, strains)

    def strain_at(self, progress: float) -> np.ndarray:
        value = float(progress)
        low, high = float(self.progress[0]), float(self.progress[-1])
        if (
            not np.isfinite(value)
            or value < low - BOUND_TOLERANCE
            or value > high + BOUND_TOLERANCE
        ):
            raise ConstraintError(
                f"progress {value!r} is outside the curve span [{low!r}, {high!r}]"
            )
        value = min(max(value, low), high)
        if self.function is not None:
            return _strain_vector(self.function(value))
        return _linear_strain(self.progress, self.strains, value)


# ---------------------------------------------------------------------------
# Constraint family
# ---------------------------------------------------------------------------


class CellDeformationConstraint:
    """Shared interface of the cell-deformation constraints.

    A constraint is a set of scalar *components* of the log strain, each with a
    lower and an upper bound (``-inf``/``inf`` when open). The component
    functions, their analytic derivatives with respect to the six chart
    coordinates, and the exact Frobenius-metric projection onto the constraint's
    own feasible set are provided by the subclasses. All margins
    ``min(value - lower, upper - value)`` are concave in the strain, which is
    what the analytic evidence of curves and log-strain chords relies on.
    """

    name: str
    #: True when the constraint reads the progress of the state it checks.
    needs_progress: bool = False

    def components(self, chart: CellChart) -> tuple[_Component, ...]:
        raise NotImplementedError

    def values(
        self, chart: CellChart, strain: np.ndarray, progress: float | None = None
    ) -> np.ndarray:
        raise NotImplementedError

    def value_jacobian(
        self, chart: CellChart, strain: np.ndarray, progress: float | None = None
    ) -> np.ndarray:
        """``(n_components, 6)`` derivative of the component values."""
        raise NotImplementedError

    def project(
        self, chart: CellChart, strain: np.ndarray, progress: float | None = None
    ) -> np.ndarray:
        """Frobenius-nearest strain satisfying this constraint alone."""
        raise NotImplementedError

    def breakpoints(self) -> tuple[float, ...] | None:
        """Progress values where the constraint's own data stops being linear.

        ``()`` for a constraint without progress data; ``None`` when its data is
        not piecewise linear in log strain, which rules out analytic curve
        evidence.
        """
        return ()

    def analytic_lattice_chord(
        self,
        chart: CellChart,
        strain0: np.ndarray,
        strain1: np.ndarray,
        progress0: float | None = None,
        progress1: float | None = None,
    ) -> tuple[float, float, str] | None:
        """Exact ``(minimum margin, chord parameter, component)`` on a lattice chord.

        ``None`` when no exact bound exists; the check is then sampled.
        """
        return None

    # -- shared evaluation ------------------------------------------------
    def _progress(self, progress: float | None) -> float | None:
        if self.needs_progress and progress is None:
            raise ConstraintError(
                f"{self.name} compares with a reference path and needs the progress "
                "of the state it checks"
            )
        return progress

    def margins(
        self, chart: CellChart, strain: np.ndarray, progress: float | None = None
    ) -> np.ndarray:
        """Per component slack ``min(value - lower, upper - value)``; negative violates."""
        values = self.values(chart, strain, progress)
        return np.array(
            [
                min(value - part.lower, part.upper - value)
                for value, part in zip(values, self.components(chart))
            ],
            dtype=float,
        )

    def margin(
        self, chart: CellChart, strain: np.ndarray, progress: float | None = None
    ) -> float:
        return float(np.min(self.margins(chart, strain, progress)))

    def describe(self) -> str:
        return f"{self.name}: {type(self).__name__}"


@dataclass(frozen=True, eq=False)
class VolumeRatioBound(CellDeformationConstraint):
    """``V / V_ref`` within ``[lower, upper]``.

    The log volume ratio is the trace of the log strain,
    ``ln(V / V_ref) = s_0 + s_1 + s_2``, so the constraint is affine in the chart
    and leaves every shear and shape direction free. This is the implementation
    behind ``IntervalContactOptions.volume_ratio_bounds``.
    """

    lower: float
    upper: float
    name: str = "volume_ratio"

    def __post_init__(self) -> None:
        message = "volume ratio bounds must be positive, finite and increasing"
        lower = _real_scalar(self.lower, message)
        upper = _real_scalar(self.upper, message)
        if not 0 < lower < upper:
            raise ConstraintError(message)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    @property
    def log_bounds(self) -> np.ndarray:
        return np.log(np.array((self.lower, self.upper), dtype=float))

    @staticmethod
    def trace(strain: np.ndarray) -> float:
        """Log volume ratio of a strain: the sum of the three stretch coordinates."""
        return float(np.sum(np.asarray(strain, dtype=float)[:3]))

    def accepts_trace(self, trace: float, tolerance: float = BOUND_TOLERANCE) -> bool:
        tolerance = _acceptance_tolerance(tolerance)
        low, high = self.log_bounds
        return bool(low - tolerance <= trace <= high + tolerance)

    def retract(
        self, chart: CellChart, original: np.ndarray, clipped: np.ndarray
    ) -> np.ndarray:
        """Retract a strain onto the trace slab while keeping the shape free.

        ``clipped`` is ``original`` after the strain-ball clip. When it already
        satisfies the bound it is returned unchanged. Otherwise the trace is set
        to the nearer bound and the traceless part of ``original`` (shear
        included) is scaled into the ball's cross-section at that trace. The
        result is feasible but, unlike :meth:`project`, not necessarily the
        nearest feasible strain. This is the retraction of the volume-constrained
        interval restoration and keeps its behaviour exactly.
        """
        if self.accepts_trace(self.trace(clipped)):
            return np.array(clipped, dtype=float, copy=True)
        trace = float(np.clip(self.trace(clipped), *self.log_bounds))
        strain = np.array(original, dtype=float, copy=True)
        strain[:3] -= np.mean(strain[:3])
        transverse_limit = np.sqrt(max(0.0, chart.max_strain**2 - trace**2 / 3.0))
        norm = chart.strain_norm(strain)
        if norm > transverse_limit:
            strain *= transverse_limit / norm
        strain[:3] += trace / 3.0
        return strain

    def components(self, chart: CellChart) -> tuple[_Component, ...]:
        low, high = self.log_bounds
        return (
            _Component("log_volume_ratio", _DIMENSIONLESS, float(low), float(high)),
        )

    def values(self, chart, strain, progress=None):
        return np.array([self.trace(_strain_vector(strain))])

    def value_jacobian(self, chart, strain, progress=None):
        return np.array([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])

    def project(self, chart, strain, progress=None):
        values = np.array(_strain_vector(strain), copy=True)
        trace = self.trace(values)
        target = float(np.clip(trace, *self.log_bounds))
        values[:3] += (target - trace) / 3.0
        return values

    def analytic_lattice_chord(
        self, chart, strain0, strain1, progress0=None, progress1=None
    ):
        # det((1-t) A + t B) is a cubic in t: four samples fix it exactly and its
        # extrema are the end points and the roots of the quadratic derivative.
        reference = chart.reference_lattice
        cells = [
            np.linalg.solve(reference, chart.lattice(strain))
            for strain in (_strain_vector(strain0), _strain_vector(strain1))
        ]
        samples = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
        determinants = [
            np.linalg.det((1 - t) * cells[0] + t * cells[1]) for t in samples
        ]
        poly = np.polynomial.polynomial
        coefficients = poly.polyfit(samples, determinants, 3)
        candidates = [0.0, 1.0] + [
            root
            for root in _quadratic_roots(
                3.0 * coefficients[3], 2.0 * coefficients[2], coefficients[1]
            )
            if 0.0 < root < 1.0
        ]
        ratios = [float(poly.polyval(t, coefficients)) for t in candidates]
        low_log, high_log = self.log_bounds
        floor = float(np.finfo(float).tiny)
        best = None
        for t, ratio in zip(candidates, ratios):
            log_ratio = math.log(max(ratio, floor))
            margin = min(log_ratio - low_log, high_log - log_ratio)
            if best is None or margin < best[0]:
                best = (margin, t)
        return best[0], best[1], "log_volume_ratio"

    def describe(self) -> str:
        return f"{self.name}: volume ratio in [{self.lower:g}, {self.upper:g}]"


@dataclass(frozen=True, eq=False)
class TotalLogStrainBound(CellDeformationConstraint):
    """Total log strain ``||S||_F`` at most ``max_norm``.

    ``max_norm=None`` means the chart's declared ``max_strain``, so the bound
    that ``clip_state`` and the optimizers already enforce is reported through the
    same diagnostics. The projection is the radial scaling of ``clip_state``.
    """

    max_norm: float | None = None
    name: str = "total_log_strain"

    def __post_init__(self) -> None:
        if self.max_norm is None:
            return
        message = "max_norm must be finite and non-negative"
        max_norm = _real_scalar(self.max_norm, message)
        if max_norm < 0.0:
            raise ConstraintError(message)
        object.__setattr__(self, "max_norm", max_norm)

    def radius(self, chart: CellChart) -> float:
        return float(chart.max_strain if self.max_norm is None else self.max_norm)

    def components(self, chart):
        return (
            _Component("log_strain_norm", _DIMENSIONLESS, -np.inf, self.radius(chart)),
        )

    def values(self, chart, strain, progress=None):
        return np.array([chart.strain_norm(_strain_vector(strain))])

    def value_jacobian(self, chart, strain, progress=None):
        return _norm_gradient(chart, _strain_vector(strain))[None, :]

    def project(self, chart, strain, progress=None):
        return _ball_clip(
            chart, self.radius(chart), np.zeros(6), _strain_vector(strain)
        )

    def describe(self) -> str:
        what = "the chart bound" if self.max_norm is None else f"{self.max_norm:g}"
        return f"{self.name}: ||log strain||_F <= {what}"


@dataclass(frozen=True, eq=False)
class PrincipalStrainBound(CellDeformationConstraint):
    """Every principal log strain within ``[lower, upper]``.

    The principal strains are the eigenvalues of ``S``. Bounding all of them is
    ``lower I <= S <= upper I`` and needs only the smallest eigenvalue against
    ``lower`` and the largest against ``upper``. The derivative of an eigenvalue
    is ``v^T E_a v``; it is not unique where the extreme eigenvalue is repeated,
    and any orthonormal eigenbasis is then used. The projection clips the
    eigenvalues and is the exact Frobenius-nearest point.
    """

    lower: float | None = None
    upper: float | None = None
    name: str = "principal_strain"

    def __post_init__(self) -> None:
        message = "a principal strain bound needs a finite lower or upper value"
        if self.lower is None and self.upper is None:
            raise ConstraintError(message)
        for side in ("lower", "upper"):
            value = getattr(self, side)
            if value is not None:
                object.__setattr__(self, side, _real_scalar(value, message))
        if (
            self.lower is not None
            and self.upper is not None
            and not self.lower < self.upper
        ):
            raise ConstraintError("principal strain bounds must be increasing")

    def components(self, chart):
        parts = []
        if self.lower is not None:
            parts.append(
                _Component(
                    "principal_strain_min", _DIMENSIONLESS, float(self.lower), np.inf
                )
            )
        if self.upper is not None:
            parts.append(
                _Component(
                    "principal_strain_max", _DIMENSIONLESS, -np.inf, float(self.upper)
                )
            )
        return tuple(parts)

    def _extreme_indices(self) -> tuple[int, ...]:
        return tuple(
            index
            for index, bound in ((0, self.lower), (-1, self.upper))
            if bound is not None
        )

    def values(self, chart, strain, progress=None):
        eigenvalues = np.linalg.eigvalsh(chart.strain_tensor(_strain_vector(strain)))
        return np.array([eigenvalues[index] for index in self._extreme_indices()])

    def value_jacobian(self, chart, strain, progress=None):
        _, vectors = np.linalg.eigh(chart.strain_tensor(_strain_vector(strain)))
        return np.array(
            [
                np.einsum(
                    "i,aij,j->a",
                    vectors[:, index],
                    STRAIN_GENERATORS,
                    vectors[:, index],
                )
                for index in self._extreme_indices()
            ]
        )

    def project(self, chart, strain, progress=None):
        eigenvalues, vectors = np.linalg.eigh(
            chart.strain_tensor(_strain_vector(strain))
        )
        low = -np.inf if self.lower is None else self.lower
        high = np.inf if self.upper is None else self.upper
        clipped = (vectors * np.clip(eigenvalues, low, high)) @ vectors.T
        return _strain_from_tensor(0.5 * (clipped + clipped.T))

    def describe(self) -> str:
        return f"{self.name}: principal log strains in [{self.lower}, {self.upper}]"


@dataclass(frozen=True, eq=False)
class ReferenceAxisShear(CellDeformationConstraint):
    """Engineering shear ``2 S'_pq`` within bounds, in a declared axis frame.

    ``S' = Q S Q^T`` with ``Q = axes``: orthonormal rows that are the unit axis
    vectors in the Cartesian frame of the reference lattice (default identity,
    i.e. the chart's own coordinates ``s_3 .. s_5``). ``bounds`` is a symmetric
    magnitude or a ``(lower, upper)`` pair. ``pairs`` selects the axis pairs
    ``(p, q)`` with ``p < q``. Shear coordinates are orthogonal in the Frobenius
    metric, so the projection is an exact clip.
    """

    bounds: Any
    pairs: tuple[tuple[int, int], ...] = _SHEAR_COMPONENTS
    axes: Any = None
    name: str = "reference_axis_shear"

    def __post_init__(self) -> None:
        message = (
            "shear bounds must be one non-negative magnitude or an increasing "
            "(lower, upper) pair"
        )
        given = (self.bounds,) if np.ndim(self.bounds) == 0 else tuple(self.bounds)
        raw = [_real_scalar(value, message) for value in given]
        if len(raw) == 1 and raw[0] >= 0.0:
            low, high = -raw[0], raw[0]
        elif len(raw) == 2 and raw[0] < raw[1]:
            low, high = raw[0], raw[1]
        else:
            raise ConstraintError(message)
        pairs = tuple((int(p), int(q)) for p, q in self.pairs)
        if (
            not pairs
            or len(set(pairs)) != len(pairs)
            or any(not 0 <= p < q <= 2 for p, q in pairs)
        ):
            raise ConstraintError(
                "shear pairs must be distinct axis pairs (p, q) with 0 <= p < q <= 2"
            )
        frame = (
            np.eye(3)
            if self.axes is None
            else np.array(self.axes, dtype=float, copy=True)
        )
        if (
            frame.shape != (3, 3)
            or not np.isfinite(frame).all()
            or np.abs(frame @ frame.T - np.eye(3)).max() > KINEMATICS_CELL_AXES_TOL
        ):
            raise ConstraintError(
                "reference axes must be a finite orthonormal (3, 3) frame"
            )
        frame.setflags(write=False)
        object.__setattr__(self, "bounds", (low, high))
        object.__setattr__(self, "pairs", pairs)
        object.__setattr__(self, "axes", frame)

    def _rows(self) -> np.ndarray:
        return np.array(
            [
                2.0
                * np.einsum("i,aij,j->a", self.axes[p], STRAIN_GENERATORS, self.axes[q])
                for p, q in self.pairs
            ]
        )

    def components(self, chart):
        low, high = self.bounds
        return tuple(
            _Component(
                f"shear_{_AXIS_LETTERS[p]}{_AXIS_LETTERS[q]}", _DIMENSIONLESS, low, high
            )
            for p, q in self.pairs
        )

    def values(self, chart, strain, progress=None):
        return self._rows() @ _strain_vector(strain)

    def value_jacobian(self, chart, strain, progress=None):
        return self._rows()

    def project(self, chart, strain, progress=None):
        low, high = self.bounds
        frame = self.axes
        tensor = frame @ chart.strain_tensor(_strain_vector(strain)) @ frame.T
        for p, q in self.pairs:
            shear = float(np.clip(2.0 * tensor[p, q], low, high))
            tensor[p, q] = tensor[q, p] = 0.5 * shear
        return _strain_from_tensor(frame.T @ tensor @ frame)

    def describe(self) -> str:
        return f"{self.name}: shear {list(self.pairs)} in {self.bounds}"


@dataclass(frozen=True, eq=False)
class ReferencePathDeviation(CellDeformationConstraint):
    """``||S - S_ref(progress)||_F`` at most ``max_norm`` against a reference path.

    The deviation is the Frobenius norm of the difference of the two log strains
    in the shared reference chart. It is not the log strain of the relative
    deformation ``F_ref^-1 F``; the two agree only when the strains commute. The
    constraint depends on the progress of the state it checks, so it is a
    path-level constraint: a trajectory optimizer applies one shared constraint to
    every frame and cannot carry it. Bind one progress per state for IK or single
    state checks.
    """

    reference: ReferenceCellPath
    max_norm: float
    name: str = "reference_path_deviation"
    needs_progress = True

    def __post_init__(self) -> None:
        if not isinstance(self.reference, ReferenceCellPath):
            raise ConstraintError("reference must be a ReferenceCellPath")
        message = "max_norm must be finite and non-negative"
        max_norm = _real_scalar(self.max_norm, message)
        if max_norm < 0.0:
            raise ConstraintError(message)
        object.__setattr__(self, "max_norm", max_norm)

    def _offset(self, chart, strain, progress):
        return _strain_vector(strain) - self.reference.strain_at(
            self._progress(progress)
        )

    def components(self, chart):
        return (
            _Component("deviation_norm", _DIMENSIONLESS, -np.inf, float(self.max_norm)),
        )

    def values(self, chart, strain, progress=None):
        return np.array([chart.strain_norm(self._offset(chart, strain, progress))])

    def value_jacobian(self, chart, strain, progress=None):
        return _norm_gradient(chart, self._offset(chart, strain, progress))[None, :]

    def project(self, chart, strain, progress=None):
        center = self.reference.strain_at(self._progress(progress))
        return _ball_clip(chart, self.max_norm, center, _strain_vector(strain))

    def breakpoints(self):
        return self.reference.breakpoints

    def describe(self) -> str:
        return f"{self.name}: ||log strain - reference||_F <= {self.max_norm:g}"


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComponentDiagnostic:
    """One constraint component at one state: value, bounds, margin, violation."""

    constraint: str
    label: str
    unit: str
    value: float
    lower: float
    upper: float
    margin: float
    violation: float
    satisfied: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint": self.constraint,
            "label": self.label,
            "unit": self.unit,
            "value": _json_number(self.value),
            "lower": _json_number(self.lower),
            "upper": _json_number(self.upper),
            "margin": _json_number(self.margin),
            "violation": _json_number(self.violation),
            "satisfied": self.satisfied,
        }


@dataclass(frozen=True)
class CellStateReport:
    """Every component of a constraint set at one cell state."""

    components: tuple[ComponentDiagnostic, ...]
    tolerance: float
    progress: float | None = None

    @property
    def satisfied(self) -> bool:
        return all(item.satisfied for item in self.components)

    @property
    def max_violation(self) -> float:
        return max((item.violation for item in self.components), default=0.0)

    def violated(self) -> tuple[ComponentDiagnostic, ...]:
        return tuple(item for item in self.components if not item.satisfied)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": "single_state",
            "satisfied": self.satisfied,
            "max_violation": self.max_violation,
            "tolerance": self.tolerance,
            "progress": self.progress,
            "components": [item.to_dict() for item in self.components],
        }


@dataclass(frozen=True, eq=False)
class CellProjection:
    """A projected cell strain, its distance from the input, and whether it is feasible."""

    strain: np.ndarray
    state: KinematicState | None
    status: ProjectionStatus
    distance: float
    iterations: int
    max_violation: float
    tolerance: float
    active: tuple[str, ...] = ()

    @property
    def reached(self) -> bool:
        """True when the returned strain satisfies every constraint within tolerance."""
        return self.status is not ProjectionStatus.UNREACHED

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "reached": self.reached,
            "distance": self.distance,
            "iterations": self.iterations,
            "max_violation": self.max_violation,
            "tolerance": self.tolerance,
            "active": list(self.active),
            "strain": self.strain.tolist(),
        }


@dataclass(frozen=True)
class ScopeVerdict:
    """The outcome of one constraint over one acceptance scope.

    ``claim`` states exactly what was shown; ``not_implied`` lists the scopes the
    verdict does not speak for. ``worst_margin`` is the smallest component margin
    found (analytic evidence: its exact minimum over the scope); negative means a
    violation of that size in the component's unit.
    """

    constraint: str
    scope: AcceptanceScope
    status: VerdictStatus
    evidence: EvidenceKind
    worst_margin: float
    worst_progress: float | None
    worst_component: str | None
    tolerance: float
    evaluations: int
    claim: str
    not_implied: tuple[str, ...]
    chart: ChordChart | None = None
    sampling: Mapping[str, float] | None = None

    @property
    def established(self) -> bool:
        """True when the scope is covered exhaustively or analytically."""
        return self.status is VerdictStatus.SATISFIED

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint": self.constraint,
            "scope": self.scope.value,
            "chart": None if self.chart is None else self.chart.value,
            "status": self.status.value,
            "evidence": self.evidence.value,
            "established": self.established,
            "worst_margin": _json_number(self.worst_margin),
            "worst_progress": self.worst_progress,
            "worst_component": self.worst_component,
            "tolerance": self.tolerance,
            "evaluations": self.evaluations,
            "sampling": None if self.sampling is None else dict(self.sampling),
            "claim": self.claim,
            "not_implied": list(self.not_implied),
        }


@dataclass(frozen=True)
class CellPathReport:
    """Scoped verdicts of a constraint set on one cell curve."""

    verdicts: tuple[ScopeVerdict, ...]
    tolerance: float

    def select(
        self,
        scope: AcceptanceScope | None = None,
        *,
        constraint: str | None = None,
        chart: ChordChart | None = None,
    ) -> tuple[ScopeVerdict, ...]:
        return tuple(
            item
            for item in self.verdicts
            if (scope is None or item.scope is scope)
            and (constraint is None or item.constraint == constraint)
            and (chart is None or item.chart is chart)
        )

    def verdict(
        self,
        constraint: str,
        scope: AcceptanceScope,
        chart: ChordChart | None = None,
    ) -> ScopeVerdict:
        found = self.select(scope, constraint=constraint, chart=chart)
        if len(found) != 1:
            raise KeyError(f"{len(found)} verdicts for {constraint!r} on {scope.value}")
        return found[0]

    def accepted(self, scope: AcceptanceScope, *, allow_sampled: bool = False) -> bool:
        """All verdicts of one scope hold; sampled ones count only when allowed."""
        verdicts = self.select(scope)
        return bool(verdicts) and all(
            item.established
            or (allow_sampled and item.status is VerdictStatus.SAMPLED_SATISFIED)
            for item in verdicts
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tolerance": self.tolerance,
            "verdicts": [item.to_dict() for item in self.verdicts],
        }


# ---------------------------------------------------------------------------
# Optimizer constraint
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CellKinematicConstraint:
    """A cell-deformation constraint as a :class:`KinematicConstraint`.

    Every finite bound of every component is one inequality row
    ``value - lower >= 0`` or ``upper - value >= 0``, so the optimizers, the IK
    solver and the path validator treat it like ``DistanceConstraint``. The
    derivative is analytic: the cell tangent coordinates are the chart
    coordinates, so a row's gradient is the component gradient on the ``cell``
    block and zero elsewhere. A constraint that reads the progress of its state is
    bound to one progress here.
    """

    constraint: CellDeformationConstraint
    chart: CellChart
    progress: float | None = None
    tolerance: float = KINEMATICS_CELL_CONSTRAINT_TOL

    def __post_init__(self) -> None:
        object.__setattr__(self, "tolerance", _acceptance_tolerance(self.tolerance))
        object.__setattr__(self, "progress", _optional_progress(self.progress))
        self.constraint._progress(self.progress)
        rows = []
        for index, part in enumerate(self.constraint.components(self.chart)):
            if np.isfinite(part.lower):
                rows.append((index, 1.0, part, "min", part.lower))
            if np.isfinite(part.upper):
                rows.append((index, -1.0, part, "max", part.upper))
        if not rows:
            raise ConstraintError(
                f"{self.constraint.name} has no finite bound to enforce"
            )
        object.__setattr__(self, "_rows", tuple(rows))

    @property
    def name(self) -> str:
        return self.constraint.name

    @property
    def kind(self) -> ConstraintKind:
        return ConstraintKind.INEQUALITY

    @property
    def units(self) -> tuple[str, ...]:
        return tuple(row[2].unit for row in self._rows)

    @property
    def tolerances(self) -> tuple[float, ...]:
        return (float(self.tolerance),) * len(self._rows)

    def labels(self) -> Sequence[str]:
        symbol = {"min": ">=", "max": "<="}
        return tuple(
            f"{row[2].label}{symbol[row[3]]}{row[4]:.6g}" for row in self._rows
        )

    def _strain(self, model: Any, state: KinematicState) -> np.ndarray:
        chart = getattr(model, "cell_chart", None)
        if chart is None:
            raise ConstraintError(f"{self.name} needs a model with a variable cell")
        if chart.max_strain != self.chart.max_strain or not np.array_equal(
            chart.reference_lattice, self.chart.reference_lattice
        ):
            raise ConstraintError(f"{self.name} was built for a different cell chart")
        return state.values[model.layout.slice_for("cell")]

    def residual(self, model: Any, state: KinematicState) -> np.ndarray:
        values = self.constraint.values(
            self.chart, self._strain(model, state), self.progress
        )
        return np.array(
            [sign * (values[index] - bound) for index, sign, _, _, bound in self._rows]
        )

    def jacobian(self, model: Any, state: KinematicState) -> np.ndarray:
        from .forward import tangent_size, tangent_slices

        derivative = self.constraint.value_jacobian(
            self.chart, self._strain(model, state), self.progress
        )
        matrix = np.zeros((len(self._rows), tangent_size(model)))
        block = tangent_slices(model)["cell"]
        for row, (index, sign, _, _, _) in enumerate(self._rows):
            matrix[row, block] = sign * derivative[index]
        return matrix

    def describe(self) -> str:
        where = "" if self.progress is None else f" at progress {self.progress:g}"
        return f"{self.constraint.describe()}{where}"


# ---------------------------------------------------------------------------
# Constraint set
# ---------------------------------------------------------------------------


def _acceptance_tolerance(tolerance: float) -> float:
    """Finite, non-negative tolerance. NaN or True must not make a comparison pass."""
    message = "tolerance must be finite and non-negative"
    value = _real_scalar(tolerance, message)
    if value < 0.0:
        raise ConstraintError(message)
    return value


def _iteration_budget(max_iterations: int) -> int:
    """Positive integer iteration budget.

    Only a Python ``int`` or a NumPy integer is accepted. Booleans, NumPy
    booleans, floats (including values that happen to be integral), and
    infinities are refused. ``int(float('inf'))`` raises ``OverflowError``,
    so the type is checked before any cast.
    """
    if isinstance(max_iterations, (bool, np.bool_)):
        raise ConstraintError("max_iterations must be a positive integer")
    if isinstance(max_iterations, (int, np.integer)):
        value = int(max_iterations)
        if value < 1:
            raise ConstraintError("max_iterations must be a positive integer")
        return value
    raise ConstraintError("max_iterations must be a positive integer")


def _max_violation(
    chart: CellChart,
    constraints: Sequence[CellDeformationConstraint],
    strain: np.ndarray,
    progress: float | None,
) -> float:
    return max(
        (
            max(0.0, -float(item.margin(chart, strain, progress)))
            for item in constraints
        ),
        default=0.0,
    )


class CellConstraintSet:
    """Composable cell constraints on one chart.

    ``include_chart_bound`` adds the chart's declared strain ball as the constraint
    ``chart_max_strain`` (the bound ``clip_state`` and the optimizers enforce), so
    its margin is reported next to the others and the projection stays inside it.
    ``layout`` lets :meth:`check` and :meth:`project` accept a whole
    :class:`KinematicState`; :meth:`from_model` supplies it.
    """

    def __init__(
        self,
        chart: CellChart,
        constraints: Sequence[CellDeformationConstraint] = (),
        *,
        include_chart_bound: bool = True,
        layout: Any = None,
    ) -> None:
        if not isinstance(chart, CellChart):
            raise ConstraintError("a constraint set needs a CellChart")
        items = tuple(constraints)
        if any(not isinstance(item, CellDeformationConstraint) for item in items):
            raise ConstraintError("every member must be a CellDeformationConstraint")
        if include_chart_bound:
            items += (TotalLogStrainBound(None, name="chart_max_strain"),)
        names = [item.name for item in items]
        if len(set(names)) != len(names):
            raise ConstraintError(f"constraint names must be unique, got {names}")
        if not items:
            raise ConstraintError("a constraint set needs at least one constraint")
        self.chart = chart
        self.constraints = items
        self.include_chart_bound = bool(include_chart_bound)
        self.layout = layout

    @classmethod
    def from_model(
        cls,
        model: Any,
        constraints: Sequence[CellDeformationConstraint] = (),
        *,
        include_chart_bound: bool = True,
    ) -> "CellConstraintSet":
        chart = getattr(model, "cell_chart", None)
        if chart is None:
            raise ConstraintError("the model has no variable cell")
        return cls(
            chart,
            constraints,
            include_chart_bound=include_chart_bound,
            layout=model.layout,
        )

    def with_constraints(self, *more: CellDeformationConstraint) -> "CellConstraintSet":
        """A new set with extra members (the chart bound stays last)."""
        own = tuple(
            item
            for item in self.constraints
            if item.name != "chart_max_strain" or not self.include_chart_bound
        )
        return CellConstraintSet(
            self.chart,
            own + tuple(more),
            include_chart_bound=self.include_chart_bound,
            layout=self.layout,
        )

    # -- state input ------------------------------------------------------
    def _strain(self, value: Any) -> tuple[np.ndarray, KinematicState | None]:
        if isinstance(value, KinematicState):
            if self.layout is None or self.layout.cell is None:
                raise ConstraintError(
                    "pass a model-bound set (from_model) to check a KinematicState"
                )
            if value.values.shape[0] != self.layout.size:
                raise ConstraintError("the state does not match the set's layout")
            return value.values[self.layout.slice_for("cell")], value
        array = np.asarray(value, dtype=float)
        if array.shape == (3, 3):
            return self.chart.strain_from_lattice(array), None
        return _strain_vector(array), None

    # -- check ------------------------------------------------------------
    def check(
        self,
        state: Any,
        *,
        progress: float | None = None,
        tolerance: float = BOUND_TOLERANCE,
    ) -> CellStateReport:
        """Value, bounds, margin and violation of every component at one state.

        ``state`` is a :class:`KinematicState` (model-bound set), a strain vector
        ``(6,)`` or a lattice ``(3, 3)``. ``tolerance`` must be finite and
        non-negative.
        """
        progress = _optional_progress(progress)
        tolerance = _acceptance_tolerance(tolerance)
        strain, _ = self._strain(state)
        rows = []
        for constraint in self.constraints:
            values = constraint.values(self.chart, strain, progress)
            for value, part in zip(values, constraint.components(self.chart)):
                margin = min(value - part.lower, part.upper - value)
                violation = max(0.0, -float(margin))
                rows.append(
                    ComponentDiagnostic(
                        constraint.name,
                        part.label,
                        part.unit,
                        float(value),
                        part.lower,
                        part.upper,
                        float(margin),
                        violation,
                        violation <= tolerance,
                    )
                )
        return CellStateReport(tuple(rows), float(tolerance), progress)

    # -- project ----------------------------------------------------------
    def project(
        self,
        state: Any,
        *,
        progress: float | None = None,
        tolerance: float | None = None,
        max_iterations: int | None = None,
    ) -> CellProjection:
        """Pull a state back into the feasible set and report whether it got there.

        A state that already satisfies everything is returned unchanged
        (``UNCHANGED``). When projecting onto one violated constraint's own set
        already lands in every other set the result is the Frobenius-nearest
        feasible point (``EXACT``). Otherwise Dykstra's alternating projection
        runs inside the iteration budget. ``CONVERGED`` means the result is
        feasible within ``tolerance`` and the last sweep changed the strain by
        at most ``tolerance``. That change is an iteration difference, not a
        bound on the distance to a nearest feasible point. ``UNREACHED`` still
        violates and says nothing about whether the feasible set is empty.
        ``tolerance``, when given, must be finite and non-negative: a NaN
        comparison does not count as satisfaction. Only the cell block of a
        :class:`KinematicState` is replaced.
        """
        progress = _optional_progress(progress)
        tol = (
            KINEMATICS_CELL_PROJECTION_TOL
            if tolerance is None
            else _acceptance_tolerance(tolerance)
        )
        budget = (
            KINEMATICS_CELL_PROJECTION_MAX_ITERATIONS
            if max_iterations is None
            else _iteration_budget(max_iterations)
        )
        strain, source = self._strain(state)
        start = np.array(strain, dtype=float, copy=True)
        chart, sets = self.chart, self.constraints

        def finish(result, status, iterations, active):
            new_state = None
            if source is not None:
                values = source.as_array()
                values[self.layout.slice_for("cell")] = result
                new_state = KinematicState(values)
            return CellProjection(
                np.array(result, dtype=float, copy=True),
                new_state,
                status,
                float(chart.strain_norm(result - start)),
                iterations,
                _max_violation(chart, sets, result, progress),
                tol,
                active,
            )

        violated = [
            item
            for item in sets
            if _max_violation(chart, (item,), start, progress) > tol
        ]
        if not violated:
            return finish(start, ProjectionStatus.UNCHANGED, 0, ())
        for item in violated:
            candidate = item.project(chart, start, progress)
            if _max_violation(chart, sets, candidate, progress) <= tol:
                return finish(candidate, ProjectionStatus.EXACT, 1, (item.name,))
        x = start.copy()
        increments = [np.zeros(6) for _ in sets]
        moved: set[str] = set()
        for sweep in range(1, budget + 1):
            previous = x.copy()
            for index, item in enumerate(sets):
                shifted = x + increments[index]
                x = item.project(chart, shifted, progress)
                increments[index] = shifted - x
                if np.any(increments[index]):
                    moved.add(item.name)
            if (
                _max_violation(chart, sets, x, progress) <= tol
                and chart.strain_norm(x - previous) <= tol
            ):
                return finish(
                    x, ProjectionStatus.CONVERGED, sweep, tuple(sorted(moved))
                )
        return finish(x, ProjectionStatus.UNREACHED, budget, tuple(sorted(moved)))

    # -- optimizer constraints ---------------------------------------------
    def kinematic_constraints(
        self,
        *,
        progress: float | None = None,
        tolerance: float = KINEMATICS_CELL_CONSTRAINT_TOL,
        include_chart_bound: bool = False,
    ) -> tuple[CellKinematicConstraint, ...]:
        """One :class:`KinematicConstraint` per member, with analytic derivatives.

        The chart's own strain ball is left out by default: the optimizers already
        enforce it from the model. A member that reads progress needs ``progress``.
        """
        return tuple(
            CellKinematicConstraint(item, self.chart, progress, tolerance)
            for item in self.constraints
            if include_chart_bound
            or not (self.include_chart_bound and item.name == "chart_max_strain")
        )

    # -- scoped path acceptance ----------------------------------------------
    def check_path(
        self,
        path: Any,
        *,
        scopes: Sequence[AcceptanceScope] = tuple(AcceptanceScope),
        chords: Sequence[ChordChart] = tuple(ChordChart),
        sampling: SamplingSpec | None = None,
        tolerance: float = BOUND_TOLERANCE,
    ) -> CellPathReport:
        """Verify every constraint over the requested acceptance scopes.

        ``path`` is a :class:`CellCurve` or a path with a variable cell. Each
        verdict names its scope, its evidence and what it does not imply; see the
        module documentation. ``sampling`` is used only where no analytic bound
        exists, and the verdict records what was actually sampled. ``tolerance``
        is validated even when ``sampling`` already carries its own tolerance:
        analytic verdicts use this argument, and a NaN must not hide a violation.
        """
        tolerance = _acceptance_tolerance(tolerance)
        curve = path if isinstance(path, CellCurve) else CellCurve.from_path(path)
        if curve.chart.max_strain != self.chart.max_strain or not np.array_equal(
            curve.chart.reference_lattice, self.chart.reference_lattice
        ):
            raise ConstraintError(
                "the curve and the constraint set use different cell charts"
            )
        spec = sampling if sampling is not None else SamplingSpec(tolerance=tolerance)
        verdicts = []
        for item in self.constraints:
            if AcceptanceScope.CONTROL_NODES in scopes:
                verdicts.append(_nodes_verdict(item, curve, tolerance))
            if AcceptanceScope.CONTINUOUS_CURVE in scopes:
                verdicts.append(_curve_verdict(item, curve, spec, tolerance))
            if AcceptanceScope.DERIVED_CHORDS in scopes:
                for chart_kind in chords:
                    verdicts.append(
                        _chord_verdict(
                            item, curve, ChordChart(chart_kind), spec, tolerance
                        )
                    )
        return CellPathReport(tuple(verdicts), float(tolerance))

    def describe(self) -> str:
        return "; ".join(item.describe() for item in self.constraints)


# ---------------------------------------------------------------------------
# Scoped verdicts
# ---------------------------------------------------------------------------


class _Worst(NamedTuple):
    margin: float
    progress: float | None
    component: str | None
    count: int


def _scan(
    constraint: CellDeformationConstraint,
    chart: CellChart,
    points: Sequence[tuple[float, np.ndarray]],
) -> _Worst:
    best: tuple[float, float, int] | None = None
    parts = constraint.components(chart)
    for progress, strain in points:
        margins = constraint.margins(chart, strain, progress)
        index = int(np.argmin(margins))
        if best is None or margins[index] < best[0]:
            best = (float(margins[index]), float(progress), index)
    assert best is not None
    return _Worst(best[0], best[1], parts[best[2]].label, len(points))


def _verdict(
    constraint: CellDeformationConstraint,
    scope: AcceptanceScope,
    evidence: EvidenceKind,
    worst: _Worst,
    tolerance: float,
    claim: str,
    *,
    chart: ChordChart | None = None,
    sampling: Mapping[str, float] | None = None,
) -> ScopeVerdict:
    if worst.margin < -tolerance:
        status = VerdictStatus.VIOLATED
    elif evidence is EvidenceKind.SAMPLED:
        status = VerdictStatus.SAMPLED_SATISFIED
    else:
        status = VerdictStatus.SATISFIED
    not_implied = _NOT_IMPLIED[scope]
    if evidence is EvidenceKind.SAMPLED:
        not_implied = not_implied + ("between_samples",)
    return ScopeVerdict(
        constraint.name,
        scope,
        status,
        evidence,
        worst.margin,
        worst.progress,
        worst.component,
        float(tolerance),
        worst.count,
        claim,
        not_implied,
        chart,
        sampling,
    )


def _grid(knots: np.ndarray, max_gap: float) -> tuple[np.ndarray, float]:
    """Sample progress values: every knot plus uniform subdivisions below ``max_gap``."""
    if (float(knots[-1]) - float(knots[0])) / max_gap > (
        KINEMATICS_CELL_SAMPLING_MAX_POINTS
    ):
        raise ConstraintError(
            f"sampling max_gap {max_gap:g} needs more than "
            f"{KINEMATICS_CELL_SAMPLING_MAX_POINTS} samples; use a larger max_gap"
        )
    points = [float(knots[0])]
    realized = 0.0
    for low, high in zip(knots[:-1], knots[1:]):
        count = max(1, int(math.ceil((high - low) / max_gap)))
        points.extend(float(low + (high - low) * k / count) for k in range(1, count))
        points.append(float(high))
        realized = max(realized, float((high - low) / count))
    return np.array(points), realized


def _sampled_verdict(
    constraint, curve, scope, spec, tolerance, strain_at, chart=None, subject=""
):
    knots, realized = _grid(curve.progress, spec.max_gap)
    worst = _scan(
        constraint, curve.chart, [(float(p), strain_at(float(p))) for p in knots]
    )
    declared = {
        "max_gap_declared": spec.max_gap,
        "max_gap_realized": realized,
        "tolerance": spec.tolerance,
    }
    claim = (
        f"{subject}evaluated at {worst.count} progress values with largest gap "
        f"{realized:.3g} (declared {spec.max_gap:.3g}) and tolerance "
        f"{spec.tolerance:.1e}; nothing is established between those samples."
    )
    return _verdict(
        constraint,
        scope,
        EvidenceKind.SAMPLED,
        worst,
        spec.tolerance,
        claim,
        chart=chart,
        sampling=declared,
    )


def _nodes_verdict(constraint, curve, tolerance) -> ScopeVerdict:
    points = [(float(p), curve.strains[i]) for i, p in enumerate(curve.progress)]
    worst = _scan(constraint, curve.chart, points)
    claim = (
        f"Evaluated exhaustively at all {worst.count} control nodes; this says nothing "
        "about the curve or about any chord between the nodes."
    )
    return _verdict(
        constraint,
        AcceptanceScope.CONTROL_NODES,
        EvidenceKind.NODES,
        worst,
        tolerance,
        claim,
    )


def _breakpoint_mesh(constraint, knots: np.ndarray) -> np.ndarray | None:
    """Nodes plus the constraint's own breakpoints, or ``None`` if it has non-linear data."""
    extra = constraint.breakpoints()
    if extra is None:
        return None
    inside = [float(value) for value in extra if knots[0] < value < knots[-1]]
    return np.unique(np.concatenate([knots, inside]))


def _analytic_linear_verdict(constraint, curve, scope, tolerance, chart_kind, subject):
    mesh = _breakpoint_mesh(constraint, curve.progress)
    if mesh is None:
        return None
    linear = lambda p: _linear_strain(curve.progress, curve.strains, p)  # noqa: E731
    worst = _scan(constraint, curve.chart, [(float(p), linear(float(p))) for p in mesh])
    claim = (
        f"{subject}holds on the whole scope: every component margin is concave in the log "
        f"strain and the strain is linear between the {worst.count} evaluated "
        "breakpoints, so the minimum margin is attained at one of them."
    )
    return _verdict(
        constraint,
        scope,
        EvidenceKind.ANALYTIC,
        worst,
        tolerance,
        claim,
        chart=chart_kind,
    )


def _curve_verdict(constraint, curve, spec, tolerance) -> ScopeVerdict:
    subject = "The native log-strain curve "
    if curve.is_native:
        verdict = _analytic_linear_verdict(
            constraint,
            curve,
            AcceptanceScope.CONTINUOUS_CURVE,
            tolerance,
            None,
            subject,
        )
        if verdict is not None:
            return verdict
    return _sampled_verdict(
        constraint,
        curve,
        AcceptanceScope.CONTINUOUS_CURVE,
        spec,
        tolerance,
        curve.strain_at,
        subject="The curve ",
    )


def _lattice_chord_strain(
    chart: CellChart, curve: CellCurve, index: int, t: float
) -> np.ndarray:
    first, second = (chart.lattice(curve.strains[i]) for i in (index, index + 1))
    return chart.strain_from_lattice((1.0 - t) * first + t * second)


def _chord_verdict(constraint, curve, chart_kind, spec, tolerance) -> ScopeVerdict:
    scope = AcceptanceScope.DERIVED_CHORDS
    subject = f"The {chart_kind.value} chords between the nodes "
    if chart_kind is ChordChart.LOG_STRAIN:
        verdict = _analytic_linear_verdict(
            constraint, curve, scope, tolerance, chart_kind, subject
        )
        if verdict is not None:
            return verdict
        return _sampled_verdict(
            constraint,
            curve,
            scope,
            spec,
            tolerance,
            lambda p: _linear_strain(curve.progress, curve.strains, p),
            chart=chart_kind,
            subject=subject,
        )
    results = []
    for index in range(curve.progress.size - 1):
        exact = constraint.analytic_lattice_chord(
            curve.chart,
            curve.strains[index],
            curve.strains[index + 1],
            float(curve.progress[index]),
            float(curve.progress[index + 1]),
        )
        if exact is None:
            results = None
            break
        margin, t, label = exact
        low, high = float(curve.progress[index]), float(curve.progress[index + 1])
        results.append((margin, low + t * (high - low), label))
    if results is not None:
        margin, progress, label = min(results, key=lambda item: item[0])
        worst = _Worst(float(margin), float(progress), label, 4 * len(results))
        claim = (
            f"{subject}hold exactly: the determinant along each lattice chord is a cubic in the "
            "chord parameter and its extrema were located analytically."
        )
        return _verdict(
            constraint,
            scope,
            EvidenceKind.ANALYTIC,
            worst,
            tolerance,
            claim,
            chart=chart_kind,
        )

    def strain_at(progress: float) -> np.ndarray:
        index = int(
            np.clip(
                np.searchsorted(curve.progress, progress, side="right") - 1,
                0,
                curve.progress.size - 2,
            )
        )
        low, high = float(curve.progress[index]), float(curve.progress[index + 1])
        return _lattice_chord_strain(
            curve.chart, curve, index, (progress - low) / (high - low)
        )

    return _sampled_verdict(
        constraint,
        curve,
        scope,
        spec,
        tolerance,
        strain_at,
        chart=chart_kind,
        subject=subject,
    )


__all__ = [
    "AcceptanceScope",
    "CellConstraintSet",
    "CellCurve",
    "CellDeformationConstraint",
    "CellKinematicConstraint",
    "CellPathReport",
    "CellProjection",
    "CellStateReport",
    "ChordChart",
    "ComponentDiagnostic",
    "EvidenceKind",
    "PrincipalStrainBound",
    "ProjectionStatus",
    "ReferenceAxisShear",
    "ReferenceCellPath",
    "ReferencePathDeviation",
    "SamplingSpec",
    "ScopeVerdict",
    "TotalLogStrainBound",
    "VerdictStatus",
    "VolumeRatioBound",
]
