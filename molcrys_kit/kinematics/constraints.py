"""Constraint protocol: equality, inequality and diagnostic observations.

Semantics are fixed by ``docs/kinematics.md`` (section 7):

* equality constraints require ``C(q) = 0``;
* inequality constraints require ``g(q) >= 0``;
* diagnostics are reported and never enforced;
* hard constraints are verified independently on accepted samples - optimizer
  convergence or a small penalty value is never accepted as satisfaction;
* residuals carry per-component units and tolerances, so a mixed-unit closure
  set is reported honestly instead of being collapsed into one norm;
* a declared periodic image offset is an integer triple whose Cartesian image
  ``m @ L(q)`` is formed on the *state* lattice (``current_lattice``), so a
  bounded cell-strain slot keeps one periodic distance convention:
  ``d = ||x_j(q) - x_i(q) + m @ L(q)||``; non-periodic axes have zero offset.

This module provides the generic protocol and the minimal cut-bond closure set
(one length, two angles, one chirality diagnostic). The flexible-ring builder
instead constrains the complete cycle and uses the general task solver.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from numbers import Integral
from typing import TYPE_CHECKING, Protocol, Sequence, runtime_checkable

import numpy as np

from ..constants.symmetry_path import AFFINE_METRIC_TOLERANCE
from .coordinates import KinematicState
from .errors import ConstraintError
from .forward import current_lattice

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .model import KinematicModel


class ConstraintKind(str, Enum):
    """How a residual is interpreted."""

    EQUALITY = "equality"
    INEQUALITY = "inequality"
    DIAGNOSTIC = "diagnostic"


@dataclass(frozen=True, eq=False)
class ConstraintResidual:
    """Evaluated residual set of one constraint at one state."""

    name: str
    kind: ConstraintKind
    residuals: np.ndarray
    units: tuple[str, ...]
    tolerances: tuple[float, ...]
    labels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        try:
            kind = ConstraintKind(self.kind)
        except (TypeError, ValueError) as exc:
            raise ConstraintError(
                f"constraint {self.name!r} has unsupported kind {self.kind!r}"
            ) from exc
        residuals = np.array(self.residuals, dtype=float, copy=True)
        residuals.setflags(write=False)
        units = tuple(self.units)
        labels = tuple(self.labels)
        tolerances = np.asarray(tuple(self.tolerances), dtype=float)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "residuals", residuals)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "labels", labels)
        if len(units) != residuals.size:
            raise ConstraintError(
                f"constraint {self.name!r} declares {len(units)} units for "
                f"{residuals.size} residuals"
            )
        if tolerances.shape != (residuals.size,):
            raise ConstraintError(
                f"constraint {self.name!r} declares {tolerances.size} "
                f"tolerances for {residuals.size} residuals"
            )
        if not np.isfinite(residuals).all():
            raise ConstraintError(f"constraint {self.name!r} has non-finite residuals")
        if not np.isfinite(tolerances).all() or np.any(tolerances < 0.0):
            raise ConstraintError(
                f"constraint {self.name!r} tolerances must be finite and non-negative"
            )
        object.__setattr__(self, "tolerances", tuple(float(x) for x in tolerances))
        if labels and len(labels) != residuals.size:
            raise ConstraintError(
                f"constraint {self.name!r} declares {len(labels)} labels for "
                f"{residuals.size} residuals"
            )

    @property
    def size(self) -> int:
        return int(self.residuals.size)

    def label(self, index: int) -> str:
        """Human-readable label of one residual component."""
        if self.labels:
            return self.labels[index]
        return f"{self.name}[{index}]"

    def violations(self) -> np.ndarray:
        """Per-component violation amount in the component's own unit.

        Equality: ``|r| - tol``; inequality: ``-r - tol``; diagnostics: zero.
        """
        magnitudes = np.abs(self.residuals)
        tolerances = np.asarray(self.tolerances, dtype=float)
        if self.kind is ConstraintKind.EQUALITY:
            return magnitudes - tolerances
        if self.kind is ConstraintKind.INEQUALITY:
            return -self.residuals - tolerances
        return np.zeros_like(magnitudes)

    def violated(self) -> bool:
        """True when any component exceeds its hard tolerance."""
        if self.kind is ConstraintKind.DIAGNOSTIC:
            return False
        return bool(np.any(self.violations() > 0.0))

    def worst(self) -> tuple[str, float, float, str]:
        """``(label, metric, tolerance, unit)`` of the worst component."""
        magnitudes = np.abs(self.residuals)
        if self.size == 0:
            return self.name, 0.0, 0.0, "dimensionless"
        index = int(np.argmax(magnitudes))
        return (
            self.label(index),
            float(magnitudes[index]),
            float(self.tolerances[index]),
            self.units[index],
        )

    def summary(self) -> str:
        """One-line report with units, worst value and tolerance."""
        label, metric, tolerance, unit = self.worst()
        status = "ok" if not self.violated() else "violated"
        return (
            f"{self.name} [{self.kind.value}] {status}: worst {label} = "
            f"{metric:.3e} {unit} (tol {tolerance:.1e} {unit})"
        )


@runtime_checkable
class KinematicConstraint(Protocol):
    """Structural protocol every constraint implements."""

    name: str
    kind: ConstraintKind

    @property
    def units(self) -> tuple[str, ...]:
        """Unit of every residual component, in order."""

    @property
    def tolerances(self) -> tuple[float, ...]:
        """Hard tolerance of every residual component, in order."""

    def residual(self, model: "KinematicModel", state: KinematicState) -> np.ndarray:
        """Evaluate the raw residual vector at a state."""

    def jacobian(
        self, model: "KinematicModel", state: KinematicState
    ) -> np.ndarray | None:
        """Return ``(m, tangent_size)`` derivatives, or ``None`` if analytic
        derivatives are not implemented for this constraint."""

    def labels(self) -> Sequence[str]:
        """Per-component labels aligned with :meth:`residual`."""

    def describe(self) -> str:
        """One-line description used in provenance and reports."""


def evaluate_constraint(
    model: "KinematicModel",
    state: KinematicState,
    constraint: KinematicConstraint,
) -> ConstraintResidual:
    """Evaluate one constraint into a typed residual report."""
    return _residual_report(constraint, constraint.residual(model, state))


def _residual_report(constraint, residual):
    raw = np.asarray(residual, dtype=float).reshape(-1)
    return ConstraintResidual(
        name=constraint.name,
        kind=constraint.kind,
        residuals=raw,
        units=tuple(constraint.units),
        tolerances=tuple(constraint.tolerances),
        labels=tuple(constraint.labels()),
    )


def constraint_residuals(
    model: "KinematicModel",
    state: KinematicState,
    constraints: Sequence[KinematicConstraint],
) -> tuple[ConstraintResidual, ...]:
    """Evaluate every constraint at one state, in order."""
    geometry = None
    reports = []
    for item in constraints:
        if type(item) is DistanceConstraint:
            if geometry is None:
                from .observables import GeometrySnapshot

                geometry = GeometrySnapshot.from_state(model, state)
            reports.append(_residual_report(item, item._residual_from_snapshot(geometry)))
        else:
            reports.append(evaluate_constraint(model, state, item))
    return tuple(reports)


def constraints_satisfied(
    model: "KinematicModel",
    state: KinematicState,
    constraints: Sequence[KinematicConstraint],
) -> bool:
    """True when every hard constraint (equality/inequality) is satisfied."""
    return all(
        not report.violated()
        for report in constraint_residuals(model, state, constraints)
    )


def constraint_jacobian(
    model: "KinematicModel",
    state: KinematicState,
    constraint: KinematicConstraint,
    *,
    finite_difference_step: float | None = None,
) -> np.ndarray:
    """Return ``(m, tangent_size)`` derivatives of one constraint's residual.

    Uses the analytic :meth:`KinematicConstraint.jacobian` when available and a
    central-difference fallback (through
    :func:`~molcrys_kit.kinematics.forward.apply_tangent`) otherwise.
    """
    derivative = getattr(constraint, "jacobian", None)
    analytic = derivative(model, state) if callable(derivative) else None
    if analytic is not None:
        return np.asarray(analytic, dtype=float)
    from ..constants.config import KINEMATICS_DERIVATIVE_REL_TOL
    from .forward import apply_tangent, tangent_size

    base = np.asarray(constraint.residual(model, state), dtype=float).reshape(-1)
    columns = []
    step = (
        finite_difference_step
        if finite_difference_step is not None
        else max(1e-7, KINEMATICS_DERIVATIVE_REL_TOL * 0.01)
    )
    size = tangent_size(model)
    for index in range(size):
        direction = np.zeros(size, dtype=float)
        direction[index] = 1.0
        plus = np.asarray(
            constraint.residual(
                model, apply_tangent(model, state, direction, scale=step)
            ),
            dtype=float,
        ).reshape(-1)
        minus = np.asarray(
            constraint.residual(
                model, apply_tangent(model, state, direction, scale=-step)
            ),
            dtype=float,
        ).reshape(-1)
        columns.append((plus - minus) / (2.0 * step))
    if not columns:  # pragma: no cover - a model always has coordinates
        return np.zeros((base.size, 0), dtype=float)
    return np.column_stack(columns)


#: Below this length an atom pair is treated as coincident (degenerate geometry).
_DEGENERATE_LENGTH_A = 1e-12

#: Below this ``|sin|`` an angle triple is collinear and its gradient undefined.
_COLLINEAR_SIN = 1e-8


def _flat_positions(model: "KinematicModel", state: KinematicState) -> np.ndarray:
    """Cartesian positions of a state in the model's flat atom order."""
    from .forward import evaluate_positions

    return evaluate_positions(model, state)


def _atom_indices(model: "KinematicModel", atom_ids: Sequence[str]) -> list[int]:
    """Flat indices of a declared atom-id sequence, typed on unknown ids."""
    try:
        return [model.global_index(atom_id) for atom_id in atom_ids]
    except KeyError as error:
        raise ConstraintError(str(error)) from None


def _spatial_jacobian(model: "KinematicModel", state: KinematicState) -> np.ndarray:
    """Analytic ``(N, 3, tangent_size)`` position derivatives of every atom."""
    from .forward import materialize_jacobian

    jacobian = materialize_jacobian(model, state)
    return jacobian.reshape(model.view.n_atoms, 3, -1)


def _interval_angle(first: np.ndarray, second: np.ndarray, label: str) -> float:
    """Angle in ``[0, pi]`` between two vectors, refusing degenerate triples."""
    norm_first = float(np.linalg.norm(first))
    norm_second = float(np.linalg.norm(second))
    if norm_first <= _DEGENERATE_LENGTH_A or norm_second <= _DEGENERATE_LENGTH_A:
        raise ConstraintError(f"{label}: zero-length bond vector")
    unit_first = first / norm_first
    unit_second = second / norm_second
    sine = float(np.linalg.norm(np.cross(unit_first, unit_second)))
    cosine = float(np.clip(np.dot(unit_first, unit_second), -1.0, 1.0))
    if sine <= _COLLINEAR_SIN:
        raise ConstraintError(
            f"{label}: collinear triple; the angle gradient is undefined"
        )
    return float(np.arctan2(sine, cosine))


def _other_ring_neighbour(index: int, partner: int, count: int) -> int:
    """The ring neighbour of ``index`` that is not its cut partner."""
    for candidate in ((index - 1) % count, (index + 1) % count):
        if candidate != partner:
            return candidate
    raise ConstraintError("ring closure: an atom has no ring neighbour left")


def _ring_closure_values(
    positions: np.ndarray,
    indices: Sequence[int],
    cut_bond: tuple[int, int],
) -> tuple[float, float, float]:
    """``(cut bond length, angle at first, angle at second)`` of one ring cut.

    The adjacent atom of each cut atom is its other ring neighbour: the cut
    partner cannot define an angle with itself, so the "cyclic predecessor" of
    the contract is read on the ring path that does not contain the cut bond.
    """
    points = np.asarray(positions, dtype=float)[list(indices)]
    count = len(indices)
    first, second = int(cut_bond[0]), int(cut_bond[1])
    cut = points[second] - points[first]
    length = float(np.linalg.norm(cut))
    if length <= _DEGENERATE_LENGTH_A:
        raise ConstraintError(
            "ring closure: the cut bond has zero length; closure is undefined"
        )
    neighbours = {
        first: _other_ring_neighbour(first, second, count),
        second: _other_ring_neighbour(second, first, count),
    }
    angle_first = _interval_angle(
        points[neighbours[first]] - points[first],
        cut,
        "ring closure at first",
    )
    angle_second = _interval_angle(
        points[neighbours[second]] - points[second],
        points[first] - points[second],
        "ring closure at second",
    )
    return length, angle_first, angle_second


@dataclass(frozen=True)
class FixedAtomsConstraint:
    """Anchor: selected atoms must keep their reference positions.

    ``targets`` defaults to the reference Cartesian positions of the model.
    Units: Angstrom.
    """

    atom_ids: tuple[str, ...]
    tolerance: float
    targets: np.ndarray | None = None
    name: str = "fixed_atoms"

    @property
    def kind(self) -> ConstraintKind:
        return ConstraintKind.EQUALITY

    @property
    def units(self) -> tuple[str, ...]:
        return tuple("A" for _ in self.atom_ids for _ in range(3))

    @property
    def tolerances(self) -> tuple[float, ...]:
        return tuple(float(self.tolerance) for _ in self.atom_ids for _ in range(3))

    def labels(self) -> Sequence[str]:
        return tuple(
            f"position({atom_id})[{axis}]"
            for atom_id in self.atom_ids
            for axis in ("x", "y", "z")
        )

    def _targets(self, model: "KinematicModel") -> np.ndarray:
        """Declared targets, or the reference positions they default to."""
        if self.targets is None:
            indices = _atom_indices(model, self.atom_ids)
            return np.asarray(model.positions, dtype=float)[indices]
        targets = np.asarray(self.targets, dtype=float)
        expected = (len(self.atom_ids), 3)
        if targets.shape != expected:
            raise ConstraintError(
                f"fixed-atom targets have shape {targets.shape}, expected {expected}"
            )
        return targets

    def residual(self, model: "KinematicModel", state: KinematicState) -> np.ndarray:
        """Position residual of every anchored atom, in Angstrom."""
        indices = _atom_indices(model, self.atom_ids)
        current = _flat_positions(model, state)[indices]
        return (current - self._targets(model)).reshape(-1)

    def jacobian(
        self, model: "KinematicModel", state: KinematicState
    ) -> np.ndarray | None:
        """Analytic translation/rotation derivatives of the anchored positions."""
        indices = _atom_indices(model, self.atom_ids)
        blocks = _spatial_jacobian(model, state)[indices]
        return blocks.reshape(3 * len(indices), blocks.shape[-1])

    def describe(self) -> str:
        return f"fixed atoms {list(self.atom_ids)} within {self.tolerance:.1e} A"


@dataclass(frozen=True)
class DistanceConstraint:
    """One atom-pair distance (optionally with a periodic image offset).

    Supply ``target`` for an equality constraint, or ``bounds=(min, max)`` for
    an inequality pair ``(d - min >= 0, max - d >= 0)``. Units: Angstrom.
    """

    atom_id_a: str
    atom_id_b: str
    tolerance: float
    target: float | None = None
    bounds: tuple[float, float] | None = None
    image_shift: tuple[int, int, int] = (0, 0, 0)
    name: str = "distance"

    def __post_init__(self) -> None:
        from .observables import AtomDistance, ObservableError

        if (self.target is None) == (self.bounds is None):
            raise ConstraintError(
                "DistanceConstraint needs exactly one of target or bounds"
            )
        if self.bounds is not None and self.bounds[0] >= self.bounds[1]:
            raise ConstraintError("distance bounds must be non-empty")
        try:
            observable = AtomDistance(self.atom_id_a, self.atom_id_b, self.image_shift)
        except (ObservableError, TypeError) as exc:
            raise ConstraintError(str(exc)) from exc
        object.__setattr__(self, "image_shift", observable.image_shift)

    @property
    def kind(self) -> ConstraintKind:
        return (
            ConstraintKind.EQUALITY
            if self.target is not None
            else ConstraintKind.INEQUALITY
        )

    @property
    def units(self) -> tuple[str, ...]:
        return ("A",) if self.target is not None else ("A", "A")

    @property
    def tolerances(self) -> tuple[float, ...]:
        count = 1 if self.target is not None else 2
        return tuple(float(self.tolerance) for _ in range(count))

    def labels(self) -> Sequence[str]:
        pair = f"{self.atom_id_a}-{self.atom_id_b}"
        if self.target is not None:
            return (f"distance({pair})",)
        return (f"min_distance({pair})", f"max_distance({pair})")

    def _observation(self, geometry):
        """Evaluate the shared distance observable on the current state.

        The declared ``image_shift`` is authoritative and is applied to atom
        ``b`` as ``m @ L(q)``: the integer triple is fixed by the declaration
        (the codebase convention of ``BondRecord.right_image_shift``), while
        its Cartesian image follows the **state** lattice
        (:func:`~molcrys_kit.kinematics.forward.current_lattice`), which is the
        reference lattice when the model has no cell slot. The shortest-image
        convention is never substituted for the declaration.
        """
        from .observables import AtomDistance, ObservableError

        observable = AtomDistance(self.atom_id_a, self.atom_id_b, self.image_shift)
        try:
            distance = float(observable.value(geometry)[0])
        except ObservableError as exc:
            raise ConstraintError(str(exc)) from exc
        if distance <= _DEGENERATE_LENGTH_A:
            raise ConstraintError(
                f"distance {self.atom_id_a}-{self.atom_id_b} is zero; its "
                "gradient is undefined"
            )
        return observable, geometry, distance

    def residual(self, model: "KinematicModel", state: KinematicState) -> np.ndarray:
        """Distance residual(s) including the declared image offset."""
        from .observables import GeometrySnapshot

        return self._residual_from_snapshot(GeometrySnapshot.from_state(model, state))

    def _residual_from_snapshot(self, geometry):
        _observable, _geometry, distance = self._observation(geometry)
        if self.target is not None:
            return np.array([distance - float(self.target)], dtype=float)
        assert self.bounds is not None
        lower, upper = float(self.bounds[0]), float(self.bounds[1])
        return np.array([distance - lower, upper - distance], dtype=float)

    def jacobian(
        self, model: "KinematicModel", state: KinematicState
    ) -> np.ndarray | None:
        """Analytic derivatives including image motion under cell strain."""
        from .forward import tangent_slices
        from .observables import GeometrySnapshot, ObservableError

        observable, geometry, _distance = self._observation(GeometrySnapshot.from_state(model, state))
        try:
            cotangent = observable.vjp(geometry, np.ones(1))
        except ObservableError as exc:
            raise ConstraintError(str(exc)) from exc
        gradient = model.vjp(state, cotangent.positions)
        if (
            model.layout.cell is not None
            and cotangent.lattice is not None
            and np.any(cotangent.lattice)
        ):
            chart = model.layout.cell.chart
            strain = state.values[model.layout.slice_for("cell")]
            block = tangent_slices(model)["cell"]
            for index, direction in enumerate(np.eye(chart.size)):
                lattice_step = chart.jvp(strain, direction)
                gradient[block.start + index] += np.sum(
                    cotangent.lattice * lattice_step
                )
        if self.target is not None:
            return gradient.reshape(1, gradient.shape[0])
        return np.vstack([gradient, -gradient])

    def describe(self) -> str:
        what = (
            f"= {self.target:.4f} A" if self.target is not None else f"in {self.bounds}"
        )
        image = (
            f" image={self.image_shift} -> m @ L(q) on the state lattice"
            if any(int(value) != 0 for value in self.image_shift)
            else ""
        )
        return f"distance {self.atom_id_a}-{self.atom_id_b} {what}{image}"


@dataclass(frozen=True)
class RingClosureConstraint:
    """Minimal closure set for one cut ring bond.

    ``atom_ids`` is the ring order, ``cut_bond`` the index pair ``(i, i+1)``
    whose bond was cut. Residuals: the cut-bond length in Angstrom and the two
    adjacent bond angles in radians. Chirality of the ring atoms is reported as
    a separate diagnostic by the M3 validation report, never as a proof of
    closure. A ring that this set cannot close is refused, not approximated.
    """

    atom_ids: tuple[str, ...]
    cut_bond: tuple[int, int]
    tolerance_position_A: float
    tolerance_angle_rad: float
    target: tuple[float, float, float] | None = None
    name: str = "ring_closure"

    def __post_init__(self) -> None:
        if len(self.atom_ids) < 4:
            raise ConstraintError("ring closure needs at least four ring atoms")
        first, second = self.cut_bond
        if not (0 <= first < len(self.atom_ids) and 0 <= second < len(self.atom_ids)):
            raise ConstraintError("cut_bond indices are outside the ring order")

    @property
    def kind(self) -> ConstraintKind:
        return ConstraintKind.EQUALITY

    @property
    def units(self) -> tuple[str, ...]:
        return ("A", "rad", "rad")

    @property
    def tolerances(self) -> tuple[float, ...]:
        return (
            float(self.tolerance_position_A),
            float(self.tolerance_angle_rad),
            float(self.tolerance_angle_rad),
        )

    def labels(self) -> Sequence[str]:
        return ("cut_bond_length", "angle_at_first", "angle_at_second")

    def _values(
        self, model: "KinematicModel", state: KinematicState
    ) -> tuple[float, float, float]:
        indices = _atom_indices(model, self.atom_ids)
        return _ring_closure_values(
            _flat_positions(model, state), indices, self.cut_bond
        )

    def _target_values(self, model: "KinematicModel") -> tuple[float, float, float]:
        if self.target is not None:
            values = tuple(float(value) for value in self.target)
            if len(values) != 3:
                raise ConstraintError(
                    "ring closure target must be (length, angle_a, angle_b)"
                )
            return values  # type: ignore[return-value]
        indices = _atom_indices(model, self.atom_ids)
        return _ring_closure_values(
            np.asarray(model.positions, dtype=float), indices, self.cut_bond
        )

    def residual(self, model: "KinematicModel", state: KinematicState) -> np.ndarray:
        """Closure residuals ``(length, angle_a, angle_b)``."""
        achieved = np.array(self._values(model, state), dtype=float)
        return achieved - np.array(self._target_values(model), dtype=float)

    def jacobian(
        self, model: "KinematicModel", state: KinematicState
    ) -> np.ndarray | None:
        """Closure derivatives, or ``None`` for the central-difference fallback.

        The length row has the same closed form as :class:`DistanceConstraint`,
        but the two angle rows would need hand-derived spherical-derivative
        chains. Returning ``None`` keeps the whole closure set on one consistent
        central-difference fallback through :func:`constraint_jacobian`; the
        tests verify that fallback against a finite difference of the residual.
        """
        return None

    def describe(self) -> str:
        return (
            f"ring closure over {len(self.atom_ids)} atoms, cut bond "
            f"{self.cut_bond} of {self.name}"
        )


@lru_cache(maxsize=128)
def _metric_projection(rotation_values: tuple[float, ...]) -> np.ndarray:
    """Independent coordinates of the linear metric-invariance equations."""
    rotation = np.asarray(rotation_values, dtype=float).reshape(3, 3)
    basis = []
    for row, col in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
        value = np.zeros((3, 3))
        value[row, col] = value[col, row] = 1.0
        basis.append(value)
    operator = np.column_stack(
        [(rotation.T @ value @ rotation - value).reshape(-1) for value in basis]
    )
    left, singular, _ = np.linalg.svd(operator, full_matrices=False)
    threshold = np.finfo(float).eps * max(operator.shape) * max(1.0, singular[0])
    rank = int(np.count_nonzero(singular > threshold))
    result = left[:, :rank].T.copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class SymmetryCouplingConstraint:
    """Crystallographic group action coupling two declared body sets.

    ``pairs`` maps a source atom id to a target atom id whose position must
    equal the operation applied to the source position (plus ``image_shifts``).
    The operation is a
    :class:`~molcrys_kit.structures.symmetry.FractionalAffineOperation`; an
    improper operation is never replaced by a proper rotation - it is applied
    as declared, and its determinant is part of the provenance. By default the
    operation must be a verifiable crystallographic affine operation and the
    state lattice must preserve its metric. Set ``crystallographic=False`` to
    use an opaque callable as a general geometric coupling; it then makes no
    crystallographic symmetry claim. ``metric_tolerance`` bounds the metric
    residual in A^2: each of its independent components uses this tolerance
    divided by the square root of their count, so acceptance bounds the full
    Frobenius norm as well. This verifies one operation and the declared pairs,
    not closure of a complete space group.
    """

    pairs: tuple[tuple[str, str], ...]
    operation: object
    tolerance: float
    image_shifts: tuple[tuple[int, int, int], ...] = ()
    name: str = "symmetry_coupling"
    crystallographic: bool = True
    metric_tolerance: float = AFFINE_METRIC_TOLERANCE

    def __post_init__(self) -> None:
        if not self.crystallographic and self.name == "symmetry_coupling":
            object.__setattr__(self, "name", "geometric_coupling")

    def _crystal_operation(self):
        from ..structures.symmetry import FractionalAffineOperation

        operation = self.operation
        if isinstance(operation, FractionalAffineOperation):
            return operation
        if isinstance(operation, (tuple, list)) and len(operation) == 2:
            try:
                return FractionalAffineOperation(operation[0], operation[1])
            except (TypeError, ValueError) as exc:
                raise ConstraintError(
                    f"invalid crystallographic operation: {exc}"
                ) from exc
        raise ConstraintError(
            "crystallographic symmetry requires a verifiable fractional affine "
            "operation; use crystallographic=False for a general geometric coupling"
        )

    def _metric_rows(self) -> np.ndarray:
        if not self.crystallographic:
            return np.zeros((0, 9), dtype=float)
        if not np.isfinite(self.metric_tolerance) or self.metric_tolerance <= 0:
            raise ConstraintError("metric_tolerance must be finite and positive")
        rotation = self._crystal_operation().rotation
        return _metric_projection(tuple(float(value) for value in rotation.reshape(-1)))

    @property
    def kind(self) -> ConstraintKind:
        return ConstraintKind.EQUALITY

    @property
    def units(self) -> tuple[str, ...]:
        return ("A",) * (3 * len(self.pairs)) + ("A^2",) * len(self._metric_rows())

    @property
    def tolerances(self) -> tuple[float, ...]:
        count = len(self._metric_rows())
        metric_tol = float(self.metric_tolerance) / np.sqrt(count) if count else 0.0
        return (float(self.tolerance),) * (3 * len(self.pairs)) + (metric_tol,) * count

    def labels(self) -> Sequence[str]:
        labels = tuple(
            f"map({source}->{target})[{axis}]"
            for source, target in self.pairs
            for axis in ("x", "y", "z")
        )
        return labels + tuple(
            f"lattice_metric[{i}]" for i in range(len(self._metric_rows()))
        )

    def _shifts(self) -> tuple[tuple[int, int, int], ...]:
        """One integer image shift per declared pair."""
        if not self.image_shifts:
            return tuple((0, 0, 0) for _ in self.pairs)
        if len(self.image_shifts) != len(self.pairs):
            raise ConstraintError(
                f"symmetry coupling declares {len(self.image_shifts)} image "
                f"shifts for {len(self.pairs)} pairs"
            )
        shifts = []
        for shift in self.image_shifts:
            try:
                valid = len(shift) == 3 and all(
                    isinstance(value, Integral)
                    and not isinstance(value, (bool, np.bool_))
                    for value in shift
                )
            except TypeError:
                valid = False
            if not valid:
                raise ConstraintError("symmetry image shifts must be integer triples")
            shifts.append(tuple(int(value) for value in shift))
        return tuple(shifts)

    def _operation(self):
        """Resolve the declared operation into a fractional affine map.

        Crystallographic mode accepts a ``FractionalAffineOperation`` or a
        ``(matrix, translation)`` pair validated by that class. General
        geometric mode additionally supports, in order of precedence:

        * anything exposing ``apply(fractional, wrap=False)`` - this is what
          :class:`~molcrys_kit.structures.symmetry.FractionalAffineOperation`
          provides, and it is applied verbatim (an improper operation keeps its
          negative determinant);
        * a callable taking ``(3,)`` fractional coordinates and returning ``(3,)``;
        * a pair ``(matrix, translation)`` interpreted in the column convention
          ``f' = W f + w`` of the structures layer.

        A rotation-only row matrix is never reinterpreted, so no improper
        operation is silently converted into a proper rotation.
        """
        operation = self.operation
        if self.crystallographic:
            return self._crystal_operation().apply
        applier = getattr(operation, "apply", None)
        if callable(applier):
            return applier
        if callable(operation):
            return operation
        if isinstance(operation, (tuple, list)) and len(operation) == 2:
            matrix = np.asarray(operation[0], dtype=float)
            translation = np.asarray(operation[1], dtype=float)
            if matrix.shape != (3, 3) or translation.shape != (3,):
                raise ConstraintError(
                    "symmetry operation pair must be a (3, 3) matrix and a (3,) "
                    "translation"
                )

            def affine(
                fractional: np.ndarray,
                *,
                _matrix: np.ndarray = matrix,
                _translation: np.ndarray = translation,
            ) -> np.ndarray:
                return np.asarray(fractional, dtype=float) @ _matrix.T + _translation

            return affine
        raise ConstraintError(
            "symmetry coupling needs an operation with apply(), a callable, or a "
            "(matrix, translation) pair"
        )

    def residual(self, model: "KinematicModel", state: KinematicState) -> np.ndarray:
        """Per-pair Euclidean residual and independent metric residuals.

        Both the fractional conversion of the source position, the Cartesian
        image of the declared integer shift and the back-conversion of the
        mapped fractional coordinate use the **state** lattice
        (:func:`~molcrys_kit.kinematics.forward.current_lattice`): the operation
        acts on the fractional coordinates of the strained cell, so a bounded
        cell-strain slot keeps the declared coupling in one convention. A model
        without a cell slot reports its reference lattice, which leaves the
        fixed-cell case unchanged. In crystallographic mode, independent
        components of ``W.T @ (L @ L.T) @ W - L @ L.T`` are appended in A^2.
        """
        lattice = current_lattice(model, state)
        if lattice is None:
            raise ConstraintError(
                "symmetry coupling needs a periodic model with a lattice"
            )
        lattice = np.asarray(lattice, dtype=float)
        if self.crystallographic and not all(model.pbc):
            raise ConstraintError(
                "crystallographic symmetry requires three periodic axes"
            )
        shifts = self._shifts()
        if any(
            value and not periodic
            for shift in shifts
            for value, periodic in zip(shift, model.pbc)
        ):
            raise ConstraintError("image shifts must be zero on non-periodic axes")
        inverse = np.linalg.inv(lattice)
        indices = _atom_indices(
            model, tuple(atom_id for pair in self.pairs for atom_id in pair)
        )
        positions = _flat_positions(model, state)
        apply_operation = self._operation()
        residuals = np.zeros((len(self.pairs), 3), dtype=float)
        for row, ((source, target), shift) in enumerate(zip(self.pairs, shifts)):
            source_index = indices[2 * row]
            target_index = indices[2 * row + 1]
            source_fractional = positions[source_index] @ inverse
            mapped = np.asarray(
                apply_operation(np.asarray(source_fractional, dtype=float)),
                dtype=float,
            ).reshape(3)
            image = np.asarray(shift, dtype=float) @ lattice
            residuals[row] = positions[target_index] - (mapped @ lattice + image)
        positional = residuals.reshape(-1)
        if not self.crystallographic:
            return positional
        rotation = self._crystal_operation().rotation
        metric = lattice @ lattice.T
        difference = rotation.T @ metric @ rotation - metric
        metric_residual = self._metric_rows() @ difference.reshape(-1)
        return np.concatenate((positional, metric_residual))

    def jacobian(
        self, model: "KinematicModel", state: KinematicState
    ) -> np.ndarray | None:
        """Coupling derivatives, or ``None`` for the central-difference fallback.

        The operation is an opaque callable, so its derivative is not available
        analytically. Returning ``None`` keeps the declared operation applied
        exactly as written instead of assuming a linearisation.
        """
        return None

    def describe(self) -> str:
        determinant = getattr(self.operation, "determinant", None)
        label = (
            "crystallographic symmetry"
            if self.crystallographic
            else "general geometric coupling"
        )
        return (
            f"{label} of {len(self.pairs)} pairs "
            f"(operation det={determinant}, fractional map and image offsets "
            "in the state lattice L(q))"
        )


def ring_closure_constraints(
    model: "KinematicModel",
    ring_atom_ids: Sequence[str],
    *,
    cut_bond: tuple[int, int] | None = None,
    tolerance_position_A: float | None = None,
    tolerance_angle_rad: float | None = None,
) -> tuple[RingClosureConstraint, ...]:
    """Build the minimal closure constraint for one cut ring bond.

    Returns a single :class:`RingClosureConstraint`. The helper exists so M3 and
    callers share the same target extraction from the reference state; a ring
    whose declared atoms are not a single cycle is refused.
    """
    ring = tuple(str(atom_id) for atom_id in ring_atom_ids)
    if len(set(ring)) != len(ring):
        raise ConstraintError("ring closure atom ids must be distinct")
    indices = _atom_indices(model, ring)
    members = set(indices)
    component_index = None
    for component in model.view.components:
        if members <= set(component.global_indices):
            component_index = component.index
            break
    if component_index is None:
        raise ConstraintError(
            "ring closure atoms must belong to one component of the model"
        )

    graph = model.view.component_graph(component_index)
    local_of = {
        global_index: local
        for local, global_index in enumerate(
            model.view.components[component_index].global_indices
        )
    }
    if not members <= set(local_of):
        raise ConstraintError("ring closure atom ids do not resolve to the graph")
    local_ring = [local_of[index] for index in indices]

    import networkx as nx

    induced = graph.subgraph(local_ring)
    degrees = dict(induced.degree())
    if any(degrees[node] != 2 for node in local_ring):
        raise ConstraintError(
            "ring closure atoms must form one cycle; each atom needs exactly two "
            f"ring neighbours, got degrees {sorted(degrees.values())}"
        )
    if not nx.is_connected(induced):
        raise ConstraintError(
            "ring closure atoms form more than one ring; a single closure "
            "constraint cannot represent it"
        )

    pair = (0, len(ring) - 1) if cut_bond is None else cut_bond
    first, second = int(pair[0]), int(pair[1])
    if first == second or not (0 <= first < len(ring) and 0 <= second < len(ring)):
        raise ConstraintError("cut_bond indices are outside the ring order")
    gap = abs(first - second) % len(ring)
    if gap not in (1, len(ring) - 1):
        raise ConstraintError(
            "cut_bond must join two consecutive ring atoms; a non-adjacent pair "
            "would not close the cycle"
        )

    constraint = RingClosureConstraint(
        atom_ids=ring,
        cut_bond=(first, second),
        tolerance_position_A=float(
            model.tolerances.constraint_position_A
            if tolerance_position_A is None
            else tolerance_position_A
        ),
        tolerance_angle_rad=float(
            model.tolerances.constraint_angle_rad
            if tolerance_angle_rad is None
            else tolerance_angle_rad
        ),
    )
    # The target is extracted now, from the model's reference state, so callers
    # cannot accidentally close the ring onto a deformed current state.
    constraint.residual(model, model.reference_state())
    return (constraint,)


__all__ = [
    "ConstraintKind",
    "ConstraintResidual",
    "DistanceConstraint",
    "FixedAtomsConstraint",
    "KinematicConstraint",
    "RingClosureConstraint",
    "SymmetryCouplingConstraint",
    "constraint_jacobian",
    "constraint_residuals",
    "constraints_satisfied",
    "evaluate_constraint",
    "ring_closure_constraints",
]
