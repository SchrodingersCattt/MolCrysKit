"""Constraint protocol: equality, inequality and diagnostic observations.

Semantics are fixed by ``docs/kinematics.md`` (section 7):

* equality constraints require ``C(q) = 0``;
* inequality constraints require ``g(q) >= 0``;
* diagnostics are reported and never enforced;
* hard constraints are verified independently on accepted samples - optimizer
  convergence or a small penalty value is never accepted as satisfaction;
* residuals carry per-component units and tolerances, so a mixed-unit closure
  set is reported honestly instead of being collapsed into one norm.

Ring-specific solvers stay in #118. This module provides the generic protocol
plus the minimal closure set (one length, two angles, one chirality
diagnostic); fused, spiro and bridged systems that the declared set cannot
solve are refused rather than approximated.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Protocol, Sequence, runtime_checkable

import numpy as np

from .coordinates import KinematicState
from .errors import ConstraintError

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
        residuals = np.array(self.residuals, dtype=float, copy=True)
        residuals.setflags(write=False)
        object.__setattr__(self, "residuals", residuals)
        if len(self.units) != residuals.size:
            raise ConstraintError(
                f"constraint {self.name!r} declares {len(self.units)} units for "
                f"{residuals.size} residuals"
            )
        if len(self.tolerances) != residuals.size:
            raise ConstraintError(
                f"constraint {self.name!r} declares {len(self.tolerances)} "
                f"tolerances for {residuals.size} residuals"
            )
        if self.labels and len(self.labels) != residuals.size:
            raise ConstraintError(
                f"constraint {self.name!r} declares {len(self.labels)} labels for "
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
    raw = np.asarray(constraint.residual(model, state), dtype=float).reshape(-1)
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
    return tuple(evaluate_constraint(model, state, item) for item in constraints)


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
    analytic = constraint.jacobian(model, state)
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

    def residual(self, model: "KinematicModel", state: KinematicState) -> np.ndarray:
        """Position residual of every anchored atom, in Angstrom."""
        raise NotImplementedError("M2: constraints are implemented in milestone M2")

    def jacobian(
        self, model: "KinematicModel", state: KinematicState
    ) -> np.ndarray | None:
        """Analytic translation/rotation derivatives of the anchored positions."""
        raise NotImplementedError("M2: constraints are implemented in milestone M2")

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
        if (self.target is None) == (self.bounds is None):
            raise ConstraintError(
                "DistanceConstraint needs exactly one of target or bounds"
            )
        if self.bounds is not None and self.bounds[0] >= self.bounds[1]:
            raise ConstraintError("distance bounds must be non-empty")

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

    def residual(self, model: "KinematicModel", state: KinematicState) -> np.ndarray:
        """Distance residual(s) including the declared image offset."""
        raise NotImplementedError("M2: constraints are implemented in milestone M2")

    def jacobian(
        self, model: "KinematicModel", state: KinematicState
    ) -> np.ndarray | None:
        """Analytic distance derivatives."""
        raise NotImplementedError("M2: constraints are implemented in milestone M2")

    def describe(self) -> str:
        what = (
            f"= {self.target:.4f} A" if self.target is not None else f"in {self.bounds}"
        )
        return f"distance {self.atom_id_a}-{self.atom_id_b} {what} image={self.image_shift}"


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

    def residual(self, model: "KinematicModel", state: KinematicState) -> np.ndarray:
        """Closure residuals ``(length, angle_a, angle_b)``."""
        raise NotImplementedError("M2: constraints are implemented in milestone M2")

    def jacobian(
        self, model: "KinematicModel", state: KinematicState
    ) -> np.ndarray | None:
        """Closure derivatives, or ``None`` for the central-difference fallback."""
        raise NotImplementedError("M2: constraints are implemented in milestone M2")

    def describe(self) -> str:
        return (
            f"ring closure over {len(self.atom_ids)} atoms, cut bond "
            f"{self.cut_bond} of {self.name}"
        )


@dataclass(frozen=True)
class SymmetryCouplingConstraint:
    """Crystallographic group action coupling two declared body sets.

    ``pairs`` maps a source atom id to a target atom id whose position must
    equal the operation applied to the source position (plus ``image_shifts``).
    The operation is a
    :class:`~molcrys_kit.structures.symmetry.FractionalAffineOperation`; an
    improper operation is never replaced by a proper rotation - it is applied
    as declared, and its determinant is part of the provenance.
    """

    pairs: tuple[tuple[str, str], ...]
    operation: object
    tolerance: float
    image_shifts: tuple[tuple[int, int, int], ...] = ()
    name: str = "symmetry_coupling"

    @property
    def kind(self) -> ConstraintKind:
        return ConstraintKind.EQUALITY

    @property
    def units(self) -> tuple[str, ...]:
        return tuple("A" for _ in self.pairs for _ in range(3))

    @property
    def tolerances(self) -> tuple[float, ...]:
        return tuple(float(self.tolerance) for _ in self.pairs for _ in range(3))

    def labels(self) -> Sequence[str]:
        return tuple(
            f"map({source}->{target})[{axis}]"
            for source, target in self.pairs
            for axis in ("x", "y", "z")
        )

    def residual(self, model: "KinematicModel", state: KinematicState) -> np.ndarray:
        """Per-pair Euclidean coupling residual in Angstrom."""
        raise NotImplementedError("M2: constraints are implemented in milestone M2")

    def jacobian(
        self, model: "KinematicModel", state: KinematicState
    ) -> np.ndarray | None:
        """Coupling derivatives, or ``None`` for the central-difference fallback."""
        raise NotImplementedError("M2: constraints are implemented in milestone M2")

    def describe(self) -> str:
        determinant = getattr(self.operation, "determinant", None)
        return (
            f"symmetry coupling of {len(self.pairs)} pairs "
            f"(operation det={determinant})"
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
    raise NotImplementedError(
        "M2: ring closure helpers are implemented in milestone M2"
    )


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
