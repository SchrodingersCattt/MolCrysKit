"""Central tolerance classes for the kinematic layer.

Tolerance classes are deliberately separate (see ``docs/kinematics.md``,
section 5): an analytic rigid fixture, a real endpoint fit and an iterative
closure solve have different meaning and different units, and collapsing them
into one number hides which contract was met. Every report carries the
achieved residual next to the tolerance it was compared with.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from math import isfinite
from numbers import Real

from ..constants.config import (
    KINEMATICS_CONSTRAINT_ANGLE_TOL_RAD,
    KINEMATICS_CONSTRAINT_POSITION_TOL_A,
    KINEMATICS_DERIVATIVE_REL_TOL,
    KINEMATICS_FIT_POSITION_TOL_A,
    KINEMATICS_POSITION_TOL_A,
    KINEMATICS_RECONSTRUCTION_TOL_A,
    KINEMATICS_RIGID_POSITION_TOL_A,
)
from .errors import KinematicError


@dataclass(frozen=True)
class KinematicTolerances:
    """Named finite, non-negative tolerances used across the kinematic layer."""

    #: Analytic ``SO(3)``/``SE(3)`` fixtures and exact rigid FK targets.
    rigid_position_A: float = KINEMATICS_RIGID_POSITION_TOL_A
    #: General FK agreement and state round-trip checks.
    position_A: float = KINEMATICS_POSITION_TOL_A
    #: Endpoint fit acceptance; user-configurable, unit-aware.
    fit_position_A: float = KINEMATICS_FIT_POSITION_TOL_A
    #: Hard equality/inequality residual in Angstrom.
    constraint_position_A: float = KINEMATICS_CONSTRAINT_POSITION_TOL_A
    #: Hard angular residual in radians.
    constraint_angle_rad: float = KINEMATICS_CONSTRAINT_ANGLE_TOL_RAD
    #: Agreement between analytic tangent blocks and central differences.
    derivative_rel: float = KINEMATICS_DERIVATIVE_REL_TOL
    #: Flexible-body attachment and local-mode reconstruction.
    reconstruction_position_A: float = KINEMATICS_RECONSTRUCTION_TOL_A

    def __post_init__(self) -> None:
        _validate_tolerances(self)

    def with_overrides(self, **overrides: float) -> "KinematicTolerances":
        """Return a copy with selected tolerance classes replaced."""
        unknown = set(overrides) - set(self.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown tolerance classes: {sorted(unknown)}")
        return replace(self, **overrides)


def _validate_tolerances(tolerances: KinematicTolerances) -> None:
    """Reject corrupted instances as well as invalid newly constructed ones."""
    for item in fields(KinematicTolerances):
        value = getattr(tolerances, item.name)
        try:
            valid = (
                isinstance(value, Real)
                and not isinstance(value, bool)
                and isfinite(float(value))
                and value >= 0
            )
        except (OverflowError, TypeError, ValueError):
            valid = False
        if not valid:
            raise KinematicError(
                f"kinematic tolerance {item.name} must be finite and non-negative"
            )


DEFAULT_TOLERANCES = KinematicTolerances()


__all__ = ["DEFAULT_TOLERANCES", "KinematicTolerances"]
