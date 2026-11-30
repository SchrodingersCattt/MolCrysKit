"""Typed failures of the kinematic layer.

Every failure mode of ``molcrys_kit.kinematics`` is a distinct exception so
callers can branch on *why* a structure, endpoint or path was refused instead
of parsing messages. Failure to find a path is never a proof that no path
exists, and an unsupported input is never reported as an infeasible one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .inverse import FitResult


class KinematicError(Exception):
    """Base class for every kinematic-layer failure."""


class KinematicModelError(KinematicError):
    """A model could not be constructed or validated."""


class UnsupportedStructureError(KinematicModelError):
    """The supplied structure is outside the supported scope.

    Examples: an infinite covalent or coordination network, an empty
    selection, or a periodic rank the layer does not represent.
    """


class DecompositionError(KinematicModelError):
    """Ownership, connectivity or joint decoration is inconsistent."""


class EndpointRepresentationError(KinematicError):
    """The declared model cannot represent an endpoint within tolerance.

    Carries the two :class:`~molcrys_kit.kinematics.inverse.FitResult` objects
    so callers can inspect the achieved residuals and per-body reasons.
    """

    def __init__(self, *results: "FitResult", message: str | None = None) -> None:
        self.results: tuple["FitResult", ...] = tuple(results)
        if message is None:
            details = "; ".join(
                f"{result.policy}: {result.reason} "
                f"(max {result.residuals.max_atom_A:.3e} A)"
                for result in self.results
            )
            message = f"Endpoint not representable by the declared model: {details}"
        super().__init__(message)


class ConstraintError(KinematicError):
    """A constraint definition is invalid or cannot be evaluated."""


class PathValidationError(KinematicError):
    """A path was rejected by validation.

    The attached report carries every check, its worst sample and the
    tolerance it was compared with.
    """

    def __init__(self, report: object, message: str | None = None) -> None:
        self.report = report
        if message is None:
            failures = getattr(report, "failures", ())
            names: Sequence[str] = tuple(
                getattr(check, "name", str(check)) for check in failures
            )
            message = "Kinematic path failed validation: " + (
                ", ".join(names) if names else "unknown check"
            )
        super().__init__(message)


__all__ = [
    "ConstraintError",
    "DecompositionError",
    "EndpointRepresentationError",
    "KinematicError",
    "KinematicModelError",
    "PathValidationError",
    "UnsupportedStructureError",
]
