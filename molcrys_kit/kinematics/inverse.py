"""Endpoint fitting: strict rigid fits, bounded flexibility and refusals.

The fitting layer answers one question: *can the declared model represent this
target within tolerance?* It never adds an implicit Cartesian residual, never
snaps endpoints, and never treats optimizer convergence as representation.

Hierarchical strategy (see ``docs/kinematics.md``, section 6):

1. resolve the atom mapping between the model's reference atoms and the target;
2. fit each root pose from its owned atoms (``SO(3)`` + translation, or
   unwrapped fractional translation for a periodic root);
3. fit each joint coordinate on its own one-dimensional chart along the
   parent-to-child chain, fixing the attachment geometry rather than blending
   coordinates;
4. fit bounded local modes by constrained least squares inside their declared
   bounds;
5. optionally refine the whole vector with a constrained nonlinear least
   squares step, then verify reconstruction residuals independently.

The result always reports per-body residuals, the global worst atom
displacement, the achieved local displacements and a typed reason. ``strict``
refuses a fit whose worst residual exceeds the tolerance; refusing is a
successful outcome, not an error path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from .coordinates import KinematicState
from .errors import EndpointRepresentationError, KinematicError
from .model import EndpointPolicy

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .constraints import KinematicConstraint
    from .model import KinematicModel


class FitStatus(str, Enum):
    """Outcome class of a fit."""

    REPRESENTABLE = "representable"
    RESIDUAL_EXCEEDS_TOLERANCE = "residual_exceeds_tolerance"
    INFEASIBLE_CONSTRAINTS = "infeasible_constraints"
    UNSUPPORTED_TARGET = "unsupported_target"
    APPROXIMATE = "approximate"


@dataclass(frozen=True, eq=False)
class FitResiduals:
    """Residual report of one fitted state against one target."""

    per_body_A: Mapping[str, float] = field(default_factory=dict)
    per_atom_A: np.ndarray = field(default_factory=lambda: np.zeros(0))
    max_atom_A: float = 0.0
    rms_A: float = 0.0
    global_A: float = 0.0
    local_displacement_A: Mapping[str, float] = field(default_factory=dict)
    attachment_A: float = 0.0

    def summary(self) -> str:
        """One-line report with the worst body and the global residual."""
        worst_body = max(
            self.per_body_A.items(), key=lambda item: item[1], default=("n/a", 0.0)
        )
        return (
            f"max atom {self.max_atom_A:.3e} A, rms {self.rms_A:.3e} A, "
            f"global {self.global_A:.3e} A, worst body {worst_body[0]} "
            f"({worst_body[1]:.3e} A), max local displacement "
            f"{max(self.local_displacement_A.values(), default=0.0):.3e} A"
        )


@dataclass(frozen=True, eq=False)
class FitResult:
    """One fitted endpoint under a declared policy."""

    model: "KinematicModel"
    state: KinematicState
    policy: EndpointPolicy
    status: FitStatus
    residuals: FitResiduals
    reconstructed: np.ndarray
    tolerance_A: float
    mapping: Mapping[str, str] = field(default_factory=dict)
    constraint_reports: tuple[Any, ...] = ()
    reason: str = ""
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        """True when the fit both reconstructs and satisfies hard constraints."""
        if self.status not in {FitStatus.REPRESENTABLE, FitStatus.APPROXIMATE}:
            return False
        return not any(
            getattr(report, "violated", lambda: False)()
            for report in self.constraint_reports
        )

    @property
    def approximate(self) -> bool:
        """True for an explicitly labelled approximate (bounded approximation)."""
        return self.status is FitStatus.APPROXIMATE

    def require_representable(self, *, other: "FitResult | None" = None) -> "FitResult":
        """Raise :class:`EndpointRepresentationError` unless accepted."""
        if not self.accepted:
            if other is None:
                raise EndpointRepresentationError(self)
            raise EndpointRepresentationError(self, other)
        return self

    def positions(self) -> np.ndarray:
        """Reconstructed Cartesian positions ``(N, 3)``."""
        return np.array(self.reconstructed, dtype=float, copy=True)

    def summary(self) -> str:
        """One-line report used by callers and tests."""
        return (
            f"FitResult(policy={self.policy.value}, status={self.status.value}, "
            f"tol={self.tolerance_A:.1e} A, {self.residuals.summary()})"
        )


def resolve_atom_mapping(
    model: "KinematicModel",
    target: Any,
    mapping: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Resolve model atom ids to target atom ids.

    Explicit mappings win and are validated (unknown sources, duplicates and
    missing atoms are typed errors). Without an explicit mapping, atoms are
    matched by stable ``mck_atom_id``; a target without stable ids is matched by
    order and the choice is recorded in the fit diagnostics. Element mismatch
    is refused, never silently reordered.
    """
    raise NotImplementedError("M2: endpoint fitting is implemented in milestone M2")


def fit_state(
    model: "KinematicModel",
    target: Any,
    *,
    mapping: Mapping[str, str] | None = None,
    strict: bool = True,
    tolerance: float | None = None,
    policy: EndpointPolicy | str | None = None,
    reference_state: KinematicState | None = None,
    constraints: Sequence["KinematicConstraint"] = (),
    max_iterations: int = 200,
    refine: bool = True,
) -> FitResult:
    """Fit generalized coordinates of ``model`` to a target structure.

    ``target`` may be a structure (``MolecularCrystal``/``CrystalMolecule``/
    ``Atoms``) or an explicit ``(atom_ids, positions)`` pair. ``strict=True``
    refuses a residual above ``tolerance`` (default: the model's
    ``fit_position_A`` class) instead of returning a silently corrected state.

    The returned :class:`FitResult` always contains the fitted state, the
    reconstructed positions, the full residual report and a typed status; an
    invalid constraint set produces ``FitStatus.INFEASIBLE_CONSTRAINTS`` with
    independently evaluated constraint reports rather than a converged state.
    """
    raise NotImplementedError("M2: endpoint fitting is implemented in milestone M2")


def fit_reference(model: "KinematicModel") -> FitResult:
    """Fit the model's own reference structure (a no-op representability check).

    Useful as a contract test: a correctly built rigid model returns
    ``FitStatus.REPRESENTABLE`` with a residual at the analytic rigid tolerance.
    """
    raise NotImplementedError("M2: endpoint fitting is implemented in milestone M2")


def require_endpoints(*results: FitResult) -> tuple[FitResult, ...]:
    """Raise :class:`EndpointRepresentationError` unless every result is accepted."""
    for result in results:
        if not result.accepted:
            raise EndpointRepresentationError(*results)
    return tuple(results)


def endpoint_representation_error(result: FitResult) -> KinematicError:
    """Return the typed error a caller should raise for a refused endpoint."""
    return EndpointRepresentationError(result)


__all__ = [
    "FitResiduals",
    "FitResult",
    "FitStatus",
    "fit_reference",
    "fit_state",
    "require_endpoints",
    "resolve_atom_mapping",
]
