"""Optional fixed-topology trajectory optimization (milestone M4).

This module is separately callable and never a prerequisite for using the
core. It minimises a discrete geometric objective over interior states of a
fixed-topology path with frozen endpoints::

    J = w_l * sum_k ||v_k||^2_W0
      + w_s * sum_k ||v_{k+1} - v_k||^2_W0
      + sum_k [ w_d * E_deform(q_k) + w_c * E_contact(f_K(q_k), H_k) ]

Design constraints fixed by ``docs/kinematics.md``:

* the metric `W_0` is a fixed positive geometric weighting in Angstrom units;
  Atloug-equivalent coordinate scaling comes from the diagonal of the induced
  metric ``J^T W_0 J`` so rotations, torsions and translations are comparable
  instead of mixing radians and Angstrom;
* rotation increments use one convention only: the spatial (left-trivialised)
  increment ``omega_k = Log(R_{k+1} R_k^T)^v``, matching the retraction used by
  :func:`~molcrys_kit.kinematics.forward.apply_tangent`;
* first differences, second differences and deformation-from-reference are
  distinct terms; a second-difference penalty alone never limits motion;
* periodic contacts use a frozen pair/image list per inner solve, a smooth
  cutoff with zero derivative at the cutoff, a conservative skin bound and an
  explicit rebuild-and-restart path, and the final path is re-evaluated with the
  authoritative periodic distance routine;
* no local solver proves that no path exists. Statuses distinguish
  convergence, budget exhaustion, model inadequacy and unsupported input.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ..constants.config import KINEMATICS_CONTACT_MIN_SEPARATION_A
from .coordinates import KinematicState
from .errors import KinematicError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .constraints import KinematicConstraint
    from .model import KinematicModel


class SolverStatus(str, Enum):
    """Outcome class of a trajectory solve."""

    CONVERGED = "converged"
    BUDGET_EXHAUSTED = "budget_exhausted"
    INFEASIBLE_CONSTRAINTS = "infeasible_constraints"
    MODEL_INADEQUATE = "model_inadequate"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class SolverBudget:
    """Explicit solver budget; search truncation is always reported."""

    max_iterations: int = 200
    max_pair_list_rebuilds: int = 8
    max_wall_seconds: float | None = None
    convergence_tol: float = 1e-6


@dataclass(frozen=True)
class TrajectoryObjective:
    """Discrete geometric objective with declared weights and screens."""

    reference_weighting: np.ndarray | None = None
    w_length: float = 1.0
    w_smoothness: float = 1.0
    w_deformation: float = 1.0
    w_contact: float = 1.0
    contact_cutoff_A: float = 4.0
    contact_min_separation_A: float = KINEMATICS_CONTACT_MIN_SEPARATION_A
    contact_skin_A: float = 0.5
    graph_distance_exclusion: int | None = 3
    excluded_atom_pairs: tuple[tuple[str, str], ...] = ()
    image_offsets: tuple[tuple[int, int, int], ...] | None = None

    def __post_init__(self) -> None:
        for name in ("w_length", "w_smoothness", "w_deformation", "w_contact"):
            if getattr(self, name) < 0.0:
                raise KinematicError(f"{name} must be non-negative")
        if self.contact_cutoff_A <= 0.0:
            raise KinematicError("contact_cutoff_A must be positive")
        if self.contact_min_separation_A <= 0.0:
            raise KinematicError("contact_min_separation_A must be positive")
        if self.contact_skin_A <= 0.0:
            raise KinematicError("contact_skin_A must be positive")


@dataclass(frozen=True)
class OptimizationResult:
    """Result of one trajectory solve, including its honest status."""

    model: "KinematicModel"
    states: tuple[KinematicState, ...]
    lambdas: np.ndarray
    status: SolverStatus
    objective: TrajectoryObjective
    initial_value: float
    final_value: float
    iterations: int = 0
    objective_history: tuple[float, ...] = ()
    pair_list_rebuilds: int = 0
    metric_scale_A: Mapping[str, float] = field(default_factory=dict)
    constraint_reports: tuple[Any, ...] = ()
    contact_report: Mapping[str, Any] = field(default_factory=dict)
    message: str = ""

    @property
    def converged(self) -> bool:
        """True only for a converged, independently re-validated solve."""
        return self.status is SolverStatus.CONVERGED

    def summary(self) -> str:
        """One-line report used by callers and tests."""
        return (
            f"OptimizationResult(status={self.status.value}, "
            f"J: {self.initial_value:.6e} -> {self.final_value:.6e}, "
            f"iterations={self.iterations}, rebuilds={self.pair_list_rebuilds})"
        )


def optimize_kinematic_states(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    *,
    lambdas: Sequence[float] | None = None,
    objective: TrajectoryObjective | None = None,
    constraints: Sequence["KinematicConstraint"] = (),
    budget: SolverBudget | None = None,
    free_indices: Sequence[int] | None = None,
) -> OptimizationResult:
    """Optimise interior states of a sampled path with frozen endpoints.

    ``states[0]`` and ``states[-1]`` are never modified. ``free_indices``
    optionally restricts which path frames may move. The solver owns an inner
    local optimiser, a frozen periodic pair/image list with a conservative skin
    bound, and an outer loop that rebuilds the list and restarts the inner
    solver when the bound is exhausted. Hard constraints are enforced during the
    solve and re-verified afterwards; a solve that cannot enforce them returns
    ``SolverStatus.INFEASIBLE_CONSTRAINTS`` instead of a converged state.
    """
    raise NotImplementedError(
        "M4: trajectory optimisation is implemented in milestone M4"
    )


def interval_increments(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    objective: TrajectoryObjective | None = None,
) -> np.ndarray:
    """Angstrom-equivalent coordinate increments between consecutive states.

    Shape ``(K, tangent_size)`` where ``K = len(states) - 1``. Rotation and
    torsion increments are scaled by the diagonal of the induced metric, so a
    radian of rotation is weighted by the Angstrom displacement it produces.
    The scale factors are part of the returned diagnostics of a solve.
    """
    raise NotImplementedError("M4: trajectory metrics are implemented in milestone M4")


def deformation_energy(
    model: "KinematicModel",
    state: KinematicState,
    objective: TrajectoryObjective | None = None,
) -> float:
    """Angstrom-squared local deformation energy of one state."""
    raise NotImplementedError("M4: objectives are implemented in milestone M4")


def contact_energy(
    model: "KinematicModel",
    state: KinematicState,
    objective: TrajectoryObjective | None = None,
) -> tuple[float, Mapping[str, Any]]:
    """Periodic contact energy of one state with its pair/image diagnostics.

    Uses a smooth cutoff with zero derivative at the cutoff and the frozen
    image-offset contract; exact coincidence is reported rather than turned into
    a non-differentiable spike.
    """
    raise NotImplementedError("M4: objectives are implemented in milestone M4")


def objective_breakdown(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    objective: TrajectoryObjective | None = None,
    *,
    constraints: Sequence["KinematicConstraint"] = (),
) -> Mapping[str, float]:
    """Per-term objective values of a sampled path (length, smoothness,
    deformation, contact, total) used by tests and reports."""
    raise NotImplementedError("M4: objectives are implemented in milestone M4")


__all__ = [
    "OptimizationResult",
    "SolverBudget",
    "SolverStatus",
    "TrajectoryObjective",
    "contact_energy",
    "deformation_energy",
    "interval_increments",
    "objective_breakdown",
    "optimize_kinematic_states",
]
