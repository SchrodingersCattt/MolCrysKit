"""Continuous kinematic paths: direct interpolation, resampling, optimisation.

A path is ``q: [0, 1] -> Q`` with exact mapped endpoints representable by the
model, or an explicitly labelled approximate result that reports its actual
reconstructed endpoints and residual targets. A list of independently optimised
Cartesian frames is not a continuous path; :class:`KinematicPath` therefore
stores generalized-coordinate states, their parameter values and the
provenance of the branch/embedding choices.

This module is a workflow adapter: it may import ``kinematics`` and the
structure/IO helpers, and it materialises ASE or crystal frames only through
:mod:`molcrys_kit.operations.kinematic_bridge`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ..kinematics.coordinates import KinematicState
from ..kinematics.errors import KinematicError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ase import Atoms

    from ..kinematics.constraints import KinematicConstraint
    from ..kinematics.model import KinematicModel
    from ..kinematics.optimize import (
        OptimizationResult,
        SolverBudget,
        TrajectoryObjective,
    )
    from ..structures.crystal import MolecularCrystal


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

    def __post_init__(self) -> None:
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

    def evaluate(self, lam: float) -> KinematicState:
        """Evaluate the continuous path at arbitrary progress ``lam``.

        Values are interpolated on their own charts between the two enclosing
        samples, so ``evaluate(lambdas[i])`` returns ``states[i]`` exactly and
        no branch change is introduced by resampling.
        """
        raise NotImplementedError(
            "M3: direct path evaluation is implemented in milestone M3"
        )

    def positions_at(self, lam: float) -> np.ndarray:
        """Cartesian positions at arbitrary progress ``lam``."""
        return self.model.forward(self.evaluate(lam))

    def resampled(self, n_images: int) -> "KinematicPath":
        """Return a reproducible resampling of this path."""
        return resample_kinematic_path(self, n_images=n_images)

    def to_ase_images(self, *, template: "Atoms | None" = None) -> list["Atoms"]:
        """Optional ASE adapter; see :mod:`molcrys_kit.operations.kinematic_bridge`."""
        from .kinematic_bridge import path_to_ase_images

        return path_to_ase_images(self, template=template)

    def to_crystal_frames(
        self, *, template: "MolecularCrystal | None" = None
    ) -> list["MolecularCrystal"]:
        """Optional crystal adapter; preserves ids, order, cell and pbc."""
        from .kinematic_bridge import crystal_frames_from_path

        return crystal_frames_from_path(self, template=template)

    def describe(self) -> str:
        """Multi-line summary of the path and its provenance."""
        return (
            f"KinematicPath(source={self.source}, frames={self.n_frames}, "
            f"lambda=[{self.lambdas[0]:.3f}, {self.lambdas[-1]:.3f}], "
            f"approximate={self.approximate}, "
            f"coordinates={self.model.layout.size}, "
            f"constraints={[getattr(c, 'name', '?') for c in self.constraints]})"
        )


def interpolate_kinematic(
    model: "KinematicModel",
    start: KinematicState,
    stop: KinematicState,
    *,
    n_images: int = 21,
    constraints: Sequence["KinematicConstraint"] = (),
    branch_policy: str | None = None,
    schedule: Sequence[float] | None = None,
    source: str = "direct",
    provenance: Mapping[str, Any] | None = None,
) -> KinematicPath:
    """Direct manifold interpolation between two states of one model.

    ``n_images`` counts the sampled frames including the endpoints
    (``n_images >= 2``). ``schedule`` optionally supplies the progress values
    explicitly (strictly increasing, within ``[0, 1]``). Endpoints are stored
    exactly as supplied: the planner never re-fits or snaps them.
    """
    raise NotImplementedError("M3: direct paths are implemented in milestone M3")


def resample_kinematic_path(
    path: KinematicPath,
    *,
    n_images: int = 21,
    schedule: Sequence[float] | None = None,
) -> KinematicPath:
    """Resample a path at a uniform or explicitly supplied progress schedule.

    Resampling is reproducible and preserves the model, constraints, branch
    policy and provenance; only ``source`` is updated.
    """
    raise NotImplementedError("M3: path resampling is implemented in milestone M3")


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
) -> KinematicOptimizationResult:
    """Optional trajectory optimisation of a fixed-topology path (milestone M4).

    Frozen endpoints, declared constraints and an explicit budget; the solver
    reports convergence, budget exhaustion, model inadequacy and unsupported
    input distinctly. The returned path is re-validated by the caller through
    :func:`~molcrys_kit.analysis.path_diagnostics.validate_kinematic_path`.
    """
    from ..kinematics.optimize import optimize_kinematic_states

    merged_constraints = tuple(path.constraints) + tuple(constraints)
    solver = optimize_kinematic_states(
        path.model,
        path.states,
        lambdas=path.lambdas,
        objective=objective,
        constraints=merged_constraints,
        budget=budget,
        free_indices=free_frames,
    )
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
    "interpolate_kinematic",
    "optimize_kinematic_path",
    "path_from_states",
    "resample_kinematic_path",
]
