"""Optional fixed-topology trajectory optimization (milestone M4).

This module is separately callable and never a prerequisite for using the
core. It minimises a discrete geometric objective over interior states of a
fixed-topology path with frozen endpoints::

    J = w_l * sum_k ||u_k||^2 / h_k
      + w_s * sum_k a_k ||(r_{k+1} - r_k) / b_k||^2
      + sum_i w_i [w_d E_deform(q_i) + w_c E_contact(f_K(q_i), H_i)]

Here ``u_k = S(q_0) * increment(K, q_k, q_{k+1})``, ``r_k = u_k / h_k``,
``h_k = lambda[k+1] - lambda[k]``, and ``b_k`` is the mean adjacent interval
width. The ``w_i`` are trapezoidal node weights including both fixed endpoints;
``a_k`` are dual-cell acceleration weights with the nearest acceleration extended
to each endpoint half-interval. The scale ``S(q_0)`` is computed once at the
input start state and remains fixed for the entire solve.

Mesh weights
------------
Length approximates the squared path velocity. Smoothness approximates the
squared acceleration and is exact for a quadratic coordinate path on any
strictly increasing mesh. Deformation and contact are trapezoidal node
integrals; the fixed endpoints contribute constants to the objective. There
is no mean-mesh multiplier, so refinement does not artificially scale the
weights. ``lambdas`` and interval widths remain explicit in the diagnostics.
Zero or negative widths are rejected as typed errors.

Design constraints fixed by ``docs/kinematics.md``:

* the fixed reference metric uses the diagonal of ``J(q_0)^T W_X J(q_0)``,
  an explicit lattice term and a positive numerical floor; it makes rotations,
  torsions and translations comparable without claiming off-diagonal coupling;
* rotation increments use the spatial (left-trivialised) logarithm
  ``Log(R_{k+1} R_k^T)^v``, matching the retraction;
* first differences, second differences and deformation are distinct terms;
  a second-difference penalty alone never bounds motion;
* periodic contacts use a frozen pair/image list per inner solve, a C1
  repulsive penalty, a conservative skin bound and an explicit rebuild and
  restart, followed by an independent fresh screen;
* local convergence is not proof that no other path exists.

Metric scaling
--------------
At the fixed input start state ``q_0``, the diagonal scale is assembled once
from unit-tangent Jacobian-vector products::

    atom_i = sum_atoms w_a * ||jvp(K, q_0, e_i)_atom||^2
    cell_i = a0^2 * ||solve(L(q_0), dL(q_0)[e_i])||_F^2
    S_ii(q_0) = max(floor_A, sqrt(atom_i + cell_i))

Here ``a0 = det(L(q_0))**(1/3)`` in Angstrom, and the lattice contribution is
zero for non-cell directions. The floor is a numerical gauge regularizer,
not a physical prior; floor-limited directions are reported. ``S(q_0)`` has
units of Angstrom per generalized coordinate. It is retained for every
interval and reported per slot in ``metric_scale_A`` and the objective
breakdown. Off-diagonal metric coupling is not modelled.

The increment helper ``tangent_increment``
------------------------------------------
:func:`tangent_increment` (module level, deliberately outside ``__all__``)
returns the tangent vector whose exponential retraction maps one state onto
another on the model charts: root rotations through the spatial logarithm
``Log(R_stop R_start^T)``, root translations as the difference of the stored
(unwrapped) translations - Cartesian, or fractional for a periodic root - and
joints, local modes and the cell block as additive chart differences.
``apply_tangent(K, start, tangent_increment(K, start, stop))`` reproduces
``stop`` within ``KINEMATICS_RIGID_POSITION_TOL_A`` (``1e-10`` Angstrom) in
Cartesian positions and exactly in every non-rotation coordinate. A spatial log
whose angle is within ``1e-6`` rad of pi is reported explicitly
(``rotation_log_branch_count`` in :func:`objective_breakdown`, and
``contact_report["rotation_log_branch"]`` plus the result message of a solve):
the axis sign there is the deterministic gauge of the eigenvector branch of
:func:`~molcrys_kit.utils.geometry.rotation_log_vector`, never a silent wrap,
and the increment still reproduces the stop state. That branch is
ill-conditioned by construction - the angle of a rotation that close to pi is
resolved only to the double-precision resolution of ``cos(theta)``, measured at
``2.7e-8`` Angstrom in the worst case over the reported band - so the
documented reproduction tolerance there is ``1e-7`` Angstrom instead of
``1e-10``. A body-frame (right-trivialised) increment is never mixed in.

Periodic contact screen
-----------------------
One pair/image convention is used by the whole file: ``delta = x_i - x_j`` is
the **raw (unfolded) Cartesian displacement** of a pair and an integer offset
``m`` names the image whose distance is ``d = ||delta + m L||`` (the offset
shifts the first atom by ``+m L``, equivalently the second by ``-m L``). The
enumeration and the evaluated distance therefore always describe the same
image; a minimum-image displacement is never used as the enumeration frame for
the stored pair. The screen is a frozen list of ``(i, j, m)`` triples of atom
indices and integer image offsets with these documented rules:

* **pair deduplication**: a physical contact has exactly one entry. For
  ``i < j`` the pair is the ordered pair ``i < j`` with the offset convention
  above; a self pair ``(i, i, m)`` is stored in the canonical form
  ``max(m, -m)``;
* **non-periodic axes**: ``m`` is zero on every axis whose ``pbc`` flag is
  false, and a declared ``image_offsets`` entry that is non-zero on such an axis
  is refused;
* **self-image handling**: a self pair with a non-zero offset is a real contact
  (an atom approaching its own periodic image) and is screened even though the
  chemical-graph distance from an atom to itself is zero. Explicit exclusions
  name two distinct atoms and therefore never apply to a self pair; the zero
  offset is never a contact;
* **exclusions**: chemical-graph distance excludes only the zero image of a
  bonded pair; nonzero images remain contacts. Explicit ``excluded_atom_pairs``
  exclude all images of the pair. Hydrogen bonds and coordination contacts are
  never silently exempted;
* **conservative superset**: every pair/image whose distance at the frozen
  frames is below ``contact_cutoff_A + contact_skin_A`` is kept. Image offsets
  come from the exact Gram-Schmidt shell enumeration on the **state lattice**
  (:func:`~molcrys_kit.utils.lattice_mic.translations_within_cartesian`), never
  from a fixed ``{-1,0,1}^3`` stencil and never from a per-axis range: the
  enumeration is exact for the declared radius on the current lattice, so a
  skewed cell whose lattice vectors almost cancel (an offset of magnitude 10
  can be 1 Angstrom long) can neither drop a genuine contact nor keep a
  collision-free offset that the scoring distance never evaluates. The shell
  bound is a statement about the *declared radius on the current lattice*; the
  frozen signature of the list itself still needs the coverage machinery
  below for motion during the solve. If every atom stays within
  ``contact_skin_A / 2`` of the state the list was frozen at, every pair that
  later reaches the cut-off was already in the list. On a variable cell that
  half-skin budget is shared with the frozen-image drift
  ``max_m ||m (L - L_anchor)||`` and the strain must stay inside
  ``KINEMATICS_CELL_CONTACT_STRAIN_SKIN`` of the anchor; the integer offsets
  stay the ones frozen at the anchor. Each objective evaluation and each
  analytic-gradient evaluation is checked before scoring; exhausted coverage
  interrupts the inner solve and restarts it on a newly built list within the
  global budgets;
* **declared offsets**: when ``image_offsets`` is supplied the screen may only
  score those offsets. The solver first verifies that the declared offsets reach
  every pair/image the automatic screen would find on the input path; a declared
  set that does not cover the screen makes the request
  :attr:`SolverStatus.UNSUPPORTED` instead of silently scoring a partial
  periodic screen. A contact that only emerges later through an undeclared image
  is caught by the independent authoritative re-evaluation and prevents
  ``CONVERGED``;
* **energy**: ``E = sum_pairs max(0, d_min - d)^2``. The penalty is
  monotone repulsive and continuously differentiable at ``d_min``. The
  search cutoff and skin only define the neighbor envelope; a pair is a hard
  collision precisely when its distance is below ``d_min``;
* **coincidence**: an exactly coincident pair is reported in the diagnostics
  (atom ids and image offset) and evaluated at the coincidence floor
  ``KINEMATICS_POSITION_TOL_A`` instead of being turned into a non-differentiable
  spike; a coincidence that survives at the returned states prevents
  ``CONVERGED``;
* **independent re-evaluation**: the final path is re-screened frame by frame
  with a fresh exact enumeration of pair/image combinations on the *state lattice*
  of each frame
  (:func:`~molcrys_kit.kinematics.forward.current_lattice`, never the reference
  lattice) and the violations of that screen are reported. The screen samples
  the stored path frames only: **a sampled check is never a proof of continuous
  clearance**, and that limitation is stated in the result message and in the
  diagnostics.

The screen is an exact all-pairs scan followed by an exact image search per pair;
a cell list is deliberately out of scope for this milestone, so the
screening cost grows with the square of the atom count.

Status mapping
--------------
* ``CONVERGED``: the inner solver reported success **and** every independent
  post-check passed - hard constraints satisfied at every frame, no
  coincidence, frozen-list coverage still valid, no authoritative screen
  violation, and the final objective reproduced by an independently rebuilt
  screen within ``1e-8`` relative tolerance.
* ``BUDGET_EXHAUSTED``: an explicit budget stopped the search (inner iteration
  cap - the declared ``max_iterations`` is a budget of the whole call, so every
  inner solve receives only what is left of it - wall-clock cap, or the
  pair-list rebuild cap with coverage still exhausted), or the inner solver
  stopped without success for a reason other than detected constraint
  infeasibility, or a declared chart bound violation survives retraction.
  Search truncation is never reported as convergence.
* ``INFEASIBLE_CONSTRAINTS``: hard residuals are still violated at the returned
  states. Hard constraints are enforced inside the inner solve on the *movable*
  frames only (a frozen frame contributes a constant residual and would make the
  constraint Jacobian rank deficient); a hard residual that a frozen frame
  already violates is therefore detected before the solve and reported here with
  the independent residuals attached. A local solver cannot prove that no
  feasible point exists and the result message says so.
* ``MODEL_INADEQUATE``: the model and the objective cannot be evaluated
  consistently at the returned states - the authoritative minimum-image screen
  disagrees with the scoring screen or finds a coincidence, or the final
  objective is not reproduced by the rebuilt screen although coverage holds.
* ``UNSUPPORTED``: the request cannot be honoured - fewer than three frames, no
  movable interior frame, weights that leave only the second-difference term,
  an input path that already violates a declared chart bound, a declared
  ``image_offsets`` set that does not cover the periodic screen, or an input
  frame that does not fit its own frozen contact-screen anchor. A
  variable-cell strain slot with an active contact screen is admitted inside
  a per-frame strain ball and image-drift bound on :class:`_ContactScreen`.
  The anchor of each frame is that frame's frozen strain and lattice, so a
  physical cell change between endpoints is not itself a coverage failure.
  A trial that leaves its own anchor rebuilds the list instead of being
  refused up front.

Declared bounds are enforced
----------------------------
``JointSlot.bounds`` and ``LocalModeSlot.bounds`` are the model's declared
flexibility contract and are enforced by the solve: a per-variable box is
derived from the model layout for every movable interior frame in the offset
variables the inner solver uses (offsets relative to that frame's *input*
state, so ``[lo, hi]`` on a coordinate whose input value is ``v`` becomes
``[lo - v, hi - v]``), the box is passed to ``minimize(bounds=...)`` for both
L-BFGS-B and SLSQP, and every returned state is verified against the declared
bounds afterwards. A variable the inner solver left outside its box is retracted
to the bound, the objective is re-evaluated at the retracted point, and the
event is reported as ``bounds_clipped`` / ``bounds_clipped_variables`` /
``bounds_max_violation`` in the diagnostics and in the result message. A bound
violation that survives retraction prevents ``CONVERGED``. The input path itself
must already lie inside the declared bounds; a request whose start point is off
its declared chart is refused instead of silently moved onto it.
:func:`~molcrys_kit.kinematics.forward.apply_tangent` stays a **pure
retraction** and never clips: a validation probe must be able to leave a
declared box, and clipping is a solver policy, not a chart property.

Analytic objective gradient
---------------------------
The inner solver minimises the geometric total above with an analytic
gradient. That total is still length, smoothness, deformation and frozen-list
contact; the gradient is not a physical energy, a nudged elastic band or a
transition-state derivative. Variable-cell contact differentiates the current
lattice, both through the positions and through ``m @ dL``. It is taken with
respect to the tangent offsets
applied to each free frame's input state, using the fixed reference metric
from the input start state. Root-rotation increments use the spatial logarithm
and the SO(3) left Jacobian. A logarithm within ``1e-6`` of pi is not
differentiated and raises
:class:`~molcrys_kit.kinematics.errors.KinematicError` instead of being
wrapped. Finite differences remain available only to validate that gradient;
the production solve does not fall back to them. A gradient evaluation that
leaves the frozen contact list raises the same coverage interruption as an
objective evaluation, so a restart still rebuilds the list.

Determinism: no randomness is used, the start point is the supplied path, pairs
and frames are processed in a sorted deterministic order, and identical inputs
produce identical states, statuses and histories. The only time-dependent input
is a declared ``max_wall_seconds``, whose deadline is anchored at the start of
the call (it is never reset by a pair-list rebuild) and which truncates the
search earlier while still reporting :attr:`SolverStatus.BUDGET_EXHAUSTED`.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ..constants.config import (
    KINEMATICS_CELL_CONTACT_STRAIN_SKIN,
    KINEMATICS_CONTACT_MIN_SEPARATION_A,
    KINEMATICS_CONTACT_RESTART_FRACTION,
    KINEMATICS_POSITION_TOL_A,
    KINEMATICS_REFERENCE_METRIC_FLOOR_A,
)
from ..utils.geometry import quaternion_to_rotation_matrix, rotation_log_vector
from ..utils.lattice_mic import translations_within_cartesian
from .constraints import ConstraintKind, constraint_residuals
from .contact_policy import ContactPolicy, _shift
from .coordinates import KinematicState
from .errors import KinematicError
from .forward import (
    apply_tangent,
    current_lattice,
    evaluate_positions,
    jvp,
    local_mode_displacements,
    tangent_slices,
    tangent_size,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .constraints import KinematicConstraint
    from .model import KinematicModel

#: Rotation angle (radian) above which a spatial log branch is reported.
_NEAR_PI_LOG_RAD = np.pi - 1e-6
#: Distance (Angstrom) below which a screened pair counts as coincident.
_COINCIDENCE_TOLERANCE_A = float(KINEMATICS_POSITION_TOL_A)
#: Relative tolerance of the final objective re-evaluation.
_OBJECTIVE_CONSISTENCY_RTOL = 1e-8
#: Absolute tolerance of the declared-bound verification of a returned state.
_BOUND_VERIFY_TOL = 1e-12
#: Relative tolerance within which a mesh counts as uniform (``linspace`` meshes
#: differ by one ulp across intervals).
_MESH_UNIFORM_RTOL = 1e-12
# SciPy's default L-BFGS-B projected-gradient tolerance, expressed in the
# original offset coordinates before conditioning of the solver variables.
_PROJECTED_GRADIENT_TOL = 1e-5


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


_CONTACT_UNSET = object()


@dataclass(frozen=True)
class TrajectoryObjective:
    """Discrete geometric objective with declared weights and screens."""

    reference_weighting: np.ndarray | None = None
    w_length: float = 1.0
    w_smoothness: float = 1.0
    w_deformation: float = 1.0
    w_contact: float = 1.0
    contact_cutoff_A: float = 4.0
    contact_min_separation_A: float = _CONTACT_UNSET
    contact_skin_A: float = 0.5
    graph_distance_exclusion: int | None = _CONTACT_UNSET
    excluded_atom_pairs: tuple[tuple[str, str], ...] = _CONTACT_UNSET
    image_offsets: tuple[tuple[int, int, int], ...] | None = None
    contact_policy: ContactPolicy | None = None

    def __post_init__(self) -> None:
        if self.contact_policy is not None:
            if not isinstance(self.contact_policy, ContactPolicy):
                raise KinematicError("contact_policy must be a ContactPolicy")
            policy = self.contact_policy
            if (
                self.contact_min_separation_A is not _CONTACT_UNSET
                and self.contact_min_separation_A != policy.default_min_separation_A
            ):
                raise KinematicError("conflicting contact minimum and contact_policy")
            if (
                self.graph_distance_exclusion is not _CONTACT_UNSET
                and self.graph_distance_exclusion != policy.graph_distance_exclusion
            ):
                raise KinematicError("conflicting graph exclusion and contact_policy")
            if self.excluded_atom_pairs is not _CONTACT_UNSET and set(
                map(frozenset, self.excluded_atom_pairs)
            ) != set(map(frozenset, policy.excluded_atom_pairs)):
                raise KinematicError(
                    "conflicting excluded atom pairs and contact_policy"
                )
            object.__setattr__(
                self, "contact_min_separation_A", policy.default_min_separation_A
            )
            object.__setattr__(
                self, "graph_distance_exclusion", policy.graph_distance_exclusion
            )
            object.__setattr__(self, "excluded_atom_pairs", policy.excluded_atom_pairs)
        else:
            if self.contact_min_separation_A is _CONTACT_UNSET:
                object.__setattr__(
                    self,
                    "contact_min_separation_A",
                    KINEMATICS_CONTACT_MIN_SEPARATION_A,
                )
            if self.graph_distance_exclusion is _CONTACT_UNSET:
                object.__setattr__(self, "graph_distance_exclusion", 3)
            if self.excluded_atom_pairs is _CONTACT_UNSET:
                object.__setattr__(self, "excluded_atom_pairs", ())
        for name in ("w_length", "w_smoothness", "w_deformation", "w_contact"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0.0:
                raise KinematicError(f"{name} must be finite and non-negative")
        if not np.isfinite(self.contact_cutoff_A) or self.contact_cutoff_A <= 0.0:
            raise KinematicError("contact_cutoff_A must be finite and positive")
        if (
            not np.isfinite(self.contact_min_separation_A)
            or self.contact_min_separation_A < 0.0
            or (self.contact_policy is None and self.contact_min_separation_A == 0.0)
        ):
            raise KinematicError("contact_min_separation_A must be finite and positive")
        if self.contact_cutoff_A < (
            self.contact_policy.max_threshold_A
            if self.contact_policy is not None
            else self.contact_min_separation_A
        ):
            raise KinematicError("contact_cutoff_A must cover contact_min_separation_A")
        if not np.isfinite(self.contact_skin_A) or self.contact_skin_A <= 0.0:
            raise KinematicError("contact_skin_A must be finite and positive")


def _contact_policy(objective: TrajectoryObjective) -> ContactPolicy:
    return objective.contact_policy or ContactPolicy(
        default_min_separation_A=objective.contact_min_separation_A,
        graph_distance_exclusion=objective.graph_distance_exclusion,
        excluded_atom_pairs=objective.excluded_atom_pairs,
    )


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


# ---------------------------------------------------------------------------
# Increments and metric scaling
# ---------------------------------------------------------------------------


def _unit_tangent(size: int, index: int) -> np.ndarray:
    """Unit tangent direction ``e_index`` used for the induced metric."""
    direction = np.zeros(size, dtype=float)
    direction[index] = 1.0
    return direction


def _weighting(model: "KinematicModel", objective: TrajectoryObjective) -> np.ndarray:
    """Resolve ``reference_weighting`` into a validated ``(N,)`` weight vector."""
    n_atoms = model.view.n_atoms
    declared = objective.reference_weighting
    if declared is None:
        return np.ones(n_atoms, dtype=float)
    weighting = np.array(declared, dtype=float, copy=True).reshape(-1)
    if weighting.shape != (n_atoms,):
        raise KinematicError(
            f"reference_weighting has {weighting.size} entries, the model has "
            f"{n_atoms} atoms"
        )
    if not np.isfinite(weighting).all():
        raise KinematicError("reference_weighting must be finite")
    if np.any(weighting < 0.0):
        raise KinematicError("reference_weighting must be non-negative")
    weighting.setflags(write=False)
    return weighting


def _metric_scale(
    model: "KinematicModel",
    state: KinematicState,
    weighting: np.ndarray,
) -> np.ndarray:
    """Fixed positive diagonal scale in Angstrom per unit tangent coordinate."""
    size = tangent_size(model)
    scale = np.empty(size, dtype=float)
    cell_block = tangent_slices(model).get("cell")
    if cell_block is not None:
        lattice = current_lattice(model, state)
        determinant = float(np.linalg.det(lattice))
        if not np.isfinite(determinant) or determinant <= 0:
            raise KinematicError("reference metric needs a positive cell volume")
        lattice_length = float(np.cbrt(determinant))
        chart = model.layout.cell.chart
        strain = state.values[model.layout.slice_for("cell")]
    for index in range(size):
        displacement = jvp(model, state, _unit_tangent(size, index))
        squared = float(np.sum(weighting[:, None] * displacement * displacement))
        if cell_block is not None and cell_block.start <= index < cell_block.stop:
            cell_direction = np.eye(chart.size)[index - cell_block.start]
            lattice_step = chart.jvp(strain, cell_direction)
            relative_step = np.linalg.solve(lattice, lattice_step)
            squared += lattice_length**2 * float(np.sum(relative_step * relative_step))
        if not np.isfinite(squared) or squared < 0:
            raise KinematicError(
                "reference metric scale is not finite and non-negative"
            )
        scale[index] = max(float(np.sqrt(squared)), KINEMATICS_REFERENCE_METRIC_FLOOR_A)
    return scale


def _floored_metric_indices(scale: np.ndarray) -> tuple[int, ...]:
    """Indices whose fixed scale is at the declared numerical floor."""
    return tuple(
        int(index)
        for index in np.flatnonzero(scale <= KINEMATICS_REFERENCE_METRIC_FLOOR_A)
    )


def _floored_metric_labels(
    model: "KinematicModel", scale: np.ndarray
) -> tuple[str, ...]:
    """Named tangent coordinates at the floor, including within mixed slots."""
    indices = set(_floored_metric_indices(scale))
    return tuple(
        f"{key}[{index - block.start}]"
        for key, block in tangent_slices(model).items()
        for index in range(block.start, block.stop)
        if index in indices
    )


def _scale_by_key(model: "KinematicModel", scale: np.ndarray) -> dict[str, float]:
    """Report one slot maximum per tangent key."""
    return {
        key: float(np.max(scale[block])) for key, block in tangent_slices(model).items()
    }


def _root_rotations(
    model: "KinematicModel", state: KinematicState
) -> dict[str, np.ndarray]:
    """Root rotation matrices of a state, keyed by body id."""
    rotations: dict[str, np.ndarray] = {}
    for slot in model.layout.roots:
        block = model.layout.slice_for(f"root:{slot.body_id}")
        rotations[slot.body_id] = quaternion_to_rotation_matrix(
            state.values[block.start : block.start + 4]
        )
    return rotations


def _additive_keys(model: "KinematicModel") -> tuple[str, ...]:
    """Keys updated additively on their chart, in deterministic layout order."""
    keys = [
        *(f"joint:{slot.joint_id}" for slot in model.layout.joints),
        *(f"mode:{slot.mode_id}" for slot in model.layout.local_modes),
    ]
    if model.layout.cell is not None:
        keys.append("cell")
    return tuple(keys)


def _chart_increment(
    model: "KinematicModel",
    start: KinematicState,
    stop: KinematicState,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Flat chart increment from ``start`` to ``stop`` plus branch notes."""
    slices = tangent_slices(model)
    increment = np.zeros(tangent_size(model), dtype=float)
    notes: list[str] = []
    start_rotations = _root_rotations(model, start)
    stop_rotations = _root_rotations(model, stop)
    for slot in model.layout.roots:
        key = f"root:{slot.body_id}"
        layout_block = model.layout.slice_for(key)
        tangent_block = slices[key]
        relative = stop_rotations[slot.body_id] @ start_rotations[slot.body_id].T
        omega = rotation_log_vector(relative)
        angle = float(np.linalg.norm(omega))
        if angle >= _NEAR_PI_LOG_RAD:
            notes.append(
                f"{key}: spatial log increment near pi (theta={angle:.9f} rad); "
                "the axis sign is the deterministic gauge of the eigenvector "
                "branch and is never wrapped"
            )
        increment[tangent_block.start : tangent_block.start + 3] = omega
        increment[tangent_block.start + 3 : tangent_block.stop] = (
            stop.values[layout_block.start + 4 : layout_block.start + 7]
            - start.values[layout_block.start + 4 : layout_block.start + 7]
        )
    for key in _additive_keys(model):
        layout_block = model.layout.slice_for(key)
        increment[slices[key]] = stop.values[layout_block] - start.values[layout_block]
    return increment, tuple(notes)


def tangent_increment(
    model: "KinematicModel",
    start: KinematicState,
    stop: KinematicState,
) -> np.ndarray:
    """Tangent vector that retracts ``start`` onto ``stop`` on the charts.

    Module-level helper of the M4 objective, deliberately outside ``__all__``.
    Root rotations carry the spatial log increment ``Log(R_stop @ R_start.T)``,
    root translations the difference of the stored unwrapped translations
    (Cartesian, or fractional for a periodic root), and joints, local modes and
    the cell block the additive difference of their chart values.
    ``apply_tangent(model, start, tangent_increment(model, start, stop))``
    reproduces ``stop`` within ``KINEMATICS_RIGID_POSITION_TOL_A`` in Cartesian
    positions and exactly in every non-rotation coordinate (``1e-7`` Angstrom
    for a log branch within ``1e-6`` rad of pi, where the angle itself is only
    resolved to double-precision of ``cos(theta)``). A pi-near log branch is
    handled by the eigenvector branch of
    :func:`~molcrys_kit.utils.geometry.rotation_log_vector`, never wrapped, and
    is reported by :func:`objective_breakdown` and by the contact report of a
    solve.
    """
    increment, _notes = _chart_increment(model, start, stop)
    return increment


def _validate_states(model: "KinematicModel", states: Sequence[KinematicState]) -> None:
    """Refuse a path whose states do not fit the model layout."""
    if not states:
        raise KinematicError("a path needs at least one state")
    for index, state in enumerate(states):
        if not isinstance(state, KinematicState):
            raise KinematicError(f"states[{index}] is not a KinematicState")
        if state.values.shape[0] != model.layout.size:
            raise KinematicError(
                f"states[{index}] has {state.values.shape[0]} coordinates, the "
                f"model layout has {model.layout.size}"
            )


def _scaled_increments(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    weighting: np.ndarray,
    *,
    reference_scale: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Scale every increment by the same diagonal metric evaluated at q0."""
    count = max(len(states) - 1, 0)
    size = tangent_size(model)
    increments = np.zeros((count, size), dtype=float)
    scales = np.zeros((count, size), dtype=float)
    notes: list[str] = []
    if count:
        fixed_scale = (
            _metric_scale(model, states[0], weighting)
            if reference_scale is None
            else np.asarray(reference_scale, dtype=float)
        )
        if (
            fixed_scale.shape != (size,)
            or not np.isfinite(fixed_scale).all()
            or np.any(fixed_scale <= 0)
        ):
            raise KinematicError(
                "reference metric scale must be finite, positive and match the tangent size"
            )
        scales[:] = fixed_scale
    for index in range(count):
        increment, branch_notes = _chart_increment(
            model, states[index], states[index + 1]
        )
        increments[index] = scales[index] * increment
        notes.extend(branch_notes)
    return increments, scales, tuple(notes)


def _slot_scales(model: "KinematicModel", scales: np.ndarray) -> dict[str, float]:
    """Per-slot maximum of the fixed reference diagonal scale."""
    if scales.shape[0] == 0:
        return {key: 0.0 for key in tangent_slices(model)}
    return _scale_by_key(model, np.max(scales, axis=0))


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
    resolved = objective if objective is not None else TrajectoryObjective()
    state_tuple = tuple(states)
    _validate_states(model, state_tuple)
    weighting = _weighting(model, resolved)
    increments, _scales, _notes = _scaled_increments(model, state_tuple, weighting)
    return increments


def _deformation_of_state(
    model: "KinematicModel",
    state: KinematicState,
    weighting: np.ndarray,
) -> float:
    """Weighted per-mode local displacement energy of one state."""
    if not model.modes:
        return 0.0
    displacements = local_mode_displacements(model, state)
    total = 0.0
    for mode in model.modes:
        body = model.body(mode.body_id)
        atoms = np.asarray(body.global_indices, dtype=int)
        field = displacements[mode.mode_id]
        total += float(np.sum(weighting[atoms, None] * field * field))
    return total


def deformation_energy(
    model: "KinematicModel",
    state: KinematicState,
    objective: TrajectoryObjective | None = None,
) -> float:
    """Angstrom-squared local deformation of one state.

    Per mode, the world-frame displacement returned by
    :func:`~molcrys_kit.kinematics.forward.local_mode_displacements` is
    weighted by ``reference_weighting`` on the atoms of the mode-owning body.
    Modes on one body stay separate terms, ``sum_m ||phi_m||^2``. Rigid motion
    of the whole model contributes nothing. The result is in Angstrom^2.

    An affine chart has ``phi`` linear in the mode coordinate, so the sum is
    quadratic in that coordinate. A nonlinear chart uses
    ``phi = value(eta) - reference``. The sum is the squared norm of that
    displacement. :class:`~molcrys_kit.kinematics.body_geometry.NonlinearGeometry`
    builds it from ``f(eta) = eta + 0.5 eta^2`` on a fixed direction basis, so
    the squared norm scales with ``f(eta)^2``.
    """
    resolved = objective if objective is not None else TrajectoryObjective()
    _validate_states(model, (state,))
    if not model.modes:
        return 0.0
    return _deformation_of_state(model, state, _weighting(model, resolved))


# ---------------------------------------------------------------------------
# Periodic contact screen
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Pair:
    """One screened atom pair with a frozen integer image offset."""

    first: int
    second: int
    offset: tuple[int, int, int]

    @property
    def key(self) -> tuple[int, int, tuple[int, int, int]]:
        return (self.first, self.second, self.offset)


_IndexPair = tuple[int, int]
#: One screened frame: path index, state and its evaluated positions.
_Frame = tuple[int, KinematicState, np.ndarray]


def _explicit_pairs(
    model: "KinematicModel",
    objective: TrajectoryObjective,
) -> frozenset[_IndexPair]:
    """Resolve ``excluded_atom_pairs`` into an unordered index-pair set."""
    excluded: set[_IndexPair] = set()
    for first_id, second_id in objective.excluded_atom_pairs:
        for atom_id in (first_id, second_id):
            if atom_id not in model.view.index_of:
                raise KinematicError(
                    f"excluded atom pair references unknown atom id {atom_id!r}"
                )
        low = model.global_index(first_id)
        high = model.global_index(second_id)
        if low == high:
            raise KinematicError(
                f"excluded atom pair ({first_id!r}, {second_id!r}) names one atom twice"
            )
        excluded.add((low, high) if low < high else (high, low))
    return frozenset(excluded)


def _graph_adjacent(
    model: "KinematicModel",
    first: int,
    second: int,
    limit: int | None,
    cache: dict[_IndexPair, bool],
) -> bool:
    """True when two atoms are within ``limit`` bonds in the chemical graph.

    A bounded breadth-first search on
    :meth:`~molcrys_kit.kinematics.decomposition.StructureView.component_graph`
    (nodes are component-local indices). Atoms in different components have no
    graph path and are therefore never adjacency-excluded. The graph is used
    through its node mapping only, so no graph library API is required.
    """
    if limit is None:
        return False
    if first > second:
        first, second = second, first
    known = cache.get((first, second))
    if known is not None:
        return known
    atom_ids = model.atom_ids
    owner = model.view.component_of_atom(atom_ids[first])
    other = model.view.component_of_atom(atom_ids[second])
    if owner.index != other.index:
        cache[(first, second)] = False
        return False
    graph = model.view.component_graph(owner.index)
    source = owner.local_index(atom_ids[first])
    target = owner.local_index(atom_ids[second])
    frontier: deque[tuple[int, int]] = deque([(source, 0)])
    visited = {source}
    found = False
    while frontier:
        node, depth = frontier.popleft()
        if node == target and depth > 0:
            found = True
            break
        if depth >= limit:
            continue
        for neighbour in graph[node]:
            if neighbour not in visited:
                visited.add(neighbour)
                frontier.append((neighbour, depth + 1))
    cache[(first, second)] = found
    return found


def _lattice_offset(lattice: np.ndarray | None, offset: np.ndarray) -> np.ndarray:
    """Cartesian shift of an integer image offset on one lattice.

    ``offset`` is in the lattice row convention, so the shift of the pair
    distance ``d = ||delta + m L||`` is ``m @ L``.
    """
    if lattice is None:  # pragma: no cover - offsets are zero without a lattice
        return np.zeros(3, dtype=float)
    return np.asarray(offset, dtype=float) @ np.asarray(lattice, dtype=float)


def _declared_offsets(
    model: "KinematicModel",
    lattice: np.ndarray | None,
    objective: TrajectoryObjective,
) -> tuple[tuple[int, int, int], ...]:
    """Validate the caller-declared ``image_offsets`` set."""
    declared = objective.image_offsets
    if declared is None:
        return ()
    if lattice is None:
        raise KinematicError(
            "image_offsets were declared but the model has no periodic lattice"
        )
    pbc = np.asarray(model.pbc, dtype=bool)
    resolved: set[tuple[int, int, int]] = set()
    for entry in declared:
        values = _shift(entry)
        for axis in range(3):
            if values[axis] != 0 and not pbc[axis]:
                raise KinematicError(
                    f"image offset {values} is non-zero on non-periodic axis {axis}"
                )
        resolved.add(values)
    if not resolved:
        raise KinematicError("image_offsets must not be empty when declared")
    return tuple(sorted(resolved))


def _pair_offsets(
    delta: np.ndarray,
    lattice: np.ndarray | None,
    pbc: np.ndarray,
    radius: float,
    declared: Sequence[tuple[int, int, int]],
) -> list[tuple[int, int, int]]:
    """Offsets of one pair whose image is closer than ``radius``.

    Single convention (see the module docstring): ``delta = x_first - x_second``
    is the raw displacement and an offset ``m`` has distance
    ``||delta + m @ L||``. The automatic list is the exact Gram-Schmidt shell
    enumeration :func:`~molcrys_kit.utils.lattice_mic.translations_within_cartesian`,
    which returns every shift ``S`` with ``||delta + S @ L|| < radius`` on the
    supplied lattice; its bound is exact for that radius, so skewed cells whose
    lattice vectors cancel are handled without a per-axis range. A declared
    ``image_offsets`` set is scored on the same convention and filtered to the
    same open ball, so enumeration, storage and evaluation always describe the
    same image. The result is deterministic: the kernel returns its shifts in
    lexicographic order and a declared set is stored in validated sorted order.
    """
    if lattice is None:
        return [(0, 0, 0)] if float(np.linalg.norm(delta)) < radius else []
    if declared:
        return [
            tuple(int(value) for value in offset)
            for offset in declared
            if float(
                np.linalg.norm(
                    delta + _lattice_offset(lattice, np.asarray(offset, dtype=float))
                )
            )
            < radius
        ]
    cell = np.asarray(lattice, dtype=float)
    return [
        (int(shift[0]), int(shift[1]), int(shift[2]))
        for shift in translations_within_cartesian(delta, cell, pbc, radius)
    ]


def _screen_pairs(
    model: "KinematicModel",
    objective: TrajectoryObjective,
    lattice: np.ndarray | None,
    positions: np.ndarray,
    *,
    radius: float,
    explicit: frozenset[_IndexPair],
    declared: Sequence[tuple[int, int, int]],
    cache: dict[_IndexPair, bool],
) -> tuple[_Pair, ...]:
    """Conservative pair/image superset below ``radius`` at one configuration.

    ``lattice`` is the lattice of that configuration, taken from
    :func:`~molcrys_kit.kinematics.forward.current_lattice`, so the enumeration
    never falls back to the reference lattice of the model.
    """
    pairs: list[_Pair] = []
    policy = _contact_policy(objective).bind(model)
    pbc = np.asarray(model.pbc, dtype=bool)
    for first in range(positions.shape[0]):
        for second in range(first, positions.shape[0]):
            delta = positions[first] - positions[second]
            if first == second:
                offsets = [
                    offset
                    for offset in _pair_offsets(delta, lattice, pbc, radius, declared)
                    if any(offset)
                ]
                canonical = {
                    max(offset, tuple(-value for value in offset)) for offset in offsets
                }
                pair_iter = sorted(canonical)
            else:
                if (first, second) in explicit:
                    continue
                bonded = _graph_adjacent(
                    model,
                    first,
                    second,
                    objective.graph_distance_exclusion,
                    cache,
                )
                pair_iter = _pair_offsets(delta, lattice, pbc, radius, declared)
                if bonded:
                    pair_iter = [offset for offset in pair_iter if any(offset)]
            for offset in pair_iter:
                if not policy.excludes(first, second, offset):
                    pairs.append(_Pair(first, second, offset))
    return tuple(pairs)


def _pair_distance(
    pair: _Pair, positions: np.ndarray, lattice: np.ndarray | None
) -> float:
    """Distance of one frozen pair/image at a configuration.

    Uses the raw displacement and the stored offset in the documented
    convention ``d = ||x_first - x_second + m L||``, so the distance always
    describes the image the offset was enumerated for.
    """
    delta = positions[pair.first] - positions[pair.second]
    shift = _lattice_offset(lattice, np.array(pair.offset, dtype=float))
    return float(np.linalg.norm(delta + shift))


def _pair_energy(distance: float, separation: float) -> float:
    """Squared hinge: repulsive below the minimum separation and zero above."""
    return max(0.0, separation - distance) ** 2


def _coincidence_floor(distance: float) -> float:
    """Floor a distance so an exact coincidence is bounded, never a spike."""
    return max(float(distance), _COINCIDENCE_TOLERANCE_A)


def _screen_radius(objective: TrajectoryObjective) -> float:
    return float(objective.contact_cutoff_A + objective.contact_skin_A)


@dataclass(frozen=True)
class _ContactScreen:
    """Frozen pair/image list plus the state it was frozen at.

    ``lattice`` is the anchor lattice of the list: the offsets are integer
    vectors of that lattice. A fixed-cell screen evaluates every distance on
    this anchor. A variable-cell screen keeps those offsets and evaluates
    distances on each frame's current lattice
    (:func:`~molcrys_kit.kinematics.forward.current_lattice`).

    Coverage on a variable cell is sufficient, not a claim that every
    intermediate cell on a segment is covered. It requires
    Each frame is covered against its own frozen anchor, not against the first
    frame. ``||S(strain) - S(anchor_strain_of_this_frame)||_F <= cell_strain_skin``
    (``S`` is the symmetric logarithmic strain, the same Frobenius norm as
    :meth:`~molcrys_kit.kinematics.coordinates.CellChart.strain_norm`), image
    drift ``max_m ||m (L_current - L_anchor_of_this_frame)||_2 <= skin / 2``,
    and atom motion at most ``skin / 2 - drift`` so atoms and images share the
    skin. A pair inside the policy threshold on the current lattice whose key
    is not frozen is not covered. Endpoint cell breathing larger than the skin
    stays covered when each endpoint still sits on its own anchor.
    """

    pairs: tuple[_Pair, ...]
    reference_positions: tuple[np.ndarray, ...]
    radius_A: float
    skin_A: float
    cutoff_A: float
    frames: tuple[int, ...] = ()
    lattice: np.ndarray | None = None
    lattice_source: str = "cell_slot_absent"
    variable_cell: bool = False
    anchor_strain: np.ndarray | None = None
    anchor_strains: tuple[np.ndarray, ...] = ()
    anchor_lattices: tuple[np.ndarray, ...] = ()
    cell_strain_skin: float = KINEMATICS_CELL_CONTACT_STRAIN_SKIN

    @property
    def coverage_bound_A(self) -> float:
        """Documented per-atom displacement bound that keeps coverage valid."""
        return 0.5 * float(self.skin_A)


def _screen_anchor_lattice(
    model: "KinematicModel", frames: Sequence[_Frame]
) -> tuple[np.ndarray | None, str]:
    """Anchor lattice of a screen and a note describing where it came from."""
    lattice = current_lattice(model, frames[0][1]) if frames else None
    if lattice is None:
        return None, "no_lattice"
    if model.layout.cell is None:
        return lattice, "cell_slot_absent"
    return lattice, "first_screened_frame_of_a_cell_slot"


def _anchor_strain(
    model: "KinematicModel", frames: Sequence[_Frame]
) -> np.ndarray | None:
    """Strain of the first screened frame, or none when the model has no cell."""
    if model.layout.cell is None or not frames:
        return None
    block = model.layout.slice_for("cell")
    strain = np.array(frames[0][1].values[block], dtype=float, copy=True)
    strain.setflags(write=False)
    return strain


def _frame_anchor_strain(screen: _ContactScreen, slot: int) -> np.ndarray | None:
    """Strain frozen for one screened frame."""
    if screen.anchor_strains:
        return screen.anchor_strains[slot]
    return screen.anchor_strain


def _frame_anchor_lattice(screen: _ContactScreen, slot: int) -> np.ndarray | None:
    """Lattice frozen for one screened frame."""
    if screen.anchor_lattices:
        return screen.anchor_lattices[slot]
    return screen.lattice


def _strain_outside_frozen_ball(
    model: "KinematicModel",
    screen: _ContactScreen,
    state: KinematicState,
    slot: int,
) -> bool:
    """True when the frame's strain leaves its own frozen Frobenius ball."""
    chart = None if model.layout.cell is None else model.layout.cell.chart
    anchor = _frame_anchor_strain(screen, slot)
    if anchor is None or chart is None:
        return True
    block = model.layout.slice_for("cell")
    strain = np.asarray(state.values[block], dtype=float)
    excursion = chart.strain_norm(strain - np.asarray(anchor, dtype=float))
    return bool(excursion > float(screen.cell_strain_skin))


def _frozen_offset_drift(
    screen: _ContactScreen,
    lattice: np.ndarray | None,
    anchor_lattice: np.ndarray | None = None,
) -> float:
    """Largest Cartesian shift of a frozen offset under a lattice change.

    ``drift = max_m ||m @ (L_current - L_anchor)||_2``. ``L_anchor`` is the
    lattice frozen for this frame. An empty offset set drifts by zero. A
    missing lattice cannot certify that bound.
    """
    offsets = {pair.offset for pair in screen.pairs}
    if not offsets:
        return 0.0
    anchor = screen.lattice if anchor_lattice is None else anchor_lattice
    if anchor is None or lattice is None:
        return float("inf")
    delta_l = np.asarray(lattice, dtype=float) - np.asarray(anchor, dtype=float)
    drift = 0.0
    for offset in offsets:
        shift = np.asarray(offset, dtype=float) @ delta_l
        drift = max(drift, float(np.linalg.norm(shift)))
    return drift


def _shared_skin_exhausted(
    screen: _ContactScreen,
    lattice: np.ndarray | None,
    moved: float,
    anchor_lattice: np.ndarray | None = None,
) -> bool:
    """True when image drift and atom motion no longer share half the skin.

    Coverage needs ``drift <= skin / 2`` and ``moved <= skin / 2 - drift``.
    Drift is measured from this frame's frozen lattice. Drift alone above
    half the skin is uncovered even if no atom moved.
    """
    drift = _frozen_offset_drift(screen, lattice, anchor_lattice)
    half = 0.5 * float(screen.skin_A)
    if drift > half:
        return True
    return moved > half - drift


def _offsets_cover_screen(
    model: "KinematicModel",
    objective: TrajectoryObjective,
    frames: Sequence[_Frame],
) -> tuple[bool, str]:
    """True when declared ``image_offsets`` reach every automatic screen pair."""
    lattice, _source = _screen_anchor_lattice(model, frames)
    declared = _declared_offsets(model, lattice, objective)
    if not declared:
        return True, ""
    radius = _screen_radius(objective)
    explicit = _explicit_pairs(model, objective)
    cache: dict[_IndexPair, bool] = {}
    for _index, state, positions in frames:
        frame_lattice = current_lattice(model, state)
        automatic = {
            pair.key
            for pair in _screen_pairs(
                model,
                objective,
                frame_lattice,
                positions,
                radius=radius,
                explicit=explicit,
                declared=(),
                cache=cache,
            )
        }
        declared_pairs = {
            pair.key
            for pair in _screen_pairs(
                model,
                objective,
                frame_lattice,
                positions,
                radius=radius,
                explicit=explicit,
                declared=declared,
                cache=cache,
            )
        }
        missing = sorted(automatic - declared_pairs)
        if missing:
            first, second, offset = missing[0]
            return False, (
                f"declared image_offsets miss pair ({model.atom_ids[first]!r}, "
                f"{model.atom_ids[second]!r}, {offset})"
            )
    return True, ""


def _build_screen(
    model: "KinematicModel",
    objective: TrajectoryObjective,
    frames: Sequence[_Frame],
) -> _ContactScreen:
    """Freeze the conservative pair/image list from the screened frames.

    A fixed-cell list is enumerated on the first frame's lattice, which is
    also every later distance. A variable-cell list unions the pairs found on
    each frame's own lattice and stores that frame's strain and lattice as its
    coverage anchor. Later distances still use each frame's current lattice, so
    an integer offset is never silently replaced by a new minimum image.
    """
    radius = _screen_radius(objective)
    explicit = _explicit_pairs(model, objective)
    lattice, lattice_source = _screen_anchor_lattice(model, frames)
    variable_cell = model.layout.cell is not None
    anchor_strain = _anchor_strain(model, frames)
    declared = _declared_offsets(model, lattice, objective)
    cache: dict[_IndexPair, bool] = {}
    merged: dict[tuple[int, int, tuple[int, int, int]], None] = {}
    anchor_strains: list[np.ndarray] = []
    anchor_lattices: list[np.ndarray] = []
    for _index, state, positions in frames:
        frame_lattice = current_lattice(model, state)
        if variable_cell:
            block = model.layout.slice_for("cell")
            strain = np.array(state.values[block], dtype=float, copy=True)
            strain.setflags(write=False)
            anchor_strains.append(strain)
            if frame_lattice is None:
                raise KinematicError(
                    "a variable-cell contact screen requires a lattice on every frame"
                )
            frozen_lattice = np.array(frame_lattice, dtype=float, copy=True)
            frozen_lattice.setflags(write=False)
            anchor_lattices.append(frozen_lattice)
            enumerate_lattice = frame_lattice
        else:
            # The frozen list is anchored at the first frame's lattice; without
            # any lattice the per-frame accessor is still the one consulted.
            enumerate_lattice = lattice if lattice is not None else frame_lattice
        for pair in _screen_pairs(
            model,
            objective,
            enumerate_lattice,
            positions,
            radius=radius,
            explicit=explicit,
            declared=declared,
            cache=cache,
        ):
            merged.setdefault(pair.key, None)
    ordered = tuple(
        _Pair(first, second, offset) for first, second, offset in sorted(merged)
    )
    return _ContactScreen(
        pairs=ordered,
        reference_positions=tuple(
            np.array(positions, dtype=float, copy=True)
            for _index, _state, positions in frames
        ),
        radius_A=radius,
        skin_A=float(objective.contact_skin_A),
        cutoff_A=float(objective.contact_cutoff_A),
        frames=tuple(index for index, _state, _positions in frames),
        lattice=lattice,
        lattice_source=lattice_source,
        variable_cell=variable_cell,
        anchor_strain=anchor_strain,
        anchor_strains=tuple(anchor_strains),
        anchor_lattices=tuple(anchor_lattices),
    )


def _contact_sum(
    model: "KinematicModel",
    objective: TrajectoryObjective,
    frames: Sequence[_Frame],
    screen: _ContactScreen | None,
    *,
    include_pairs: bool = False,
    frame_weights: Mapping[int, float] | None = None,
) -> tuple[float, dict[str, Any]]:
    """Contact energy over the supplied frames, frozen or rebuilt per frame.

    A fixed-cell frozen screen is evaluated on its anchor lattice. A
    variable-cell frozen screen keeps those integer offsets and evaluates them
    on each frame's current lattice, the same images the coverage test uses.
    Without a screen every frame is screened on its own state lattice.
    """
    cutoff = float(objective.contact_cutoff_A)
    separation = float(objective.contact_min_separation_A)
    policy = _contact_policy(objective).bind(model)
    atom_ids = model.atom_ids
    explicit = _explicit_pairs(model, objective)
    radius = _screen_radius(objective)
    cache: dict[_IndexPair, bool] = {}
    total = 0.0
    minimum_distance = float("inf")
    minimum_pair: tuple[str, str, tuple[int, int, int]] | None = None
    coincidences: list[tuple[str, str, tuple[int, int, int]]] = []
    listed_pairs: list[tuple[str, str, tuple[int, int, int]]] = []
    evaluated = 0
    max_moved = 0.0
    displacement_exhausted = False
    missing_pair = False
    for index, state, positions in frames:
        frame_weight = 1.0 if frame_weights is None else float(frame_weights[index])
        if not np.isfinite(frame_weight) or frame_weight < 0.0:
            raise KinematicError(
                "contact quadrature weights must be finite and non-negative"
            )
        if screen is None or screen.variable_cell:
            frame_lattice = current_lattice(model, state)
        else:
            frame_lattice = screen.lattice
        if screen is None:
            frame_pairs = _screen_pairs(
                model,
                objective,
                frame_lattice,
                positions,
                radius=radius,
                explicit=explicit,
                declared=(),
                cache=cache,
            )
        else:
            frame_pairs = screen.pairs
            if index in screen.frames:
                slot = screen.frames.index(index)
                difference = positions - screen.reference_positions[slot]
                moved = float(np.sqrt(np.max(np.sum(difference * difference, axis=1))))
                max_moved = max(max_moved, moved)
                if screen.variable_cell:
                    anchor_lattice = _frame_anchor_lattice(screen, slot)
                    if _strain_outside_frozen_ball(
                        model, screen, state, slot
                    ) or _shared_skin_exhausted(
                        screen, frame_lattice, moved, anchor_lattice
                    ):
                        displacement_exhausted = True
                elif moved > screen.coverage_bound_A:
                    displacement_exhausted = True
        for pair in frame_pairs:
            distance = _pair_distance(pair, positions, frame_lattice)
            if include_pairs:
                listed_pairs.append(
                    (atom_ids[pair.first], atom_ids[pair.second], pair.offset)
                )
            if distance <= _COINCIDENCE_TOLERANCE_A:
                coincidences.append(
                    (atom_ids[pair.first], atom_ids[pair.second], pair.offset)
                )
            if distance < minimum_distance:
                minimum_distance = distance
                minimum_pair = (
                    atom_ids[pair.first],
                    atom_ids[pair.second],
                    pair.offset,
                )
            total += frame_weight * _pair_energy(
                _coincidence_floor(distance), policy.threshold(pair.first, pair.second)
            )
            evaluated += 1
        if screen is not None and not missing_pair:
            frozen_keys = {pair.key for pair in screen.pairs}
            for pair in _screen_pairs(
                model,
                objective,
                frame_lattice,
                positions,
                radius=policy.policy.max_threshold_A,
                explicit=explicit,
                declared=(),
                cache=cache,
            ):
                if (
                    _pair_distance(pair, positions, frame_lattice)
                    < policy.threshold(pair.first, pair.second)
                    and pair.key not in frozen_keys
                ):
                    missing_pair = True
                    break
        if screen is not None and index not in screen.frames:
            # A frame the screen was not frozen at: its coverage cannot be claimed.
            displacement_exhausted = True
    rebuild_required = bool(displacement_exhausted or missing_pair)
    diagnostics: dict[str, Any] = {
        "energy": float(total),
        "pair_count": 0 if screen is None else len(screen.pairs),
        "frozen_pair_count": 0 if screen is None else len(screen.pairs),
        "evaluated_pair_count": evaluated,
        "minimum_distance_A": (
            float(minimum_distance) if np.isfinite(minimum_distance) else None
        ),
        "minimum_pair": minimum_pair,
        "frozen": screen is not None,
        "rebuild_required": rebuild_required,
        "screen": "rebuilt" if screen is None else "frozen",
        "screen_radius_A": radius,
        "coverage_bound_A": 0.5 * float(objective.contact_skin_A),
        "contact_cutoff_A": cutoff,
        "contact_skin_A": float(objective.contact_skin_A),
        "contact_min_separation_A": separation,
        "contact_policy": policy.policy.to_dict(),
        "max_atom_displacement_A": float(max_moved),
        "displacement_exhausted": bool(displacement_exhausted),
        "missing_pair": bool(missing_pair),
        "coincidence_tolerance_A": _COINCIDENCE_TOLERANCE_A,
        "coincidences": tuple(coincidences),
        "offset_convention": "d = ||x_first - x_second + m L||",
        "lattice_source": (
            "frame_state_lattice" if screen is None else screen.lattice_source
        ),
        "clearance_certificate": "sampled_mesh_only",
        "clearance_note": (
            "clearance is sampled at the stored path frames only; it is not a "
            "proof of continuous clearance"
        ),
    }
    if include_pairs:
        diagnostics["pairs"] = tuple(listed_pairs)
    return total, diagnostics


def contact_energy(
    model: "KinematicModel",
    state: KinematicState,
    objective: TrajectoryObjective | None = None,
    *,
    include_pairs: bool = False,
) -> tuple[float, Mapping[str, Any]]:
    """Periodic contact energy of one state with its pair/image diagnostics.

    Uses a squared-hinge penalty at the minimum separation and the frozen
    image-offset contract; exact coincidence is reported rather than turned into
    a non-differentiable spike. The screen is built on the state lattice
    (:func:`~molcrys_kit.kinematics.forward.current_lattice`) with the exact
    shell enumeration of the documented offset convention. ``include_pairs``
    additionally reports the frozen ``(first_id, second_id, offset)`` list.
    """
    resolved = objective if objective is not None else TrajectoryObjective()
    _validate_states(model, (state,))
    positions = evaluate_positions(model, state)
    frame = (0, state, positions)
    screen = _build_screen(model, resolved, (frame,))
    covered, _ = _screen_coverage(model, resolved, screen, (frame,))
    if not covered:
        raise KinematicError("declared contact screen does not cover the input state")
    energy, diagnostics = _contact_sum(
        model, resolved, (frame,), screen, include_pairs=include_pairs
    )
    return float(energy), diagnostics


def _authoritative_screen(
    model: "KinematicModel",
    objective: TrajectoryObjective,
    frames: Sequence[_Frame],
) -> Mapping[str, Any]:
    """Independent pair/image clearance report of a sampled path.

    Every frame is evaluated on its own state lattice
    (:func:`~molcrys_kit.kinematics.forward.current_lattice`), never on the
    reference lattice of the model.
    """
    cutoff = float(objective.contact_cutoff_A)
    separation = float(objective.contact_min_separation_A)
    policy = _contact_policy(objective).bind(model)
    radius = _screen_radius(objective)
    pbc = np.asarray(model.pbc, dtype=bool)
    explicit = _explicit_pairs(model, objective)
    cache: dict[_IndexPair, bool] = {}
    atom_ids = model.atom_ids
    violations: list[tuple[str, str]] = []
    violating_images: list[tuple[str, str, tuple[int, int, int]]] = []
    violating_thresholds: list[float] = []
    coincidences: list[tuple[str, str]] = []
    screened = 0
    minimum_distance = float("inf")
    minimum_pair: tuple[str, str] | None = None
    for _index, state, positions in frames:
        lattice = current_lattice(model, state)
        n_atoms = positions.shape[0]
        for first in range(n_atoms):
            for second in range(first, n_atoms):
                if (first, second) in explicit:
                    continue
                bonded = first != second and _graph_adjacent(
                    model,
                    first,
                    second,
                    objective.graph_distance_exclusion,
                    cache,
                )
                delta = positions[first] - positions[second]
                if lattice is None or not np.any(pbc):
                    offsets = (
                        [(0, 0, 0)] if float(np.linalg.norm(delta)) < radius else []
                    )
                else:
                    offsets = [
                        tuple(int(x) for x in shift)
                        for shift in translations_within_cartesian(
                            delta, lattice, pbc, radius
                        )
                    ]
                for offset in offsets:
                    if (first == second or bonded) and not any(offset):
                        continue
                    if first == second and offset < tuple(-x for x in offset):
                        continue
                    if policy.excludes(first, second, offset):
                        continue
                    distance = float(
                        np.linalg.norm(
                            delta + _lattice_offset(lattice, np.asarray(offset))
                        )
                    )
                    screened += 1
                    if distance < minimum_distance:
                        minimum_distance = distance
                        minimum_pair = (atom_ids[first], atom_ids[second])
                    if distance < policy.threshold(first, second):
                        violations.append((atom_ids[first], atom_ids[second]))
                        violating_thresholds.append(policy.threshold(first, second))
                        violating_images.append(
                            (atom_ids[first], atom_ids[second], offset)
                        )
                    if distance <= _COINCIDENCE_TOLERANCE_A:
                        coincidences.append((atom_ids[first], atom_ids[second]))
    return {
        "evaluator": "fresh exact pair/image shell enumeration",
        "screened_pair_count": screened,
        "violations": tuple(violations),
        "violating_images": tuple(violating_images),
        "violation_thresholds_A": tuple(violating_thresholds),
        "violation_count": len(violations),
        "coincidences": tuple(coincidences),
        "coincidence_count": len(coincidences),
        "minimum_distance_A": (
            float(minimum_distance) if np.isfinite(minimum_distance) else None
        ),
        "minimum_pair": minimum_pair,
        "radius_A": radius,
        "cutoff_A": cutoff,
        "collision_threshold_A": separation,
        "contact_policy": policy.policy.to_dict(),
        "sampled_frames": len(frames),
        "lattice": "state_lattice(current_lattice)",
        "certificate": "sampled_mesh_only",
        "note": (
            "a sampled screen is not a proof of continuous clearance; the "
            "fresh pair/image enumeration is the independent distance evaluation"
        ),
    }


def _path_frames(
    model: "KinematicModel", states: Sequence[KinematicState]
) -> tuple[_Frame, ...]:
    """Every sampled frame as ``(index, state, positions)`` triples."""
    return tuple(
        (index, states[index], evaluate_positions(model, states[index]))
        for index in range(len(states))
    )


def _mesh_widths(
    lambdas: Sequence[float] | np.ndarray | None,
    count: int,
) -> np.ndarray:
    """Strictly positive interval widths ``lambda[k+1] - lambda[k]``.

    ``None`` selects ``linspace(0, 1, count)``. A zero (or negative) width is a
    typed error: an interval without extent has no defined increment rate.
    """
    if lambdas is None:
        values = np.linspace(0.0, 1.0, count)
    else:
        values = np.asarray(lambdas, dtype=float).reshape(-1)
        if values.size != count:
            raise KinematicError(
                f"lambdas has {values.size} entries for {count} states"
            )
        if not np.isfinite(values).all():
            raise KinematicError("lambdas must be finite")
    widths = np.diff(values)
    if widths.size and bool(np.any(widths <= 0.0)):
        raise KinematicError(
            "lambdas must be strictly increasing; a zero-width interval has no "
            "defined increment rate"
        )
    return widths


def _mesh_node_weights(widths: np.ndarray) -> np.ndarray:
    """Trapezoidal node weights for the complete sampled path."""
    weights = np.zeros(widths.size + 1, dtype=float)
    if widths.size:
        weights[:-1] += 0.5 * widths
        weights[1:] += 0.5 * widths
    return weights


def _mesh_is_uniform(widths: np.ndarray) -> bool:
    """True when every interval has the same width up to floating-point noise."""
    if widths.size == 0:
        return True
    return bool(
        np.allclose(widths, float(widths[0]), rtol=_MESH_UNIFORM_RTOL, atol=0.0)
    )


def _path_terms(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    objective: TrajectoryObjective,
    weighting: np.ndarray,
    *,
    lambdas: Sequence[float] | np.ndarray | None,
    screen: _ContactScreen | None,
    reference_scale: np.ndarray | None = None,
) -> tuple[
    dict[str, float], tuple[str, ...], np.ndarray, Mapping[str, Any], np.ndarray
]:
    """Weighted objective terms, branch notes, interval scales and contacts.

    ``length`` integrates squared velocity, ``smoothness`` integrates squared
    acceleration using centered differences on the nonuniform mesh, and both
    per-frame terms use trapezoidal weights including the frozen endpoints.
    """
    increments, scales, notes = _scaled_increments(
        model, states, weighting, reference_scale=reference_scale
    )
    widths = _mesh_widths(lambdas, len(states))
    rates = increments / widths[:, None]
    length = float(objective.w_length * np.sum(widths[:, None] * rates * rates))
    if widths.size > 1:
        second = rates[1:] - rates[:-1]
        node_widths = 0.5 * (widths[1:] + widths[:-1])
        acceleration = second / node_widths[:, None]
        quadrature = node_widths.copy()
        quadrature[0] += 0.5 * widths[0]
        quadrature[-1] += 0.5 * widths[-1]
        smoothness = float(
            objective.w_smoothness
            * np.sum(quadrature[:, None] * acceleration * acceleration)
        )
    else:
        smoothness = 0.0
    node_weights = _mesh_node_weights(widths)
    deformation = float(
        objective.w_deformation
        * sum(
            node_weights[index] * _deformation_of_state(model, state, weighting)
            for index, state in enumerate(states)
        )
    )
    contact = 0.0
    contact_diagnostics: Mapping[str, Any] = {}
    if widths.size and objective.w_contact > 0.0:
        frames = _path_frames(model, states)
        contact_sum, contact_diagnostics = _contact_sum(
            model,
            objective,
            frames,
            screen,
            frame_weights={
                index: float(weight) for index, weight in enumerate(node_weights)
            },
        )
        contact = float(objective.w_contact * contact_sum)
    terms = {
        "length": length,
        "smoothness": smoothness,
        "deformation": deformation,
        "contact": contact,
        "total": length + smoothness + deformation + contact,
    }
    return terms, notes, scales, contact_diagnostics, widths


def objective_breakdown(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    objective: TrajectoryObjective | None = None,
    *,
    constraints: Sequence["KinematicConstraint"] = (),
    lambdas: Sequence[float] | None = None,
) -> Mapping[str, float]:
    """Per-term objective values of a sampled path (length, smoothness,
    deformation, contact, total) used by tests and reports.

    ``lambdas`` is the mesh of the supplied states. Interval terms approximate
    velocity and acceleration integrals, and per-frame terms use trapezoidal
    weights including endpoints. ``None`` selects ``linspace(0, 1, len(states))``. The
    per-interval widths are reported as one float per interval
    (``interval_width_<k>``, plus ``interval_width_count``,
    ``interval_width_min``, ``interval_width_max``, ``interval_width_mean`` and
    ``mesh_uniform``); every value of the mapping stays a float because the
    path-comparison report formats each entry with ``float()``, so a
    non-uniform mesh is never hidden behind a nested object.

    The screen is frozen from all path frames (deterministically, in
    frame order) and its size is reported as ``frozen_pair_count``;
    ``contact_rebuild_required`` reports honestly when that frozen list is not
    covered by the sampled frames. With ``w_contact == 0`` the contact screen is
    not part of the objective, so no pair list is built and both entries are
    zero. Constraint entries
    (``constraint_penalty``, ``constraint_violation_max``,
    ``constraint_infeasible_frames``) are *reported*, never added to ``total``:
    the penalty mixes the units of the declared residuals and hard constraints
    are enforced by the solver and verified independently, not folded into the
    objective.
    """
    resolved = objective if objective is not None else TrajectoryObjective()
    state_tuple = tuple(states)
    _validate_states(model, state_tuple)
    weighting = _weighting(model, resolved)
    screen: _ContactScreen | None = None
    if resolved.w_contact > 0.0:
        screened = _path_frames(model, state_tuple)
        screen = _build_screen(model, resolved, screened)
        covered, _ = _screen_coverage(model, resolved, screen, screened)
        if not covered:
            raise KinematicError(
                "declared contact screen does not cover the input path"
            )
    terms, notes, scales, diagnostics, widths = _path_terms(
        model, state_tuple, resolved, weighting, lambdas=lambdas, screen=screen
    )
    values: dict[str, float] = dict(terms)
    slot_scales = _slot_scales(model, scales)
    for key, value in slot_scales.items():
        values[f"metric_scale:{key}"] = value
    reported = np.asarray(list(slot_scales.values()), dtype=float)
    values["metric_scale_min"] = float(np.min(reported)) if reported.size else 0.0
    values["metric_scale_max"] = float(np.max(reported)) if reported.size else 0.0
    reference_scale = scales[0] if scales.shape[0] else np.empty(0)
    values["metric_scale_floor_A"] = float(KINEMATICS_REFERENCE_METRIC_FLOOR_A)
    values["metric_scale_floor_count"] = float(
        len(_floored_metric_indices(reference_scale))
    )
    values["metric_scale_min_dof_A"] = (
        float(np.min(reference_scale)) if reference_scale.size else 0.0
    )
    values["frozen_pair_count"] = float(0 if screen is None else len(screen.pairs))
    values["rotation_log_branch_count"] = float(len(notes))
    values["contact_rebuild_required"] = float(
        bool(diagnostics.get("rebuild_required", False))
    )
    values["interval_width_count"] = float(widths.size)
    values["interval_width_min"] = float(np.min(widths)) if widths.size else 0.0
    values["interval_width_max"] = float(np.max(widths)) if widths.size else 0.0
    values["interval_width_mean"] = float(np.mean(widths)) if widths.size else 0.0
    values["mesh_uniform"] = float(_mesh_is_uniform(widths))
    for index, width in enumerate(widths):
        values[f"interval_width_{index}"] = float(width)
    values["constraint_penalty"] = 0.0
    values["constraint_violation_max"] = 0.0
    values["constraint_infeasible_frames"] = 0.0
    if constraints:
        _reports, penalty, worst, frames = _constraint_entries(
            model, state_tuple, constraints
        )
        values["constraint_penalty"] = penalty
        values["constraint_violation_max"] = worst
        values["constraint_infeasible_frames"] = float(frames)
    return values


# ---------------------------------------------------------------------------
# The solver
# ---------------------------------------------------------------------------


class _BudgetExhausted(RuntimeError):
    """Internal marker raised when the wall-clock budget is exceeded."""


class _ModelInadequate(RuntimeError):
    """Internal marker for a model/objective that cannot be evaluated."""


class _CoverageExhausted(RuntimeError):
    """An inner trial left the frozen contact-list coverage envelope."""

    def __init__(self, offsets: np.ndarray, max_moved: float) -> None:
        super().__init__("trial states exceed frozen contact-list coverage")
        self.offsets = np.array(offsets, dtype=float, copy=True)
        self.max_moved = float(max_moved)


def _constraint_entries(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    constraints: Sequence["KinematicConstraint"],
) -> tuple[tuple[Any, ...], float, float, int]:
    """Independent residual reports, mixed-unit penalty, worst and frame count."""
    reports: list[Any] = []
    penalty = 0.0
    worst = 0.0
    infeasible = 0
    for state in states:
        frame_bad = False
        for report in constraint_residuals(model, state, constraints):
            reports.append(report)
            if report.kind is ConstraintKind.DIAGNOSTIC:
                continue
            violations = report.violations()
            penalty += float(np.sum(np.maximum(violations, 0.0) ** 2))
            if report.violated():
                frame_bad = True
                worst = max(worst, float(np.max(violations)))
        if frame_bad:
            infeasible += 1
    return tuple(reports), penalty, worst, infeasible


def _resolve_lambdas(lambdas: Sequence[float] | None, count: int) -> np.ndarray:
    if lambdas is None:
        return np.linspace(0.0, 1.0, count)
    values = np.asarray(lambdas, dtype=float).reshape(-1)
    if values.size != count:
        raise KinematicError(f"lambdas has {values.size} entries for {count} states")
    if not np.isfinite(values).all() or not bool(np.all(np.diff(values) > 0.0)):
        raise KinematicError("lambdas must be finite and strictly increasing")
    return np.array(values, dtype=float, copy=True)


def _resolve_free_indices(
    count: int,
    free_indices: Sequence[int] | None,
) -> tuple[int, ...]:
    """Deterministic, validated set of movable interior frames."""
    allowed = tuple(range(1, max(count - 1, 1)))
    if free_indices is None:
        return allowed
    resolved = tuple(int(index) for index in free_indices)
    if any(index not in set(allowed) for index in resolved):
        raise KinematicError(
            f"free_indices must be interior frames in [1, {count - 2}]; endpoints "
            "are always frozen"
        )
    if len(set(resolved)) != len(resolved):
        raise KinematicError("free_indices must not repeat a frame")
    if list(resolved) != sorted(resolved):
        raise KinematicError("free_indices must be strictly increasing")
    return resolved


def _interval_scales(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    weighting: np.ndarray,
) -> dict[str, float]:
    """Metric scale report of a path, per tangent slot."""
    _increments, scales, _notes = _scaled_increments(model, states, weighting)
    return _slot_scales(model, scales)


def _early_result(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    objective: TrajectoryObjective,
    lambdas: np.ndarray,
    status: SolverStatus,
    message: str,
    *,
    budget: SolverBudget,
    metric_scale: Mapping[str, float] | None = None,
    constraint_reports: Sequence[Any] = (),
    reason: str = "",
) -> OptimizationResult:
    """Result of a request the layer refuses or cannot repair."""
    report: dict[str, Any] = {
        "support": status.value,
        "reason": message,
        "budget_max_iterations": int(budget.max_iterations),
        "iteration_budget": int(budget.max_iterations),
        "wall_clock_budget_seconds": budget.max_wall_seconds,
        "wall_clock_hit": reason == "wall_clock",
        "deadline_anchor": "start_of_call",
        "clearance_certificate": "not_evaluated",
    }
    if reason:
        report["reason_code"] = reason
    return OptimizationResult(
        model=model,
        states=tuple(states),
        lambdas=lambdas,
        status=status,
        objective=objective,
        initial_value=float("nan"),
        final_value=float("nan"),
        iterations=0,
        objective_history=(),
        pair_list_rebuilds=0,
        metric_scale_A=dict(metric_scale or {}),
        constraint_reports=tuple(constraint_reports),
        contact_report=report,
        message=f"{status.value}: {message}",
    )


def _unsupported(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    objective: TrajectoryObjective,
    lambdas: np.ndarray,
    message: str,
    *,
    budget: SolverBudget,
    metric_scale: Mapping[str, float] | None = None,
    reason: str = "",
) -> OptimizationResult:
    return _early_result(
        model,
        states,
        objective,
        lambdas,
        SolverStatus.UNSUPPORTED,
        f"{message}; the request was refused rather than silently degraded",
        budget=budget,
        metric_scale=metric_scale,
        reason=reason,
    )


def _declared_bounds(model: "KinematicModel") -> dict[str, tuple[float, float]]:
    """Component bounds shared with state feasibility validation."""
    from ._feasibility import declared_bounds

    return declared_bounds(model)


def _offset_bounds(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    free: Sequence[int],
) -> np.ndarray:
    """Per-variable box of the solver variables, shape ``(n, 2)``.

    The solver moves a movable frame by a tangent offset applied to its input
    state, so a declared chart interval ``[lo, hi]`` on a coordinate whose input
    value is ``v`` becomes the offset interval ``[lo - v, hi - v]``; every other
    variable is unbounded. The box is derived from the model layout, per movable
    frame, exactly as the solver consumes the variables - never from the
    reference state, which is not the state the offsets are applied to.
    """
    size = tangent_size(model)
    slices = tangent_slices(model)
    bounds = np.tile(np.array([-np.inf, np.inf], dtype=float), (size * len(free), 1))
    declared = _declared_bounds(model)
    if not declared:
        return bounds
    for slot, frame in enumerate(free):
        values = states[frame].values
        for key, (low, high) in declared.items():
            block = slices[key]
            layout_block = model.layout.slice_for(key)
            for offset in range(block.start, block.stop):
                value = float(values[layout_block.start + (offset - block.start)])
                bounds[slot * size + offset, 0] = low - value
                bounds[slot * size + offset, 1] = high - value
    return bounds


def _clip_offsets_to_bounds(
    x: np.ndarray, bounds: np.ndarray
) -> tuple[np.ndarray, int, float]:
    """Retract variables onto their declared box.

    Returns the clipped vector, the number of variables whose bound was
    violated beyond :data:`_BOUND_VERIFY_TOL` and the worst excess before
    clipping.
    """
    values = np.asarray(x, dtype=float)
    low = bounds[:, 0]
    high = bounds[:, 1]
    excess = np.maximum(np.maximum(low - values, values - high), 0.0)
    violated = int(np.count_nonzero(excess > _BOUND_VERIFY_TOL))
    worst = float(np.max(excess)) if violated else 0.0
    return np.clip(values, low, high), violated, worst


def _bound_violations(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    frames: Sequence[int],
) -> tuple[int, float]:
    """Number and worst excess of declared chart bound violations.

    Checks the stored chart values of every named frame against
    ``JointSlot.bounds`` / ``LocalModeSlot.bounds`` with
    :data:`_BOUND_VERIFY_TOL`, i.e. against the same contract the offset box is
    derived from, and independently of how the state was produced.
    """
    from ._feasibility import state_bound_violations

    violations = [
        item
        for index in frames
        for item in state_bound_violations(model, states[index])
    ]
    return len(violations), max((value for _key, value in violations), default=0.0)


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
    solve on the movable frames and re-verified independently at every frame
    afterwards; a solve that cannot enforce them returns
    ``SolverStatus.INFEASIBLE_CONSTRAINTS`` instead of a converged state.

    Joint and local-mode bounds and the cell strain norm bound are enforced.
    The solver derives one box in its own offset variables per movable
    frame and adds the strain-ball inequality for a variable cell. It retracts
    any returned variable that
    still violates its bound and re-evaluates the objective there, and reports
    ``bounds_clipped`` in the diagnostics and the message. A bound violation that
    survives retraction is never reported as convergence. The input path itself
    must lie inside the declared bounds; a request whose start point is off its
    declared chart is refused rather than silently moved onto it.

    Scheduled ring-bond models return ``SolverStatus.UNSUPPORTED``: this entry
    point accepts only constraints shared by all frames and cannot enforce the
    distinct hard bond targets carried by a continuation schedule.

    The inner iteration uses the analytic gradient of this geometric objective.
    The objective is not an energy surface, a nudged elastic band or a
    transition-state search.
    """
    call_started = time.monotonic()
    resolved_objective = objective if objective is not None else TrajectoryObjective()
    resolved_budget = budget if budget is not None else SolverBudget()
    state_tuple = tuple(states)
    _validate_states(model, state_tuple)
    lam = _resolve_lambdas(lambdas, len(state_tuple))
    if (getattr(model, "provenance", {}) or {}).get("ring_bond_policy") == "scheduled":
        return _unsupported(
            model,
            state_tuple,
            resolved_objective,
            lam,
            "scheduled ring bonds require per-frame hard targets, which trajectory "
            "optimization cannot enforce",
            budget=resolved_budget,
            reason="scheduled_bond_targets_unsupported",
        )

    from scipy.optimize import minimize

    from ._feasibility import merge_model_constraints
    from .trajectory_gradient import (
        _retraction_offset_gradient,
        trajectory_objective_gradient,
    )

    resolved_constraints = merge_model_constraints(model, constraints)
    if len(state_tuple) < 3:
        return _unsupported(
            model,
            state_tuple,
            resolved_objective,
            lam,
            "trajectory optimisation needs at least three frames; a shorter path "
            "has no interior state to retract",
            budget=resolved_budget,
        )
    free = _resolve_free_indices(len(state_tuple), free_indices)
    weighting = _weighting(model, resolved_objective)
    reference_scale = _metric_scale(model, state_tuple[0], weighting)
    if not free:
        return _unsupported(
            model,
            state_tuple,
            resolved_objective,
            lam,
            "no movable interior frame was declared",
            budget=resolved_budget,
        )
    if resolved_objective.w_length <= 0.0 and resolved_objective.w_deformation <= 0.0:
        return _unsupported(
            model,
            state_tuple,
            resolved_objective,
            lam,
            "the declared weights leave no first-difference or deformation term; a "
            "second-difference penalty alone never bounds motion",
            budget=resolved_budget,
        )
    if resolved_objective.w_contact > 0.0 and resolved_objective.image_offsets:
        covered, why = _offsets_cover_screen(
            model, resolved_objective, _path_frames(model, state_tuple)
        )
        if not covered:
            return _unsupported(
                model,
                state_tuple,
                resolved_objective,
                lam,
                why,
                budget=resolved_budget,
                metric_scale=_interval_scales(model, state_tuple, weighting),
            )
    input_frames = tuple(range(len(state_tuple)))
    input_violations, input_worst = _bound_violations(model, state_tuple, input_frames)
    if input_violations:
        return _unsupported(
            model,
            state_tuple,
            resolved_objective,
            lam,
            "the input path already violates a declared chart bound "
            f"({input_violations} coordinate(s), worst excess {input_worst:.3e} in "
            "the bound's own unit); the caller's states are never silently moved "
            "onto the declared chart",
            budget=resolved_budget,
            metric_scale=_interval_scales(model, state_tuple, weighting),
            reason="input_violates_declared_bounds",
        )

    size = tangent_size(model)
    free_set = set(free)
    slot_of = {frame: slot for slot, frame in enumerate(free)}
    x0 = np.zeros(size * len(free), dtype=float)
    offset_bounds = _offset_bounds(model, state_tuple, free)
    x0, start_clipped, start_excess = _clip_offsets_to_bounds(x0, offset_bounds)

    # One unit of the inner solver's Euclidean step should correspond to a
    # modest atom displacement, even when root translations are fractional in a
    # large cell. This is a fixed change of variables only: W0 and the actual
    # objective do not change, and the exact coverage check remains decisive.
    if resolved_objective.w_contact > 0.0:
        unweighted_scale = _metric_scale(
            model, state_tuple[0], np.ones(model.view.n_atoms, dtype=float)
        )
        if not np.isfinite(unweighted_scale).all():
            raise KinematicError("the unweighted search metric must be finite")
        active = unweighted_scale > np.finfo(float).eps
        per_slot = np.ones(size, dtype=float)
        if np.any(active):
            radius = (
                KINEMATICS_CONTACT_RESTART_FRACTION
                * 0.5
                * float(resolved_objective.contact_skin_A)
                / np.sqrt(np.count_nonzero(active))
            )
            # A positive floor prevents variable conversion from underflowing;
            # the exact coverage test remains authoritative at extreme scales.
            per_slot[active] = np.clip(
                radius / unweighted_scale[active], np.sqrt(np.finfo(float).eps), 1.0
            )
        search_scale = np.tile(per_slot, len(free))
    else:
        search_scale = np.ones_like(x0)
    search_bounds = [
        (
            None if lower is None else lower / scale,
            None if upper is None else upper / scale,
        )
        for (lower, upper), scale in zip(offset_bounds, search_scale, strict=True)
    ]

    def states_from(x: np.ndarray) -> tuple[KinematicState, ...]:
        rebuilt: list[KinematicState] = []
        for index, state in enumerate(state_tuple):
            if index in free_set:
                offset = slot_of[index] * size
                rebuilt.append(
                    apply_tangent(
                        model, state, np.asarray(x[offset : offset + size], dtype=float)
                    )
                )
            else:
                rebuilt.append(state)
        return tuple(rebuilt)

    reference_reports = constraint_residuals(
        model, state_tuple[0], resolved_constraints
    )
    classified = tuple(zip(resolved_constraints, reference_reports, strict=True))
    hard_pairs = tuple(
        (item, report)
        for item, report in classified
        if report.kind in (ConstraintKind.EQUALITY, ConstraintKind.INEQUALITY)
    )
    hard = tuple(item for item, _report in hard_pairs)
    frozen_states = tuple(
        state for index, state in enumerate(state_tuple) if index not in free_set
    )
    if hard and frozen_states:
        # A frozen frame cannot be repaired by the optimiser: a hard residual it
        # already violates makes the whole request infeasible, and that is
        # reported instead of letting a rank-deficient constraint row poison the
        # inner solver.
        frozen_reports, _penalty, worst, _frames = _constraint_entries(
            model, frozen_states, resolved_constraints
        )
        if any(
            report.violated()
            for report in frozen_reports
            if report.kind is not ConstraintKind.DIAGNOSTIC
        ):
            reports, _penalty, _worst, _frames = _constraint_entries(
                model, state_tuple, resolved_constraints
            )
            return _early_result(
                model,
                state_tuple,
                resolved_objective,
                lam,
                SolverStatus.INFEASIBLE_CONSTRAINTS,
                "a frozen frame already violates a hard constraint (worst "
                f"violation {worst:.3e} in the residual's own unit); frozen frames "
                "are never moved and a local solver cannot prove infeasibility",
                budget=resolved_budget,
                metric_scale=_interval_scales(model, state_tuple, weighting),
                constraint_reports=reports,
                reason="frozen_frame_violates_hard_constraint",
            )
    equality_parts = [
        np.full(report.size, report.kind is ConstraintKind.EQUALITY, dtype=bool)
        for _index in free
        for _item, report in hard_pairs
    ]
    equality_mask = (
        np.concatenate(equality_parts) if equality_parts else np.zeros(0, dtype=bool)
    )
    inequality_mask = ~equality_mask

    def constraint_vector(x: np.ndarray) -> np.ndarray:
        """Raw equality/inequality residuals of every movable frame, in order."""
        states_now = states_from(x)
        values: list[np.ndarray] = []
        for index in free:
            for report in constraint_residuals(model, states_now[index], hard):
                values.append(np.asarray(report.residuals, dtype=float))
        if not values:  # pragma: no cover - guarded by an empty hard set
            return np.zeros(0, dtype=float)
        return np.concatenate(values)

    def physical_offsets(search_offsets: np.ndarray) -> np.ndarray:
        return np.asarray(search_offsets, dtype=float) * search_scale

    def cell_feasibility(x: np.ndarray) -> np.ndarray:
        """SLSQP inequality for the complete strain ball of each free frame."""
        states_now = states_from(x)
        limit = float(model.cell_chart.max_strain)
        block = model.layout.slice_for("cell")
        return np.asarray(
            [
                limit * limit
                - model.cell_chart.strain_norm(states_now[index].values[block]) ** 2
                for index in free
            ]
        )

    deadline = (
        None
        if resolved_budget.max_wall_seconds is None
        else call_started + float(resolved_budget.max_wall_seconds)
    )
    history: list[float] = []
    screen: _ContactScreen | None = None
    termination: dict[str, str] = {}
    coverage_events = 0
    coverage_backtracks = 0
    constraint_precision_refinements = 0
    slsqp_ftol = float(resolved_budget.convergence_tol)
    inner_iterations: list[int] = []
    inner_callback_count = 0
    accepted_x = np.array(x0, dtype=float, copy=True)
    accepted_value: float | None = None
    bounds_events: list[tuple[int, float]] = []
    if start_clipped:
        bounds_events.append((start_clipped, start_excess))

    def evaluate(x: np.ndarray) -> float:
        if deadline is not None and time.monotonic() > deadline:
            raise _BudgetExhausted("max_wall_seconds exceeded")
        states_now = states_from(x)
        if screen is not None:
            covered, moved = _screen_coverage(
                model, resolved_objective, screen, _path_frames(model, states_now)
            )
            if not covered:
                raise _CoverageExhausted(x, moved)
        terms, _notes, _scales, _diagnostics, _widths = _path_terms(
            model,
            states_now,
            resolved_objective,
            weighting,
            lambdas=lam,
            screen=screen,
            reference_scale=reference_scale,
        )
        value = float(terms["total"])
        if not np.isfinite(value):
            raise _ModelInadequate("the objective is not finite at the trial states")
        return value

    def record(x: np.ndarray) -> None:
        """Objective history entry per inner iteration."""
        nonlocal accepted_x, accepted_value, inner_callback_count
        inner_callback_count += 1
        try:
            value = float(evaluate(x))
            history.append(value)
            accepted_x = np.array(x, dtype=float, copy=True)
            accepted_value = value
        except _BudgetExhausted:
            raise
        except _ModelInadequate:
            # The same evaluation raises inside the line search and ends the
            # inner solve with an explicit model-inadequacy report.
            return

    def hard_violation_vector(x: np.ndarray) -> np.ndarray:
        """Positive hard residual excesses, kept in each component's own unit."""
        if not hard:
            return np.zeros(0, dtype=float)
        states_now = states_from(x)
        return np.concatenate(
            [
                np.maximum(report.violations(), 0.0)
                for index in free
                for report in constraint_residuals(model, states_now[index], hard)
            ]
        )

    def covered_restart(exhausted: _CoverageExhausted) -> tuple[np.ndarray, int]:
        """Backtrack to a covered point that improves the objective or feasibility."""
        if screen is None:  # pragma: no cover - coverage requires a screen
            raise _ModelInadequate("coverage restart requires a frozen screen")
        base = np.array(accepted_x, dtype=float, copy=True)
        covered, _ = _screen_coverage(
            model, resolved_objective, screen, _path_frames(model, states_from(base))
        )
        if not covered:
            # The previous accepted point can belong to an older screen after
            # a restart; the current screen was built at x_current.
            base = np.array(x_current, dtype=float, copy=True)
            covered, _ = _screen_coverage(
                model,
                resolved_objective,
                screen,
                _path_frames(model, states_from(base)),
            )
        if not covered:
            raise _ModelInadequate(
                "no covered anchor is available for a contact restart"
            )
        base_value = evaluate(base)
        base_violations = hard_violation_vector(base)
        direction = np.asarray(exhausted.offsets, dtype=float) - base
        scale = max(exhausted.max_moved, screen.coverage_bound_A)
        fraction = min(
            1.0, KINEMATICS_CONTACT_RESTART_FRACTION * screen.coverage_bound_A / scale
        )
        reductions = 0
        while fraction > np.finfo(float).eps:
            candidate, _clipped, _excess = _clip_offsets_to_bounds(
                base + fraction * direction, offset_bounds
            )
            if np.array_equal(candidate, base):
                break
            covered, _ = _screen_coverage(
                model,
                resolved_objective,
                screen,
                _path_frames(model, states_from(candidate)),
            )
            if covered:
                if evaluate(candidate) < base_value:
                    return candidate, reductions
                if np.any(base_violations > 0.0):
                    violations = hard_violation_vector(candidate)
                    if np.all(violations <= base_violations) and np.any(
                        violations < base_violations
                    ):
                        return candidate, reductions
            fraction *= 0.5
            reductions += 1
        if not np.array_equal(base, x_current):
            # An accepted point on the old envelope can be safely recentered.
            return base, reductions
        raise _ModelInadequate(
            "cannot find an improving trial within frozen contact coverage"
        )

    if resolved_objective.w_contact > 0.0:
        start_states = states_from(x0)
        screen = _build_screen(
            model, resolved_objective, _path_frames(model, start_states)
        )
    try:
        initial_value = evaluate(x0)
    except _CoverageExhausted as exhausted:
        return _unsupported(
            model,
            state_tuple,
            resolved_objective,
            lam,
            "the input path does not fit its frozen per-frame contact-screen "
            f"anchors ({exhausted})",
            budget=resolved_budget,
            metric_scale=_interval_scales(model, state_tuple, weighting),
            reason="input_outside_contact_coverage",
        )
    except _BudgetExhausted as exhausted:
        return _early_result(
            model,
            state_tuple,
            resolved_objective,
            lam,
            SolverStatus.BUDGET_EXHAUSTED,
            f"the wall-clock budget was already exhausted before the first "
            f"evaluation: {exhausted}",
            budget=resolved_budget,
            metric_scale=_interval_scales(model, state_tuple, weighting),
            reason="wall_clock",
        )
    except _ModelInadequate as inadequate:
        return _early_result(
            model,
            state_tuple,
            resolved_objective,
            lam,
            SolverStatus.MODEL_INADEQUATE,
            f"the objective cannot be evaluated on the input path: {inadequate}",
            budget=resolved_budget,
            metric_scale=_interval_scales(model, state_tuple, weighting),
            reason="model",
        )
    x_current = np.array(x0, dtype=float, copy=True)
    accepted_value = float(initial_value)
    rebuilds = 0
    iterations = 0
    inner_success = False
    inner_message = ""
    final_value = float(initial_value)

    def jac(search_offsets: np.ndarray) -> np.ndarray:
        """Analytic gradient in the scaled coordinates passed to the solver.

        The coverage check matches :func:`evaluate`. A trial outside the frozen
        list raises :class:`_CoverageExhausted` with the physical offsets, so
        the restart path is unchanged. The returned value is the derivative
        with respect to the search variables: the tangent gradient is pulled
        back through the rotation retraction and then multiplied by
        ``search_scale``.
        """
        if deadline is not None and time.monotonic() > deadline:
            raise _BudgetExhausted("max_wall_seconds exceeded")
        physical = physical_offsets(search_offsets)
        states_now = states_from(physical)
        if screen is not None:
            covered, moved = _screen_coverage(
                model,
                resolved_objective,
                screen,
                _path_frames(model, states_now),
            )
            if not covered:
                raise _CoverageExhausted(physical, moved)
        tangent_gradient = trajectory_objective_gradient(
            model,
            states_now,
            resolved_objective,
            lambdas=lam,
            weighting=weighting,
            reference_scale=reference_scale,
            screen=screen,
            free_indices=free,
        )
        if (
            tangent_gradient.shape != physical.shape
            or not np.isfinite(tangent_gradient).all()
        ):
            raise _ModelInadequate(
                "the analytic objective gradient is not finite or does not match "
                "the offset variables"
            )
        physical_gradient = _retraction_offset_gradient(
            model, physical, tangent_gradient, free
        )
        return np.ascontiguousarray(physical_gradient * search_scale, dtype=float)

    while True:
        # The declared iteration ceiling is a budget of the whole call, not of
        # one inner solve: every inner solve receives what is left of it.
        remaining = int(resolved_budget.max_iterations) - iterations
        if remaining <= 0:
            termination["iteration_budget"] = (
                "the accumulated iteration budget max_iterations="
                f"{resolved_budget.max_iterations} is exhausted"
            )
            break
        inner_callback_count = 0
        options: dict[str, Any] = {"maxiter": remaining}
        scipy_constraints: list[dict[str, Any]] = []
        cell_constrained = (
            model.cell_chart is not None and model.cell_chart.max_strain > 0.0
        )
        if hard or cell_constrained:
            method = "SLSQP"
            options["ftol"] = slsqp_ftol
            if bool(np.any(equality_mask)):
                scipy_constraints.append(
                    {
                        "type": "eq",
                        "fun": lambda x, mask=equality_mask: constraint_vector(x)[mask],
                    }
                )
            if bool(np.any(inequality_mask)):
                scipy_constraints.append(
                    {
                        "type": "ineq",
                        "fun": lambda x, mask=inequality_mask: constraint_vector(x)[
                            mask
                        ],
                    }
                )
            if cell_constrained:
                scipy_constraints.append({"type": "ineq", "fun": cell_feasibility})
        else:
            method = "L-BFGS-B"
            options["ftol"] = float(resolved_budget.convergence_tol)
            options["gtol"] = _PROJECTED_GRADIENT_TOL * float(np.min(search_scale))
        outcome_iterations = 0
        try:
            outcome = minimize(
                lambda x: evaluate(physical_offsets(x)),
                x_current / search_scale,
                method=method,
                # Analytic derivative of the geometric objective. ``jac`` checks
                # frozen-list coverage itself and raises ``_CoverageExhausted``;
                # it does not fall back to numerical differences.
                jac=jac,
                bounds=search_bounds,
                constraints=[
                    {
                        **constraint,
                        "fun": lambda x, fun=constraint["fun"]: fun(
                            physical_offsets(x)
                        ),
                    }
                    for constraint in scipy_constraints
                ],
                callback=lambda x: record(physical_offsets(x)),
                options=options,
            )
            outcome_iterations = max(0, int(getattr(outcome, "nit", 0) or 0))
            candidate, clipped_variables, clip_excess = _clip_offsets_to_bounds(
                physical_offsets(outcome.x), offset_bounds
            )
            if clipped_variables:
                bounds_events.append((clipped_variables, clip_excess))
            if screen is not None:
                covered, moved = _screen_coverage(
                    model,
                    resolved_objective,
                    screen,
                    _path_frames(model, states_from(candidate)),
                )
                if not covered:
                    raise _CoverageExhausted(candidate, moved)
            candidate_value = float(
                evaluate(candidate) if clipped_variables else outcome.fun
            )
            if not np.isfinite(candidate_value):
                raise _ModelInadequate(
                    "the inner solver returned a non-finite objective"
                )
        except _CoverageExhausted as exhausted:
            # A trial never reaches the energy calculation outside its frozen
            # envelope. Backtrack to a covered point before building a fresh
            # list; every aborted inner solve consumes at least one iteration
            # of the global budget.
            used = min(remaining, max(1, inner_callback_count, outcome_iterations))
            inner_iterations.append(used)
            iterations += used
            coverage_events += 1
            inner_success = False
            inner_message = str(exhausted)
            if rebuilds >= int(resolved_budget.max_pair_list_rebuilds):
                termination["rebuild_budget"] = (
                    "pair_list_rebuilds reached max_pair_list_rebuilds="
                    f"{resolved_budget.max_pair_list_rebuilds}"
                )
                x_current = np.array(accepted_x, copy=True)
                final_value = float(accepted_value)
                break
            if iterations >= int(resolved_budget.max_iterations):
                termination["iteration_budget"] = (
                    "the accumulated iteration budget max_iterations="
                    f"{resolved_budget.max_iterations} is exhausted"
                )
                x_current = np.array(accepted_x, copy=True)
                final_value = float(accepted_value)
                break
            try:
                x_current, reductions = covered_restart(exhausted)
            except _BudgetExhausted as wall:
                termination["wall_clock"] = str(wall)
                inner_message = str(wall)
                x_current = np.array(accepted_x, copy=True)
                final_value = float(accepted_value)
                break
            except _ModelInadequate as inadequate:
                termination["model"] = str(inadequate)
                x_current = np.array(accepted_x, copy=True)
                final_value = float(accepted_value)
                break
            coverage_backtracks += reductions
            trial_frames = _path_frames(model, states_from(x_current))
            screen = _build_screen(model, resolved_objective, trial_frames)
            rebuilds += 1
            covered, _moved = _screen_coverage(
                model, resolved_objective, screen, trial_frames
            )
            if not covered:
                termination["coverage_unsupported"] = (
                    "a rebuilt pair list cannot cover the trial, for example because "
                    "the declared image offsets omit an active pair"
                )
                x_current = np.array(accepted_x, copy=True)
                final_value = float(accepted_value)
                break
            try:
                trial_value = evaluate(x_current)
            except _BudgetExhausted as exhausted_time:
                termination["wall_clock"] = str(exhausted_time)
                inner_message = str(exhausted_time)
                x_current = np.array(accepted_x, copy=True)
                final_value = float(accepted_value)
                break
            except _ModelInadequate as inadequate:
                termination["model"] = str(inadequate)
                x_current = np.array(accepted_x, copy=True)
                final_value = float(accepted_value)
                break
            final_value = float(trial_value)
            if trial_value <= float(accepted_value):
                accepted_x = np.array(x_current, copy=True)
                accepted_value = float(trial_value)
            continue
        except _BudgetExhausted as exhausted:
            used = min(remaining, max(inner_callback_count, outcome_iterations))
            if used:
                inner_iterations.append(used)
                iterations += used
            inner_message = str(exhausted)
            termination["wall_clock"] = inner_message
            x_current = np.array(accepted_x, copy=True)
            final_value = float(accepted_value)
            break
        except _ModelInadequate as inadequate:
            used = min(remaining, max(inner_callback_count, outcome_iterations))
            if used:
                inner_iterations.append(used)
                iterations += used
            inner_message = str(inadequate)
            termination["model"] = inner_message
            x_current = np.array(accepted_x, copy=True)
            final_value = float(accepted_value)
            break
        x_current = np.array(candidate, dtype=float, copy=True)
        final_value = candidate_value
        used = min(remaining, max(inner_callback_count, outcome_iterations))
        inner_iterations.append(used)
        iterations += used
        inner_success = bool(outcome.success)
        inner_message = str(getattr(outcome, "message", "") or "")
        if inner_success and hard and constraint_precision_refinements == 0:
            # SLSQP's ftol also governs objective progress and combines raw
            # constraint components of different units. Its success flag alone
            # does not imply each component met its declared tolerance.
            current_states = states_from(x_current)
            current_reports = tuple(
                report
                for index in free
                for report in constraint_residuals(model, current_states[index], hard)
            )
            if any(report.violated() for report in current_reports):
                smallest_tolerance = min(
                    tolerance
                    for report in current_reports
                    for tolerance in report.tolerances
                )
                # This scalar is only a numerical solve target; the actual
                # acceptance test remains component-wise in each original unit.
                stricter_ftol = max(
                    np.finfo(float).eps,
                    min(0.5 * slsqp_ftol, 0.5 * smallest_tolerance),
                )
                if stricter_ftol < slsqp_ftol and iterations < int(
                    resolved_budget.max_iterations
                ):
                    if used == 0:
                        inner_iterations[-1] = 1
                        iterations += 1
                    if iterations < int(resolved_budget.max_iterations):
                        constraint_precision_refinements += 1
                        slsqp_ftol = stricter_ftol
                        accepted_x = np.array(x_current, copy=True)
                        accepted_value = final_value
                        inner_success = False
                        continue
                if iterations >= int(resolved_budget.max_iterations):
                    termination["iteration_budget"] = (
                        "the accumulated iteration budget max_iterations="
                        f"{resolved_budget.max_iterations} is exhausted"
                    )
        if not inner_success and iterations >= int(resolved_budget.max_iterations):
            termination["iteration_budget"] = (
                "the accumulated iteration budget max_iterations="
                f"{resolved_budget.max_iterations} is exhausted"
            )
        break

    final_states = states_from(x_current)
    final_frames = _path_frames(model, final_states)
    from ._contact_geometry import severe_overlap_report

    severe_frames = []
    severe_error = None
    for index, state, positions in final_frames:
        try:
            entry = dict(severe_overlap_report(model, state, positions))
        except Exception as exc:  # noqa: BLE001 - an unverifiable result fails closed
            severe_error = (
                f"independent severe-overlap check failed at frame {index}: {exc}"
            )
            break
        for key in ("minimum_margin_A", "distance_A"):
            if not np.isfinite(entry[key]):
                entry[key] = None
        severe_frames.append({"frame": index, **entry})
    severe_violations = sum(int(entry["violation_count"]) for entry in severe_frames)
    reports, _penalty, _worst, _frames = _constraint_entries(
        model, final_states, resolved_constraints
    )
    satisfied = all(
        not report.violated()
        for report in reports
        if report.kind is not ConstraintKind.DIAGNOSTIC
    )
    authoritative = _authoritative_screen(model, resolved_objective, final_frames)
    (
        independent_terms,
        _notes,
        _scales,
        independent_diagnostics,
        widths,
    ) = _path_terms(
        model,
        final_states,
        resolved_objective,
        weighting,
        lambdas=lam,
        screen=None,
        reference_scale=reference_scale,
    )
    consistency = abs(independent_terms["total"] - final_value) <= (
        _OBJECTIVE_CONSISTENCY_RTOL * max(1.0, abs(final_value))
    )
    coverage_valid = True
    max_moved = 0.0
    if screen is not None:
        coverage_valid, max_moved = _screen_coverage(
            model, resolved_objective, screen, final_frames
        )
    violations = int(authoritative["violation_count"])
    coincidences = int(authoritative["coincidence_count"])
    branch_notes = _branch_notes(model, final_states)
    metric_scale = _scale_by_key(model, reference_scale)
    remaining_bounds, remaining_bound_excess = _bound_violations(
        model, final_states, tuple(range(len(final_states)))
    )
    clipped_variables = int(sum(moved for moved, _excess in bounds_events))
    contact_report: dict[str, Any] = {
        "reference_metric_floor_A": float(KINEMATICS_REFERENCE_METRIC_FLOOR_A),
        "reference_metric_floor_indices": _floored_metric_indices(reference_scale),
        "reference_metric_floor_labels": _floored_metric_labels(model, reference_scale),
        "reference_metric_scales_A": tuple(float(value) for value in reference_scale),
        "reference_lattice_metric": (
            "a0^2 * ||solve(L(q0), dL)||_F^2; a0=det(L(q0))^(1/3)"
            if model.layout.cell is not None
            else "not_applicable"
        ),
        "frozen_pair_count": 0 if screen is None else len(screen.pairs),
        "pair_list_rebuilds": rebuilds,
        "max_pair_list_rebuilds": int(resolved_budget.max_pair_list_rebuilds),
        "coverage_valid": bool(coverage_valid),
        "coverage_trivial_no_pairs": bool(
            screen is not None
            and _nonperiodic_contact_topology_empty(model, resolved_objective, screen)
        ),
        "coverage_bound_A": 0.5 * float(resolved_objective.contact_skin_A),
        "max_atom_displacement_A": float(max_moved),
        "screen_radius_A": _screen_radius(resolved_objective),
        "inner_success": bool(inner_success),
        "inner_message": inner_message,
        "objective_consistent": bool(consistency),
        "independent_violations": violations,
        "independent_coincidences": coincidences,
        "independent_severe_overlap_violations": severe_violations,
        "independent_severe_overlap_frames": tuple(severe_frames),
        "independent_severe_overlap_error": severe_error,
        "authoritative": authoritative,
        "frozen_rebuild_required": bool(
            independent_diagnostics.get("rebuild_required", False)
        ),
        "rotation_log_branch": branch_notes,
        "rotation_log_branch_count": len(branch_notes),
        "constraints_satisfied": bool(satisfied),
        "contact_active": bool(resolved_objective.w_contact > 0.0),
        "coverage_exhaustion_events": coverage_events,
        "coverage_backtracks": coverage_backtracks,
        "coverage_restart_fraction": KINEMATICS_CONTACT_RESTART_FRACTION,
        "constraint_precision_refinements": constraint_precision_refinements,
        "constraint_solver_ftol": slsqp_ftol,
        "search_offset_scale_min": float(np.min(search_scale)),
        "search_offset_scale_max": float(np.max(search_scale)),
        "termination_reasons": dict(termination),
        "bounds_enforced": True,
        "bounds_declared_slots": tuple(sorted(_declared_bounds(model))),
        "bounds_clipped": bool(bounds_events),
        "bounds_clip_events": len(bounds_events),
        "bounds_clipped_variables": clipped_variables,
        "bounds_max_violation": (
            float(max(excess for _moved, excess in bounds_events))
            if bounds_events
            else 0.0
        ),
        "bounds_remaining_violations": int(remaining_bounds),
        "bounds_remaining_max_excess": float(remaining_bound_excess),
        "bounds_note": (
            "the inner solver receives one box per movable frame in the offset "
            "variables relative to that frame's input state; a returned variable "
            "outside its box is retracted to the bound and the objective is "
            "re-evaluated there"
        ),
        "iteration_budget": int(resolved_budget.max_iterations),
        "iterations_accumulated": int(iterations),
        "inner_solve_iterations": tuple(inner_iterations),
        "inner_solve_count": len(inner_iterations),
        "wall_clock_budget_seconds": resolved_budget.max_wall_seconds,
        "wall_clock_hit": bool("wall_clock" in termination),
        "deadline_anchor": "start_of_call",
        "interval_widths": tuple(float(width) for width in widths),
        "interval_width_count": int(widths.size),
        "mesh_uniform": _mesh_is_uniform(widths),
        "mesh_note": (
            "lambdas are provenance (returned unchanged) and the quadrature "
            "weights of the mesh; velocity and acceleration are integrated "
            "on the mesh, and per-frame terms use trapezoidal node weights"
        ),
        "clearance_certificate": "sampled_mesh_only",
        "clearance_note": (
            "clearance is reported at the stored path frames only; a sampled "
            "check is not a proof of continuous clearance"
        ),
    }
    if (
        model.layout.cell is not None
        and resolved_objective.w_contact > 0.0
        and screen is not None
    ):
        contact_report["lattice_source"] = "current_state_lattice"
        contact_report["cell_strain_skin"] = float(screen.cell_strain_skin)
    reasons: list[str] = []
    if "coverage_unsupported" in termination:
        status = SolverStatus.UNSUPPORTED
        reasons.append(termination["coverage_unsupported"])
    elif severe_error is not None:
        status = SolverStatus.MODEL_INADEQUATE
        reasons.append(severe_error)
    elif severe_violations:
        status = SolverStatus.MODEL_INADEQUATE
        reasons.append(
            f"the independent severe-overlap screen found {severe_violations} "
            "violating atom/image pair(s), including ordinary contact exclusions"
        )
    elif not satisfied:
        status = SolverStatus.INFEASIBLE_CONSTRAINTS
        reasons.append(
            "hard constraints are still violated at the returned states; a local "
            "solver cannot prove infeasibility"
        )
        if not inner_success:
            reasons.append(f"the inner solver stopped: {inner_message or 'no message'}")
    elif "model" in termination:
        status = SolverStatus.MODEL_INADEQUATE
        reasons.append(termination["model"])
    elif not inner_success:
        status = SolverStatus.BUDGET_EXHAUSTED
        reasons.append(
            f"the inner solver stopped without success: {inner_message or 'no message'}"
        )
    elif not coverage_valid:
        status = SolverStatus.BUDGET_EXHAUSTED
        reasons.append(
            "the frozen pair/image list is not covered by the returned states after "
            f"{rebuilds} rebuild(s)"
        )
    elif violations or coincidences:
        status = SolverStatus.MODEL_INADEQUATE
        reasons.append(
            "the independent contact screen found "
            f"{violations} pair(s) below the minimum separation and {coincidences} "
            "coincidence(s); a coincident pair has no defined separation direction"
        )
    elif not consistency:
        status = SolverStatus.MODEL_INADEQUATE
        reasons.append(
            "the final objective is not reproduced by an independently rebuilt screen"
        )
    elif remaining_bounds:
        status = SolverStatus.BUDGET_EXHAUSTED
        reasons.append(
            "a declared chart bound violation survives retraction at the returned "
            f"states ({remaining_bounds} coordinate(s), worst excess "
            f"{remaining_bound_excess:.3e}); the search stops at the declared "
            "chart boundary and is never reported as convergence"
        )
    else:
        status = SolverStatus.CONVERGED
    message_parts = [
        f"{status.value}: {inner_message or 'inner solver converged'}"
        if inner_message
        else status.value
    ]
    message_parts.extend(reasons)
    if bounds_events:
        message_parts.append(
            "declared chart bounds were enforced: "
            f"{clipped_variables} variable(s) were retracted to their bound "
            f"(worst excess {max(excess for _moved, excess in bounds_events):.3e}) "
            "and the objective was re-evaluated there"
        )
    message_parts.append(
        f"J {initial_value:.6e} -> {final_value:.6e}, iterations={iterations}, "
        f"rebuilds={rebuilds}, frozen pairs="
        f"{0 if screen is None else len(screen.pairs)}"
    )
    message_parts.append(
        "contact clearance is sampled at the stored path frames only and is not a "
        "proof of continuous clearance"
    )
    if branch_notes:
        message_parts.append(
            f"{len(branch_notes)} spatial rotation log branch(es) near pi were reported"
        )
    return OptimizationResult(
        model=model,
        states=final_states,
        lambdas=lam,
        status=status,
        objective=resolved_objective,
        initial_value=float(initial_value),
        final_value=float(final_value),
        iterations=iterations,
        objective_history=tuple(history),
        pair_list_rebuilds=rebuilds,
        metric_scale_A=metric_scale,
        constraint_reports=reports,
        contact_report=contact_report,
        message="; ".join(message_parts),
    )


def _nonperiodic_contact_topology_empty(
    model: "KinematicModel", objective: TrajectoryObjective, screen: _ContactScreen
) -> bool:
    """Prove that no eligible nonperiodic pair can ever enter the screen."""
    if screen.pairs or any(model.pbc):
        return False
    return not _screen_pairs(
        model,
        objective,
        None,
        np.zeros((model.view.n_atoms, 3)),
        radius=_contact_policy(objective).max_threshold_A,
        explicit=_explicit_pairs(model, objective),
        declared=(),
        cache={},
    )


def _screen_coverage(
    model: "KinematicModel",
    objective: TrajectoryObjective,
    screen: _ContactScreen,
    frames: Sequence[_Frame],
) -> tuple[bool, float]:
    """Coverage check of a frozen list at the current frames.

    Covered means: the frames are the ones the list was frozen at, no atom moved
    further than half the skin from that frozen state, and no pair/image now
    inside the contact penalty range is missing from the list. The search
    cutoff and outer skin are buffers; missing pairs outside the penalty range
    do not affect the current objective. On a variable cell the half-skin budget
    is shared with image drift and the strain must stay inside the frozen
    Frobenius ball; that certificate does not cover intermediate cells.
    A fixed-cell re-screen enumerates offsets on the anchor lattice. A
    variable-cell re-screen uses each frame's current lattice with the same
    shell kernel, and still scores the frozen integer offsets.
    """
    frozen_keys = {pair.key for pair in screen.pairs}
    policy = _contact_policy(objective).bind(model)
    explicit = _explicit_pairs(model, objective)
    cache: dict[_IndexPair, bool] = {}
    # Coinciding synthetic positions place every possible nonperiodic pair
    # inside the cutoff; this test does not evaluate the actual objective.
    no_possible_pairs = _nonperiodic_contact_topology_empty(model, objective, screen)
    max_moved = 0.0
    for index, state, positions in frames:
        if index not in screen.frames:
            return False, max_moved
        slot = screen.frames.index(index)
        difference = positions - screen.reference_positions[slot]
        moved = float(np.sqrt(np.max(np.sum(difference * difference, axis=1))))
        max_moved = max(max_moved, moved)
        if screen.variable_cell:
            lattice_now = current_lattice(model, state)
            anchor_lattice = _frame_anchor_lattice(screen, slot)
            if _strain_outside_frozen_ball(model, screen, state, slot):
                return False, max_moved
            drift = _frozen_offset_drift(screen, lattice_now, anchor_lattice)
            half = 0.5 * float(screen.skin_A)
            if drift > half:
                return False, max_moved
            if moved > half - drift and not no_possible_pairs:
                return False, max_moved
        elif moved > screen.coverage_bound_A and not no_possible_pairs:
            return False, max_moved
    if no_possible_pairs:
        return True, max_moved
    for _index, state, positions in frames:
        if screen.variable_cell:
            lattice = current_lattice(model, state)
        else:
            lattice = screen.lattice
            if lattice is None:
                lattice = current_lattice(model, state)
        for pair in _screen_pairs(
            model,
            objective,
            lattice,
            positions,
            radius=policy.policy.max_threshold_A,
            explicit=explicit,
            declared=(),
            cache=cache,
        ):
            if (
                _pair_distance(pair, positions, lattice)
                < policy.threshold(pair.first, pair.second)
                and pair.key not in frozen_keys
            ):
                return False, max_moved
    return True, max_moved


def _branch_notes(
    model: "KinematicModel",
    states: Sequence[KinematicState],
) -> tuple[str, ...]:
    """Near-pi rotation log branches of a path, reported never wrapped."""
    notes: list[str] = []
    for index in range(len(states) - 1):
        _increment, branch_notes = _chart_increment(
            model, states[index], states[index + 1]
        )
        notes.extend(branch_notes)
    return tuple(notes)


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
