"""Optional fixed-topology trajectory optimization (milestone M4).

This module is separately callable and never a prerequisite for using the
core. It minimises a discrete geometric objective over interior states of a
fixed-topology path with frozen endpoints::

    J = w_l * sum_k ||v_k||^2_W0
      + w_s * sum_k ||v_{k+1} - v_k||^2_W0
      + sum_{k=1..K-1} [ w_d * E_deform(q_k) + w_c * E_contact(f_K(q_k), H_k) ]

where ``v_k = S(q_k) . increment(K, q_k, q_{k+1})`` is the Angstrom-scaled
coordinate increment between consecutive frames. First differences
(``length``), second differences (``smoothness``) and deformation-from-reference
(``deformation``) are distinct terms and are reported separately; a
second-difference penalty is never the only term that limits motion - a weight
set that would leave motion bounded by curvature alone is refused with
:attr:`SolverStatus.UNSUPPORTED`.

Design constraints fixed by ``docs/kinematics.md``:

* the metric `W_0` is a fixed positive geometric weighting in Angstrom units;
  Angstrom-equivalent coordinate scaling comes from the diagonal of the induced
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
  convergence, budget exhaustion, constraint infeasibility, model inadequacy
  and unsupported input.

Metric scaling
--------------
For every interval the diagonal of the induced metric is assembled from
unit-tangent-direction Jacobian-vector products::

    S_ii(q) = sqrt( sum_atoms w_a * || jvp(K, q, e_i)_atom ||^2 )

``S(q)`` has units of Angstrom per generalized coordinate (per radian for
rotations, per unit for joints, modes and the strain chart), so a metric-scaled
increment is Angstrom-equivalent and a radian of rotation is weighted by the
displacement it actually produces. ``S`` is evaluated at the start frame of each
interval, is a pure function of the states, and is reported per slot in
:attr:`OptimizationResult.metric_scale_A` (the scale of the *returned* path, per
slot maximum over its intervals) and by :func:`objective_breakdown` as
``metric_scale:<slot>`` (slot maximum over the sampled intervals). The scalingis the documented *diagonal approximation* of ``J^T W_0 J``: off-diagonal
coupling between the coordinates of one frame is not modelled, and that
approximation is part of the objective definition rather than a hidden
numerical detail.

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
The screen is a frozen list of ``(i, j, m)`` triples of atom indices and
integer image offsets with these documented rules:

* **pair deduplication**: a physical contact has exactly one entry. For
  ``i < j`` the offset is applied to the second atom (``d = ||x_i - x_j - m L||``);
  a self pair ``(i, i, m)`` is stored in the canonical form ``max(m, -m)``;
* **non-periodic axes**: ``m`` is zero on every axis whose ``pbc`` flag is
  false, and a declared ``image_offsets`` entry that is non-zero on such an axis
  is refused;
* **self-image handling**: a self pair with a non-zero offset is a real contact
  (an atom approaching its own periodic image) and is screened even though the
  chemical-graph distance from an atom to itself is zero. Explicit exclusions
  name two distinct atoms and therefore never apply to a self pair; the zero
  offset is never a contact;
* **exclusions**: only the exclusions declared by :class:`TrajectoryObjective`
  are applied - chemical-graph distance through
  ``model.view.component_graph`` and the explicit ``excluded_atom_pairs`` - and
  nothing else. Hydrogen bonds and coordination contacts are never silently
  exempted, and atoms in different components have no graph path at all;
* **conservative superset**: every pair/image whose distance at the frozen
  frames is below ``contact_cutoff_A + contact_skin_A`` is kept. Image offsets
  come from a rigorous fractional box bound (see
  :func:`~molcrys_kit.utils.lattice_mic.minimum_image_cartesian`), never from a
  fixed ``{-1,0,1}^3`` stencil. If every atom stays within
  ``contact_skin_A / 2`` of the state the list was frozen at, every pair that
  later reaches the cut-off was already in the list: that is the documented
  coverage bound. The outer loop re-screens after each inner solve, counts
  ``pair_list_rebuilds`` and stops at ``SolverBudget.max_pair_list_rebuilds``;
* **declared offsets**: when ``image_offsets`` is supplied the screen may only
  score those offsets. The solver first verifies that the declared offsets reach
  every pair/image the automatic screen would find on the input path; a declared
  set that does not cover the screen makes the request
  :attr:`SolverStatus.UNSUPPORTED` instead of silently scoring a partial
  periodic screen. A contact that only emerges later through an undeclared image
  is caught by the independent authoritative re-evaluation and prevents
  ``CONVERGED``;
* **energy**: ``E = sum_pairs (d_min - d)^2 q(t)`` with
  ``t = (d - d_min) / (cutoff - d_min)`` clamped to ``[0, 1]`` and
  ``q(t) = 1 - 3 t^2 + 2 t^3``. It is exactly zero with zero derivative at the
  Angstrom^2 per pair. The screened shell between ``d_min`` and the cut-off
  carries a smooth taper rather than a hard step, so the term is twice
  continuously differentiable everywhere;
* **coincidence**: an exactly coincident pair is reported in the diagnostics
  (atom ids and image offset) and evaluated at the coincidence floor
  ``KINEMATICS_POSITION_TOL_A`` instead of being turned into a non-differentiable
  spike; a coincidence that survives at the returned states prevents
  ``CONVERGED``;
* **independent re-evaluation**: the final path is re-screened frame by frame
  with the authoritative minimum-image routine
  (:func:`~molcrys_kit.utils.geometry.minimum_image_distance` for fully
  periodic cells, the same exact Fincke-Pohst kernel with the model's ``pbc``
  mask otherwise - ``ase.geometry.find_mic`` is not used because ASE is an
  optional dependency of the package and the kinematic core stays NumPy-only)
  and the violations of that screen are reported. The screen samples the stored
  path frames only: **a sampled check is never a proof of continuous
  clearance**, and that limitation is stated in the result message and in the
  diagnostics.

The screen is an exact all-pairs scan followed by an exact minimum-image search
per pair; a cell list is deliberately out of scope for this milestone, so the
screening cost grows with the square of the atom count.

Status mapping
--------------
* ``CONVERGED``: the inner solver reported success **and** every independent
  post-check passed - hard constraints satisfied at every frame, no
  coincidence, frozen-list coverage still valid, no authoritative screen
  violation, and the final objective reproduced by an independently rebuilt
  screen within ``1e-8`` relative tolerance.
* ``BUDGET_EXHAUSTED``: an explicit budget stopped the search (inner iteration
  cap, wall-clock cap, or the pair-list rebuild cap with coverage still
  exhausted), or the inner solver stopped without success for a reason other
  than detected constraint infeasibility. Search truncation is never reported
  as convergence.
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
  movable interior frame, a variable-cell strain slot combined with an active
  contact screen (the coverage bound of a frozen image list on a changing
  lattice is not statable), weights that leave only the second-difference term,
  or a declared ``image_offsets`` set that does not cover the periodic screen.

Determinism: no randomness is used, the start point is the supplied path, pairs
and frames are processed in a sorted deterministic order, and identical inputs
produce identical states, statuses and histories. The only time-dependent input
is a declared ``max_wall_seconds``, which truncates the search earlier and still
reports :attr:`SolverStatus.BUDGET_EXHAUSTED`. Declared chart bounds
(``JointSlot.bounds``, ``LocalModeSlot.bounds``) are not enforced here;
:func:`~molcrys_kit.kinematics.coordinates.clip_state` remains the caller's
explicit clipping step. The objective is a discrete geometric objective over the
supplied sampling: ``lambdas`` are provenance (they are returned unchanged), not
quadrature weights.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ..constants.config import (
    KINEMATICS_CONTACT_MIN_SEPARATION_A,
    KINEMATICS_POSITION_TOL_A,
)
from ..utils.geometry import (
    minimum_image_distance,
    quaternion_to_rotation_matrix,
    rotation_log_vector,
)
from ..utils.lattice_mic import minimum_image_cartesian
from .constraints import ConstraintKind, constraint_residuals
from .coordinates import KinematicState
from .errors import KinematicError
from .forward import (
    apply_tangent,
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
#: Lattice row length (Angstrom) below which an axis counts as degenerate.
_DEGENERATE_ROW_A = 1e-9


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
    weighting = np.asarray(declared, dtype=float).reshape(-1)
    if weighting.shape != (n_atoms,):
        raise KinematicError(
            f"reference_weighting has {weighting.size} entries, the model has "
            f"{n_atoms} atoms"
        )
    if not np.isfinite(weighting).all():
        raise KinematicError("reference_weighting must be finite")
    if np.any(weighting < 0.0):
        raise KinematicError("reference_weighting must be non-negative")
    return weighting


def _metric_scale(
    model: "KinematicModel",
    state: KinematicState,
    weighting: np.ndarray,
) -> np.ndarray:
    """Diagonal step scale ``S_ii`` in Angstrom per unit coordinate."""
    size = tangent_size(model)
    scale = np.empty(size, dtype=float)
    for index in range(size):
        displacement = jvp(model, state, _unit_tangent(size, index))
        scale[index] = float(
            np.sqrt(np.sum(weighting[:, None] * displacement * displacement))
        )
    return scale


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
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Angstrom-scaled increments ``(K, tangent_size)``, scales and notes."""
    count = max(len(states) - 1, 0)
    size = tangent_size(model)
    increments = np.zeros((count, size), dtype=float)
    scales = np.zeros((count, size), dtype=float)
    notes: list[str] = []
    for index in range(count):
        increment, branch_notes = _chart_increment(
            model, states[index], states[index + 1]
        )
        scale = _metric_scale(model, states[index], weighting)
        increments[index] = scale * increment
        scales[index] = scale
        notes.extend(branch_notes)
    return increments, scales, tuple(notes)


def _slot_scales(model: "KinematicModel", scales: np.ndarray) -> dict[str, float]:
    """Per-slot maximum of the diagonal step scale over sampled intervals."""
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
    """Angstrom-squared local deformation energy of one state.

    Per mode, the world-frame local displacement field returned by
    :func:`~molcrys_kit.kinematics.forward.local_mode_displacements` is summed
    with ``reference_weighting`` restricted to the atoms of the mode-owning
    body. The energy is zero for any rigid motion of the whole model, quadratic
    in each mode coordinate, and in Angstrom^2. Several modes on one body are
    summed per mode (``sum_m ||phi_m||^2``), never silently folded into
    ``||sum_m phi_m||^2``.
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


def _offset_box(model: "KinematicModel", radius: float) -> np.ndarray:
    """Rigorous periodic image-offset box bounding a screening radius.

    Every offset outside the returned box has ``||m @ L|| >= radius``: with
    ``s_a = ||L_a||`` and ``n_a = ceil(radius / s_a + 1)``, a single coordinate
    of magnitude ``n_a`` alone already gives ``n_a s_a > radius + s_a >=
    ||m @ L||``, so no offset outside the box can be closer than ``radius``.
    Non-periodic axes contribute only the zero offset.
    """
    lattice = model.view.lattice
    pbc = np.asarray(model.pbc, dtype=bool)
    spans: list[range] = []
    for axis in range(3):
        norm = 0.0
        if lattice is not None:
            norm = float(np.linalg.norm(np.asarray(lattice[axis], dtype=float)))
        if not pbc[axis] or norm <= _DEGENERATE_ROW_A:
            spans.append(range(0, 1))
            continue
        reach = int(np.ceil(radius / norm + 1.0))
        spans.append(range(-reach, reach + 1))
    return np.array(
        [
            (first, second, third)
            for first in spans[0]
            for second in spans[1]
            for third in spans[2]
        ],
        dtype=int,
    ).reshape(-1, 3)


def _lattice_offset(model: "KinematicModel", offset: np.ndarray) -> np.ndarray:
    lattice = model.view.lattice
    if lattice is None:  # pragma: no cover - offsets are zero without a lattice
        return np.zeros(3, dtype=float)
    return np.asarray(offset, dtype=float) @ np.asarray(lattice, dtype=float)


def _declared_offsets(
    model: "KinematicModel",
    objective: TrajectoryObjective,
) -> tuple[tuple[int, int, int], ...]:
    """Validate the caller-declared ``image_offsets`` set."""
    declared = objective.image_offsets
    if declared is None:
        return ()
    if model.view.lattice is None:
        raise KinematicError(
            "image_offsets were declared but the model has no periodic lattice"
        )
    pbc = np.asarray(model.pbc, dtype=bool)
    resolved: set[tuple[int, int, int]] = set()
    for entry in declared:
        values = tuple(int(value) for value in entry)
        if len(values) != 3:
            raise KinematicError("image offsets must be integer triples")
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
    model: "KinematicModel",
    column: np.ndarray,
    radius: float,
    candidates: Sequence[tuple[int, int, int]],
) -> list[tuple[int, int, int]]:
    """Offset candidates of one pair below ``radius``, deterministically sorted."""
    limit = radius + float(np.linalg.norm(column))
    found: list[tuple[float, tuple[int, int, int]]] = []
    for offset in candidates:
        shift = _lattice_offset(model, np.array(offset, dtype=float))
        if float(np.linalg.norm(shift)) > limit:
            continue
        distance = float(np.linalg.norm(column - shift))
        if distance < radius:
            found.append((distance, offset))
    found.sort(key=lambda item: (item[0], item[1]))
    return [item[1] for item in found]


def _minimal_column(model: "KinematicModel", delta: np.ndarray) -> np.ndarray:
    """Minimum-image Cartesian displacement of one pair (authoritative kernel)."""
    lattice = model.view.lattice
    pbc = np.asarray(model.pbc, dtype=bool)
    if lattice is None or not bool(np.any(pbc)):
        return np.array(delta, dtype=float, copy=True)
    return minimum_image_cartesian(delta, np.asarray(lattice, dtype=float), pbc)


def _screen_pairs(
    model: "KinematicModel",
    objective: TrajectoryObjective,
    positions: np.ndarray,
    *,
    radius: float,
    explicit: frozenset[_IndexPair],
    candidates: Sequence[tuple[int, int, int]],
    cache: dict[_IndexPair, bool],
) -> tuple[_Pair, ...]:
    """Conservative pair/image superset below ``radius`` at one configuration."""
    pairs: list[_Pair] = []
    for first in range(positions.shape[0]):
        for second in range(first, positions.shape[0]):
            column = _minimal_column(model, positions[first] - positions[second])
            if first == second:
                offsets = [
                    offset
                    for offset in _pair_offsets(model, column, radius, candidates)
                    if any(offset)
                ]
                canonical = {
                    max(offset, tuple(-value for value in offset)) for offset in offsets
                }
                pair_iter = sorted(canonical)
            else:
                if (first, second) in explicit:
                    continue
                if _graph_adjacent(
                    model,
                    first,
                    second,
                    objective.graph_distance_exclusion,
                    cache,
                ):
                    continue
                pair_iter = _pair_offsets(model, column, radius, candidates)
            for offset in pair_iter:
                pairs.append(_Pair(first, second, offset))
    return tuple(pairs)


def _pair_distance(
    model: "KinematicModel", pair: _Pair, positions: np.ndarray
) -> float:
    """Distance of one frozen pair/image at a configuration."""
    delta = positions[pair.first] - positions[pair.second]
    shift = _lattice_offset(model, np.array(pair.offset, dtype=float))
    return float(np.linalg.norm(delta - shift))


def _pair_energy(distance: float, cutoff: float, separation: float) -> float:
    """Smooth cut-off pair energy with zero derivative at the cut-off."""
    if distance >= cutoff:
        return 0.0
    overlap = separation - distance
    if distance <= separation:
        return overlap * overlap
    fraction = (distance - separation) / (cutoff - separation)
    taper = 1.0 - 3.0 * fraction * fraction + 2.0 * fraction**3
    return overlap * overlap * taper


def _coincidence_floor(distance: float) -> float:
    """Floor a distance so an exact coincidence is bounded, never a spike."""
    return max(float(distance), _COINCIDENCE_TOLERANCE_A)


def _screen_radius(objective: TrajectoryObjective) -> float:
    return float(objective.contact_cutoff_A + objective.contact_skin_A)


@dataclass(frozen=True)
class _ContactScreen:
    """Frozen pair/image list plus the state it was frozen at."""

    pairs: tuple[_Pair, ...]
    reference_positions: tuple[np.ndarray, ...]
    radius_A: float
    skin_A: float
    cutoff_A: float
    frames: tuple[int, ...] = ()

    @property
    def coverage_bound_A(self) -> float:
        """Documented per-atom displacement bound that keeps coverage valid."""
        return 0.5 * float(self.skin_A)


def _screen_candidates(
    model: "KinematicModel",
    objective: TrajectoryObjective,
    radius: float,
) -> tuple[tuple[int, int, int], ...]:
    """Offset candidates of the screen: declared set, or the automatic box."""
    declared = _declared_offsets(model, objective)
    if declared:
        return declared
    return tuple(
        tuple(int(value) for value in row) for row in _offset_box(model, radius)
    )


def _offsets_cover_screen(
    model: "KinematicModel",
    objective: TrajectoryObjective,
    indexed_positions: Sequence[tuple[int, np.ndarray]],
) -> tuple[bool, str]:
    """True when declared ``image_offsets`` reach every automatic screen pair."""
    declared = _declared_offsets(model, objective)
    if not declared:
        return True, ""
    radius = _screen_radius(objective)
    explicit = _explicit_pairs(model, objective)
    cache: dict[_IndexPair, bool] = {}
    for _index, frame in indexed_positions:
        automatic = {
            pair.key
            for pair in _screen_pairs(
                model,
                objective,
                frame,
                radius=radius,
                explicit=explicit,
                candidates=tuple(
                    tuple(int(value) for value in row)
                    for row in _offset_box(model, radius)
                ),
                cache=cache,
            )
        }
        declared_pairs = {
            pair.key
            for pair in _screen_pairs(
                model,
                objective,
                frame,
                radius=radius,
                explicit=explicit,
                candidates=declared,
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
    indexed_positions: Sequence[tuple[int, np.ndarray]],
) -> _ContactScreen:
    """Freeze the conservative pair/image list from the screened frames."""
    radius = _screen_radius(objective)
    explicit = _explicit_pairs(model, objective)
    candidates = _screen_candidates(model, objective, radius)
    cache: dict[_IndexPair, bool] = {}
    merged: dict[tuple[int, int, tuple[int, int, int]], None] = {}
    for _index, frame in indexed_positions:
        for pair in _screen_pairs(
            model,
            objective,
            frame,
            radius=radius,
            explicit=explicit,
            candidates=candidates,
            cache=cache,
        ):
            merged.setdefault(pair.key, None)
    ordered = tuple(
        _Pair(first, second, offset) for first, second, offset in sorted(merged)
    )
    return _ContactScreen(
        pairs=ordered,
        reference_positions=tuple(
            np.array(frame, dtype=float, copy=True)
            for _index, frame in indexed_positions
        ),
        radius_A=radius,
        skin_A=float(objective.contact_skin_A),
        cutoff_A=float(objective.contact_cutoff_A),
        frames=tuple(index for index, _frame in indexed_positions),
    )


def _contact_sum(
    model: "KinematicModel",
    objective: TrajectoryObjective,
    indexed_positions: Sequence[tuple[int, np.ndarray]],
    screen: _ContactScreen | None,
) -> tuple[float, dict[str, Any]]:
    """Contact energy over the supplied frames, frozen or rebuilt per frame."""
    cutoff = float(objective.contact_cutoff_A)
    separation = float(objective.contact_min_separation_A)
    atom_ids = model.atom_ids
    explicit = _explicit_pairs(model, objective)
    radius = _screen_radius(objective)
    candidates = _screen_candidates(model, objective, radius)
    cache: dict[_IndexPair, bool] = {}
    total = 0.0
    minimum_distance = float("inf")
    minimum_pair: tuple[str, str, tuple[int, int, int]] | None = None
    coincidences: list[tuple[str, str, tuple[int, int, int]]] = []
    evaluated = 0
    max_moved = 0.0
    displacement_exhausted = False
    missing_pair = False
    for index, frame in indexed_positions:
        if screen is None:
            frame_pairs = _screen_pairs(
                model,
                objective,
                frame,
                radius=radius,
                explicit=explicit,
                candidates=candidates,
                cache=cache,
            )
        else:
            frame_pairs = screen.pairs
            if index in screen.frames:
                slot = screen.frames.index(index)
                difference = frame - screen.reference_positions[slot]
                moved = float(np.sqrt(np.max(np.sum(difference * difference, axis=1))))
                max_moved = max(max_moved, moved)
                if moved > screen.coverage_bound_A:
                    displacement_exhausted = True
        for pair in frame_pairs:
            distance = _pair_distance(model, pair, frame)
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
            total += _pair_energy(_coincidence_floor(distance), cutoff, separation)
            evaluated += 1
        if screen is not None and not missing_pair:
            frozen_keys = {pair.key for pair in screen.pairs}
            for pair in _screen_pairs(
                model,
                objective,
                frame,
                radius=radius,
                explicit=explicit,
                candidates=candidates,
                cache=cache,
            ):
                if pair.key not in frozen_keys:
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
        "max_atom_displacement_A": float(max_moved),
        "displacement_exhausted": bool(displacement_exhausted),
        "missing_pair": bool(missing_pair),
        "coincidence_tolerance_A": _COINCIDENCE_TOLERANCE_A,
        "coincidences": tuple(coincidences),
        "clearance_certificate": "sampled_mesh_only",
        "clearance_note": (
            "clearance is sampled at the stored path frames only; it is not a "
            "proof of continuous clearance"
        ),
    }
    return total, diagnostics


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
    resolved = objective if objective is not None else TrajectoryObjective()
    _validate_states(model, (state,))
    positions = evaluate_positions(model, state)
    screen = _build_screen(model, resolved, ((0, positions),))
    energy, diagnostics = _contact_sum(model, resolved, ((0, positions),), screen)
    return float(energy), diagnostics


def _authoritative_distance(
    model: "KinematicModel",
    first: np.ndarray,
    second: np.ndarray,
) -> float:
    """Minimum-image distance with the authoritative periodic routine."""
    lattice = model.view.lattice
    pbc = np.asarray(model.pbc, dtype=bool)
    if lattice is None or not bool(np.any(pbc)):
        return float(np.linalg.norm(first - second))
    cell = np.asarray(lattice, dtype=float)
    if bool(np.all(pbc)):
        fractional_first = first @ np.linalg.inv(cell)
        fractional_second = second @ np.linalg.inv(cell)
        return float(minimum_image_distance(fractional_first, fractional_second, cell))
    return float(np.linalg.norm(minimum_image_cartesian(first - second, cell, pbc)))


def _authoritative_screen(
    model: "KinematicModel",
    objective: TrajectoryObjective,
    positions: Sequence[np.ndarray],
) -> Mapping[str, Any]:
    """Independent minimum-image clearance report of a sampled path."""
    cutoff = float(objective.contact_cutoff_A)
    radius = _screen_radius(objective)
    explicit = _explicit_pairs(model, objective)
    cache: dict[_IndexPair, bool] = {}
    atom_ids = model.atom_ids
    violations: list[tuple[str, str]] = []
    coincidences: list[tuple[str, str]] = []
    screened = 0
    minimum_distance = float("inf")
    minimum_pair: tuple[str, str] | None = None
    for frame in positions:
        n_atoms = frame.shape[0]
        for first in range(n_atoms):
            for second in range(first + 1, n_atoms):
                if (first, second) in explicit:
                    continue
                if _graph_adjacent(
                    model,
                    first,
                    second,
                    objective.graph_distance_exclusion,
                    cache,
                ):
                    continue
                distance = _authoritative_distance(model, frame[first], frame[second])
                if distance >= radius:
                    continue
                screened += 1
                if distance < minimum_distance:
                    minimum_distance = distance
                    minimum_pair = (atom_ids[first], atom_ids[second])
                if distance < cutoff:
                    violations.append((atom_ids[first], atom_ids[second]))
                if distance <= _COINCIDENCE_TOLERANCE_A:
                    coincidences.append((atom_ids[first], atom_ids[second]))
    return {
        "evaluator": "minimum_image_distance / minimum_image_cartesian",
        "screened_pair_count": screened,
        "violations": tuple(violations),
        "violation_count": len(violations),
        "coincidences": tuple(coincidences),
        "coincidence_count": len(coincidences),
        "minimum_distance_A": (
            float(minimum_distance) if np.isfinite(minimum_distance) else None
        ),
        "minimum_pair": minimum_pair,
        "radius_A": radius,
        "cutoff_A": cutoff,
        "sampled_frames": len(positions),
        "certificate": "sampled_mesh_only",
        "note": (
            "a sampled screen is not a proof of continuous clearance; the "
            "minimum-image routine is the authoritative distance evaluation"
        ),
    }


def _interior_indices(count: int) -> tuple[int, ...]:
    return tuple(range(1, max(count - 1, 0)))


def _interior_positions(
    model: "KinematicModel", states: Sequence[KinematicState]
) -> tuple[tuple[int, np.ndarray], ...]:
    return tuple(
        (index, evaluate_positions(model, states[index]))
        for index in _interior_indices(len(states))
    )


def _path_terms(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    objective: TrajectoryObjective,
    weighting: np.ndarray,
    *,
    screen: _ContactScreen | None,
) -> tuple[dict[str, float], tuple[str, ...], np.ndarray, Mapping[str, Any]]:
    """Weighted objective terms, branch notes, interval scales and contacts."""
    increments, scales, notes = _scaled_increments(model, states, weighting)
    length = float(objective.w_length * np.sum(increments * increments))
    if increments.shape[0] > 1:
        second = increments[1:] - increments[:-1]
        smoothness = float(objective.w_smoothness * np.sum(second * second))
    else:
        smoothness = 0.0
    index_list = _interior_indices(len(states))
    deformation = float(
        objective.w_deformation
        * sum(
            _deformation_of_state(model, states[index], weighting)
            for index in index_list
        )
    )
    contact = 0.0
    contact_diagnostics: Mapping[str, Any] = {}
    if index_list and objective.w_contact > 0.0:
        positions = _interior_positions(model, states)
        contact_sum, contact_diagnostics = _contact_sum(
            model, objective, positions, screen
        )
        contact = float(objective.w_contact * contact_sum)
    terms = {
        "length": length,
        "smoothness": smoothness,
        "deformation": deformation,
        "contact": contact,
        "total": length + smoothness + deformation + contact,
    }
    return terms, notes, scales, contact_diagnostics


def objective_breakdown(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    objective: TrajectoryObjective | None = None,
    *,
    constraints: Sequence["KinematicConstraint"] = (),
) -> Mapping[str, float]:
    """Per-term objective values of a sampled path (length, smoothness,
    deformation, contact, total) used by tests and reports.

    The screen is frozen from the path's interior frames (deterministically, in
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
    index_list = _interior_indices(len(state_tuple))
    screen: _ContactScreen | None = None
    if resolved.w_contact > 0.0:
        screened: tuple[tuple[int, np.ndarray], ...] = (
            _interior_positions(model, state_tuple)
            if index_list
            else ((0, evaluate_positions(model, state_tuple[0])),)
        )
        screen = _build_screen(model, resolved, screened)
    terms, notes, scales, diagnostics = _path_terms(
        model, state_tuple, resolved, weighting, screen=screen
    )
    values: dict[str, float] = dict(terms)
    slot_scales = _slot_scales(model, scales)
    for key, value in slot_scales.items():
        values[f"metric_scale:{key}"] = value
    reported = np.asarray(list(slot_scales.values()), dtype=float)
    values["metric_scale_min"] = float(np.min(reported)) if reported.size else 0.0
    values["metric_scale_max"] = float(np.max(reported)) if reported.size else 0.0
    values["frozen_pair_count"] = float(0 if screen is None else len(screen.pairs))
    values["rotation_log_branch_count"] = float(len(notes))
    values["contact_rebuild_required"] = float(
        bool(diagnostics.get("rebuild_required", False))
    )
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
    solve on the movable frames and re-verified independently at every frame
    afterwards; a solve that cannot enforce them returns
    ``SolverStatus.INFEASIBLE_CONSTRAINTS`` instead of a converged state.
    """
    from scipy.optimize import minimize

    resolved_objective = objective if objective is not None else TrajectoryObjective()
    resolved_budget = budget if budget is not None else SolverBudget()
    state_tuple = tuple(states)
    _validate_states(model, state_tuple)
    lam = _resolve_lambdas(lambdas, len(state_tuple))
    resolved_constraints = tuple(constraints)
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
    if model.layout.cell is not None and resolved_objective.w_contact > 0.0:
        return _unsupported(
            model,
            state_tuple,
            resolved_objective,
            lam,
            "a variable-cell strain slot with an active contact screen has no "
            "statable coverage bound for a frozen image list",
            budget=resolved_budget,
        )
    if resolved_objective.w_contact > 0.0 and resolved_objective.image_offsets:
        covered, why = _offsets_cover_screen(
            model, resolved_objective, _interior_positions(model, state_tuple)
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

    size = tangent_size(model)
    free_set = set(free)
    slot_of = {frame: slot for slot, frame in enumerate(free)}
    x0 = np.zeros(size * len(free), dtype=float)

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

    hard = tuple(
        item
        for item in resolved_constraints
        if item.kind in (ConstraintKind.EQUALITY, ConstraintKind.INEQUALITY)
    )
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
    constraint_sizes = [
        report.size for report in constraint_residuals(model, state_tuple[0], hard)
    ]
    equality_parts = [
        np.full(size_i, item.kind is ConstraintKind.EQUALITY, dtype=bool)
        for _index in free
        for item, size_i in zip(hard, constraint_sizes, strict=True)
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

    deadline = (
        None
        if resolved_budget.max_wall_seconds is None
        else time.monotonic() + float(resolved_budget.max_wall_seconds)
    )
    history: list[float] = []
    screen: _ContactScreen | None = None
    termination: dict[str, str] = {}
    coverage_events = 0

    def evaluate(x: np.ndarray) -> float:
        if deadline is not None and time.monotonic() > deadline:
            raise _BudgetExhausted("max_wall_seconds exceeded")
        states_now = states_from(x)
        terms, _notes, _scales, _diagnostics = _path_terms(
            model, states_now, resolved_objective, weighting, screen=screen
        )
        value = float(terms["total"])
        if not np.isfinite(value):
            raise _ModelInadequate("the objective is not finite at the trial states")
        return value

    def record(x: np.ndarray) -> None:
        """Objective history entry per inner iteration."""
        try:
            history.append(float(evaluate(x)))
        except _BudgetExhausted:
            raise
        except _ModelInadequate:
            # The same evaluation raises inside the line search and ends the
            # inner solve with an explicit model-inadequacy report.
            return

    if resolved_objective.w_contact > 0.0:
        start_states = states_from(x0)
        screen = _build_screen(
            model, resolved_objective, _interior_positions(model, start_states)
        )
    try:
        initial_value = evaluate(x0)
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
    rebuilds = 0
    iterations = 0
    inner_success = False
    inner_message = ""
    final_value = float(initial_value)
    while True:
        options: dict[str, Any] = {"maxiter": int(resolved_budget.max_iterations)}
        scipy_constraints: list[dict[str, Any]] = []
        if hard:
            method = "SLSQP"
            options["ftol"] = float(resolved_budget.convergence_tol)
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
        else:
            method = "L-BFGS-B"
            options["ftol"] = float(resolved_budget.convergence_tol)
        try:
            outcome = minimize(
                evaluate,
                x_current,
                method=method,
                jac=None,
                bounds=None,
                constraints=scipy_constraints,
                callback=record,
                options=options,
            )
        except _BudgetExhausted as exhausted:
            inner_message = str(exhausted)
            termination["wall_clock"] = inner_message
            break
        except _ModelInadequate as inadequate:
            inner_message = str(inadequate)
            termination["model"] = inner_message
            break
        x_current = np.array(outcome.x, dtype=float, copy=True)
        final_value = float(outcome.fun)
        iterations += int(getattr(outcome, "nit", 0) or 0)
        inner_success = bool(outcome.success)
        inner_message = str(getattr(outcome, "message", "") or "")
        if screen is None:
            break
        final_positions = _interior_positions(model, states_from(x_current))
        covered, _moved = _screen_coverage(
            model, resolved_objective, screen, final_positions
        )
        if covered:
            break
        if rebuilds >= int(resolved_budget.max_pair_list_rebuilds):
            termination["rebuild_budget"] = (
                "pair_list_rebuilds reached max_pair_list_rebuilds="
                f"{resolved_budget.max_pair_list_rebuilds}"
            )
            break
        coverage_events += 1
        rebuilds += 1
        screen = _build_screen(model, resolved_objective, final_positions)

    final_states = states_from(x_current)
    final_positions = _interior_positions(model, final_states)
    reports, _penalty, _worst, _frames = _constraint_entries(
        model, final_states, resolved_constraints
    )
    satisfied = all(
        not report.violated()
        for report in reports
        if report.kind is not ConstraintKind.DIAGNOSTIC
    )
    authoritative = _authoritative_screen(
        model, resolved_objective, [p for _i, p in final_positions]
    )
    independent_terms, _notes, _scales, independent_diagnostics = _path_terms(
        model, final_states, resolved_objective, weighting, screen=None
    )
    consistency = abs(independent_terms["total"] - final_value) <= (
        _OBJECTIVE_CONSISTENCY_RTOL * max(1.0, abs(final_value))
    )
    coverage_valid = True
    max_moved = 0.0
    if screen is not None:
        coverage_valid, max_moved = _screen_coverage(
            model, resolved_objective, screen, final_positions
        )
    violations = int(authoritative["violation_count"])
    coincidences = int(authoritative["coincidence_count"])
    branch_notes = _branch_notes(model, final_states)
    metric_scale = _interval_scales(model, final_states, weighting)
    contact_report: dict[str, Any] = {
        "frozen_pair_count": 0 if screen is None else len(screen.pairs),
        "pair_list_rebuilds": rebuilds,
        "max_pair_list_rebuilds": int(resolved_budget.max_pair_list_rebuilds),
        "coverage_valid": bool(coverage_valid),
        "coverage_bound_A": 0.5 * float(resolved_objective.contact_skin_A),
        "max_atom_displacement_A": float(max_moved),
        "screen_radius_A": _screen_radius(resolved_objective),
        "inner_success": bool(inner_success),
        "inner_message": inner_message,
        "objective_consistent": bool(consistency),
        "independent_violations": violations,
        "independent_coincidences": coincidences,
        "authoritative": authoritative,
        "frozen_rebuild_required": bool(
            independent_diagnostics.get("rebuild_required", False)
        ),
        "rotation_log_branch": branch_notes,
        "rotation_log_branch_count": len(branch_notes),
        "constraints_satisfied": bool(satisfied),
        "contact_active": bool(resolved_objective.w_contact > 0.0),
        "coverage_exhaustion_events": coverage_events,
        "termination_reasons": dict(termination),
        "clearance_certificate": "sampled_mesh_only",
        "clearance_note": (
            "clearance is reported at the stored path frames only; a sampled "
            "check is not a proof of continuous clearance"
        ),
    }
    reasons: list[str] = []
    if not satisfied:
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
            "the authoritative minimum-image screen disagrees with the scoring "
            f"screen ({violations} pair(s) inside the cut-off, {coincidences} "
            "coincidence(s)); a coincident pair has no defined separation direction"
        )
    elif not consistency:
        status = SolverStatus.MODEL_INADEQUATE
        reasons.append(
            "the final objective is not reproduced by an independently rebuilt screen"
        )
    else:
        status = SolverStatus.CONVERGED
    message_parts = [
        f"{status.value}: {inner_message or 'inner solver converged'}"
        if inner_message
        else status.value
    ]
    message_parts.extend(reasons)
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


class _ModelInadequate(RuntimeError):
    """Internal marker for a model/objective that cannot be evaluated."""


def _screen_coverage(
    model: "KinematicModel",
    objective: TrajectoryObjective,
    screen: _ContactScreen,
    indexed_positions: Sequence[tuple[int, np.ndarray]],
) -> tuple[bool, float]:
    """Coverage check of a frozen list at the current frames.

    Covered means: the frames are the ones the list was frozen at, no atom moved
    further than half the skin from that frozen state, and no pair/image now
    inside the screening envelope (cut-off plus skin) is missing from the list.
    """
    frozen_keys = {pair.key for pair in screen.pairs}
    max_moved = 0.0
    for index, frame in indexed_positions:
        if index not in screen.frames:
            return False, max_moved
        slot = screen.frames.index(index)
        difference = frame - screen.reference_positions[slot]
        moved = float(np.sqrt(np.max(np.sum(difference * difference, axis=1))))
        max_moved = max(max_moved, moved)
        if moved > screen.coverage_bound_A:
            return False, max_moved
    explicit = _explicit_pairs(model, objective)
    candidates = _screen_candidates(model, objective, screen.radius_A)
    cache: dict[_IndexPair, bool] = {}
    for _index, frame in indexed_positions:
        for pair in _screen_pairs(
            model,
            objective,
            frame,
            radius=screen.radius_A,
            explicit=explicit,
            candidates=candidates,
            cache=cache,
        ):
            if pair.key not in frozen_keys:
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
