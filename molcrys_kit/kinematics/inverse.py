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
    from .model import BodySpec, JointSpec, KinematicModel


class FitStatus(str, Enum):
    """Outcome class of a fit."""

    REPRESENTABLE = "representable"
    RESIDUAL_EXCEEDS_TOLERANCE = "residual_exceeds_tolerance"
    INFEASIBLE_CONSTRAINTS = "infeasible_constraints"
    UNSUPPORTED_TARGET = "unsupported_target"
    APPROXIMATE = "approximate"


@dataclass(frozen=True, eq=False)
class FitResiduals:
    """Residual report of one fitted state against one target.

    ``per_body_A`` is the worst atom displacement of each body, ``per_atom_A``
    the displacement of every atom in the model's flat order, ``rms_A`` the root
    mean square over atoms and ``global_A`` the Frobenius norm of the whole
    displacement matrix. ``local_displacement_A`` is the achieved amplitude of
    each declared local mode (Angstrom) and ``attachment_A`` the largest change
    of a joint anchor length in the target, which a joint that preserves bond
    lengths cannot represent.
    """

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


@dataclass(frozen=True)
class _Target:
    """Normalised target: ids, positions and element symbols in id order."""

    ids: tuple[str, ...]
    positions: np.ndarray
    symbols: tuple[str, ...]
    explicit_pairs: bool = False


def _target_data(target: Any) -> _Target:
    """Normalise every accepted target shape into a :class:`_Target`.

    The ``(atom_ids, positions)`` form is an explicit pairing *by model atom
    id*, so it carries no independent symbol information and needs no mapping.
    """
    if (
        isinstance(target, (tuple, list))
        and len(target) == 2
        and not hasattr(target, "get_positions")
    ):
        atom_ids, positions = target
        ids = tuple(str(atom_id) for atom_id in atom_ids)
        array = np.asarray(positions, dtype=float)
        if array.shape != (len(ids), 3):
            raise KinematicError(
                f"explicit target positions have shape {array.shape}, expected "
                f"{(len(ids), 3)}"
            )
        if len(set(ids)) != len(ids):
            raise KinematicError("explicit target atom ids contain duplicates")
        return _Target(
            ids=ids,
            positions=array,
            symbols=tuple("" for _ in ids),
            explicit_pairs=True,
        )

    from .decomposition import structure_view

    try:
        view = structure_view(target)
    except KinematicError as error:
        raise KinematicError(
            "targets must be a MolecularCrystal, CrystalMolecule, ASE Atoms or "
            f"an (atom_ids, positions) pair: {error}"
        ) from None
    return _Target(
        ids=tuple(view.atom_ids),
        positions=np.asarray(view.positions, dtype=float),
        symbols=tuple(view.symbols),
    )


def _resolve_mapping(
    model: "KinematicModel",
    data: _Target,
    explicit: Mapping[str, str] | None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Resolve the model-to-target atom mapping of a normalised target."""
    index = {atom_id: position for position, atom_id in enumerate(data.ids)}
    resolved: dict[str, str] = {}
    used: set[str] = set()
    methods: list[str] = []
    if explicit is not None:
        for source, destination in explicit.items():
            source = str(source)
            if source not in model.view.index_of:
                raise KinematicError(
                    f"atom mapping references unknown model atom id {source!r}"
                )
            destination = str(destination)
            if destination not in index:
                raise KinematicError(
                    f"atom mapping target {destination!r} is not in the target"
                )
            if destination in used:
                raise KinematicError(
                    f"atom mapping maps two model atoms onto {destination!r}"
                )
            resolved[source] = destination
            used.add(destination)
        methods.append("explicit")

    missing = [atom_id for atom_id in model.atom_ids if atom_id not in resolved]
    if data.explicit_pairs:
        # The pair form pairs by model atom id explicitly, so the remaining
        # atoms are filled by identity and a short target is a typed error.
        for atom_id in missing:
            if atom_id not in index:
                raise KinematicError(
                    "an explicit (atom_ids, positions) target must list every "
                    f"model atom; missing {atom_id!r}"
                )
            resolved[atom_id] = atom_id
            used.add(atom_id)
        return resolved, {
            "method": "explicit",
            "explicit_entries": len(resolved),
            "size": len(resolved),
        }

    by_id = [atom_id for atom_id in missing if atom_id in index]
    if by_id and len(by_id) != len(missing):
        raise KinematicError(
            "the target carries stable ids for only part of the model atoms "
            f"({len(by_id)} of {len(missing)}); pass a structure whose components "
            "match the model, or an explicit mapping"
        )
    if missing:
        if by_id:
            for atom_id in missing:
                resolved[atom_id] = atom_id
                used.add(atom_id)
            methods.append("atom_id")
        else:
            remaining = [atom_id for atom_id in data.ids if atom_id not in used]
            if len(remaining) != len(missing):
                raise KinematicError(
                    f"cannot resolve a one-to-one mapping: {len(missing)} model "
                    f"atoms against {len(remaining)} available target atoms"
                )
            symbols = dict(zip(data.ids, data.symbols))
            model_symbols = dict(zip(model.atom_ids, model.view.symbols))
            for atom_id, destination in zip(missing, remaining):
                if model_symbols[atom_id] != symbols[destination]:
                    raise KinematicError(
                        f"element mismatch: model atom {model_symbols[atom_id]}"
                        f"{atom_id} would map to {symbols[destination]}{destination}"
                    )
            for atom_id, destination in zip(missing, remaining):
                resolved[atom_id] = destination
                used.add(destination)
            methods.append("order")

    info = {
        "method": "+".join(dict.fromkeys(methods)) or "none",
        "explicit_entries": len(explicit) if explicit is not None else 0,
        "size": len(resolved),
    }
    return resolved, info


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
    resolved, _ = _resolve_mapping(model, _target_data(target), mapping)
    return resolved


#: Coarse samples of a torsion objective over one full revolution.
_TORSION_GRID = 361


def _body_order(model: "KinematicModel") -> list[str]:
    """Root-to-leaf body order (breadth first, deterministic)."""
    queue = [body.body_id for body in model.bodies if body.is_root]
    order: list[str] = []
    cursor = 0
    while cursor < len(queue):
        body_id = queue[cursor]
        cursor += 1
        order.append(body_id)
        queue.extend(body.body_id for body in model.bodies if body.parent_id == body_id)
    return order


def _subtree_indices(model: "KinematicModel") -> dict[str, np.ndarray]:
    """Global atom indices of every body subtree, keyed by body id."""
    children: dict[str, list[str]] = {}
    for body in model.bodies:
        if body.parent_id is not None:
            children.setdefault(body.parent_id, []).append(body.body_id)
    by_id = {body.body_id: body for body in model.bodies}
    result: dict[str, np.ndarray] = {}

    def collect(body_id: str) -> np.ndarray:
        if body_id in result:
            return result[body_id]
        indices = list(by_id[body_id].global_indices)
        for child in children.get(body_id, ()):
            indices.extend(int(index) for index in collect(child))
        result[body_id] = np.asarray(sorted(indices), dtype=int)
        return result[body_id]

    for body in model.bodies:
        collect(body.body_id)
    return result


def _kabsch_toward_reference(
    mobile: np.ndarray,
    target: np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    """Best-fit rotation, with degenerate directions resolved toward ``reference``.

    A body whose atoms are collinear (or symmetric about their centroid) leaves
    one or two rotation directions completely undetermined: every rotation in
    that family reproduces the body's own atoms. The tie-break keeps the
    reference orientation on those directions instead of an arbitrary SVD
    choice, so the joints can absorb the real motion in a deterministic way.
    The regularisation is ``1e-12`` of the covariance scale, far below the
    ``1e-10`` A rigid tolerance.
    """
    covariance = np.asarray(mobile, dtype=float).T @ np.asarray(target, dtype=float)
    scale = float(np.linalg.norm(covariance))
    if scale <= 0.0:
        return np.array(reference, dtype=float, copy=True)
    covariance = covariance + 1e-12 * scale * np.asarray(reference, dtype=float)
    u, _, vt = np.linalg.svd(covariance)
    determinant = float(np.linalg.det(vt.T @ u.T))
    correction = np.diag([1.0, 1.0, 1.0 if determinant >= 0.0 else -1.0])
    return vt.T @ correction @ u.T


def _body_template(
    model: "KinematicModel", state: KinematicState, body: "BodySpec"
) -> np.ndarray:
    """Current body-local template, including any fitted local modes."""
    template = np.array(body.local_positions, dtype=float, copy=True)
    for mode in model.modes:
        if mode.body_id != body.body_id:
            continue
        eta = state.values[model.layout.slice_for(f"mode:{mode.mode_id}")]
        template = template + np.einsum("k,kij->ij", eta, mode.basis)
    return template


def _fit_root(
    model: "KinematicModel",
    state: KinematicState,
    body: "BodySpec",
    target: np.ndarray,
) -> KinematicState:
    """Fit one root pose from the body's owned atoms only."""
    from ..utils.geometry import rotation_matrix_to_quaternion
    from .coordinates import root_rotation, root_slot

    indices = np.asarray(body.global_indices, dtype=int)
    owned = np.asarray(target[indices], dtype=float)
    centroid = owned.mean(axis=0)
    template = _body_template(model, state, body)
    # The reference orientation is kept when the body determines no orientation
    # (one atom or fully coincident points); the remaining discrepancy is
    # reported, never hidden.
    reference_rotation = root_rotation(state, model.layout, body.body_id)
    rotation = reference_rotation
    if body.size >= 2:
        centered = owned - centroid
        if float(np.linalg.norm(centered)) > 0.0:
            rotation = _kabsch_toward_reference(template, centered, reference_rotation)

    values = state.as_array()
    block = model.layout.slice_for(f"root:{body.body_id}")
    values[block.start : block.start + 4] = rotation_matrix_to_quaternion(rotation)
    slot = root_slot(model.layout, body.body_id)
    if slot is not None and slot.periodic:
        lattice = model.view.lattice
        if lattice is None:  # pragma: no cover - guarded by validate_state
            raise KinematicError(f"periodic root {body.body_id!r} needs a lattice")
        fractional = centroid @ np.linalg.inv(np.asarray(lattice, dtype=float))
        reference = values[block.start + 4 : block.start + 7]
        # Lift to the image nearest the reference value: a target that sits in
        # the next cell must not jump a whole cell.
        values[block.start + 4 : block.start + 7] = fractional + np.round(
            reference - fractional
        )
    else:
        values[block.start + 4 : block.start + 7] = centroid
    return KinematicState(values)


def _fit_prismatic(
    model: "KinematicModel",
    state: KinematicState,
    joint: "JointSpec",
    target: np.ndarray,
    subtree: np.ndarray,
) -> KinematicState:
    """One-dimensional length fit along a prismatic joint axis."""
    from .forward import joint_world_frame

    frame = joint_world_frame(model, state, joint.joint_id)
    axis = np.asarray(frame.axis_world, dtype=float)
    current = np.asarray(model.forward(state)[subtree], dtype=float)
    offsets = (np.asarray(target[subtree], dtype=float) - current) @ axis
    return _apply_joint_tangent(model, state, joint, float(offsets.mean()))


def _apply_joint_tangent(
    model: "KinematicModel",
    state: KinematicState,
    joint: "JointSpec",
    delta: float,
) -> KinematicState:
    """Retract a one-component joint step through :func:`apply_tangent`."""
    from .forward import apply_tangent, tangent_slices, tangent_size

    step = np.zeros(tangent_size(model), dtype=float)
    step[tangent_slices(model)[f"joint:{joint.joint_id}"].start] = float(delta)
    return apply_tangent(model, state, step)


def _torsion_objective(
    current: np.ndarray,
    target: np.ndarray,
    pivot: np.ndarray,
    axis: np.ndarray,
    angles: np.ndarray,
) -> np.ndarray:
    """Squared subtree displacement for a batch of torsion angles."""
    relative = current - pivot
    retained = np.outer(relative @ axis, axis)  # invariant under the rotation
    perpendicular = relative - retained
    cross = np.cross(axis, relative)
    cosine = np.cos(angles)[:, None, None]
    sine = np.sin(angles)[:, None, None]
    moved = (
        retained[None, :, :]
        + cosine * perpendicular[None, :, :]
        + sine * cross[None, :, :]
        + pivot
    )
    delta = moved - np.asarray(target, dtype=float)[None, :, :]
    return np.einsum("aij,aij->a", delta, delta)


def _fit_torsion(
    model: "KinematicModel",
    state: KinematicState,
    joint: "JointSpec",
    target: np.ndarray,
    subtree: np.ndarray,
) -> KinematicState:
    """One-dimensional torsion fit, periodic branch lifted to the reference."""
    from scipy.optimize import minimize_scalar

    from .coordinates import lift_angle
    from .forward import joint_world_frame

    frame = joint_world_frame(model, state, joint.joint_id)
    pivot = np.asarray(frame.pivot_world, dtype=float)
    axis = np.asarray(frame.axis_world, dtype=float)
    current = np.asarray(model.forward(state)[subtree], dtype=float)
    desired = np.asarray(target[subtree], dtype=float)

    grid = np.linspace(-np.pi, np.pi, _TORSION_GRID, endpoint=False)
    objective = _torsion_objective(current, desired, pivot, axis, grid)
    index = int(np.argmin(objective))
    best = float(grid[index])

    span = float(grid[1] - grid[0])
    result = minimize_scalar(
        lambda angle: float(
            _torsion_objective(current, desired, pivot, axis, np.array([angle]))[0]
        ),
        bounds=(best - span, best + span),
        method="bounded",
        options={"xatol": 1e-13},
    )
    delta = float(result.x) if float(result.fun) <= objective[index] else best
    # A periodic coordinate is stored once: the branch nearest the reference
    # value is selected so no spurious revolution is introduced.
    period = joint.period if joint.period is not None else 2.0 * np.pi
    reference = float(
        state.values[model.layout.slice_for(f"joint:{joint.joint_id}")][0]
    )
    lifted, _ = lift_angle(reference + delta, reference, period)
    return _apply_joint_tangent(model, state, joint, lifted - reference)


def _bounded_slots(
    model: "KinematicModel", state: KinematicState
) -> tuple[np.ndarray, np.ndarray]:
    """Box bounds of a tangent *step* around ``state``.

    :func:`~molcrys_kit.kinematics.forward.apply_tangent` adds the step to the
    stored value, so a declared absolute bound becomes ``bound - current``.
    """
    from .forward import tangent_size, tangent_slices

    size = tangent_size(model)
    lower = np.full(size, -np.inf, dtype=float)
    upper = np.full(size, np.inf, dtype=float)
    slices = tangent_slices(model)
    for slot in model.layout.joints:
        if slot.bounds is None:
            continue
        block = slices[f"joint:{slot.joint_id}"]
        current = float(
            state.values[model.layout.slice_for(f"joint:{slot.joint_id}")][0]
        )
        lower[block.start] = float(slot.bounds[0]) - current
        upper[block.start] = float(slot.bounds[1]) - current
    for slot in model.layout.local_modes:
        if slot.bounds is None:
            continue
        block = slices[f"mode:{slot.mode_id}"]
        current = np.asarray(
            state.values[model.layout.slice_for(f"mode:{slot.mode_id}")], dtype=float
        )
        lower[block] = float(slot.bounds[0]) - current
        upper[block] = float(slot.bounds[1]) - current
    return lower, upper


def _box_least_squares(
    design: np.ndarray,
    target: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    """Exact box-constrained least squares for a small number of variables.

    ``scipy.optimize.lsq_linear`` accepts a visibly worse iterate on the badly
    scaled systems a local mode produces (a ``1e-16`` right-hand side against a
    ``1e-5`` basis), so small blocks are solved by enumerating the active sets:
    a convex quadratic over a box attains its minimum where the free variables
    solve the unconstrained problem and every fixed variable sits on a bound.
    Larger blocks fall back to the solver, keeping whichever candidate has the
    lower cost.
    """
    import itertools

    design = np.asarray(design, dtype=float)
    target = np.asarray(target, dtype=float).reshape(-1)
    count = design.shape[1]
    best = None
    best_cost = np.inf
    if count <= 5:
        for assignment in itertools.product((0, 1, 2), repeat=count):
            candidate = np.zeros(count, dtype=float)
            free: list[int] = []
            feasible = True
            for index, state in enumerate(assignment):
                if state == 1:
                    if not np.isfinite(lower[index]):
                        feasible = False
                        break
                    candidate[index] = lower[index]
                elif state == 2:
                    if not np.isfinite(upper[index]):
                        feasible = False
                        break
                    candidate[index] = upper[index]
                else:
                    free.append(index)
            if not feasible:
                continue
            if free:
                fixed = [index for index in range(count) if index not in free]
                offset = (
                    design[:, fixed] @ candidate[fixed]
                    if fixed
                    else np.zeros_like(target)
                )
                solution, *_ = np.linalg.lstsq(
                    design[:, free], target - offset, rcond=None
                )
                if np.any(solution < lower[free] - 1e-12) or np.any(
                    solution > upper[free] + 1e-12
                ):
                    continue
                candidate[free] = solution
            cost = float(np.linalg.norm(design @ candidate - target))
            if cost < best_cost:
                best_cost = cost
                best = candidate
        if best is not None:
            return best

    from scipy.optimize import lsq_linear

    candidates = [np.clip(np.linalg.lstsq(design, target, rcond=None)[0], lower, upper)]
    try:
        candidates.append(
            np.asarray(
                lsq_linear(design, target, bounds=(lower, upper), max_iter=200).x,
                dtype=float,
            )
        )
    except (ValueError, np.linalg.LinAlgError):  # pragma: no cover - degenerate box
        pass
    best = min(candidates, key=lambda x: float(np.linalg.norm(design @ x - target)))
    return best


def _fit_modes(
    model: "KinematicModel",
    state: KinematicState,
    target: np.ndarray,
) -> KinematicState:
    """Bounded local modes by constrained least squares inside their bounds."""
    from .forward import apply_tangent, body_transforms, tangent_size, tangent_slices

    slices = tangent_slices(model)
    slots = {slot.mode_id: slot for slot in model.layout.local_modes}
    body_index = {body.body_id: index for index, body in enumerate(model.bodies)}
    by_body: dict[str, list[Any]] = {}
    for mode in model.modes:
        by_body.setdefault(mode.body_id, []).append(mode)
    for body_id, modes in by_body.items():
        rotation = body_transforms(model, state)[body_index[body_id]][0]
        body = model.body(body_id)
        atoms = np.asarray(body.global_indices, dtype=int)
        current = np.asarray(model.forward(state)[atoms], dtype=float)
        difference = (np.asarray(target[atoms], dtype=float) - current).reshape(-1)

        columns: list[np.ndarray] = []
        keys: list[tuple[str, int, slice]] = []
        bounds: list[tuple[float, float]] = []
        for mode in modes:
            slot = slots[mode.mode_id]
            block = slices[f"mode:{mode.mode_id}"]
            current_values = np.asarray(
                state.values[model.layout.slice_for(f"mode:{mode.mode_id}")],
                dtype=float,
            )
            for component in range(mode.basis.shape[0]):
                direction = mode.basis[component] @ rotation.T
                columns.append(direction.reshape(-1))
                keys.append((mode.mode_id, component, block))
                # ``apply_tangent`` adds the step, so the declared absolute
                # bounds become bounds on the increment.
                limits = (
                    (
                        float(slot.bounds[0]) - current_values[component],
                        float(slot.bounds[1]) - current_values[component],
                    )
                    if slot.bounds is not None
                    else (-np.inf, np.inf)
                )
                bounds.append(limits)
        if not columns:
            continue
        design = np.column_stack(columns)
        lower = np.array([item[0] for item in bounds], dtype=float)
        upper = np.array([item[1] for item in bounds], dtype=float)
        coefficients = _box_least_squares(design, difference, lower, upper)
        step = np.zeros(tangent_size(model), dtype=float)
        for (mode_id, component, block), value in zip(keys, coefficients):
            step[block.start + component] = float(value)
        state = apply_tangent(model, state, step)
    return state


def _refine_state(
    model: "KinematicModel",
    state: KinematicState,
    target: np.ndarray,
    *,
    max_iterations: int,
    strict: bool,
) -> tuple[KinematicState, int, bool]:
    """Whole-vector refinement with a bounded nonlinear least-squares solve."""
    from scipy.optimize import least_squares

    from .forward import apply_tangent, evaluate_positions, tangent_size

    if max_iterations <= 0:
        return state, 0, False
    size = tangent_size(model)
    lower, upper = _bounded_slots(model, state)
    flat_target = np.asarray(target, dtype=float).reshape(-1)

    def residual(step: np.ndarray) -> np.ndarray:
        moved = evaluate_positions(model, apply_tangent(model, state, step))
        return moved.reshape(-1) - flat_target

    tolerances = (
        {"xtol": 1e-14, "ftol": 1e-14, "gtol": 1e-14}
        if strict
        else {"xtol": 1e-9, "ftol": 1e-9, "gtol": 1e-9}
    )
    # ``least_squares`` needs a strictly interior start; a coordinate that sits
    # exactly on its bound gets a negligible inward nudge instead of being
    # pushed past the bound.
    margin = 1e-10 * np.maximum(1.0, np.maximum(np.abs(lower), np.abs(upper)))
    start = np.zeros(size, dtype=float)
    low = np.isfinite(lower)
    high = np.isfinite(upper)
    start[low] = np.maximum(start[low], lower[low] + margin[low])
    start[high] = np.minimum(start[high], upper[high] - margin[high])
    try:
        solution = least_squares(
            residual,
            start,
            bounds=(lower, upper),
            max_nfev=int(max_iterations),
            method="trf",
            **tolerances,
        )
    except (ValueError, np.linalg.LinAlgError):
        # A failed refinement is reported as "no refinement", never as a
        # converged state: the caller still sees the hierarchy state and its
        # true residuals.
        return state, 0, False
    return (
        apply_tangent(model, state, np.asarray(solution.x, dtype=float)),
        int(solution.nfev),
        True,
    )


def _local_displacements(
    model: "KinematicModel", state: KinematicState
) -> dict[str, float]:
    """Achieved local displacement (Angstrom) of every declared mode."""
    from .forward import local_mode_displacements

    displacements = local_mode_displacements(model, state)
    return {
        mode_id: float(np.linalg.norm(values, axis=1).max()) if values.size else 0.0
        for mode_id, values in displacements.items()
    }


def _attachment_residual(model: "KinematicModel", target: np.ndarray) -> float:
    """Largest joint anchor-length distortion of the target.

    The forward map attaches every child body rigidly to its parent, so the
    attachment itself is exact by construction. What the model cannot represent
    is a *changed* anchor geometry in the target (a bond length that the
    declared joint preserves); that mismatch is reported here instead of being
    absorbed silently.
    """
    worst = 0.0
    for joint in model.joints:
        if joint.chemical_anchor is None:
            continue
        parent_atom, child_atom = joint.chemical_anchor
        try:
            parent_index = model.global_index(parent_atom)
            child_index = model.global_index(child_atom)
        except KeyError:  # pragma: no cover - anchors come from the view
            continue
        reference = float(
            np.linalg.norm(model.positions[child_index] - model.positions[parent_index])
        )
        achieved = float(np.linalg.norm(target[child_index] - target[parent_index]))
        worst = max(worst, abs(achieved - reference))
    return worst


def _residual_report(
    model: "KinematicModel",
    state: KinematicState,
    target: np.ndarray,
) -> tuple[np.ndarray, FitResiduals]:
    """Reconstruct a state and report every residual independently."""
    from .forward import evaluate_positions

    reconstructed = evaluate_positions(model, state)
    difference = _position_displacements(model, reconstructed, target)
    per_atom = np.linalg.norm(difference, axis=1)
    per_body = {
        body.body_id: (
            float(per_atom[np.asarray(body.global_indices, dtype=int)].max())
            if body.size
            else 0.0
        )
        for body in model.bodies
    }
    residuals = FitResiduals(
        per_body_A=per_body,
        per_atom_A=per_atom,
        max_atom_A=float(per_atom.max()) if per_atom.size else 0.0,
        rms_A=float(np.sqrt(np.mean(per_atom**2))) if per_atom.size else 0.0,
        global_A=float(np.linalg.norm(difference)),
        local_displacement_A=_local_displacements(model, state),
        attachment_A=_attachment_residual(model, target),
    )
    return reconstructed, residuals


def _position_displacements(
    model: "KinematicModel", reconstructed: np.ndarray, target: np.ndarray
) -> np.ndarray:
    """Per-atom displacement in Angstrom, periodic axes taken modulo the cell.

    For a periodic model the target and the reconstruction live on a torus: a
    target written in the next cell describes the same structure. The residual
    is therefore measured with the minimum-image displacement, which is a metric
    choice and never a correction - the returned state is untouched. The choice
    is recorded in the fit diagnostics.
    """
    difference = np.asarray(reconstructed, dtype=float) - np.asarray(
        target, dtype=float
    )
    lattice = model.view.lattice
    if lattice is None:
        return difference
    periodic = np.asarray(model.view.pbc, dtype=bool)
    if not bool(periodic.any()):
        return difference
    lattice = np.asarray(lattice, dtype=float)
    fractional = difference @ np.linalg.inv(lattice)
    if bool(periodic.all()):
        from ..utils.geometry import minimum_image_vector

        return np.asarray(minimum_image_vector(fractional, lattice), dtype=float)
    fractional[:, ~periodic] = 0.0
    return (fractional - np.round(fractional)) @ lattice


def _max_atom_residual(
    model: "KinematicModel", state: KinematicState, target: np.ndarray
) -> float:
    """Worst per-atom displacement of a reconstructed state (Angstrom)."""
    from .forward import evaluate_positions

    displacements = _position_displacements(
        model, evaluate_positions(model, state), target
    )
    return float(np.linalg.norm(displacements, axis=1).max())


def _coerce_endpoint_policy(
    policy: EndpointPolicy | str | None,
) -> EndpointPolicy | None:
    """Resolve a public endpoint policy name."""
    if policy is None:
        return None
    if isinstance(policy, EndpointPolicy):
        return policy
    try:
        return EndpointPolicy(str(policy))
    except ValueError:
        raise ValueError(
            f"Unknown endpoint policy: {policy!r}; expected one of "
            f"{[member.value for member in EndpointPolicy]}"
        ) from None


def _status_for(
    residuals: FitResiduals,
    reports: Sequence[Any],
    tolerance: float,
    *,
    policy: EndpointPolicy,
) -> tuple[FitStatus, str]:
    """Typed status and reason of one fit."""
    violated = [
        report for report in reports if getattr(report, "violated", lambda: False)()
    ]
    worst = max(
        residuals.per_body_A.items(), key=lambda item: item[1], default=("", 0.0)
    )
    if violated:
        details = "; ".join(report.summary() for report in violated)
        return (
            FitStatus.INFEASIBLE_CONSTRAINTS,
            f"hard constraints are violated after fitting: {details}",
        )
    if residuals.max_atom_A <= tolerance:
        return (
            FitStatus.REPRESENTABLE,
            f"worst body {worst[0]} = {worst[1]:.3e} A within {tolerance:.1e} A",
        )
    if policy is EndpointPolicy.BOUNDED_APPROXIMATION:
        # Only a model that *declares* bounded approximation may report an
        # inexact endpoint as acceptable; the original-target residuals stay in
        # the report and the reason says so.
        return (
            FitStatus.APPROXIMATE,
            f"bounded approximation: the result is approximate; worst body "
            f"{worst[0]} = {worst[1]:.3e} A against the original target "
            f"(tolerance {tolerance:.1e} A)",
        )
    return (
        FitStatus.RESIDUAL_EXCEEDS_TOLERANCE,
        f"worst body {worst[0]} = {worst[1]:.3e} A exceeds the "
        f"{tolerance:.1e} A tolerance",
    )


def _unsupported_result(
    model: "KinematicModel",
    state: KinematicState,
    target: np.ndarray,
    policy: EndpointPolicy,
    tolerance: float,
    mapping: Mapping[str, str],
    reason: str,
) -> FitResult:
    """Typed refusal for a target that cannot be aligned at all."""
    reconstructed, residuals = _residual_report(model, state, target)
    return FitResult(
        model=model,
        state=state,
        policy=policy,
        status=FitStatus.UNSUPPORTED_TARGET,
        residuals=residuals,
        reconstructed=reconstructed,
        tolerance_A=float(tolerance),
        mapping=dict(mapping),
        constraint_reports=(),
        reason=reason,
        diagnostics={
            "mapping_source": "resolved",
            "mapping_size": len(mapping),
            "iterations": 0,
            "refined": False,
        },
    )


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
    from .constraints import constraint_residuals

    data = _target_data(target)
    resolved, info = _resolve_mapping(model, data, mapping)
    position_of = {
        atom_id: data.positions[index] for index, atom_id in enumerate(data.ids)
    }
    target_positions = np.asarray(
        [position_of[resolved[atom_id]] for atom_id in model.atom_ids],
        dtype=float,
    )
    if target_positions.shape != (model.view.n_atoms, 3):  # pragma: no cover - guarded
        raise KinematicError("resolved target positions do not cover the model")
    resolved_policy = _coerce_endpoint_policy(policy) or model.endpoint_policy
    if (
        resolved_policy is EndpointPolicy.BOUNDED_APPROXIMATION
        and model.endpoint_policy is not EndpointPolicy.BOUNDED_APPROXIMATION
    ):
        raise KinematicError(
            "an approximate result needs a model whose endpoint_policy is "
            "bounded_approximation; the declared model is "
            f"{model.endpoint_policy.value!r}"
        )
    used_tolerance = float(
        model.tolerances.fit_position_A if tolerance is None else tolerance
    )
    base = model.reference_state() if reference_state is None else reference_state

    if not np.isfinite(target_positions).all():
        return _unsupported_result(
            model,
            base,
            np.where(np.isfinite(target_positions), target_positions, model.positions),
            resolved_policy,
            used_tolerance,
            resolved,
            "target coordinates are not finite; the endpoint cannot be aligned",
        )

    # 1. hierarchical initial fit: root poses, then joints root-to-leaf, then
    #    bounded local modes. Parent geometry is never blended with the child.
    #    A flexible model needs a second sweep because a local mode changes the
    #    body template the root pose was fitted against.
    state = base
    subtree = _subtree_indices(model)
    ordered = _body_order(model)
    joint_deltas: dict[str, float] = {}
    sweeps = 1 + (1 if model.modes else 0)
    for _ in range(sweeps):
        for body_id in ordered:
            body = model.body(body_id)
            if body.is_root:
                state = _fit_root(model, state, body, target_positions)
                continue
            if body.joint_id is None:  # pragma: no cover - validate() rejects this
                raise KinematicError(f"body {body_id!r} has no parent joint")
            joint = model.joint(body.joint_id)
            before = np.asarray(model.forward(state)[subtree[body_id]], dtype=float)
            if joint.kind == "prismatic":
                state = _fit_prismatic(
                    model, state, joint, target_positions, subtree[body_id]
                )
            else:
                state = _fit_torsion(
                    model, state, joint, target_positions, subtree[body_id]
                )
            after = np.asarray(model.forward(state)[subtree[body_id]], dtype=float)
            joint_deltas[joint.joint_id] = float(np.linalg.norm(after - before))
        if model.modes:
            state = _fit_modes(model, state, target_positions)

    # 2. optional whole-vector refinement, then independent verification. The
    #    refinement is only kept when it actually improves the residual, so a
    #    converged hierarchical fit keeps its own (lifted) branch instead of
    #    drifting along a gauge direction.
    iterations = 0
    refined = False
    refinement_accepted = False
    if refine:
        before = _max_atom_residual(model, state, target_positions)
        candidate, iterations, refined = _refine_state(
            model,
            state,
            target_positions,
            max_iterations=max_iterations,
            strict=strict,
        )
        refinement_accepted = (
            _max_atom_residual(model, candidate, target_positions) < before
        )
        if refinement_accepted:
            state = candidate

    reconstructed, residuals = _residual_report(model, state, target_positions)
    reports = constraint_residuals(model, state, constraints)
    status, reason = _status_for(
        residuals, reports, used_tolerance, policy=resolved_policy
    )
    joint_values = {
        joint.joint_id: float(
            state.values[model.layout.slice_for(f"joint:{joint.joint_id}")][0]
        )
        for joint in model.joints
    }
    mode_values = {
        mode.mode_id: [
            float(value)
            for value in state.values[model.layout.slice_for(f"mode:{mode.mode_id}")]
        ]
        for mode in model.modes
    }
    diagnostics = {
        "mapping_source": info["method"],
        "mapping_info": dict(info),
        "joint_values": joint_values,
        "joint_subtree_displacement_A": joint_deltas,
        "mode_values": mode_values,
        "hierarchical_sweeps": int(sweeps),
        "iterations": int(iterations),
        "refined": bool(refined),
        "refinement_accepted": bool(refinement_accepted),
        "strict": bool(strict),
        "body_order": tuple(ordered),
        "tolerance_A": used_tolerance,
        "residual_metric": ("minimum_image" if model.view.is_periodic else "cartesian"),
    }
    return FitResult(
        model=model,
        state=state,
        policy=resolved_policy,
        status=status,
        residuals=residuals,
        reconstructed=reconstructed,
        tolerance_A=used_tolerance,
        mapping=dict(resolved),
        constraint_reports=tuple(reports),
        reason=reason,
        diagnostics=diagnostics,
    )


def fit_reference(model: "KinematicModel") -> FitResult:
    """Fit the model's own reference structure (a no-op representability check).

    Useful as a contract test: a correctly built rigid model returns
    ``FitStatus.REPRESENTABLE`` with a residual at the analytic rigid tolerance.
    """
    return fit_state(
        model,
        (tuple(model.atom_ids), np.array(model.positions, dtype=float, copy=True)),
        tolerance=model.tolerances.rigid_position_A,
    )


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
