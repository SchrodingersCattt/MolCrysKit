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
5. use the shared task-space IK solver for optional positional refinement and
   hard constraints, then verify reconstruction residuals independently.

Two further stages complete the endpoint contract:

* **cell stage.** When the model declares a cell slot and the target carries a
  lattice, the strain is fitted in closed form through
  :meth:`~molcrys_kit.kinematics.coordinates.CellChart.strain_from_lattice`
  *before* the positional stages, so every fractional root translation is
  interpreted in the fitted cell. A lattice the strain chart cannot represent
  (a cell rotation, or a strain beyond ``max_strain``) is a typed
  ``FitStatus.UNSUPPORTED_TARGET`` refusal that names the gauge refusal and the
  achieved positional residual; the lattice is never silently ignored. When the
  model has no cell slot, a differing target lattice is refused. Explicit
  ``(atom_ids, positions)`` targets request a positional-only fit.
* **constrained refinement.** The mapped Cartesian target is a soft task and
  the model and problem constraints remain hard. The shared IK solver handles
  both, with the fitted cell frozen. Independent verification decides whether
  the returned state represents the endpoint.

The result always reports per-body residuals, the global worst atom
displacement, the achieved local displacements, the dimensionless cell residual
and a typed reason. ``strict`` refuses a fit whose worst residual exceeds the
tolerance; refusing is a successful outcome, not an error path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ..constants.config import KINEMATICS_POSITION_TOL_A
from .coordinates import KinematicState
from .errors import EndpointRepresentationError, KinematicError
from .model import EndpointPolicy
from ._mapping import validate_endpoint_mapping

#: Tolerance of the dimensionless cell residual
#: ``||L(q) - L_target||_F / ||L_ref||_F`` of one fit. ``tolerances.py`` carries
#: the named tolerance classes of the layer, so the cell tolerance is derived
#: here from the absolute position tolerance instead of adding a class there:
#: the same number is read as a dimensionless Cartesian deformation tolerance.
#: The residual ``||solve(L_ref, L - L_target)||_F`` is invariant under a
#: common lattice-basis change and a common Cartesian rotation.
CELL_STRAIN_REL_TOL = KINEMATICS_POSITION_TOL_A

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .constraints import KinematicConstraint
    from .model import BodySpec, JointSpec, KinematicModel


class FitStatus(str, Enum):
    """Outcome class of a fit."""

    REPRESENTABLE = "representable"
    POSITIONALLY_REPRESENTABLE = "positionally_representable"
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
    lengths cannot represent. ``cell_strain_residual`` is the dimensionless
    lattice mismatch ``||solve(L_ref, L(q) - L_target)||_F``; it stays ``0.0``
    when no target lattice was supplied. Fixed-cell targets are compared with
    the model's fixed reference lattice.
    """

    per_body_A: Mapping[str, float] = field(default_factory=dict)
    per_atom_A: np.ndarray = field(default_factory=lambda: np.zeros(0))
    max_atom_A: float = 0.0
    rms_A: float = 0.0
    global_A: float = 0.0
    local_displacement_A: Mapping[str, float] = field(default_factory=dict)
    attachment_A: float = 0.0
    cell_strain_residual: float = 0.0

    def summary(self) -> str:
        """One-line report with the worst body and the global residual."""
        worst_body = max(
            self.per_body_A.items(), key=lambda item: item[1], default=("n/a", 0.0)
        )
        text = (
            f"max atom {self.max_atom_A:.3e} A, rms {self.rms_A:.3e} A, "
            f"global {self.global_A:.3e} A, worst body {worst_body[0]} "
            f"({worst_body[1]:.3e} A), max local displacement "
            f"{max(self.local_displacement_A.values(), default=0.0):.3e} A"
        )
        if self.cell_strain_residual > 0.0:
            text += f", cell residual {self.cell_strain_residual:.3e} (relative)"
        return text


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
        if self.status not in {
            FitStatus.REPRESENTABLE,
            FitStatus.POSITIONALLY_REPRESENTABLE,
            FitStatus.APPROXIMATE,
        }:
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
    """Normalised target: ids, positions, symbols and any declared cell.

    ``lattice``/``pbc`` are only filled for a structure target that really
    carries a cell (a ``MolecularCrystal``, or an ASE ``Atoms`` whose ``pbc``
    and ``cell`` describe one). The explicit ``(atom_ids, positions)`` pair form
    carries positions only, so it records ``lattice=None`` and the fit keeps the
    model's lattice.
    """

    ids: tuple[str, ...]
    positions: np.ndarray
    symbols: tuple[str, ...]
    explicit_pairs: bool = False
    lattice: np.ndarray | None = None
    pbc: tuple[bool, bool, bool] | None = None
    view: Any = None

    @property
    def has_cell(self) -> bool:
        """True when the target declares a usable lattice."""
        return self.lattice is not None


def _target_data(target: Any) -> _Target:
    """Normalise every accepted target shape into a :class:`_Target`.

    The ``(atom_ids, positions)`` form is an explicit pairing *by model atom
    id*, so it carries no independent symbol information and no cell: the fit is
    positional and the model keeps its own lattice.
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

    from .decomposition import StructureView, structure_view

    try:
        view = target if isinstance(target, StructureView) else structure_view(target)
    except KinematicError as error:
        raise KinematicError(
            "targets must be a MolecularCrystal, CrystalMolecule, ASE Atoms, StructureView or "
            f"an (atom_ids, positions) pair: {error}"
        ) from None
    lattice = None
    pbc = tuple(bool(value) for value in view.pbc)
    if view.lattice is not None:
        candidate = np.asarray(view.lattice, dtype=float)
        if candidate.shape == (3, 3) and abs(float(np.linalg.det(candidate))) > 1e-12:
            lattice = candidate
    return _Target(
        ids=tuple(view.atom_ids),
        positions=np.asarray(view.positions, dtype=float),
        symbols=tuple(view.symbols),
        lattice=lattice,
        pbc=pbc,
        view=view,
    )


def _resolve_mapping(
    model: "KinematicModel",
    data: _Target,
    explicit: Mapping[str, str] | None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Resolve the model-to-target atom mapping of a normalised target.

    Every path ends in the same verification: the resolution must be a
    bijection over all model and target atoms and, whenever the target carries element
    symbols, every mapped pair must agree on the element. An explicit mapping is
    validated exactly like a derived one, so a caller can never pair two
    different elements or silently drop a model atom.
    """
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
            if atom_id in used:
                raise KinematicError(
                    f"atom mapping maps two model atoms onto {atom_id!r}"
                )
            resolved[atom_id] = atom_id
            used.add(atom_id)
        methods.append("explicit")
        explicit_entries = len(resolved)
    else:
        by_id = [
            atom_id for atom_id in missing if atom_id in index and atom_id not in used
        ]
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
        explicit_entries = len(explicit) if explicit is not None else 0

    unresolved = [atom_id for atom_id in model.atom_ids if atom_id not in resolved]
    if unresolved:
        raise KinematicError(
            "the atom mapping does not cover the model: "
            f"{len(unresolved)} atoms unresolved, e.g. {unresolved[:3]}"
        )
    if len(set(resolved.values())) != len(resolved):
        duplicated = sorted(
            destination
            for destination in set(resolved.values())
            if list(resolved.values()).count(destination) > 1
        )
        raise KinematicError(
            f"atom mapping is not one-to-one; reused target atoms {duplicated[:3]}"
        )
    validate_endpoint_mapping(
        model.atom_ids,
        data.ids,
        model.view.symbols,
        data.symbols,
        resolved,
        positional_only=data.explicit_pairs,
        source_view=model.view,
        target_view=data.view,
    )
    info = {
        "method": "+".join(dict.fromkeys(methods)) or "none",
        "explicit_entries": explicit_entries,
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
    order and the choice is recorded in the fit diagnostics. Every resolution is
    then verified with the same rules: it must be a complete bijection over both
    structures and, whenever the target carries element symbols, every mapped
    pair must agree on the element. Element mismatch is refused on every path -
    including an explicit mapping - never silently reordered.
    """
    resolved, _ = _resolve_mapping(model, _target_data(target), mapping)
    return resolved


def _pair_mapping_for(
    model: "KinematicModel",
    data: _Target,
    mapping: Mapping[str, str] | None,
) -> tuple[Mapping[str, str] | None, bool]:
    """Choose the mapping to resolve, reusing a stored pair pairing when it fits.

    ``KinematicModel.from_structure_pair`` records the pairing it resolved in
    ``model.pair_mapping``. Passing ``mapping=None`` reuses that pairing whenever
    it is authoritative for the target at hand - it covers every model atom and
    every target id it names is present in the target - so refitting one of the
    pair endpoints reproduces the pairing the model was built with instead of
    re-deriving one from the target's own order. The reuse is recorded as
    ``mapping_source="pair"`` in the fit diagnostics, and an explicit ``mapping``
    always wins.
    """
    if mapping is not None:
        return mapping, False
    if data.view is not None and data.view.structure is model.view.structure:
        return {atom_id: atom_id for atom_id in model.atom_ids}, False
    stored = getattr(model, "pair_mapping", None)
    if not stored:
        return None, False
    if {str(source) for source in stored} != set(model.atom_ids):
        return None, False
    targets = {atom_id for atom_id in data.ids}
    if not all(str(destination) in targets for destination in stored.values()):
        return None, False
    return stored, True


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


def _nonlinear_geometry(body: "BodySpec"):
    """Return a body's nonlinear chart, or none for the affine backend."""
    geometry = body.geometry
    if geometry is None or geometry.affine:
        return None
    return geometry


def _body_template(
    model: "KinematicModel", state: KinematicState, body: "BodySpec"
) -> np.ndarray:
    """Current body-local template, including any fitted local modes."""
    geometry = _nonlinear_geometry(body)
    if geometry is not None:
        modes = [mode for mode in model.modes if mode.body_id == body.body_id]
        if len(modes) != 1:
            raise KinematicError(
                f"body {body.body_id!r} nonlinear geometry requires exactly one local mode"
            )
        eta = state.values[model.layout.slice_for(f"mode:{modes[0].mode_id}")]
        return np.array(geometry.value(eta), dtype=float, copy=True)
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
        from .forward import current_lattice

        lattice = current_lattice(model, state)
        if lattice is None:  # pragma: no cover - guarded by validate_state
            raise KinematicError(f"periodic root {body.body_id!r} needs a lattice")
        from ._contact_geometry import nearest_allowed_image

        lattice = np.asarray(lattice, dtype=float)
        fractional = centroid @ np.linalg.inv(lattice)
        reference = values[block.start + 4 : block.start + 7]
        # The exact Cartesian MIC picks a lattice image on periodic axes only;
        # componentwise fractional rounding is not sufficient for skewed cells.
        _, shift = nearest_allowed_image(
            (fractional - reference) @ lattice, lattice, model.pbc, exclude_zero=False
        )
        fractional += np.where(model.pbc, np.asarray(shift, dtype=float), 0.0)
        values[block.start + 4 : block.start + 7] = fractional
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
        geometry = _nonlinear_geometry(body)
        for mode in modes:
            slot = slots[mode.mode_id]
            block = slices[f"mode:{mode.mode_id}"]
            current_values = np.asarray(
                state.values[model.layout.slice_for(f"mode:{mode.mode_id}")],
                dtype=float,
            )
            if geometry is not None:
                count = int(geometry.size)
                eye = np.eye(count)
            else:
                count = int(mode.basis.shape[0])
                eye = None
            for component in range(count):
                if geometry is not None:
                    local = np.asarray(
                        geometry.jvp(current_values, eye[component]), dtype=float
                    )
                else:
                    local = mode.basis[component]
                direction = local @ rotation.T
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


class _PositionFitObservable:
    """Mapped Cartesian endpoint residual on the current state lattice.

    The endpoint adapter freezes the cell tangent before solving; the captured
    current lattice is therefore exactly L(q) for every trial state. This keeps
    the observable value and target both 3N-dimensional while retaining the
    same full/partial-PBC MIC semantics as independent endpoint validation.
    """

    def __init__(
        self,
        atom_ids: Sequence[str],
        pbc: Sequence[bool],
        lattice: np.ndarray | None = None,
    ):
        self.atom_ids = tuple(atom_ids)
        self.pbc = tuple(bool(value) for value in pbc)
        self.lattice = (
            None if lattice is None else np.array(lattice, dtype=float, copy=True)
        )
        self.units = ("A",) * (3 * len(self.atom_ids))

    def value(self, geometry: Any) -> np.ndarray:
        return np.asarray(geometry.positions).reshape(-1)

    def residual(self, value: np.ndarray, target: np.ndarray) -> np.ndarray:
        from ..utils.lattice_mic import minimum_image_cartesian

        count = len(self.atom_ids)
        data = np.asarray(value, dtype=float)
        difference = data[: 3 * count].reshape(count, 3) - np.asarray(target).reshape(
            count, 3
        )
        if any(self.pbc):
            if self.lattice is None:
                raise KinematicError(
                    "periodic endpoint fitting requires the state lattice"
                )
            difference = np.asarray(
                [
                    minimum_image_cartesian(row, self.lattice, self.pbc)
                    for row in difference
                ]
            )
        return difference.reshape(-1)

    def jvp(self, geometry: Any, tangent: Any) -> np.ndarray:
        return np.asarray(tangent.positions).reshape(-1)

    def vjp(self, geometry: Any, cotangent: np.ndarray) -> Any:
        from .observables import GeometryTangent

        positions = np.asarray(cotangent, dtype=float).reshape(len(self.atom_ids), 3)
        lattice = None if geometry.lattice is None else np.zeros((3, 3), dtype=float)
        return GeometryTangent(positions, lattice)


def _lift_ring_target(
    model: "KinematicModel", state: KinematicState, target: np.ndarray, tolerance: float
) -> tuple[np.ndarray, np.ndarray]:
    """Lift the target and return vectors of the declared ring-bond edges."""
    from ._target_lifting import lift_target_geometry
    from ._task_contracts import ring_bond_edge_pairs
    from .forward import current_lattice

    edges = ring_bond_edge_pairs(model)
    if not edges:
        raise KinematicError("scheduled ring has invalid atom metadata")
    lifted = lift_target_geometry(
        model, target, current_lattice(model, state), model.pbc, tolerance
    )
    vectors = []
    for source, target_atom in edges:
        try:
            start = model.view.index(source)
            stop = model.view.index(target_atom)
        except KeyError as error:
            raise KinematicError("scheduled ring references an unknown atom") from error
        vectors.append(lifted[stop] - lifted[start])
    return lifted, np.asarray(vectors, dtype=float)


def _scheduled_bond_contract(
    model: "KinematicModel", state: KinematicState, target: np.ndarray, tolerance: float
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Build and independently verify each scheduled ring bond of a full target."""
    if model.provenance.get("ring_bond_policy") != "scheduled":
        return (), ()
    from ._task_contracts import ring_bond_edge_pairs
    from .constraints import DistanceConstraint
    from .observables import AtomDistance
    from .tasks import ObservableTarget

    edges = ring_bond_edge_pairs(model)
    _, vectors = _lift_ring_target(model, state, target, tolerance)
    lengths = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise KinematicError("scheduled endpoint has a degenerate ring bond")
    bond_invariants = {
        frozenset((item.atom_id_a, item.atom_id_b)): item
        for item in model.invariants
        if isinstance(item, DistanceConstraint) and not any(item.image_shift)
    }
    tasks = []
    checks = []
    for index, (source, target_atom) in enumerate(edges):
        invariant = bond_invariants.get(frozenset((source, target_atom)))
        bond_tolerance = (
            float(invariant.tolerance)
            if invariant is not None
            else model.tolerances.constraint_position_A
        )
        if invariant is not None and invariant.bounds is not None:
            low, high = invariant.bounds
            # Both the scheduled target and the interval have an independent
            # hard tolerance; their feasible intervals must intersect.
            if (
                lengths[index] < low - 2 * bond_tolerance
                or lengths[index] > high + 2 * bond_tolerance
            ):
                raise KinematicError(
                    f"scheduled target bond {source}-{target_atom} lies outside its declared bounds"
                )
        name = f"scheduled_target_bond_{index}"
        tasks.append(
            ObservableTarget(
                AtomDistance(source, target_atom),
                [lengths[index]],
                tolerance=bond_tolerance,
                name=name,
            )
        )
        checks.append(
            DistanceConstraint(
                source,
                target_atom,
                tolerance=bond_tolerance,
                target=float(lengths[index]),
                name=name,
            )
        )
    return tuple(tasks), tuple(checks)


def _constraint_worst_ratio(reports: Sequence[Any]) -> float:
    """Largest tolerance-scaled hard residual, without differentiating it."""
    from .constraints import ConstraintKind

    worst = 0.0
    for report in reports:
        if report.kind is ConstraintKind.DIAGNOSTIC or not report.size:
            continue
        tolerances = np.asarray(report.tolerances, dtype=float)
        divisor = np.where(tolerances > 0.0, tolerances, 1.0)
        values = (
            np.abs(report.residuals)
            if report.kind is ConstraintKind.EQUALITY
            else np.maximum(-report.residuals, 0.0)
        )
        worst = max(worst, float(np.max(values / divisor)))
    return worst


def _unified_fit_stage(
    model: "KinematicModel",
    state: KinematicState,
    target: np.ndarray,
    constraints: Sequence[Any],
    *,
    max_iterations: int,
    refine: bool,
    tolerance: float,
    policy: EndpointPolicy,
    scheduled_tasks: Sequence[Any] = (),
) -> tuple[KinematicState, dict[str, Any], dict[str, Any] | None]:
    """Use shared IK for hard-constraint feasibility and positional fitting."""
    from ._feasibility import state_bound_violations
    from .constraints import ConstraintKind, constraint_jacobian, constraint_residuals
    from .forward import current_lattice, tangent_size, tangent_slices
    from .solver import IKProblem, IKStatus, solve_kinematic_ik
    from .tasks import ObservableTarget

    before_reports = constraint_residuals(model, state, constraints)
    needs_projection = any(report.violated() for report in before_reports)
    clipped_slots: tuple[str, ...] = ()
    if (refine or needs_projection) and not state_bound_violations(model, state):
        from .coordinates import clip_state

        clipped_state, clipped_slots = clip_state(state, model.layout)
        if model.layout.cell is not None:
            # The cell stage already fitted the target and is intentionally
            # frozen during positional refinement. Explicit clip_state also
            # projects the cell, but a fitted value within bound tolerance
            # must not be silently moved during joint/mode cleanup.
            block = model.layout.slice_for("cell")
            if not np.array_equal(clipped_state.values[block], state.values[block]):
                values = clipped_state.as_array()
                values[block] = state.values[block]
                clipped_state = KinematicState(values)
                clipped_slots = clipped_slots[:-1]  # clip_state appends cell last.
        if clipped_slots:
            state = clipped_state
            before_reports = constraint_residuals(model, state, constraints)
            needs_projection = any(report.violated() for report in before_reports)
    before_worst = _constraint_worst_ratio(before_reports)
    active = np.ones(tangent_size(model), dtype=bool)
    if model.layout.cell is not None:
        active[tangent_slices(model)["cell"]] = False
    active_indices = np.flatnonzero(active)
    budget = max(0, int(max_iterations))
    require_hard_positions = (
        policy is not EndpointPolicy.BOUNDED_APPROXIMATION
        and bool(getattr(model, "default_objectives", ()) or scheduled_tasks)
    )
    position_observable = _PositionFitObservable(
        model.atom_ids, model.pbc, current_lattice(model, state)
    )
    position_target = np.asarray(target).reshape(-1)
    precision = max(
        np.finfo(float).eps, min(float(tolerance), model.tolerances.rigid_position_A)
    )
    position_task = ObservableTarget(
        position_observable,
        position_target,
        tolerance=precision / np.sqrt(3.0),
        name="mapped_endpoint_positions",
    )
    iterations = 0
    stage_results = []
    chosen = state
    chosen_reports = before_reports
    if needs_projection:
        # Restrict the first feasibility solve to coordinates with a nonzero
        # hard-constraint derivative. This avoids moving arbitrary gauge/root
        # directions when, for example, only a torsion changes a distance.
        try:
            matrices = [
                constraint_jacobian(model, state, constraint)
                for constraint, report in zip(constraints, before_reports)
                if report.kind is not ConstraintKind.DIAGNOSTIC and report.size
            ]
            derivative = np.vstack(matrices)[:, active_indices]
            norms = np.linalg.norm(derivative, axis=0)
            cutoff = (
                np.finfo(float).eps
                * max(derivative.shape)
                * max(1.0, float(np.max(norms)))
            )
            sensitive = active_indices[norms > cutoff]
        except (ValueError, np.linalg.LinAlgError, KinematicError):
            sensitive = active_indices
        if not len(sensitive):
            sensitive = active_indices
        result = solve_kinematic_ik(
            IKProblem(
                model,
                state,
                tasks=((position_task,) if require_hard_positions else ())
                + tuple(scheduled_tasks),
                constraints=constraints,
                active_dofs=tuple(sensitive),
                max_iterations=budget,
            )
        )
        stage_results.append(("constraints", result))
        iterations += result.iterations
        candidate_reports = constraint_residuals(model, result.state, constraints)
        if not state_bound_violations(model, result.state) and _constraint_worst_ratio(
            candidate_reports
        ) < before_worst * (1.0 - np.sqrt(np.finfo(float).eps)):
            chosen, chosen_reports = result.state, candidate_reports
    projection = None
    end_worst = _constraint_worst_ratio(chosen_reports)
    if needs_projection:
        projection = {
            "attempted": True,
            "outer_iterations": 1,
            "inner_steps": int(stage_results[0][1].iterations),
            "tangent_size": tangent_size(model),
            "worst_violation_start": before_worst,
            "worst_violation_end": end_worst,
            "linear_convergence_ratio": end_worst / before_worst
            if before_worst
            else 0.0,
            "linear_converged": not any(report.violated() for report in chosen_reports),
            "clipped_slots": clipped_slots,
            "backend": "solve_kinematic_ik",
            "legacy_fields_note": "outer_iterations counts unified solver invocations; inner_steps is its reported iteration count; linear_converged denotes independently verified hard-constraint satisfaction",
        }
    refined = False
    refinement_accepted = False
    objective_converged = False
    current_position = _max_atom_residual(model, chosen, target)
    hard_ok = not any(report.violated() for report in chosen_reports)
    must_run_objectives = bool(getattr(model, "default_objectives", ()))
    if (
        refine
        and hard_ok
        and (current_position > precision or must_run_objectives)
        and iterations < budget
    ):
        observable = position_observable
        position_is_hard = not needs_projection or require_hard_positions
        if not position_is_hard:
            tasks = tuple(scheduled_tasks)
            objectives = (
                ObservableTarget(
                    observable,
                    np.asarray(target).reshape(-1),
                    mode="soft",
                    name="mapped_endpoint_positions",
                ),
            )
        else:
            tasks = (position_task,) + tuple(scheduled_tasks)
            objectives = ()
        result = solve_kinematic_ik(
            IKProblem(
                model,
                chosen,
                tasks=tasks,
                objectives=objectives,
                constraints=constraints
                if needs_projection or require_hard_positions
                else (),
                active_dofs=tuple(active_indices),
                max_iterations=budget - iterations,
            )
        )
        stage_results.append(("positions", result))
        iterations += result.iterations
        refined = result.iterations > 0
        candidate_reports = constraint_residuals(model, result.state, constraints)
        candidate_position = _max_atom_residual(model, result.state, target)
        if (
            not needs_projection
            and not require_hard_positions
            and constraints
            and any(report.violated() for report in candidate_reports)
            and iterations < budget
        ):
            # The unconstrained positional proposal is never accepted if it
            # violates caller constraints; retry the shared solver with those
            # constraints hard and positions as a soft objective.
            result = solve_kinematic_ik(
                IKProblem(
                    model,
                    chosen,
                    objectives=(
                        ObservableTarget(
                            observable,
                            np.asarray(target).reshape(-1),
                            mode="soft",
                            name="mapped_endpoint_positions",
                        ),
                    ),
                    constraints=constraints,
                    active_dofs=tuple(active_indices),
                    max_iterations=budget - iterations,
                )
            )
            stage_results.append(("constrained_positions", result))
            iterations += result.iterations
            refined = refined or result.iterations > 0
            position_is_hard = False
            candidate_reports = constraint_residuals(model, result.state, constraints)
            candidate_position = _max_atom_residual(model, result.state, target)
        candidate_valid = not state_bound_violations(model, result.state) and not any(
            report.violated() for report in candidate_reports
        )
        if candidate_valid and candidate_position < current_position:
            chosen = result.state
            refinement_accepted = True
        objective_converged = candidate_valid and (
            result.accepted
            or (
                position_is_hard
                and result.status is IKStatus.TARGET_NOT_REACHED
                and result.message == IKStatus.TARGET_NOT_REACHED.value
                and candidate_position
                <= current_position
                + np.finfo(float).eps
                * max(
                    1.0,
                    float(np.linalg.norm(model.positions)),
                    float(np.linalg.norm(target)),
                )
                * len(model.atom_ids)
            )
        )
    elif (
        refine and hard_ok and current_position <= precision and not must_run_objectives
    ):
        objective_converged = True
    last = stage_results[-1][1] if stage_results else None
    budget_prevented_refinement = (
        refine
        and hard_ok
        and (current_position > precision or must_run_objectives)
        and iterations >= budget
        and not any(
            name in {"positions", "constrained_positions"} for name, _ in stage_results
        )
    )
    info = {
        "iterations": int(iterations),
        "refined": bool(refined),
        "refinement_accepted": bool(refinement_accepted),
        "unified_ik_status": (
            IKStatus.BUDGET_EXHAUSTED.value
            if budget_prevented_refinement
            else last.status.value
            if last is not None
            else "not_needed"
        ),
        "unified_ik_accepted": bool(objective_converged),
        "unified_ik_message": (
            "iteration budget exhausted before positional refinement"
            if budget_prevented_refinement
            else last.message
            if last is not None
            else "positional refinement disabled"
            if not refine
            else "endpoint already within numerical tolerance"
        ),
        "unified_ik_stages": tuple(name for name, _ in stage_results),
        "unified_ik_initial_roundoff_clipped_slots": clipped_slots,
        "unified_ik_evaluation_counts": {
            name: dict(item.evaluation_counts) for name, item in stage_results
        },
    }
    return chosen, info, projection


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


def _relative_lattice_residual(
    current: np.ndarray | None, target: np.ndarray | None, reference: np.ndarray | None
) -> float:
    """Dimensionless, basis-independent Cartesian lattice mismatch."""
    if current is None or target is None or reference is None:
        return 0.0
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    target = np.asarray(target, dtype=float)
    if any(
        value.shape != (3, 3) or not np.isfinite(value).all()
        for value in (reference, current, target)
    ):
        return float("inf")
    difference = current - target
    if not np.any(difference):
        return 0.0
    try:
        return float(np.linalg.norm(np.linalg.solve(reference, difference)))
    except np.linalg.LinAlgError:
        # A singular reference cannot define a Cartesian deformation mismatch.
        return float("inf")


def _cell_strain_residual(
    model: "KinematicModel", state: KinematicState, target_lattice: np.ndarray | None
) -> float:
    """Relative lattice residual of a state, or ``0.0`` without a cell target.

    Fixed and variable cells use the same relative lattice metric.
    """
    if target_lattice is None:
        return 0.0
    from .forward import current_lattice

    return _relative_lattice_residual(
        current_lattice(model, state), target_lattice, model.view.lattice
    )


def _residual_report(
    model: "KinematicModel",
    state: KinematicState,
    target: np.ndarray,
    *,
    target_lattice: np.ndarray | None = None,
) -> tuple[np.ndarray, FitResiduals]:
    """Reconstruct a state and report every residual independently."""
    from .forward import evaluate_positions

    reconstructed = evaluate_positions(model, state)
    difference = _position_displacements(model, state, reconstructed, target)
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
        cell_strain_residual=_cell_strain_residual(model, state, target_lattice),
    )
    return reconstructed, residuals


def _position_displacements(
    model: "KinematicModel",
    state: KinematicState,
    reconstructed: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """Per-atom displacement in Angstrom under the model's declared pbc.

    The residual admits a legal lattice translation **on periodic axes only**
    and preserves the full error on non-periodic axes: a fully periodic model
    compares structures on the torus, while a slab or a polymer compares the
    non-periodic directions exactly. The computation delegates to
    :func:`~molcrys_kit.utils.lattice_mic.minimum_image_cartesian`, the
    authoritative partial-pbc kernel, so skewed triclinic cells get the true
    minimum image instead of a fractional rounding. The metric choice is
    recorded in the fit diagnostics and is never a correction: the returned
    state is untouched.
    """
    difference = np.asarray(reconstructed, dtype=float) - np.asarray(
        target, dtype=float
    )
    from .forward import current_lattice

    lattice = current_lattice(model, state)
    if lattice is None:
        return difference
    periodic = np.asarray(model.view.pbc, dtype=bool)
    if not bool(periodic.any()):
        return difference
    from ..utils.lattice_mic import minimum_image_cartesian

    lattice = np.asarray(lattice, dtype=float)
    return np.asarray(
        [
            minimum_image_cartesian(row, lattice, periodic)
            for row in np.atleast_2d(difference)
        ],
        dtype=float,
    )


def _max_atom_residual(
    model: "KinematicModel", state: KinematicState, target: np.ndarray
) -> float:
    """Worst per-atom displacement of a reconstructed state (Angstrom)."""
    from .forward import evaluate_positions

    displacements = _position_displacements(
        model, state, evaluate_positions(model, state), target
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
    cell_tolerance: float = CELL_STRAIN_REL_TOL,
    projection: Mapping[str, Any] | None = None,
) -> tuple[FitStatus, str]:
    """Typed status and reason of one fit.

    Precedence: a violated hard constraint wins, then an endpoint whose
    positional *and* cell residuals are both inside their tolerances, then a
    declared ``bounded_approximation`` policy, and finally an honest
    ``RESIDUAL_EXCEEDS_TOLERANCE``. A constraint projection never upgrades a
    status: the reports passed here were evaluated independently on the final
    state.
    """
    violated = [
        report for report in reports if getattr(report, "violated", lambda: False)()
    ]
    worst = max(
        residuals.per_body_A.items(), key=lambda item: item[1], default=("", 0.0)
    )
    projection_note = ""
    if projection is not None and projection.get("attempted"):
        projection_note = (
            f"; constrained projection ran {projection['outer_iterations']} outer "
            f"iteration(s) and {projection['inner_steps']} inner step(s), worst "
            f"tolerance-weighted violation {projection['worst_violation_start']:.3e} "
            f"-> {projection['worst_violation_end']:.3e} (ratio "
            f"{projection['linear_convergence_ratio']:.3e}, "
            f"linear_converged={projection['linear_converged']})"
        )
        if projection.get("backend") == "solve_kinematic_ik":
            projection_note += (
                "; legacy outer_iterations counts shared-solver invocations, "
                "inner_steps is the solver-reported count, and linear_converged "
                "means independently verified hard-constraint satisfaction"
            )
    if violated:
        details = "; ".join(report.summary() for report in violated)
        return (
            FitStatus.INFEASIBLE_CONSTRAINTS,
            f"hard constraints are violated after fitting: {details}{projection_note}",
        )
    position_ok = residuals.max_atom_A <= tolerance
    cell_ok = residuals.cell_strain_residual <= cell_tolerance
    if position_ok and cell_ok:
        return (
            FitStatus.REPRESENTABLE,
            f"worst body {worst[0]} = {worst[1]:.3e} A within {tolerance:.1e} A"
            + (
                f", cell residual {residuals.cell_strain_residual:.3e} within "
                f"{cell_tolerance:.1e} (relative)"
                if residuals.cell_strain_residual > 0.0
                else ""
            )
            + projection_note,
        )
    if policy is EndpointPolicy.BOUNDED_APPROXIMATION:
        # Only a model that *declares* bounded approximation may report an
        # inexact endpoint as acceptable; the original-target residuals stay in
        # the report and the reason says so.
        return (
            FitStatus.APPROXIMATE,
            f"bounded approximation: the result is approximate; worst body "
            f"{worst[0]} = {worst[1]:.3e} A against the original target "
            f"(tolerance {tolerance:.1e} A)"
            + (
                f", cell residual {residuals.cell_strain_residual:.3e} "
                f"(tolerance {cell_tolerance:.1e}, relative)"
                if not cell_ok
                else ""
            )
            + projection_note,
        )
    if not position_ok:
        reason = (
            f"worst body {worst[0]} = {worst[1]:.3e} A exceeds the "
            f"{tolerance:.1e} A tolerance"
        )
    else:
        # The positions are inside tolerance but the lattice is not: the model
        # cannot reach the target cell, and saying otherwise would claim a cell
        # match the fit never achieved.
        reason = (
            f"the reconstructed lattice differs from the target by "
            f"{residuals.cell_strain_residual:.3e} (relative, tolerance "
            f"{cell_tolerance:.1e})"
        )
    return FitStatus.RESIDUAL_EXCEEDS_TOLERANCE, reason + projection_note


def _unsupported_result(
    model: "KinematicModel",
    state: KinematicState,
    target: np.ndarray,
    policy: EndpointPolicy,
    tolerance: float,
    mapping: Mapping[str, str],
    reason: str,
    *,
    target_lattice: np.ndarray | None = None,
    diagnostics: Mapping[str, Any] | None = None,
) -> FitResult:
    """Typed refusal for a target that cannot be aligned at all."""
    reconstructed, residuals = _residual_report(
        model, state, target, target_lattice=target_lattice
    )
    payload: dict[str, Any] = {
        "mapping_source": "resolved",
        "mapping_size": len(mapping),
        "iterations": 0,
        "refined": False,
    }
    if diagnostics:
        payload.update(diagnostics)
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
        diagnostics=payload,
    )


def _pbc_conflict(model: "KinematicModel", data: _Target) -> tuple[int, ...]:
    """Axes where a complete target and model declare different periodicity."""
    if data.pbc is None:
        return ()
    model_pbc = tuple(bool(value) for value in model.view.pbc)
    return tuple(axis for axis in range(3) if model_pbc[axis] != bool(data.pbc[axis]))


def _cell_stage(
    model: "KinematicModel", data: _Target, base: KinematicState
) -> tuple[KinematicState, dict[str, Any], str | None]:
    """Fit the declared cell slot before the positional stages.

    Returns ``(state, diagnostics, refusal)``. ``refusal`` is a fully worded
    reason when the target cell cannot be represented; the caller then reports
    ``FitStatus.UNSUPPORTED_TARGET`` after the positional fit, so the refusal
    carries the achieved positional residual instead of hiding it.
    """
    stage: dict[str, Any] = {
        "model_cell_slot": model.layout.cell is not None,
        "target_cell_supplied": data.has_cell,
        "pbc": {
            "model": tuple(bool(value) for value in model.view.pbc),
            "target": data.pbc,
        },
        "fitted": False,
        "strain": None,
        "strain_residual": 0.0,
        "strain_residual_tolerance": float(CELL_STRAIN_REL_TOL),
        "note": None,
    }
    if data.pbc is None:
        stage["note"] = (
            "the target carries no cell information (an explicit (atom_ids, "
            "positions) pair); the fit "
            "is positional and the model keeps its own lattice"
        )
    elif any(data.pbc) and not data.has_cell:
        stage["note"] = "the periodic structure target has no usable lattice"
        return base, stage, stage["note"]
    if not data.explicit_pairs and (model.view.lattice is None) != (
        data.lattice is None
    ):
        stage["note"] = "the complete target and model do not both provide a lattice"
        return base, stage, stage["note"]
    if model.layout.cell is None:
        if data.has_cell:
            reference = model.view.lattice
            if reference is None:
                stage["reference_mismatch_rel"] = None
                stage["note"] = (
                    "the complete target declares a lattice but the model has no lattice"
                )
                return base, stage, stage["note"]
            mismatch = _relative_lattice_residual(reference, data.lattice, reference)
            stage["reference_mismatch_rel"] = float(mismatch)
            if mismatch > CELL_STRAIN_REL_TOL:
                stage["note"] = (
                    "the model's fixed lattice differs from the target by "
                    f"{mismatch:.3e} (relative, tolerance {CELL_STRAIN_REL_TOL:.1e})"
                )
                return base, stage, stage["note"]
        return base, stage, None

    chart = model.cell_chart
    if chart is None:  # pragma: no cover - layout and chart are created together
        return base, stage, None
    if not data.has_cell:
        return base, stage, None
    try:
        strain = np.asarray(chart.strain_from_lattice(data.lattice), dtype=float)
    except (ValueError, np.linalg.LinAlgError) as error:
        return (
            base,
            stage,
            (
                "the target lattice cannot be represented by the model's cell chart: "
                f"{error}. The strain chart removes the cell-rotation gauge by "
                "construction, so a rotated target cell is outside the model's scope"
            ),
        )
    norm = chart.strain_norm(strain)
    stage["strain"] = [float(value) for value in strain]
    stage["strain_norm"] = norm
    from ._feasibility import BOUND_TOLERANCE

    if norm > float(chart.max_strain) + BOUND_TOLERANCE:
        return (
            base,
            stage,
            (
                f"the target lattice needs a strain of ||S||_F = {norm:.6e}, beyond the "
                f"model's declared max_strain = {float(chart.max_strain):.6e}; the "
                "bounded cell chart cannot reach it"
            ),
        )
    block = model.layout.slice_for("cell")
    values = base.as_array()
    values[block] = strain
    stage["fitted"] = True
    state = KinematicState(values)
    stage["strain_residual"] = _cell_strain_residual(model, state, data.lattice)
    stage["note"] = (
        "the cell stage fitted the lattice in closed form before the positional "
        "stages, so fractional root translations are interpreted in the fitted cell"
    )
    return state, stage, None


def _closure_seed(model, state, target):
    closure = model.provenance.get("bounded_exact_seed")
    if not closure or not np.array_equal(target, model.pair_targets.get("final")):
        return state

    from ..utils.geometry import rotation_matrix_to_quaternion
    from .forward import current_lattice

    values = state.as_array()
    lattice = current_lattice(model, state)
    for slot in model.layout.roots:
        rotation, origin = closure["root_poses"][slot.body_id]
        block = model.layout.slice_for(f"root:{slot.body_id}")
        values[block.start:block.start+4] = rotation_matrix_to_quaternion(rotation)
        values[block.start+4:block.stop] = np.linalg.solve(lattice.T, origin) if slot.periodic else origin
    for joint_id, angle in closure["joint_angles"].items():
        values[model.layout.slice_for(f"joint:{joint_id}")] = angle
    for mode in model.modes:
        if mode.provenance == "pair-derived-exact":
            values[model.layout.slice_for(f"mode:{mode.mode_id}")] = 1.
    for mode_id, coordinates in closure.get("mode_coordinates", {}).items():
        values[model.layout.slice_for(f"mode:{mode_id}")] = coordinates
    return model.state_from_array(values)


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

    Endpoint contract (see ``docs/kinematics.md`` sections 6 and 7):

    * positions are fitted by the hierarchical stages and verified
      independently; a periodic model measures them with the exact minimum
      image on its periodic axes and keeps the full error on non-periodic axes;
    * when the model declares a cell slot and the target carries a lattice, the
      strain is fitted in closed form *before* the positional stages and the
      dimensionless cell residual is reported next to the positional one
      (``FitResiduals.cell_strain_residual``, gated by
      :data:`CELL_STRAIN_REL_TOL`). A lattice the chart refuses - a cell
      rotation, or a strain beyond ``max_strain`` - and any pbc mismatch are typed
      ``FitStatus.UNSUPPORTED_TARGET`` refusals that name the reason and the
      achieved positional residual. A model without a cell slot refuses a
      differing complete target lattice. An explicit pair requests positions
      only and returns ``POSITIONALLY_REPRESENTABLE`` on an exact fit;
    * the shared task-space IK solver minimizes the position residual subject
      to hard constraints, which are re-evaluated independently. A
      satisfied constraint that costs positional accuracy is reported as
      ``FitStatus.RESIDUAL_EXCEEDS_TOLERANCE``, and a projection that cannot
      reach the declared tolerances stays ``FitStatus.INFEASIBLE_CONSTRAINTS``.

    The returned :class:`FitResult` always contains the fitted state, the
    reconstructed positions, the full residual report and a typed status; an
    invalid constraint set produces ``FitStatus.INFEASIBLE_CONSTRAINTS`` with
    independently evaluated constraint reports rather than a converged state.
    """
    from .constraints import constraint_residuals
    from ._feasibility import merge_model_constraints

    constraints = merge_model_constraints(model, constraints)
    data = _target_data(target)
    effective_mapping, pair_reused = _pair_mapping_for(model, data, mapping)
    resolved, info = _resolve_mapping(model, data, effective_mapping)
    if pair_reused:
        info["pair_mapping_reused"] = True
        info["method"] = "pair"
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

    # 0. pbc scope check, then the cell stage. A periodic model cannot represent
    #    an endpoint that declares one of its torus axes non-periodic, and a
    #    lattice the strain chart refuses is never silently ignored.
    conflict = _pbc_conflict(model, data)
    if conflict:
        return _unsupported_result(
            model,
            base,
            target_positions,
            resolved_policy,
            used_tolerance,
            resolved,
            f"the target and model have different periodic/non-periodic pbc on axes {list(conflict)}",
            target_lattice=data.lattice,
            diagnostics={"pbc_conflict_axes": conflict},
        )
    state, cell_stage, cell_refusal = _cell_stage(model, data, base)

    try:
        if model.provenance.get("ring_atoms") and any(model.pbc):
            from ._target_lifting import lift_target_geometry
            from .forward import current_lattice

            target_positions = lift_target_geometry(
                model,
                target_positions,
                current_lattice(model, state),
                model.pbc,
                used_tolerance,
            )
        scheduled_tasks, scheduled_checks = _scheduled_bond_contract(
            model, state, target_positions, used_tolerance
        )
    except (KinematicError, ValueError, np.linalg.LinAlgError) as error:
        return _unsupported_result(
            model,
            state,
            target_positions,
            resolved_policy,
            used_tolerance,
            resolved,
            f"cannot establish scheduled endpoint bond targets: {error}",
            target_lattice=data.lattice,
        )
    constraints = (*constraints, *scheduled_checks)

    # 1. hierarchical initial fit: root poses, then joints root-to-leaf, then
    #    bounded local modes. Parent geometry is never blended with the child.
    #    A flexible model needs a second sweep because a local mode changes the
    #    body template the root pose was fitted against.
    subtree = _subtree_indices(model)
    ordered = _body_order(model)
    joint_deltas: dict[str, float] = {}
    hinted = _closure_seed(model, state, target_positions)
    if not cell_refusal and model.provenance.get("bounded_exact_seed") and np.max(
        np.linalg.norm(model.forward(hinted) - target_positions, axis=1)
    ) <= used_tolerance:
        state = hinted
        sweeps = 0
    else:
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

    # 2. One shared task-space solver handles positional refinement and the
    #    hard constraints together. The fitted cell is excluded from its active
    #    tangent so it cannot be traded against position or constraint residuals.
    state, solve_info, projection = _unified_fit_stage(
        model,
        state,
        target_positions,
        constraints,
        max_iterations=max_iterations,
        refine=refine,
        tolerance=used_tolerance,
        policy=resolved_policy,
        scheduled_tasks=scheduled_tasks,
    )

    # 3. Independently reconstruct the selected state and all hard constraints.
    reports = constraint_residuals(model, state, constraints)

    reconstructed, residuals = _residual_report(
        model, state, target_positions, target_lattice=data.lattice
    )
    status, reason = _status_for(
        residuals,
        reports,
        used_tolerance,
        policy=resolved_policy,
        projection=projection,
    )
    if data.explicit_pairs and status is FitStatus.REPRESENTABLE:
        status = FitStatus.POSITIONALLY_REPRESENTABLE
        reason = (
            "positional-only target; no cell, PBC or chemistry was verified; " + reason
        )
    if status is FitStatus.APPROXIMATE and not solve_info.get(
        "unified_ik_accepted", False
    ):
        status = FitStatus.RESIDUAL_EXCEEDS_TOLERANCE
        reason = (
            "the approximate positional objective did not converge in the shared "
            f"solver ({solve_info['unified_ik_status']}); {reason}"
        )
    if cell_refusal is not None:
        # The lattice is never silently ignored: keep the achieved positional
        # residual in the report and refuse the cell part explicitly.
        status = FitStatus.UNSUPPORTED_TARGET
        reason = (
            f"{cell_refusal}; the achieved positional residual is "
            f"{residuals.max_atom_A:.3e} A (tolerance {used_tolerance:.1e} A) and "
            f"the cell residual is {residuals.cell_strain_residual:.3e} (relative, "
            f"tolerance {CELL_STRAIN_REL_TOL:.1e})"
        )
    from ._feasibility import state_bound_violations

    bound_violations = state_bound_violations(model, state)
    if bound_violations and cell_refusal is None:
        status = FitStatus.INFEASIBLE_CONSTRAINTS
        reason = f"the fitted state violates declared bounds: {bound_violations}"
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
    cell_stage["strain_residual"] = float(residuals.cell_strain_residual)
    diagnostics = {
        "mapping_source": info["method"],
        "target_scope": "positions_only"
        if data.explicit_pairs
        else "complete_structure",
        "mapping_info": dict(info),
        "state_bound_violations": bound_violations,
        "joint_values": joint_values,
        "joint_subtree_displacement_A": joint_deltas,
        "mode_values": mode_values,
        "hierarchical_sweeps": int(sweeps),
        **solve_info,
        "strict": bool(strict),
        "body_order": tuple(ordered),
        "tolerance_A": used_tolerance,
        "residual_metric": ("minimum_image" if model.view.is_periodic else "cartesian"),
        "cell": cell_stage,
        "cell_strain_residual": float(residuals.cell_strain_residual),
        "cell_strain_residual_tolerance": float(CELL_STRAIN_REL_TOL),
        "scheduled_bond_target_count": len(scheduled_tasks),
    }
    if cell_refusal is not None:
        diagnostics["cell_refusal"] = cell_refusal
    if constraints:
        diagnostics["constraint_projection"] = (
            dict(projection)
            if projection is not None
            else {
                "attempted": False,
                "outer_iterations": 0,
                "inner_steps": 0,
                "tangent_size": 0,
                "worst_violation_start": 0.0,
                "worst_violation_end": 0.0,
                "linear_convergence_ratio": 0.0,
                "linear_converged": True,
                "clipped_slots": (),
                "note": (
                    "stage 1 already satisfied every hard constraint; no "
                    "projection was needed"
                ),
            }
        )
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
        model.view.structure,
        mapping={atom_id: atom_id for atom_id in model.atom_ids},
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
    "CELL_STRAIN_REL_TOL",
    "FitResiduals",
    "FitResult",
    "FitStatus",
    "fit_reference",
    "fit_state",
    "require_endpoints",
    "resolve_atom_mapping",
]
