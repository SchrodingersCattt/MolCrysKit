"""Public monocyclic conformation operations built on generic kinematic IK.

The ring builder declares model invariants and soft objectives; this module
assembles CP and bond tasks for the shared solver and continuation planner. It
does not contain a separate ring-specific numerical solver. A CP target alone
does not establish a full-structure endpoint, and path clearance is sampled.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np

from ..constants.config import KINEMATICS_FIT_POSITION_TOL_A
from ..kinematics._feasibility import merge_model_constraints, state_bound_violations
from ..kinematics._stereo_geometry import _NormalizedStereoVolume
from ..kinematics._target_lifting import lift_target_geometry
from ..kinematics.constraints import constraint_residuals
from ..kinematics.composite_observable import CompositeObservable
from ..kinematics.continuation import (
    ContinuationPath,
    ContinuationResult,
    plan_kinematic_continuation,
)
from ..kinematics.errors import KinematicError
from ..kinematics.forward import current_lattice
from ..kinematics.inverse import (
    CELL_STRAIN_REL_TOL,
    _position_displacements,
    _relative_lattice_residual,
    _target_data,
    resolve_atom_mapping,
)
from ..kinematics.observables import (
    AtomDistance,
    AtomPosition,
    GeometrySnapshot,
)
from ..kinematics.ring import RingModel, RingPolicy, build_ring_model
from ..kinematics.schedules import CompositeSchedule, ObservableSchedule
from ..kinematics.solver import IKProblem, IKResult, solve_kinematic_ik
from ..kinematics.tasks import ObservableTarget
from ..kinematics.transformed_observable import CosineObservable
from ..utils.puckering import polar_to_cp
from .kinematic_bridge import crystal_frames_from_path, path_to_ase_images
from .kinematic_path import path_from_states


class RingConformationSolveError(KinematicError):
    """A ring task or its independent verification did not succeed."""

    def __init__(self, message: str, result: Any = None) -> None:
        super().__init__(message)
        self.result = result


class RingEndpointMismatchError(RingConformationSolveError):
    """A complete endpoint violates the declared identity, cell or bond contract."""


@dataclass(frozen=True)
class RingVerification:
    """Fresh sampled checks of ring bonds, CP target, constraints and stereo.

    ``max_bond_error_A`` is the maximum deviation from the fixed or scheduled
    targets, or the maximum excess outside declared bounds for bounded bonds.
    ``bond_length_rms_deviation_A`` is the RMS actual-minus-target bond length,
    and ``closure_residual_A`` is the signed actual-minus-target length of the
    final edge from the last declared ring atom back to the first. Both are in
    angstroms. Fixed bonds use their reference lengths, scheduled bonds use the
    current sample's hard targets, and bounded bonds use their soft targets
    (reference lengths by default). For bounded bonds, deviations from soft
    targets do not imply that a hard bound is violated. The optional fields are
    ``None`` in legacy manually constructed reports without these measurements.
    """

    passed: bool
    max_bond_error_A: float
    max_cp_error_A: float
    max_endpoint_error_A: float | None
    constraint_reports: tuple[Any, ...]
    stereo_measurements: Mapping[str, Mapping[str, Any]]
    bound_violations: tuple[Any, ...]
    bond_policy: str = "fixed"
    bond_length_rms_deviation_A: float | None = None
    closure_residual_A: float | None = None


@dataclass(frozen=True)
class RingConformationResult:
    """Single-target task outcome with its independently verified structure."""

    ring: RingModel
    solver: IKResult
    verification: RingVerification | None
    validation: Any = None
    structure: Any = None
    message: str = ""

    @property
    def accepted(self) -> bool:
        return bool(
            self.solver.accepted
            and self.verification is not None
            and self.verification.passed
            and self.validation is not None
            and self.validation.accepted
            and self.structure is not None
        )


@dataclass(frozen=True)
class RingInterpolationResult:
    """Sampled continuation, per-frame verification and exported structures."""

    ring: RingModel
    continuation: ContinuationResult
    path: ContinuationPath | None
    verifications: tuple[RingVerification, ...] = ()
    validation: Any = None
    frames: tuple[Any, ...] = ()
    endpoint_scope: str = "observable_targets"
    message: str = ""
    initial_fit: IKResult | None = None
    endpoint_fit: IKResult | None = None

    @property
    def accepted(self) -> bool:
        return bool(
            self.path is not None
            and self.continuation.accepted
            and self.validation is not None
            and self.validation.accepted
            and len(self.verifications) == len(self.path.states)
            and all(item.passed for item in self.verifications)
            and len(self.frames) == len(self.path.states)
        )

    @property
    def certificate(self) -> str:
        return "sampled" if self.accepted else "none"


def _policy(
    ring_atoms: Sequence[str | int],
    policy: RingPolicy | None,
    *,
    bond_targets_A: Sequence[float] | None,
    bond_weight: float | None,
) -> RingPolicy:
    atoms = tuple(ring_atoms)
    resolved = RingPolicy(atoms) if policy is None else policy
    if not isinstance(resolved, RingPolicy) or tuple(resolved.atom_ids) != atoms:
        raise KinematicError("ring_atoms and RingPolicy.atom_ids must match")
    if resolved.bond_policy == "bounded":
        changes = {}
        if bond_targets_A is not None:
            changes["bond_targets_A"] = tuple(bond_targets_A)
        if bond_weight is not None:
            changes["bond_weight"] = bond_weight
        if changes:
            resolved = replace(resolved, **changes)
    elif bond_weight is not None:
        raise KinematicError("bond_weight applies only to bounded bond policy")
    return resolved


def _tolerance(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise KinematicError(f"{name} must be finite and positive")
    return value


def _cp_target(
    count: int,
    amplitudes: Sequence[float] | None,
    phases: Sequence[float] | None,
    vector: Sequence[float] | None,
) -> np.ndarray:
    if vector is not None and (amplitudes is not None or phases is not None):
        raise KinematicError("choose target_cp or amplitudes/phases, not both")
    if vector is None:
        if amplitudes is None or phases is None:
            raise KinematicError(
                "supply target_cp or both target_amplitudes and target_phases"
            )
        try:
            value = polar_to_cp(
                count,
                np.asarray(amplitudes, dtype=float),
                np.asarray(phases, dtype=float),
            )
        except (TypeError, ValueError) as exc:
            raise KinematicError(f"invalid CP amplitude/phase target: {exc}") from exc
    else:
        value = np.asarray(vector, dtype=float)
    if value.shape != (count - 3,) or not np.isfinite(value).all():
        raise KinematicError(f"target_cp must be finite with shape {(count - 3,)}")
    return np.array(value, dtype=float, copy=True)


def _bond_observables(ring: RingModel) -> tuple[AtomDistance, ...]:
    return tuple(
        AtomDistance(atom_id, ring.atom_ids[(index + 1) % len(ring.atom_ids)])
        for index, atom_id in enumerate(ring.atom_ids)
    )


def _bond_targets(
    ring: RingModel, values: Sequence[float] | None, *, required: bool
) -> np.ndarray | None:
    if ring.policy.bond_policy == "fixed":
        if values is not None:
            raise KinematicError("bond_targets_A is not used with fixed bond policy")
        return None
    if values is None:
        if required:
            raise KinematicError("scheduled bond policy requires bond_targets_A")
        values = ring.policy.bond_targets_A
        result = np.array(
            ring.bond_lengths_A if values is None else values, dtype=float, copy=True
        )
    else:
        result = np.asarray(values, dtype=float)
    if result.shape != ring.bond_lengths_A.shape or not np.isfinite(result).all():
        raise KinematicError(
            "bond_targets_A must contain one finite value per ring bond"
        )
    bounds = np.asarray(ring.policy.bond_bounds_A, dtype=float)
    tolerance = ring.policy.bond_tolerance_A
    if np.any(result < bounds[:, 0] - tolerance) or np.any(
        result > bounds[:, 1] + tolerance
    ):
        raise KinematicError("bond_targets_A must lie inside the declared bond bounds")
    return np.array(result, dtype=float, copy=True)


def _scheduled_task(
    ring: RingModel, target_cp: np.ndarray, target_bonds: np.ndarray, tolerance: float
) -> tuple[CompositeObservable, np.ndarray, np.ndarray]:
    observable = CompositeObservable((ring.observable, *_bond_observables(ring)))
    target = np.concatenate((target_cp, target_bonds))
    tolerances = np.concatenate(
        (
            np.full(len(target_cp), tolerance),
            np.full(len(target_bonds), ring.policy.bond_tolerance_A),
        )
    )
    return observable, target, tolerances


def _require_cp_plane(ring: RingModel) -> None:
    """Report an undefined Cremer–Pople plane when the caller asked for CP."""
    from ..utils.puckering import DegeneratePuckeringGeometryError, reference_plane

    state = ring.model.reference_state()
    positions = np.asarray(ring.model.forward(state), dtype=float)
    indices = [ring.model.global_index(atom_id) for atom_id in ring.atom_ids]
    try:
        reference_plane(positions[indices])
    except DegeneratePuckeringGeometryError as exc:
        raise KinematicError(
            f"Cremer-Pople was requested but the reference plane is undefined: {exc}"
        ) from exc


def _problem(
    ring: RingModel,
    target: np.ndarray,
    *,
    observable: Any = None,
    task_tolerance: Any = None,
    constraints: Sequence[Any],
    active_dofs: Sequence[int] | None,
    tolerance: float,
    max_iterations: int,
    max_wall_seconds: float | None,
    contact_screen: Any = None,
) -> IKProblem:
    return IKProblem(
        ring.model,
        ring.model.reference_state(),
        tasks=(
            ObservableTarget(
                ring.observable if observable is None else observable,
                target,
                tolerance=tolerance if task_tolerance is None else task_tolerance,
                mode="hard",
                name="ring_cp",
            ),
        ),
        constraints=tuple(constraints),
        objectives=(),
        active_dofs=ring.active_dofs() if active_dofs is None else tuple(active_dofs),
        max_iterations=max_iterations,
        max_wall_seconds=max_wall_seconds,
        contact_policy=_contact_policy(contact_screen),
    )


def _solve_observable_targets(
    ring: RingModel,
    targets: Sequence[Any],
    *,
    constraints: Sequence[Any],
    active_dofs: Sequence[int] | None,
    tolerance: float,
    max_iterations: int,
    max_wall_seconds: float | None,
    contact_screen: Any,
    return_result: bool,
) -> Any:
    """Solve generic hard and soft targets without requiring a CP coordinate."""
    from ..analysis.path_diagnostics import validate_kinematic_path

    hard = tuple(target for target in targets if target.mode == "hard")
    soft = tuple(target for target in targets if target.mode == "soft")
    if len(hard) + len(soft) != len(targets) or not targets:
        raise KinematicError(
            "ring targets must be hard or soft ObservableTarget values"
        )
    problem = IKProblem(
        ring.model,
        ring.model.reference_state(),
        tasks=hard,
        objectives=soft,
        constraints=tuple(constraints),
        active_dofs=ring.active_dofs() if active_dofs is None else tuple(active_dofs),
        max_iterations=max_iterations,
        max_wall_seconds=max_wall_seconds,
        contact_policy=_contact_policy(contact_screen),
    )
    solved = solve_kinematic_ik(problem)
    verification = validation = structure = None
    try:
        verification = _verify(
            ring,
            solved.state,
            np.zeros(max(len(ring.atom_ids) - 3, 0)),
            constraints=constraints,
            cp_tolerance=tolerance,
            cp_requested=False,
        )
    except (KinematicError, np.linalg.LinAlgError):
        if solved.accepted:
            raise
    if solved.accepted:
        check_path = path_from_states(
            ring.model,
            (solved.state, solved.state),
            constraints=tuple(constraints),
            source="ring_target_verification",
            provenance={
                "endpoint_scope": "observable_targets",
                "ring_cp_requested": False,
                "certificate": "sampled",
                "continuous_certificate": False,
            },
            contact_policy=_contact_policy(contact_screen),
        )
        validation = validate_kinematic_path(check_path, contact_screen=contact_screen)
        if verification is not None and verification.passed and validation.accepted:
            structure = _frames(check_path, (verification, verification))[0]
    if not solved.accepted:
        message = solved.message
    elif verification is None or not verification.passed:
        message = "independent ring, stereochemistry or bound verification failed"
    elif validation is None or not validation.accepted:
        message = "independent geometry/path validation failed"
    else:
        message = solved.message
    result = RingConformationResult(
        ring, solved, verification, validation, structure, message
    )
    if return_result:
        return result
    if not result.accepted:
        raise RingConformationSolveError(
            f"ring conformation not accepted: {result.message}", result
        )
    return result.structure


def _verify(
    ring: RingModel,
    state: Any,
    target_cp: np.ndarray,
    *,
    constraints: Sequence[Any],
    cp_tolerance: float,
    target_bonds: np.ndarray | None = None,
    target_positions: np.ndarray | None = None,
    endpoint_tolerance: float = KINEMATICS_FIT_POSITION_TOL_A,
    cp_requested: bool = True,
) -> RingVerification:
    model = ring.model
    positions = np.asarray(model.forward(state), dtype=float)
    indices = [model.global_index(atom_id) for atom_id in ring.atom_ids]
    points = positions[indices]
    lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    if ring.policy.bond_policy == "fixed":
        target_lengths = ring.bond_lengths_A
        bond_error = float(np.max(np.abs(lengths - target_lengths)))
    elif ring.policy.bond_policy == "scheduled":
        if target_bonds is None:
            raise KinematicError("scheduled bond verification requires target lengths")
        target_lengths = target_bonds
        bond_error = float(np.max(np.abs(lengths - target_lengths)))
    else:
        target_lengths = (
            ring.bond_lengths_A
            if ring.policy.bond_targets_A is None
            else np.asarray(ring.policy.bond_targets_A, dtype=float)
        )
        bond_bounds = np.asarray(ring.policy.bond_bounds_A, dtype=float)
        bond_error = float(
            np.max(
                np.maximum(
                    np.maximum(
                        bond_bounds[:, 0] - lengths, lengths - bond_bounds[:, 1]
                    ),
                    0.0,
                )
            )
        )
    bond_deviations = lengths - target_lengths
    bond_rms = float(np.sqrt(np.mean(np.square(bond_deviations))))
    closure_residual = float(bond_deviations[-1])
    snapshot = GeometrySnapshot.from_state(model, state)
    if cp_requested:
        cp_error = float(
            np.max(
                np.abs(
                    ring.observable.residual(ring.observable.value(snapshot), target_cp)
                )
            )
        )
    else:
        cp_error = 0.0
    reports = constraint_residuals(
        model, state, merge_model_constraints(model, constraints)
    )
    bounds = tuple(state_bound_violations(model, state))
    stereo = {}
    for invariant in model.invariants:
        observable = getattr(invariant, "observable", None)
        is_center = invariant.name.startswith("stereo_") and isinstance(
            observable, _NormalizedStereoVolume
        )
        is_bond = invariant.name.startswith("bond_stereo_") and isinstance(
            observable, CosineObservable
        )
        if not (is_center or is_bond):
            continue
        stereo[invariant.name] = {
            "value": np.asarray(observable.value(snapshot), dtype=float).tolist(),
            "units": list(invariant.units),
            "target": np.asarray(invariant.target, dtype=float).tolist(),
            "signs": np.asarray(invariant.signs, dtype=float).tolist(),
        }
    endpoint_error = None
    if target_positions is not None:
        displacement = _position_displacements(
            model, state, positions, target_positions
        )
        endpoint_error = float(np.max(np.linalg.norm(displacement, axis=1)))
    passed = (
        np.isfinite(positions).all()
        and bond_error <= ring.policy.bond_tolerance_A
        and cp_error <= cp_tolerance
        and not bounds
        and all(not report.violated() for report in reports)
        and (endpoint_error is None or endpoint_error <= endpoint_tolerance)
    )
    return RingVerification(
        bool(passed),
        bond_error,
        cp_error,
        endpoint_error,
        tuple(reports),
        stereo,
        bounds,
        ring.policy.bond_policy,
        bond_length_rms_deviation_A=bond_rms,
        closure_residual_A=closure_residual,
    )


def _target_structure(
    ring: RingModel,
    target: Any,
    mapping: Mapping[str, str] | None,
    tolerance: float,
) -> tuple[
    np.ndarray,
    Mapping[str, str],
    np.ndarray | None,
    tuple[bool, bool, bool],
    np.ndarray,
]:
    model = ring.model
    try:
        data = _target_data(target)
        if data.explicit_pairs:
            raise KinematicError("a complete structure target is required")
        resolved = resolve_atom_mapping(model, target, mapping)
    except KinematicError as exc:
        raise RingEndpointMismatchError(
            f"endpoint identity or topology mismatch: {exc}"
        ) from exc
    if data.pbc is None or tuple(data.pbc) != tuple(model.pbc):
        raise RingEndpointMismatchError("endpoint PBC does not match the reference")
    lattice = current_lattice(model, model.reference_state())
    if (lattice is None) != (data.lattice is None):
        raise RingEndpointMismatchError(
            "endpoint lattice presence differs from the reference"
        )
    if (
        lattice is not None
        and _relative_lattice_residual(lattice, data.lattice, model.view.lattice)
        > CELL_STRAIN_REL_TOL
    ):
        raise RingEndpointMismatchError(
            "endpoint lattice differs from the fixed reference cell"
        )
    positions_by_id = dict(zip(data.ids, data.positions))
    ordered = np.asarray(
        [positions_by_id[resolved[atom_id]] for atom_id in model.atom_ids], dtype=float
    )
    if not np.isfinite(ordered).all():
        raise RingEndpointMismatchError("endpoint positions must be finite")
    try:
        ordered = lift_target_geometry(
            model, ordered, data.lattice, data.pbc, tolerance
        )
    except KinematicError as exc:
        raise RingEndpointMismatchError(f"endpoint periodic geometry: {exc}") from exc
    points = ordered[[model.global_index(atom_id) for atom_id in ring.atom_ids]]
    lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    if ring.policy.bond_policy == "fixed":
        if np.max(np.abs(lengths - ring.bond_lengths_A)) > ring.policy.bond_tolerance_A:
            raise RingEndpointMismatchError(
                "fixed ring-bond lengths differ between the endpoints"
            )
    else:
        bond_bounds = np.asarray(ring.policy.bond_bounds_A, dtype=float)
        tolerance = ring.policy.bond_tolerance_A
        if np.any(lengths < bond_bounds[:, 0] - tolerance) or np.any(
            lengths > bond_bounds[:, 1] + tolerance
        ):
            raise RingEndpointMismatchError(
                "endpoint ring bonds exceed their declared bounds"
            )
    target_lattice = None if data.lattice is None else np.array(data.lattice, copy=True)
    return ordered, dict(resolved), target_lattice, tuple(data.pbc), lengths


def _fit_complete_positions(
    ring: RingModel,
    problem: IKProblem,
    initial: Any,
    positions: np.ndarray,
    target: np.ndarray,
    endpoint_tolerance: float,
    active_dofs: Sequence[int] | None,
) -> IKResult:
    """Use the same generic IK to enforce all mapped endpoint positions."""
    scheduled_task = replace(problem.tasks[0], target=target)
    position_tasks = tuple(
        ObservableTarget(
            AtomPosition(atom_id),
            positions[index],
            tolerance=endpoint_tolerance,
            mode="hard",
            name=f"endpoint_{atom_id}",
        )
        for index, atom_id in enumerate(ring.model.atom_ids)
    )
    endpoint_problem = replace(
        problem,
        initial_state=initial,
        tasks=(scheduled_task, *position_tasks),
        objectives=(),
        active_dofs=(
            ring.active_dofs(include_root=True, include_joints=True)
            if active_dofs is None
            else tuple(active_dofs)
        ),
    )
    return solve_kinematic_ik(endpoint_problem)


def _frames(
    path: Any, verifications: Sequence[RingVerification] = ()
) -> tuple[Any, ...]:
    from ..constants.config import KEY_ATOM_ID
    from ..structures.crystal import MolecularCrystal

    provenance = getattr(path, "provenance", {}) or {}
    model_provenance = getattr(path.model, "provenance", {}) or {}
    scope = str(provenance.get("endpoint_scope", "observable_targets"))

    def annotate(metadata: dict[str, Any], index: int) -> None:
        metadata["kinematic_endpoint_scope"] = scope
        metadata["kinematic_certificate"] = "sampled"
        for field in (
            "stereochemistry_verified",
            "reference_atom_cip_checks",
            "reference_bond_cip_checks",
        ):
            if field in model_provenance:
                metadata[f"kinematic_{field}"] = deepcopy(model_provenance[field])
        if verifications:
            verification = verifications[index]
            for field in ("bond_length_rms_deviation_A", "closure_residual_A"):
                value = getattr(verification, field)
                if value is not None:
                    metadata[f"kinematic_ring_{field}"] = float(value)
        if verifications and verifications[index].stereo_measurements:
            metadata["kinematic_stereo_signs_verified"] = True
            metadata["kinematic_stereo_measurements"] = dict(
                verifications[index].stereo_measurements
            )
        policy = provenance.get("ring_bond_policy")
        if policy is not None:
            metadata["kinematic_ring_bond_policy"] = str(policy)
        weight = provenance.get("ring_bond_weight")
        if weight is not None:
            metadata["kinematic_ring_bond_weight"] = float(weight)
        cp_target = provenance.get("ring_cp_target")
        if getattr(path, "schedule", None) is not None and provenance.get("ring_size"):
            count = int(provenance["ring_size"]) - 3
            cp_target = path.schedule.value(float(path.lambdas[index]))[:count]
        if cp_target is not None:
            metadata["kinematic_ring_cp_target_A"] = np.asarray(
                cp_target, dtype=float
            ).tolist()
        bounds = provenance.get("ring_bond_bounds_A")
        if bounds is not None:
            metadata["kinematic_ring_bond_bounds_A"] = np.asarray(
                bounds, dtype=float
            ).tolist()
        targets = provenance.get("ring_bond_targets_A")
        if policy == "scheduled" and getattr(path, "schedule", None) is not None:
            count = int(provenance["ring_size"])
            targets = path.schedule.value(float(path.lambdas[index]))[-count:]
        if targets is not None:
            metadata["kinematic_ring_bond_targets_A"] = np.asarray(
                targets, dtype=float
            ).tolist()

    if isinstance(path.model.structure, MolecularCrystal):
        frames = crystal_frames_from_path(path)
        for index, frame in enumerate(frames):
            annotate(frame.metadata, index)
        return tuple(frames)
    images = path_to_ase_images(path)
    for index, image in enumerate(images):
        if KEY_ATOM_ID not in image.arrays:
            image.set_array(KEY_ATOM_ID, np.asarray(path.model.atom_ids, dtype=str))
        annotate(image.info, index)
    return tuple(images)


def _contact_policy(contact_screen: Any) -> Any:
    """Resolve a caller contact screen to a ``ContactPolicy``, or ``None``.

    Newly created ring paths bind this policy so export, resampling and later
    validation keep the same rules. ``None`` leaves the path unbound, and
    independent validation then applies the default screen.
    """
    if contact_screen is None:
        return None
    from ..kinematics.contact_policy import ContactPolicy

    if isinstance(contact_screen, ContactPolicy):
        return contact_screen
    from ..analysis.path_diagnostics import _resolve_contact_screen

    threshold, exclusion, _source = _resolve_contact_screen(contact_screen)
    return ContactPolicy(
        default_min_separation_A=threshold,
        graph_distance_exclusion=exclusion,
    )


def set_ring_conformation(
    molecule: Any,
    ring_atoms: Sequence[str | int],
    target_amplitudes: Sequence[float] | None = None,
    target_phases: Sequence[float] | None = None,
    *,
    target_cp: Sequence[float] | None = None,
    policy: RingPolicy | None = None,
    bond_targets_A: Sequence[float] | None = None,
    bond_weight: float | None = None,
    constraints: Sequence[Any] = (),
    active_dofs: Sequence[int] | None = None,
    tolerance: float = KINEMATICS_FIT_POSITION_TOL_A,
    max_iterations: int = 200,
    max_wall_seconds: float | None = None,
    contact_screen: Any = None,
    targets: Sequence[Any] | None = None,
    return_result: bool = False,
) -> Any:
    """Return a new structure matching a ring target and declared bond policy.

    Pass either ``target_cp`` (Cartesian CP vector), legacy amplitudes and
    phases, or generic ``targets`` (hard or soft ``ObservableTarget`` values
    such as atom positions, dihedrals, and transannular distances). Cremer–Pople
    is optional. A CP-plane degeneracy is reported only when CP is requested.
    Scheduled bonds require one explicit target per ring bond; bounded
    bonds retain the declared intervals and use weighted soft stretch targets.
    For bounded bonds, ``bond_targets_A`` and ``bond_weight`` override the
    corresponding policy defaults when supplied.
    ``return_result=True`` returns diagnostics even on numerical failure;
    when the failed state's geometry remains evaluable, its independent ring
    verification is included without marking the solve accepted. Otherwise,
    a failed solve or verification raises ``RingConformationSolveError``.
    """
    from ..analysis.path_diagnostics import validate_kinematic_path

    tolerance = _tolerance(tolerance, "tolerance")
    ring = build_ring_model(
        molecule,
        _policy(
            ring_atoms, policy, bond_targets_A=bond_targets_A, bond_weight=bond_weight
        ),
    )
    cp_requested = any(
        value is not None for value in (target_cp, target_amplitudes, target_phases)
    )
    if targets and not cp_requested:
        return _solve_observable_targets(
            ring,
            tuple(targets),
            constraints=constraints,
            active_dofs=active_dofs,
            tolerance=tolerance,
            max_iterations=max_iterations,
            max_wall_seconds=max_wall_seconds,
            contact_screen=contact_screen,
            return_result=return_result,
        )
    if cp_requested:
        _require_cp_plane(ring)
    target = _cp_target(len(ring.atom_ids), target_amplitudes, target_phases, target_cp)
    bonds = _bond_targets(
        ring, bond_targets_A, required=ring.policy.bond_policy == "scheduled"
    )
    observable = ring.observable
    task_target = target
    task_tolerance: Any = tolerance
    if ring.policy.bond_policy == "scheduled":
        observable, task_target, task_tolerance = _scheduled_task(
            ring, target, bonds, tolerance
        )
    problem = _problem(
        ring,
        task_target,
        observable=observable,
        task_tolerance=task_tolerance,
        constraints=constraints,
        active_dofs=active_dofs,
        tolerance=tolerance,
        max_iterations=max_iterations,
        max_wall_seconds=max_wall_seconds,
        contact_screen=contact_screen,
    )
    solved = solve_kinematic_ik(problem)
    verification = validation = structure = None
    try:
        verification = _verify(
            ring,
            solved.state,
            target,
            constraints=constraints,
            cp_tolerance=tolerance,
            target_bonds=bonds if ring.policy.bond_policy == "scheduled" else None,
        )
    except (KinematicError, np.linalg.LinAlgError):
        # A failed solve may leave a geometry whose observables are undefined.
        # Preserve that solver failure; unexpected exceptions still propagate.
        if solved.accepted:
            raise
    if solved.accepted:
        provenance = {
            "endpoint_scope": "observable_targets",
            "ring_bond_policy": ring.policy.bond_policy,
            "ring_bond_bounds_A": ring.policy.bond_bounds_A,
            "ring_bond_targets_A": ring.bond_lengths_A if bonds is None else bonds,
            "ring_bond_weight": ring.policy.bond_weight
            if ring.policy.bond_policy == "bounded"
            else None,
            "ring_cp_target": target,
            "ring_size": len(ring.atom_ids),
        }
        if ring.policy.bond_policy == "scheduled":
            constant_schedule = CompositeSchedule(
                observable,
                (
                    ObservableSchedule(ring.observable, target, target),
                    *(
                        ObservableSchedule(distance, [length], [length])
                        for distance, length in zip(observable.observables[1:], bonds)
                    ),
                ),
            )
            check_path = ContinuationPath(
                model=ring.model,
                states=(solved.state, solved.state),
                lambdas=np.array([0.0, 1.0]),
                problem=replace(problem, initial_state=solved.state),
                schedule=constant_schedule,
                task_index=0,
                reports=(solved, solved),
                constraints=merge_model_constraints(ring.model, constraints),
                source="ring_target_verification",
                provenance=provenance,
                contact_policy=_contact_policy(contact_screen),
            )
        else:
            check_path = path_from_states(
                ring.model,
                (solved.state, solved.state),
                constraints=tuple(constraints),
                source="ring_target_verification",
                provenance=provenance,
                contact_policy=_contact_policy(contact_screen),
            )
        validation = validate_kinematic_path(check_path, contact_screen=contact_screen)
        if verification.passed and validation.accepted:
            structure = _frames(check_path, (verification, verification))[0]
    if not solved.accepted:
        message = solved.message
    elif verification is None or not verification.passed:
        message = "independent ring, CP, stereochemistry or bound verification failed"
    elif validation is None or not validation.accepted:
        message = "independent geometry/path validation failed"
    else:
        message = solved.message
    result = RingConformationResult(
        ring, solved, verification, validation, structure, message
    )
    if return_result:
        return result
    if not result.accepted:
        raise RingConformationSolveError(
            f"ring conformation not accepted: {result.message}", result
        )
    return result.structure


def interpolate_ring_conformation(
    molecule_a: Any,
    molecule_b: Any | None,
    ring_atoms: Sequence[str | int],
    n_images: int = 21,
    *,
    target_cp: Sequence[float] | None = None,
    target_amplitudes: Sequence[float] | None = None,
    target_phases: Sequence[float] | None = None,
    method: str = "linear",
    waypoints: Sequence[np.ndarray] = (),
    mapping: Mapping[str, str] | None = None,
    policy: RingPolicy | None = None,
    bond_targets_A: Sequence[float] | None = None,
    bond_waypoints_A: Sequence[Sequence[float]] = (),
    bond_weight: float | None = None,
    constraints: Sequence[Any] = (),
    active_dofs: Sequence[int] | None = None,
    tolerance: float = KINEMATICS_FIT_POSITION_TOL_A,
    endpoint_tolerance: float = KINEMATICS_FIT_POSITION_TOL_A,
    max_iterations: int = 200,
    max_wall_seconds: float | None = None,
    contact_screen: Any = None,
    return_result: bool = False,
) -> Any:
    """Plan and validate a sampled CP continuation with optional full endpoint.

    Supplying ``molecule_b`` requires its full mapped structure, lattice and
    PBC to be reproducible. Fixed bonds must match the reference; scheduled
    bonds follow linearly interpolated targets and optional bond waypoints;
    bounded bonds remain within declared intervals and have a soft stretch
    objective; their explicit targets and weight override policy defaults.
    Without an endpoint
    structure, scheduled bonds require explicit ``bond_targets_A``. The
    resulting certificate covers sampled frames only. ``max_iterations`` and
    ``max_wall_seconds`` apply to each correction solve, not the total path.
    """
    from ..analysis.path_diagnostics import validate_kinematic_path

    tolerance = _tolerance(tolerance, "tolerance")
    endpoint_tolerance = _tolerance(endpoint_tolerance, "endpoint_tolerance")
    ring = build_ring_model(
        molecule_a,
        _policy(
            ring_atoms, policy, bond_targets_A=bond_targets_A, bond_weight=bond_weight
        ),
    )
    reference = ring.model.reference_state()
    start_cp = ring.observable.value(GeometrySnapshot.from_state(ring.model, reference))
    endpoint = None
    endpoint_bonds = None
    if molecule_b is not None:
        endpoint, pairing, target_lattice, target_pbc, endpoint_bonds = (
            _target_structure(ring, molecule_b, mapping, endpoint_tolerance)
        )
        reference_lattice = current_lattice(ring.model, reference)
        model = replace(
            ring.model,
            pair_targets={
                "initial": np.array(ring.model.view.positions, dtype=float, copy=True),
                "final": endpoint.copy(),
            },
            pair_mapping=pairing,
            pair_lattices={
                "initial": None
                if reference_lattice is None
                else np.array(reference_lattice, copy=True),
                "final": target_lattice,
            },
            pair_pbc={"initial": tuple(ring.model.pbc), "final": target_pbc},
        )
        ring = replace(ring, model=model)
        geometry = GeometrySnapshot(
            ring.model.atom_ids, endpoint, ring.model.lattice, ring.model.pbc
        )
        stop_cp = ring.observable.value(geometry)
        if (
            target_cp is not None
            or target_amplitudes is not None
            or target_phases is not None
        ):
            requested = _cp_target(
                len(ring.atom_ids), target_amplitudes, target_phases, target_cp
            )
            if np.max(np.abs(ring.observable.residual(stop_cp, requested))) > tolerance:
                raise RingEndpointMismatchError(
                    "the declared CP target does not match the complete endpoint"
                )
    else:
        stop_cp = _cp_target(
            len(ring.atom_ids), target_amplitudes, target_phases, target_cp
        )
    if ring.policy.bond_policy == "scheduled" and endpoint_bonds is not None:
        bonds = _bond_targets(
            ring,
            endpoint_bonds if bond_targets_A is None else bond_targets_A,
            required=True,
        )
        if np.max(np.abs(bonds - endpoint_bonds)) > ring.policy.bond_tolerance_A:
            raise RingEndpointMismatchError(
                "scheduled bond targets disagree with the complete endpoint"
            )
    else:
        bonds = _bond_targets(
            ring, bond_targets_A, required=ring.policy.bond_policy == "scheduled"
        )
    if len(bond_waypoints_A) and ring.policy.bond_policy != "scheduled":
        raise KinematicError("bond_waypoints_A requires scheduled bond policy")
    bond_waypoints = tuple(
        _bond_targets(ring, values, required=True) for values in bond_waypoints_A
    )
    cp_schedule = ObservableSchedule(
        ring.observable, start_cp, stop_cp, method=method, waypoints=waypoints
    )
    observable = ring.observable
    task_target = stop_cp
    task_tolerance: Any = tolerance
    schedule: Any = cp_schedule
    if ring.policy.bond_policy == "scheduled":
        observable, task_target, task_tolerance = _scheduled_task(
            ring, stop_cp, bonds, tolerance
        )
        schedule = CompositeSchedule(
            observable,
            (
                cp_schedule,
                *(
                    ObservableSchedule(
                        distance,
                        [initial],
                        [final],
                        waypoints=tuple(
                            np.array([waypoint[index]]) for waypoint in bond_waypoints
                        ),
                    )
                    for index, (distance, initial, final) in enumerate(
                        zip(observable.observables[1:], ring.bond_lengths_A, bonds)
                    )
                ),
            ),
        )
    problem = _problem(
        ring,
        task_target,
        observable=observable,
        task_tolerance=task_tolerance,
        constraints=constraints,
        active_dofs=active_dofs,
        tolerance=tolerance,
        max_iterations=max_iterations,
        max_wall_seconds=max_wall_seconds,
        contact_screen=contact_screen,
    )
    continuation = plan_kinematic_continuation(
        problem,
        schedule,
        n_images=n_images,
        contact_policy=_contact_policy(contact_screen),
    )
    path = continuation.path
    initial_fit = None
    endpoint_fit = None
    if path is None:
        result = RingInterpolationResult(
            ring,
            continuation,
            None,
            endpoint_scope="complete_structure"
            if endpoint is not None
            else "observable_targets",
            message=continuation.message,
        )
    else:
        start_check = _verify(
            ring,
            path.states[0],
            start_cp,
            constraints=constraints,
            cp_tolerance=tolerance,
            target_bonds=(
                ring.bond_lengths_A if ring.policy.bond_policy == "scheduled" else None
            ),
            target_positions=ring.model.view.positions,
            endpoint_tolerance=endpoint_tolerance,
        )
        if not start_check.passed:
            initial_fit = _fit_complete_positions(
                ring,
                problem,
                ring.model.reference_state(),
                ring.model.view.positions,
                schedule.value(0.0),
                endpoint_tolerance,
                active_dofs,
            )
            if initial_fit.accepted:
                states = (initial_fit.state,) + path.states[1:]
                reports = (initial_fit,) + path.reports[1:]
                path = replace(path, states=states, reports=reports)
                continuation = replace(continuation, path=path, reports=reports)
        if endpoint is not None:
            end_check = _verify(
                ring,
                path.states[-1],
                stop_cp,
                constraints=constraints,
                cp_tolerance=tolerance,
                target_bonds=bonds if ring.policy.bond_policy == "scheduled" else None,
                target_positions=endpoint,
                endpoint_tolerance=endpoint_tolerance,
            )
            if not end_check.passed:
                end_result = _fit_complete_positions(
                    ring,
                    problem,
                    path.states[-1],
                    endpoint,
                    schedule.value(1.0),
                    endpoint_tolerance,
                    active_dofs,
                )
                endpoint_fit = end_result
                if end_result.accepted:
                    states = path.states[:-1] + (end_result.state,)
                    reports = path.reports[:-1] + (end_result,)
                    path = replace(path, states=states, reports=reports)
                    continuation = replace(continuation, path=path, reports=reports)
        verifications = tuple(
            _verify(
                ring,
                state,
                cp_schedule.value(float(progress)),
                constraints=constraints,
                cp_tolerance=tolerance,
                target_bonds=(
                    schedule.value(float(progress))[-len(ring.atom_ids) :]
                    if ring.policy.bond_policy == "scheduled"
                    else None
                ),
                target_positions=(
                    ring.model.view.positions
                    if index == 0
                    else endpoint
                    if index == len(path.states) - 1
                    else None
                ),
                endpoint_tolerance=endpoint_tolerance,
            )
            for index, (state, progress) in enumerate(zip(path.states, path.lambdas))
        )
        scope = "complete_structure" if endpoint is not None else "observable_targets"
        path = replace(
            path,
            provenance={
                **path.provenance,
                "endpoint_scope": scope,
                "ring_bond_policy": ring.policy.bond_policy,
                "ring_bond_bounds_A": ring.policy.bond_bounds_A,
                "ring_bond_targets_A": ring.bond_lengths_A if bonds is None else bonds,
                "ring_bond_weight": ring.policy.bond_weight
                if ring.policy.bond_policy == "bounded"
                else None,
                "ring_cp_target": stop_cp,
                "ring_size": len(ring.atom_ids),
            },
        )
        continuation = replace(continuation, path=path)
        validation = validate_kinematic_path(
            path,
            tolerances=replace(
                ring.model.tolerances, fit_position_A=endpoint_tolerance
            ),
            contact_screen=contact_screen,
        )
        accepted = all(item.passed for item in verifications) and validation.accepted
        frames = _frames(path, verifications) if accepted else ()
        result = RingInterpolationResult(
            ring=ring,
            continuation=continuation,
            path=path,
            verifications=verifications,
            validation=validation,
            frames=frames,
            endpoint_scope=scope,
            message="all samples independently verified"
            if accepted
            else "continuation endpoint or sampled geometry failed independent verification",
            initial_fit=initial_fit,
            endpoint_fit=endpoint_fit,
        )
    if return_result:
        return result
    if not result.accepted:
        raise RingConformationSolveError(
            f"ring interpolation not accepted: {result.message}", result
        )
    return list(result.frames)


__all__ = [
    "RingConformationResult",
    "RingConformationSolveError",
    "RingEndpointMismatchError",
    "RingInterpolationResult",
    "RingVerification",
    "interpolate_ring_conformation",
    "set_ring_conformation",
]
