"""Independent diagnostics for kinematic paths and trajectories.

Everything here is a *report*: validators never modify the path they inspect,
never trust the producer's own checks, and never claim more than they verified.
A sampled mesh can certify clearance only at its samples - the report says
``sampled`` and names the resolution; it never claims continuous clearance.

Reported check families (see ``docs/kinematics.md``, sections 6-8):

* endpoint reconstruction and declared policy (strict / flexible / approximate);
* forward-kinematics consistency and single-valuedness of a state;
* atom identity, order, element and cell/pbc preservation;
* proper rotations (``det R = +1``) and finite frames;
* image/embedding continuity, alternative embeddings and wrapping;
* hard constraints, closure residuals and protected geometry;
* authoritative periodic distance/contact screening on a conservative
  neighbour superset, with coincidence reported instead of spiked;
* sampled spacing and ROM/progress monotonicity diagnostics.

The report distinguishes optimizer convergence, geometric validity, incomplete
search, model inadequacy and unsupported input. Failure to find a path is never
reported as a proof that no path exists.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

import numpy as np

from ..constants.config import KINEMATICS_CONTACT_MIN_SEPARATION_A
from ..kinematics.constraints import constraint_residuals
from ..kinematics.coordinates import KinematicState
from ..kinematics.errors import KinematicError
from ..kinematics.forward import body_transforms
from ..kinematics.model import EndpointPolicy
from ..kinematics.tolerances import DEFAULT_TOLERANCES, KinematicTolerances
from ..utils.geometry import minimum_image_vector
from ..utils.lattice_mic import minimum_image_cartesian, periodic_mask

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..kinematics.model import KinematicModel

#: Check severities. Only ``hard`` checks can reject a path.
CHECK_KIND_HARD = "hard"
CHECK_KIND_DIAGNOSTIC = "diagnostic"

#: Separation at or below which two atoms are reported as coincident instead of
#: being allowed to spike a distance derivative. Angstrom.
COINCIDENCE_TOLERANCE_A = 1e-8
#: Accepted deviation of ``det(R)`` from ``+1`` for every body transform.
ROTATION_DETERMINANT_TOLERANCE = 1e-8
#: Largest tolerated change of one unwrapped fractional root coordinate between
#: adjacent samples. ``0.5`` is the half-cell ambiguity of a lattice image.
FRACTIONAL_CONTINUITY_TOLERANCE = 0.5
#: Default bond-graph radius whose pairs are excluded from the contact screen.
DEFAULT_GRAPH_DISTANCE_EXCLUSION = 3
#: Progress tolerance of the path contract ``q: [0, 1] -> Q``.
PROGRESS_TOLERANCE = 1e-12

_HARD_CHECK_NAMES = (
    "fk_finite",
    "proper_rotations",
    "cell_validity",
    "identity_preservation",
    "continuity",
    "constraint_satisfaction",
    "periodic_contact",
    "endpoints",
)
_DIAGNOSTIC_CHECK_NAMES = (
    "spacing",
    "image_report",
    "approximate_endpoints",
)
_ALL_CHECK_NAMES = _HARD_CHECK_NAMES + _DIAGNOSTIC_CHECK_NAMES
_DEFAULT_CHECK_NAMES = tuple(name for name in _ALL_CHECK_NAMES if name != "endpoints")


@dataclass(frozen=True)
class PathCheck:
    """One reported check with its worst sample and tolerance."""

    name: str
    kind: str
    passed: bool
    worst_value: float
    units: str
    tolerance: float | None
    sample_index: int | None = None
    detail: str = ""
    certified: bool = False

    def summary(self) -> str:
        """One-line report with value, unit, tolerance and sample."""
        where = "" if self.sample_index is None else f" at sample {self.sample_index}"
        tolerance = "" if self.tolerance is None else f" (tol {self.tolerance:.1e})"
        status = "ok" if self.passed else "FAILED"
        return (
            f"{self.name} [{self.kind}] {status}: {self.worst_value:.3e} "
            f"{self.units}{tolerance}{where} {self.detail}".rstrip()
        )


@dataclass(frozen=True)
class PathValidationReport:
    """Complete, honest validation report of one path."""

    accepted: bool
    checks: tuple[PathCheck, ...]
    n_frames: int
    tolerances: KinematicTolerances = DEFAULT_TOLERANCES
    certificate: str = "sampled"
    status: str = "valid"
    provenance: Mapping[str, Any] = field(default_factory=dict)

    @property
    def failures(self) -> tuple[PathCheck, ...]:
        """Hard checks that did not pass."""
        return tuple(
            check
            for check in self.checks
            if check.kind == CHECK_KIND_HARD and not check.passed
        )

    def check(self, name: str) -> PathCheck:
        """Return one named check."""
        for check in self.checks:
            if check.name == name:
                return check
        raise KeyError(f"unknown check {name!r}")

    def to_dict(self) -> dict[str, Any]:
        """Machine-readable summary for logs and CI artifacts."""
        return {
            "accepted": self.accepted,
            "status": self.status,
            "certificate": self.certificate,
            "n_frames": self.n_frames,
            "failures": [check.name for check in self.failures],
            "checks": [
                {
                    "name": check.name,
                    "kind": check.kind,
                    "passed": check.passed,
                    "worst_value": check.worst_value,
                    "units": check.units,
                    "tolerance": check.tolerance,
                    "sample_index": check.sample_index,
                    "detail": check.detail,
                }
                for check in self.checks
            ],
        }

    def summary(self) -> str:
        """Multi-line report, one line per check plus the verdict."""
        lines = [
            f"PathValidationReport(accepted={self.accepted}, "
            f"status={self.status}, certificate={self.certificate}, "
            f"frames={self.n_frames})"
        ]
        lines.extend(f"  {check.summary()}" for check in self.checks)
        return "\n".join(lines)


@dataclass(frozen=True)
class FrameDescription:
    """Chemically meaningful coordinates and residuals of one fitted frame."""

    index: int
    lam: float
    root_poses: Mapping[str, tuple[np.ndarray, np.ndarray, int]]
    joint_values: Mapping[str, float]
    mode_values: Mapping[str, np.ndarray]
    cell_strain: np.ndarray | None
    fit_residual_A: float | None
    image_shift: Mapping[str, tuple[int, int, int]]


@dataclass(frozen=True)
class TrajectoryDescription:
    """Description of a trajectory in kinematic coordinates."""

    model: "KinematicModel"
    frames: tuple[FrameDescription, ...]
    status: str
    max_fit_residual_A: float
    continuity: Mapping[str, float] = field(default_factory=dict)

    @property
    def joint_drift(self) -> Mapping[str, float]:
        """Total lifted change of every joint coordinate along the trajectory."""
        first = self.frames[0].joint_values
        last = self.frames[-1].joint_values
        return {key: float(abs(last[key] - first[key])) for key in first}

    def summary(self) -> str:
        """One-line summary of the description."""
        return (
            f"TrajectoryDescription(frames={len(self.frames)}, status={self.status}, "
            f"max_fit_residual={self.max_fit_residual_A:.3e} A)"
        )


@dataclass(frozen=True)
class PathComparison:
    """Comparison of two paths over a shared model."""

    compatible: bool
    max_deviation_A: float
    endpoint_agreement_A: float
    sample_index: int | None
    checks: tuple[PathCheck, ...] = ()
    message: str = ""


def _scalar(value: Any) -> float | None:
    """Return a finite float, or ``None`` when the value is not a scalars."""
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size != 1:
        return None
    number = float(array[0])
    return number if np.isfinite(number) else None


def _max_abs(array: np.ndarray | None) -> float | None:
    """Largest finite absolute entry, or ``None`` for a non-finite array."""
    if array is None:
        return None
    magnitudes = np.abs(np.asarray(array, dtype=float))
    finite = magnitudes[np.isfinite(magnitudes)]
    if finite.size == magnitudes.size:
        return float(finite.max()) if finite.size else 0.0
    return None


def _finite_array(array: Any) -> np.ndarray | None:
    """Return a float array, or ``None`` when it is not finite."""
    values = np.asarray(array, dtype=float).reshape(-1)
    return values if np.isfinite(values).all() else None


def _path_parts(
    path: Any,
) -> tuple["KinematicModel", tuple[KinematicState, ...], np.ndarray]:
    """Extract and validate ``model``/``states``/``lambdas`` from a path object."""
    model = getattr(path, "model", None)
    states = getattr(path, "states", None)
    lambdas = getattr(path, "lambdas", None)
    if model is None or states is None or lambdas is None:
        raise KinematicError(
            "validate_kinematic_path expects an object with model, states and "
            "lambdas (for example KinematicPath)"
        )
    layout = getattr(model, "layout", None)
    if layout is None:
        raise KinematicError("the validated model has no coordinate layout")
    state_tuple = tuple(states)
    values = np.asarray(lambdas, dtype=float)
    if values.ndim != 1:
        raise KinematicError("path lambdas must be one-dimensional")
    if values.size != len(state_tuple):
        raise KinematicError(
            f"path has {len(state_tuple)} states for {values.size} lambdas"
        )
    if values.size < 2:
        raise KinematicError("a path needs at least two samples")
    if not np.isfinite(values).all():
        raise KinematicError("path lambdas must be finite")
    if not np.all(np.diff(values) > 0.0):
        raise KinematicError("path lambdas must be strictly increasing")
    if (
        float(values[0]) < -PROGRESS_TOLERANCE
        or float(values[-1]) > 1.0 + PROGRESS_TOLERANCE
    ):
        raise KinematicError(
            f"path lambdas must lie inside [0, 1] (tolerance {PROGRESS_TOLERANCE:g})"
        )
    resolved: list[KinematicState] = []
    for index, state in enumerate(state_tuple):
        array = getattr(state, "values", None)
        if array is None:
            array = np.asarray(state, dtype=float)
        array = np.asarray(array, dtype=float)
        if array.shape != (layout.size,):
            raise KinematicError(
                f"state {index} carries {array.shape} coordinates; the model "
                f"layout expects ({layout.size},)"
            )
        resolved.append(
            state if isinstance(state, KinematicState) else KinematicState(array)
        )
    return model, tuple(resolved), values


def _resolve_checks(checks: Sequence[str] | None) -> tuple[str, ...]:
    """Validate the requested check names and return them in report order."""
    if checks is None:
        return _DEFAULT_CHECK_NAMES
    requested = [str(name) for name in checks]
    unknown = [name for name in requested if name not in _ALL_CHECK_NAMES]
    if unknown:
        raise KinematicError(
            f"unknown path check(s) {sorted(set(unknown))}; available checks: "
            f"{list(_ALL_CHECK_NAMES)}"
        )
    return tuple(name for name in _ALL_CHECK_NAMES if name in set(requested))


def _resolve_contact_screen(
    contact_screen: Any,
) -> tuple[float, int, str]:
    """Resolve the screen threshold, graph exclusion and their provenance."""
    threshold = float(KINEMATICS_CONTACT_MIN_SEPARATION_A)
    exclusion = int(DEFAULT_GRAPH_DISTANCE_EXCLUSION)
    source = "Kinematics contact constant"
    if contact_screen is None:
        return threshold, exclusion, source
    if isinstance(contact_screen, Mapping):
        raw: dict[str, Any] = dict(contact_screen)
    else:
        raw = {
            key: getattr(contact_screen, key)
            for key in ("min_separation_A", "graph_distance_exclusion")
            if hasattr(contact_screen, key)
        }
        if not raw:
            raise KinematicError(
                "contact_screen must be a mapping with 'min_separation_A' "
                "and/or 'graph_distance_exclusion'"
            )
    unknown = sorted(set(raw) - {"min_separation_A", "graph_distance_exclusion"})
    if unknown:
        raise KinematicError(
            f"unknown contact_screen key(s) {unknown}; allowed keys are "
            "['graph_distance_exclusion', 'min_separation_A']"
        )
    if "min_separation_A" in raw:
        value = _scalar(raw["min_separation_A"])
        if value is None or value < 0.0:
            raise KinematicError(
                "contact_screen['min_separation_A'] must be a finite "
                "non-negative number in Angstrom"
            )
        threshold = value
        source = "contact_screen['min_separation_A']"
    if "graph_distance_exclusion" in raw:
        value = _scalar(raw["graph_distance_exclusion"])
        if value is None or value < 0.0 or float(value) != int(value):
            raise KinematicError(
                "contact_screen['graph_distance_exclusion'] must be a "
                "non-negative integer number of bonds"
            )
        exclusion = int(value)
    return threshold, exclusion, source


def _excluded_pairs(model: "KinematicModel", exclusion: int) -> set[tuple[int, int]]:
    """Pairs connected by at most ``exclusion`` chemical bonds.

    Bonded pairs and their close neighbours are chemistry, not a contact: the
    screen excludes them by bond-graph distance inside a component.
    """
    excluded: set[tuple[int, int]] = set()
    if exclusion < 1:
        return excluded
    for component in model.view.components:
        graph = model.view.component_graph(component.index)
        globals_of = component.global_indices
        for node in graph.nodes():
            distances = _graph_distances(graph, node, exclusion)
            for other, distance in distances.items():
                if distance < 1 or distance > exclusion:
                    continue
                left = int(globals_of[int(node)])
                right = int(globals_of[int(other)])
                if left != right:
                    excluded.add((min(left, right), max(left, right)))
    return excluded


def _graph_distances(graph: Any, node: Any, cutoff: int) -> dict[Any, int]:
    """Breadth-first bond-graph distances up to ``cutoff`` from ``node``."""
    distances: dict[Any, int] = {node: 0}
    frontier = [node]
    for depth in range(1, cutoff + 1):
        next_frontier: list[Any] = []
        for current in frontier:
            for neighbour in graph.neighbors(current):
                if neighbour in distances:
                    continue
                distances[neighbour] = depth
                next_frontier.append(neighbour)
        if not next_frontier:
            break
        frontier = next_frontier
    return distances


def _screened_pairs(model: "KinematicModel", exclusion: int) -> list[tuple[int, int]]:
    """Unordered atom pairs that the contact screen must cover."""
    excluded = _excluded_pairs(model, exclusion)
    count = model.view.n_atoms
    return [
        (left, right)
        for left in range(count)
        for right in range(left + 1, count)
        if (left, right) not in excluded
    ]


def _mic_separations(
    positions: np.ndarray,
    pairs: Sequence[tuple[int, int]],
    lattice: np.ndarray,
    pbc: Sequence[bool],
) -> np.ndarray:
    """Authoritative minimum-image separation of every screened pair.

    Fully periodic cells call the same kernel as
    :func:`~molcrys_kit.utils.geometry.minimum_image_distance`
    (``minimum_image_vector`` on the fractional deltas, batched), so every
    screened pair gets exactly the distance that routine returns; partially
    periodic cells wrap only the periodic axes through
    :func:`~molcrys_kit.utils.lattice_mic.minimum_image_cartesian`, because
    ``minimum_image_distance`` assumes a fully periodic cell. No cached pair
    list or stored distance is reused.
    """
    left = np.asarray([pair[0] for pair in pairs], dtype=int)
    right = np.asarray([pair[1] for pair in pairs], dtype=int)
    deltas = positions[left] - positions[right]
    mask = periodic_mask(tuple(pbc))
    if not np.any(mask):
        return np.linalg.norm(deltas, axis=1)
    if bool(mask.all()):
        fractional = deltas @ np.linalg.inv(lattice)
        vectors = minimum_image_vector(fractional, lattice)
    else:
        vectors = np.empty_like(deltas)
        for index, delta in enumerate(deltas):
            vectors[index] = minimum_image_cartesian(delta, lattice, mask)
    return np.linalg.norm(vectors, axis=1)


def _reconstructed_view(model: "KinematicModel", positions: np.ndarray) -> Any:
    """Materialise one frame and read its identity back through ``structure_view``."""
    from ase import Atoms

    from ..constants.config import KEY_ATOM_ID
    from ..kinematics.decomposition import structure_view

    lattice = model.lattice
    if lattice is None:
        atoms = Atoms(symbols=list(model.view.symbols), positions=positions)
        atoms.set_array(KEY_ATOM_ID, np.asarray(model.view.atom_ids, dtype=str))
        return structure_view(atoms)
    molecules = []
    for component in model.view.components:
        molecule = Atoms(
            symbols=list(component.symbols),
            positions=positions[list(component.global_indices)],
        )
        molecule.set_array(KEY_ATOM_ID, np.asarray(component.atom_ids, dtype=str))
        molecules.append(molecule)
    from ..structures.crystal import MolecularCrystal

    crystal = MolecularCrystal(lattice, molecules, pbc=model.pbc)
    return structure_view(crystal)


def nearest_image_report(
    state: "KinematicState",
    model: "KinematicModel",
) -> Mapping[str, tuple[int, int, int]]:
    """Report the integer image shift of every periodic root at a state.

    The shift of a root is ``(floor(u_x), floor(u_y), floor(u_z))`` of the
    stored **unwrapped** fractional root translation ``u``: the lattice
    translation that wraps the stored unwrapped translation back into the cell.
    A reference state whose molecule lies inside the cell therefore reports all
    zeros, and the image shift introduced by another state relative to that
    reference is ``report[root] - reference_report[root]``.
    :func:`validate_kinematic_path`'s ``image_report`` check reports exactly
    that reference-relative shift, per root and per sample, whenever it differs.
    """
    layout = getattr(model, "layout", None)
    if layout is None:
        raise KinematicError("nearest_image_report requires a kinematic model")
    values = getattr(state, "values", None)
    if values is None:
        values = np.asarray(state, dtype=float)
    values = np.asarray(values, dtype=float)
    if values.shape != (layout.size,):
        raise KinematicError(
            f"state carries {values.shape} coordinates; the model layout "
            f"expects ({layout.size},)"
        )
    if model.lattice is None:
        return {}
    report: dict[str, tuple[int, int, int]] = {}
    for slot in layout.roots:
        if not slot.periodic:
            continue
        block = layout.slice_for(f"root:{slot.body_id}")
        fractional = values[block.start + 4 : block.start + 7]
        report[slot.body_id] = (
            int(np.floor(fractional[0])),
            int(np.floor(fractional[1])),
            int(np.floor(fractional[2])),
        )
    return report


def _compress_shifts(shifts: Sequence[tuple[int, int, int]]) -> str:
    """Compact ``index:shift`` description of a per-sample shift sequence."""
    runs: list[tuple[tuple[int, int, int], int, int]] = []
    for index, shift in enumerate(shifts):
        if runs and runs[-1][0] == shift:
            shift_value, start, _ = runs[-1]
            runs[-1] = (shift_value, start, index)
        else:
            runs.append((shift, index, index))
    return ", ".join(
        f"{start}={shift}" if start == stop else f"{start}..{stop}={shift}"
        for shift, start, stop in runs
    )


# ---------------------------------------------------------------------------
# Hard checks
# ---------------------------------------------------------------------------


def _check_fk_finite(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    positions: Sequence[np.ndarray | None],
    errors: Sequence[str | None],
) -> PathCheck:
    """Forward kinematics re-evaluated at every sample is finite and shaped."""
    expected = (model.view.n_atoms, 3)
    worst: float | None = 0.0
    first_failure: int | None = None
    messages: list[str] = []
    for index, (array, error) in enumerate(zip(positions, errors)):
        if error is not None:
            messages.append(f"sample {index}: forward kinematics raised {error}")
            first_failure = index if first_failure is None else first_failure
            continue
        if array is None:  # pragma: no cover - defensive
            messages.append(f"sample {index}: no positions")
            first_failure = index if first_failure is None else first_failure
            continue
        if array.shape != expected:
            messages.append(
                f"sample {index}: shape {array.shape} instead of {expected}"
            )
            first_failure = index if first_failure is None else first_failure
            continue
        magnitude = _max_abs(array)
        if magnitude is None:
            messages.append(f"sample {index}: non-finite position")
            first_failure = index if first_failure is None else first_failure
            continue
        worst = magnitude if worst is None else max(worst, magnitude)
    passed = not messages
    detail = (
        f"forward kinematics re-evaluated for {len(states)} samples; shapes and "
        f"finiteness verified (largest |coordinate| seen)"
    )
    if messages:
        detail = "; ".join([*messages[:3], *(["..."] if len(messages) > 3 else [])])
    return PathCheck(
        name="fk_finite",
        kind=CHECK_KIND_HARD,
        passed=passed,
        worst_value=float("nan") if worst is None else worst,
        units="A",
        tolerance=None,
        sample_index=first_failure,
        detail=detail,
    )


def _check_proper_rotations(
    model: "KinematicModel",
    states: Sequence[KinematicState],
) -> PathCheck:
    """Every body transform is a proper rotation at every sample."""
    worst = 0.0
    worst_index: int | None = None
    messages: list[str] = []
    for index, state in enumerate(states):
        try:
            transforms = body_transforms(model, state)
        except Exception as exc:  # noqa: BLE001 - reported, never raised
            messages.append(f"sample {index}: body transforms unavailable ({exc})")
            worst_index = index if worst_index is None else worst_index
            continue
        for body_id, (rotation, _translation) in zip(
            [body.body_id for body in model.bodies], transforms
        ):
            determinant = float(np.linalg.det(np.asarray(rotation, dtype=float)))
            deviation = abs(determinant - 1.0)
            if not np.isfinite(deviation):
                messages.append(f"sample {index}: non-finite det(R) for {body_id}")
                worst_index = index if worst_index is None else worst_index
                continue
            if deviation > worst:
                worst = deviation
                worst_index = index
    passed = not messages and worst <= ROTATION_DETERMINANT_TOLERANCE
    detail = (
        f"det(R) checked for {len(model.bodies)} body transforms at "
        f"{len(states)} samples (worst |det(R) - 1|)"
    )
    if messages:
        detail = "; ".join([*messages[:3], *(["..."] if len(messages) > 3 else [])])
    return PathCheck(
        name="proper_rotations",
        kind=CHECK_KIND_HARD,
        passed=passed,
        worst_value=worst,
        units="dimensionless",
        tolerance=ROTATION_DETERMINANT_TOLERANCE,
        sample_index=worst_index,
        detail=detail,
    )


def _check_cell_validity(
    model: "KinematicModel",
    states: Sequence[KinematicState],
) -> PathCheck:
    """Cell slot lattices stay finite, positive-determinant and same-pbc."""
    reference_lattice = model.lattice
    cell_slot = model.layout.cell
    pbc_consistent = tuple(bool(value) for value in model.pbc) == tuple(
        bool(value) for value in model.view.pbc
    )
    if cell_slot is None:
        if reference_lattice is None:
            detail = (
                "molecular model: no lattice and no cell slot; cell validity "
                f"is vacuous, pbc {tuple(bool(value) for value in model.pbc)} "
                "reported unchanged"
            )
        else:
            reference_volume = abs(
                float(np.linalg.det(np.asarray(reference_lattice, dtype=float)))
            )
            detail = (
                "no cell slot; the model's reference lattice is reported "
                f"unchanged at every sample (reference volume "
                f"{reference_volume:.6e} A^3), pbc "
                f"{tuple(bool(value) for value in model.pbc)} unchanged"
            )
        return PathCheck(
            name="cell_validity",
            kind=CHECK_KIND_HARD,
            passed=pbc_consistent,
            worst_value=0.0 if pbc_consistent else 1.0,
            units="A",
            tolerance=0.0,
            sample_index=None,
            detail=detail,
        )
    block = model.layout.slice_for("cell")
    chart = cell_slot.chart
    worst = float("inf")
    worst_index: int | None = None
    messages: list[str] = []
    for index, state in enumerate(states):
        try:
            lattice = np.asarray(chart.lattice(state.values[block]), dtype=float)
        except Exception as exc:  # noqa: BLE001 - reported, never raised
            messages.append(f"sample {index}: lattice unavailable ({exc})")
            worst_index = index if worst_index is None else worst_index
            continue
        if not np.isfinite(lattice).all():
            messages.append(f"sample {index}: non-finite lattice entries")
            worst_index = index if worst_index is None else worst_index
            continue
        determinant = float(np.linalg.det(lattice))
        if not np.isfinite(determinant) or determinant <= 0.0:
            messages.append(
                f"sample {index}: lattice determinant {determinant:.3e} is not positive"
            )
            worst_index = index if worst_index is None else worst_index
            continue
        if determinant < worst:
            worst = determinant
            worst_index = index
    if not pbc_consistent:
        messages.append(
            "the model's pbc no longer matches the reference structure view"
        )
    if worst == float("inf"):
        worst = 0.0 if messages else float("inf")
    passed = not messages and worst > 0.0
    detail = (
        f"strain-chart lattice checked at {len(states)} samples (smallest "
        f"determinant); pbc {tuple(bool(value) for value in model.pbc)} unchanged"
    )
    if messages:
        detail = "; ".join([*messages[:3], *(["..."] if len(messages) > 3 else [])])
    return PathCheck(
        name="cell_validity",
        kind=CHECK_KIND_HARD,
        passed=passed,
        worst_value=worst,
        units="A^3",
        tolerance=0.0,
        sample_index=worst_index,
        detail=detail,
    )


def _check_identity_preservation(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    positions: Sequence[np.ndarray | None],
) -> PathCheck:
    """Atom ids, element order and component partition survive materialisation."""
    reference_ids = tuple(model.view.atom_ids)
    reference_symbols = tuple(model.view.symbols)
    reference_sizes = tuple(component.n_atoms for component in model.view.components)
    ownership_ok = all(
        tuple(reference_ids[index] for index in body.global_indices)
        == tuple(body.atom_ids)
        for body in model.bodies
    )
    mismatches = 0
    first_failure: int | None = None
    messages: list[str] = []
    if not ownership_ok:
        messages.append("body ownership does not map atom ids onto their flat indices")
    verified = 0
    for index, array in enumerate(positions):
        if array is None or array.shape != (model.view.n_atoms, 3):
            mismatches += 1
            messages.append(f"sample {index}: no frame to materialise")
            first_failure = index if first_failure is None else first_failure
            continue
        try:
            view = _reconstructed_view(model, array)
        except Exception as exc:  # noqa: BLE001 - reported, never raised
            mismatches += 1
            messages.append(f"sample {index}: reconstruction failed ({exc})")
            first_failure = index if first_failure is None else first_failure
            continue
        sizes = tuple(component.n_atoms for component in view.components)
        if (
            view.atom_ids != reference_ids
            or view.symbols != reference_symbols
            or sizes != reference_sizes
        ):
            mismatches += 1
            messages.append(
                f"sample {index}: materialised identity differs from the reference view"
            )
            first_failure = index if first_failure is None else first_failure
            continue
        verified += 1
    passed = mismatches == 0 and ownership_ok
    detail = (
        f"{verified} frame(s) of {len(states)} materialised and re-read through "
        f"structure_view: atom ids ({len(reference_ids)}), element order and the "
        f"component partition ({len(reference_sizes)} components) match the "
        "reference view; body ownership maps ids onto flat indices"
    )
    if messages:
        detail = "; ".join([*messages[:3], *(["..."] if len(messages) > 3 else [])])
    return PathCheck(
        name="identity_preservation",
        kind=CHECK_KIND_HARD,
        passed=passed,
        worst_value=float(mismatches),
        units="count",
        tolerance=0.0,
        sample_index=first_failure,
        detail=detail,
    )


def _check_continuity(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    lambdas: np.ndarray,
) -> PathCheck:
    """Adjacent samples stay inside one branch and one lattice image."""
    layout = model.layout
    jumps: list[tuple[str, float, float, int, str]] = []
    for index in range(1, len(states)):
        for slot in layout.roots:
            if not slot.periodic:
                continue
            block = layout.slice_for(f"root:{slot.body_id}")
            previous = states[index - 1].values[block.start + 4 : block.start + 7]
            current = states[index].values[block.start + 4 : block.start + 7]
            for axis, (before, after) in enumerate(zip(previous, current)):
                jumps.append(
                    (
                        "fractional",
                        float(abs(float(after) - float(before))),
                        FRACTIONAL_CONTINUITY_TOLERANCE,
                        index,
                        f"root {slot.body_id} axis {'xyz'[axis]}",
                    )
                )
        for slot in layout.joints:
            if slot.period is None or not slot.is_angular:
                continue
            block = layout.slice_for(f"joint:{slot.joint_id}")
            before = float(states[index - 1].values[block.start])
            after = float(states[index].values[block.start])
            jumps.append(
                (
                    "rad",
                    float(abs(after - before)),
                    0.5 * float(slot.period),
                    index,
                    f"joint {slot.joint_id}",
                )
            )
    if not jumps:
        return PathCheck(
            name="continuity",
            kind=CHECK_KIND_HARD,
            passed=True,
            worst_value=0.0,
            units="fractional",
            tolerance=FRACTIONAL_CONTINUITY_TOLERANCE,
            sample_index=None,
            detail=(
                f"no periodic root or angular joint coordinates to screen over "
                f"{len(states)} samples"
            ),
        )
    worst = max(
        jumps,
        key=lambda entry: (
            entry[1] - entry[2] if np.isfinite(entry[1]) else float("inf"),
            entry[1] if np.isfinite(entry[1]) else float("inf"),
        ),
    )
    failures = [
        entry for entry in jumps if not np.isfinite(entry[1]) or entry[1] > entry[2]
    ]
    detail = (
        f"worst jump between samples {worst[3] - 1} and {worst[3]}: "
        f"{worst[4]} = {worst[1]:.3e} {worst[0]} (no lattice image and no "
        "wrapped torsion step); lambdas are "
        f"{float(lambdas[worst[3] - 1]):.3f} -> {float(lambdas[worst[3]]):.3f}"
    )
    if failures:
        labels = ", ".join(
            f"{entry[4]} ({entry[1]:.3e} {entry[0]} > {entry[2]:.3e})"
            for entry in failures[:3]
        )
        detail = f"branch/image jump at {labels}; " + detail
    return PathCheck(
        name="continuity",
        kind=CHECK_KIND_HARD,
        passed=not failures,
        worst_value=worst[1],
        units=worst[0],
        tolerance=worst[2],
        sample_index=worst[3],
        detail=detail,
    )


def _check_constraint_satisfaction(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    constraints: Sequence[Any],
) -> PathCheck:
    """Every supplied hard constraint is satisfied at every sample."""
    if not constraints:
        return PathCheck(
            name="constraint_satisfaction",
            kind=CHECK_KIND_DIAGNOSTIC,
            passed=True,
            worst_value=0.0,
            units="dimensionless",
            tolerance=None,
            sample_index=None,
            detail=(
                "no constraints supplied; hard-constraint satisfaction was not "
                "evaluated (skipped, never assumed)"
            ),
        )
    worst: tuple[float, float, str, str, int] | None = None
    messages: list[str] = []
    for index, state in enumerate(states):
        try:
            reports = constraint_residuals(model, state, constraints)
        except NotImplementedError as exc:
            messages.append(
                f"sample {index}: a constraint could not be evaluated ({exc})"
            )
            continue
        except Exception as exc:  # noqa: BLE001 - reported, never raised
            messages.append(f"sample {index}: constraint evaluation failed ({exc})")
            continue
        for report in reports:
            if report.size == 0:
                continue
            metrics = np.abs(report.residuals)
            violations = report.violations()
            if not np.isfinite(metrics).all():
                messages.append(
                    f"sample {index}: non-finite residual of {report.name!r}"
                )
                continue
            if np.any(violations > 0.0):
                position = int(np.argmax(violations))
            else:
                position = int(np.argmax(metrics))
            candidate = (
                float(metrics[position]),
                float(report.tolerances[position]),
                str(report.units[position]),
                f"{report.name}:{report.label(position)}",
                index,
            )
            if (
                worst is None
                or candidate[0] - candidate[1] > worst[0] - worst[1] + 1e-15
            ):
                worst = candidate
            if violations[position] > 0.0:
                messages.append(
                    f"sample {index}: {candidate[3]} violates its tolerance "
                    f"({candidate[0]:.3e} {candidate[2]} > "
                    f"{candidate[1]:.3e} {candidate[2]})"
                )
    if worst is None:
        return PathCheck(
            name="constraint_satisfaction",
            kind=CHECK_KIND_HARD,
            passed=False,
            worst_value=float("nan"),
            units="dimensionless",
            tolerance=None,
            sample_index=None,
            detail="; ".join(messages[:3]) or "no constraint residual was evaluated",
        )
    metrics, tolerance, units, label, index = worst
    detail = (
        f"{len(constraints)} constraint(s) evaluated at {len(states)} samples; "
        f"worst residual {label} = {metrics:.3e} {units} (tol {tolerance:.1e} {units})"
    )
    if messages:
        detail = "; ".join([*messages[:3], detail])
    return PathCheck(
        name="constraint_satisfaction",
        kind=CHECK_KIND_HARD,
        passed=not messages,
        worst_value=metrics,
        units=units,
        tolerance=tolerance,
        sample_index=index,
        detail=detail,
    )


def _check_periodic_contact(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    positions: Sequence[np.ndarray | None],
    threshold: float,
    exclusion: int,
    source: str,
) -> PathCheck:
    """Authoritative equal-and-opposite contact screen on the flat atom list."""
    pairs = _screened_pairs(model, exclusion)
    lattice = model.lattice
    sampled_only = (
        "clearance is certified at the sampled frames only, never continuously"
    )
    if not pairs:
        return PathCheck(
            name="periodic_contact",
            kind=CHECK_KIND_HARD,
            passed=True,
            worst_value=float("inf"),
            units="A",
            tolerance=threshold,
            sample_index=None,
            detail=(
                f"0 screened atom pairs (all {model.view.n_atoms} atoms are "
                f"coupled within {exclusion} bonds); threshold "
                f"{threshold:.4f} A from {source}; {sampled_only}"
            ),
        )
    worst = float("inf")
    worst_index: int | None = None
    worst_pair: tuple[int, int] | None = None
    coincidence: tuple[int, float, tuple[int, int]] | None = None
    messages: list[str] = []
    for index, array in enumerate(positions):
        if array is None or not np.isfinite(array).all():
            messages.append(f"sample {index}: positions unavailable or non-finite")
            continue
        separations = _mic_separations(array, pairs, lattice, model.pbc)
        if not np.isfinite(separations).all():
            messages.append(f"sample {index}: non-finite pair separation")
            continue
        position = int(np.argmin(separations))
        distance = float(separations[position])
        if distance <= COINCIDENCE_TOLERANCE_A and coincidence is None:
            coincidence = (index, distance, pairs[position])
        if distance < worst:
            worst = distance
            worst_index = index
            worst_pair = pairs[position]
    screened = f"{len(pairs)} non-bonded atom pairs screened once each"
    exclusion_note = (
        f"bonded pairs and pairs within {exclusion} bonds excluded"
        if exclusion > 0
        else "no bond-graph exclusion requested"
    )
    if coincidence is not None:
        index, distance, pair = coincidence
        labels = tuple(model.view.atom_ids[atom] for atom in pair)
        return PathCheck(
            name="periodic_contact",
            kind=CHECK_KIND_HARD,
            passed=False,
            worst_value=distance,
            units="A",
            tolerance=threshold,
            sample_index=index,
            detail=(
                f"coincidence: atoms {labels[0]} and {labels[1]} are "
                f"{distance:.3e} A apart at sample {index} "
                f"(coincidence tolerance {COINCIDENCE_TOLERANCE_A:g} A); "
                f"{screened} ({exclusion_note}, threshold {threshold:.4f} A "
                f"from {source}); {sampled_only}"
            ),
        )
    passed = not messages and worst >= threshold
    if messages:
        detail = "; ".join(
            [
                *messages[:3],
                f"{screened} ({exclusion_note}); {sampled_only}",
            ]
        )
    elif worst_pair is not None:
        labels = tuple(model.view.atom_ids[atom] for atom in worst_pair)
        detail = (
            f"closest screened pair {labels[0]}-{labels[1]} at sample "
            f"{worst_index} is {worst:.3e} A apart; {screened} "
            f"({exclusion_note}, threshold {threshold:.4f} A from {source}); "
            f"{sampled_only}"
        )
    else:  # pragma: no cover - defensive
        detail = f"{screened} ({exclusion_note}); {sampled_only}"
    return PathCheck(
        name="periodic_contact",
        kind=CHECK_KIND_HARD,
        passed=passed,
        worst_value=worst,
        units="A",
        tolerance=threshold,
        sample_index=worst_index,
        detail=detail,
    )


def _check_endpoints(
    model: "KinematicModel",
    positions: Sequence[np.ndarray | None],
    tolerances: KinematicTolerances,
) -> PathCheck:
    """Endpoint reconstruction against the model's mapped pair targets."""
    targets = getattr(model, "pair_targets", None) or {}
    strict = getattr(model, "endpoint_policy", None) is EndpointPolicy.STRICT_RIGID
    if "initial" not in targets or "final" not in targets:
        return PathCheck(
            name="endpoints",
            kind=CHECK_KIND_DIAGNOSTIC,
            passed=True,
            worst_value=0.0,
            units="A",
            tolerance=None,
            sample_index=None,
            detail=(
                "the model carries no mapped pair targets; endpoint "
                "reconstruction residual was not evaluated"
            ),
        )
    residuals: list[tuple[str, float, int]] = []
    for key, index in (("initial", 0), ("final", len(positions) - 1)):
        target = np.asarray(targets[key], dtype=float)
        achieved = positions[index]
        if achieved is None or achieved.shape != target.shape:
            residuals.append((key, float("nan"), index))
            continue
        residuals.append((key, float(np.abs(achieved - target).max()), index))
    worst_key, worst_value, worst_index = max(
        residuals, key=lambda entry: entry[1] if np.isfinite(entry[1]) else float("inf")
    )
    detail = (
        "forward kinematics at the stored endpoints compared with "
        "model.pair_targets: "
        + ", ".join(f"{key} = {value:.3e} A" for key, value, _ in residuals)
        + f"; policy {getattr(model.endpoint_policy, 'value', '?')}"
    )
    if strict:
        return PathCheck(
            name="endpoints",
            kind=CHECK_KIND_HARD,
            passed=worst_value <= tolerances.fit_position_A,
            worst_value=worst_value,
            units="A",
            tolerance=tolerances.fit_position_A,
            sample_index=worst_index,
            detail=(
                f"strict_rigid policy: hard endpoint residual within "
                f"fit_position_A; {detail}"
            ),
        )
    return PathCheck(
        name="endpoints",
        kind=CHECK_KIND_DIAGNOSTIC,
        passed=True,
        worst_value=worst_value if np.isfinite(worst_value) else float("nan"),
        units="A",
        tolerance=None,
        sample_index=worst_index,
        detail=(
            "diagnostic only: the declared policy does not promise exact rigid "
            f"endpoints, so the raw residual ({worst_key}) is reported and never "
            f"rejected; {detail}"
        ),
    )


# ---------------------------------------------------------------------------
# Diagnostic checks
# ---------------------------------------------------------------------------


def _check_spacing(positions: Sequence[np.ndarray | None]) -> PathCheck:
    """Sampled resolution of the path: max-atom displacement per interval."""
    spacings: list[float] = []
    for left, right in zip(positions[:-1], positions[1:]):
        if left is None or right is None:
            continue
        if not (np.isfinite(left).all() and np.isfinite(right).all()):
            continue
        spacings.append(float(np.abs(right - left).max()))
    if not spacings:
        return PathCheck(
            name="spacing",
            kind=CHECK_KIND_DIAGNOSTIC,
            passed=True,
            worst_value=float("nan"),
            units="A",
            tolerance=None,
            sample_index=None,
            detail="no interval could be measured from finite frames",
        )
    values = np.asarray(spacings, dtype=float)
    worst_index = int(np.argmax(values)) + 1
    return PathCheck(
        name="spacing",
        kind=CHECK_KIND_DIAGNOSTIC,
        passed=True,
        worst_value=float(values.max()),
        units="A",
        tolerance=None,
        sample_index=worst_index,
        detail=(
            f"max-atom displacement between adjacent samples over "
            f"{values.size} intervals: min {values.min():.3e} A, median "
            f"{float(np.median(values)):.3e} A, max {values.max():.3e} A "
            "(sampled resolution only; the continuous path between samples is "
            "not resolved)"
        ),
    )


def _check_image_report(
    model: "KinematicModel",
    states: Sequence[KinematicState],
) -> PathCheck:
    """Per-root lattice image shifts per sample, relative to the reference."""
    try:
        reference = nearest_image_report(model.reference_state(), model)
    except Exception as exc:  # noqa: BLE001 - reported, never raised
        return PathCheck(
            name="image_report",
            kind=CHECK_KIND_DIAGNOSTIC,
            passed=True,
            worst_value=float("nan"),
            units="lattice translations",
            tolerance=None,
            sample_index=None,
            detail=f"reference image report unavailable ({exc})",
        )
    if not reference:
        return PathCheck(
            name="image_report",
            kind=CHECK_KIND_DIAGNOSTIC,
            passed=True,
            worst_value=0.0,
            units="lattice translations",
            tolerance=None,
            sample_index=None,
            detail=(
                "the model has no periodic root; lattice image shifts are not defined"
            ),
        )
    per_root: dict[str, list[tuple[int, int, int]]] = {
        body_id: [] for body_id in reference
    }
    worst = 0
    worst_index: int | None = None
    for index, state in enumerate(states):
        report = nearest_image_report(state, model)
        for body_id, shift in report.items():
            per_root[body_id].append(shift)
            offset = tuple(
                int(shift[axis]) - int(reference[body_id][axis]) for axis in range(3)
            )
            magnitude = max(abs(value) for value in offset)
            if magnitude > worst:
                worst = magnitude
                worst_index = index
    lines = [
        f"{body_id} shifts per sample: {_compress_shifts(shifts)}"
        for body_id, shifts in per_root.items()
    ]
    lines.append(
        "reference state report "
        + ", ".join(f"{body_id}={shift}" for body_id, shift in reference.items())
    )
    if worst:
        lines.append(
            f"largest shift relative to the reference state: {worst} lattice "
            f"translation(s) at sample {worst_index}"
        )
    else:
        lines.append("no image shift relative to the reference state")
    return PathCheck(
        name="image_report",
        kind=CHECK_KIND_DIAGNOSTIC,
        passed=True,
        worst_value=float(worst),
        units="lattice translations",
        tolerance=None,
        sample_index=worst_index,
        detail="; ".join(lines),
    )


def _check_approximate_endpoints(
    approximate: bool,
    actual_endpoints: Mapping[str, Any],
    endpoint_residuals: Mapping[str, Any],
) -> PathCheck:
    """Reconstructed endpoints of an explicitly approximate path."""
    if not approximate:
        return PathCheck(
            name="approximate_endpoints",
            kind=CHECK_KIND_DIAGNOSTIC,
            passed=True,
            worst_value=0.0,
            units="A",
            tolerance=None,
            sample_index=None,
            detail=(
                "the path is not marked approximate; reconstructed-endpoint "
                "residuals are not reported"
            ),
        )
    residuals = {
        str(key): _scalar(value) for key, value in dict(endpoint_residuals).items()
    }
    finite = [value for value in residuals.values() if value is not None]
    worst = max(finite) if finite else 0.0
    return PathCheck(
        name="approximate_endpoints",
        kind=CHECK_KIND_DIAGNOSTIC,
        passed=True,
        worst_value=worst,
        units="A",
        tolerance=None,
        sample_index=None,
        detail=(
            "path is marked approximate: the reconstructed endpoints are not "
            "the original targets. actual_endpoints keys "
            f"{sorted(str(key) for key in actual_endpoints)}; residuals "
            f"{residuals} (raw, never certified, never snapped)"
        ),
    )


def validate_kinematic_path(
    path: Any,
    *,
    tolerances: KinematicTolerances | None = None,
    constraints: Sequence[Any] = (),
    contact_screen: Any = None,
    checks: Sequence[str] | None = None,
) -> PathValidationReport:
    """Validate a path independently of how it was produced.

    ``path`` is any object exposing ``model``, ``states`` and ``lambdas`` (a
    :class:`~molcrys_kit.operations.kinematic_path.KinematicPath`). Validation
    re-evaluates forward kinematics, checks identity/cell/rotation contracts,
    evaluates every hard constraint at every sample, and re-runs the
    authoritative periodic distance routine on the flat atom list. An
    approximate path is accepted only with its actual endpoints and residuals
    reported.

    ``checks`` selects a subset of the available check names; the opt-in
    ``"endpoints"`` check compares the stored endpoints with
    ``model.pair_targets`` (hard only under ``EndpointPolicy.STRICT_RIGID``).

    Every certificate is sampled: a sampled mesh can certify clearance at its
    samples, never continuous clearance, and a rejected path is never a proof
    that no path exists. ``PathCheck.certified`` therefore stays ``False``.
    """
    model, states, lambdas = _path_parts(path)
    resolved_tolerances = tolerances if tolerances is not None else DEFAULT_TOLERANCES
    if not isinstance(resolved_tolerances, KinematicTolerances):
        raise KinematicError(
            "tolerances must be a KinematicTolerances instance, got "
            f"{type(resolved_tolerances).__name__}"
        )
    requested = _resolve_checks(checks)
    requested_set = set(requested)
    threshold, exclusion, screen_source = _resolve_contact_screen(contact_screen)
    approximate = bool(getattr(path, "approximate", False))

    positions: list[np.ndarray | None] = []
    errors: list[str | None] = []
    for state in states:
        try:
            positions.append(np.asarray(model.forward(state), dtype=float))
            errors.append(None)
        except Exception as exc:  # noqa: BLE001 - reported as a failed check
            positions.append(None)
            errors.append(f"{type(exc).__name__}: {exc}")

    builders = {
        "fk_finite": lambda: _check_fk_finite(model, states, positions, errors),
        "proper_rotations": lambda: _check_proper_rotations(model, states),
        "cell_validity": lambda: _check_cell_validity(model, states),
        "identity_preservation": lambda: _check_identity_preservation(
            model, states, positions
        ),
        "continuity": lambda: _check_continuity(model, states, lambdas),
        "constraint_satisfaction": lambda: _check_constraint_satisfaction(
            model, states, constraints
        ),
        "periodic_contact": lambda: _check_periodic_contact(
            model, states, positions, threshold, exclusion, screen_source
        ),
        "endpoints": lambda: _check_endpoints(model, positions, resolved_tolerances),
        "spacing": lambda: _check_spacing(positions),
        "image_report": lambda: _check_image_report(model, states),
        "approximate_endpoints": lambda: _check_approximate_endpoints(
            approximate,
            getattr(path, "actual_endpoints", None) or {},
            getattr(path, "endpoint_residuals", None) or {},
        ),
    }
    reported: list[PathCheck] = []
    for name in _ALL_CHECK_NAMES:
        if name not in requested_set:
            continue
        if name == "approximate_endpoints" and not approximate:
            if checks is None:
                continue
            reported.append(_check_approximate_endpoints(False, {}, {}))
            continue
        reported.append(builders[name]())
    check_tuple = tuple(reported)
    accepted = all(
        check.passed for check in check_tuple if check.kind == CHECK_KIND_HARD
    )
    status = "invalid" if not accepted else ("approximate" if approximate else "valid")
    provenance = {
        "certificate": "sampled",
        "tolerance_classes": asdict(resolved_tolerances),
        "requested_checks": list(requested),
        "reported_checks": [check.name for check in check_tuple],
        "contact_screen": {
            "min_separation_A": threshold,
            "graph_distance_exclusion": exclusion,
            "source": screen_source,
        },
        "distance_routine": "utils.lattice_mic.minimum_image_cartesian(pbc)",
        "coincidence_tolerance_A": COINCIDENCE_TOLERANCE_A,
        "rotation_determinant_tolerance": ROTATION_DETERMINANT_TOLERANCE,
        "fractional_continuity_tolerance": FRACTIONAL_CONTINUITY_TOLERANCE,
        "model_policy": getattr(
            getattr(model, "endpoint_policy", None), "value", "unknown"
        ),
        "branch_policy": str(getattr(path, "branch_policy", "unknown")),
        "path_source": str(getattr(path, "source", "unknown")),
        "path_approximate": approximate,
        "independence": (
            "forward kinematics, body transforms and periodic distances are "
            "re-evaluated by this validator; stored positions and cached pair "
            "lists are never trusted"
        ),
        "failures_are_not_proofs": (
            "a rejected or missing path never proves that no path exists"
        ),
    }
    return PathValidationReport(
        accepted=accepted,
        checks=check_tuple,
        n_frames=len(states),
        tolerances=resolved_tolerances,
        certificate="sampled",
        status=status,
        provenance=provenance,
    )


def describe_trajectory(
    model: "KinematicModel",
    frames: Iterable[Any],
    *,
    mapping: Mapping[str, str] | None = None,
    tolerance: float | None = None,
    strict: bool = False,
) -> TrajectoryDescription:
    """Describe a trajectory in kinematic coordinates.

    Each interior/external frame is fitted into the model; the description
    reports lifted joint values, bounded mode values, cell strain, root poses,
    image shifts and the achieved fit residual. A frame that cannot be
    represented within tolerance is reported with its residual and status
    (``strict=True`` raises instead of downgrading silently).
    """
    raise NotImplementedError(
        "M5: trajectory description is implemented in milestone M5"
    )


def compare_kinematic_paths(
    reference: Any,
    candidate: Any,
    *,
    tolerances: KinematicTolerances | None = None,
    objective: Any = None,
) -> PathComparison:
    """Compare two paths for the same model.

    Non-unique paths are compared by physical validity and by the declared
    objective, never by demanding an identical branch: endpoint agreement,
    per-sample deviation, validity of both paths and objective values are
    reported separately.
    """
    raise NotImplementedError("M5: path comparison is implemented in milestone M5")


def _fail(message: str) -> KinematicError:
    return KinematicError(message)


__all__ = [
    "CHECK_KIND_DIAGNOSTIC",
    "CHECK_KIND_HARD",
    "COINCIDENCE_TOLERANCE_A",
    "DEFAULT_GRAPH_DISTANCE_EXCLUSION",
    "FRACTIONAL_CONTINUITY_TOLERANCE",
    "FrameDescription",
    "PathCheck",
    "PathComparison",
    "PathValidationReport",
    "ROTATION_DETERMINANT_TOLERANCE",
    "TrajectoryDescription",
    "compare_kinematic_paths",
    "describe_trajectory",
    "nearest_image_report",
    "validate_kinematic_path",
]
