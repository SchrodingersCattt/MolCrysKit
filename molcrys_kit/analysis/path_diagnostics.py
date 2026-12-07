"""Independent diagnostics for kinematic paths and trajectories.

Everything here is a *report*: validators never modify the path they inspect,
never trust the producer's own checks, and never claim more than they verified.
A sampled mesh can certify clearance only at its samples - the report says
``sampled`` and names the resolution; it never claims continuous clearance.

Reported check families (see ``docs/kinematics.md``, sections 6-8):

* endpoint reconstruction and declared policy: hard for a strict-rigid or
  bounded-flexibility model, diagnostic only for an explicitly approximate one;
* forward-kinematics consistency and single-valuedness of a state;
* atom identity, order, element and cell/pbc preservation;
* proper rotations (``det R = +1``) and finite frames;
* image/embedding continuity, alternative embeddings and wrapping;
* hard constraints, closure residuals and protected geometry;
* authoritative periodic distance/contact screening on a conservative
  neighbour superset, on each sample's state lattice, with coincidence
  reported instead of spiked;
* sampled spacing and ROM/progress monotonicity diagnostics.

The report distinguishes optimizer convergence, geometric validity, incomplete
search, model inadequacy and unsupported input. Failure to find a path is never
reported as a proof that no path exists.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from heapq import heapify, heappop, heappush
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

import numpy as np

from ..constants.config import KINEMATICS_CONTACT_MIN_SEPARATION_A
from ..kinematics.constraints import constraint_residuals
from ..kinematics.coordinates import KinematicState, root_rotation, root_translation
from ..kinematics.errors import EndpointRepresentationError, KinematicError
from ..kinematics.forward import body_transforms, current_lattice
from ..kinematics.inverse import fit_state
from ..kinematics.inverse import (
    CELL_STRAIN_REL_TOL,
    _position_displacements,
    _relative_lattice_residual,
)
from ..kinematics.model import EndpointPolicy, _path_is_approximate
from ..kinematics.tolerances import (
    DEFAULT_TOLERANCES,
    KinematicTolerances,
    _validate_tolerances,
)
from ..utils.lattice_mic import periodic_mask

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..kinematics.inverse import FitResult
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
#: Fractional tolerance within which a periodic root counts as lying on a cell
#: face, so an image-shift report does not flip with the last bits of the
#: unwrapped fractional coordinate. This is a reporting convention only and
#: never changes a state or a physical statement.
IMAGE_FACE_TOLERANCE = 1e-12

_HARD_CHECK_NAMES = (
    "fk_finite",
    "proper_rotations",
    "cell_validity",
    "state_bounds",
    "identity_preservation",
    "continuity",
    "constraint_satisfaction",
    "scheduled_targets",
    "severe_overlap",
    "periodic_contact",
    "endpoints",
    "endpoint_cell",
)
_DIAGNOSTIC_CHECK_NAMES = (
    "spacing",
    "image_report",
    "approximate_endpoints",
)
_ALL_CHECK_NAMES = _HARD_CHECK_NAMES + _DIAGNOSTIC_CHECK_NAMES
_DEFAULT_CHECK_NAMES = _ALL_CHECK_NAMES


@dataclass(frozen=True)
class IntervalSampling:
    """Progress spacing and extra path-evaluation budget for interval contacts.

    ``max_step`` is a distance in normalized path progress. The sampler seeks
    at least one interior point per stored interval and subdivides further
    until successive samples are within this spacing. ``max_evaluations``
    counts off-node requests, including those that fail to evaluate.
    """

    max_step: float
    max_evaluations: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_step, (bool, np.bool_))
            or not isinstance(self.max_step, Real)
            or not 0 < self.max_step <= 1
        ):
            raise KinematicError("interval max_step must be in (0, 1]")
        if (
            isinstance(self.max_evaluations, (bool, np.bool_))
            or not isinstance(self.max_evaluations, Integral)
            or self.max_evaluations < 0
        ):
            raise KinematicError(
                "interval max_evaluations must be a nonnegative integer"
            )
        object.__setattr__(self, "max_step", float(self.max_step))
        object.__setattr__(self, "max_evaluations", int(self.max_evaluations))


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
        summary = {
            "accepted": self.accepted,
            "status": self.status,
            "certificate": self.certificate,
            "endpoint_scope": self.provenance.get("endpoint_scope", "unspecified"),
            "contact_screen": deepcopy(self.provenance.get("contact_screen", {})),
            "approximate_endpoint_residual_verification": dict(
                self.provenance.get("approximate_endpoint_residual_verification", {})
            ),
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
        if "interval_sampling" in self.provenance:
            summary["interval_sampling"] = deepcopy(
                self.provenance["interval_sampling"]
            )
        return summary

    def summary(self) -> str:
        """Multi-line report, one line per check plus the verdict."""
        lines = [
            f"PathValidationReport(accepted={self.accepted}, "
            f"status={self.status}, certificate={self.certificate}, "
            f"frames={self.n_frames})"
        ]
        lines.extend(f"  {check.summary()}" for check in self.checks)
        if (sampling := self.provenance.get("interval_sampling")) is not None:
            lines.append(
                f"  interval sampling: {sampling['status']}, "
                f"{sampling['evaluations']} extra evaluations, "
                f"{len(sampling['unchecked_intervals'])} incomplete intervals"
            )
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
    from ..kinematics.contact_policy import ContactPolicy

    if isinstance(contact_screen, ContactPolicy):
        return (
            contact_screen.default_min_separation_A,
            contact_screen.graph_distance_exclusion or 0,
            "ContactPolicy",
        )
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
        if (
            isinstance(raw["min_separation_A"], (bool, np.bool_))
            or value is None
            or value < 0.0
        ):
            raise KinematicError(
                "contact_screen['min_separation_A'] must be a finite "
                "non-negative number in Angstrom"
            )
        threshold = value
        source = "contact_screen['min_separation_A']"
    if "graph_distance_exclusion" in raw:
        value = _scalar(raw["graph_distance_exclusion"])
        if (
            isinstance(raw["graph_distance_exclusion"], (bool, np.bool_))
            or value is None
            or value < 0.0
            or float(value) != int(value)
        ):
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


def _reconstructed_view(
    model: "KinematicModel", state: KinematicState, positions: np.ndarray
) -> Any:
    """Materialise one frame and read its identity back through ``structure_view``."""
    from ase import Atoms

    from ..constants.config import KEY_ATOM_ID
    from ..kinematics.decomposition import structure_view
    from ..structures._chemistry_metadata import CHEMISTRY_INFO_KEY

    lattice = current_lattice(model, state)
    template = model.view.structure
    if isinstance(template, Atoms) and CHEMISTRY_INFO_KEY in template.info:
        # Preserve the explicit ASE partition and flat order: the components
        # can be interleaved, whereas a temporary MolecularCrystal groups its
        # molecules in component order. ``structure_view`` independently
        # revalidates the metadata, IDs, elements and graph on this copy.
        atoms = template.copy()
        atoms.set_positions(positions)
        if lattice is not None:
            atoms.set_cell(lattice, scale_atoms=False)
        atoms.set_pbc(model.pbc)
        return structure_view(atoms)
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

    The shift is ``floor(u)`` on periodic axes and zero on non-periodic axes,
    for the stored **unwrapped** fractional root translation ``u``: the lattice
    translation that wraps the stored unwrapped translation back into the cell.
    A reference state whose molecule lies inside the cell therefore reports all
    zeros, and the image shift introduced by another state relative to that
    reference is ``report[root] - reference_report[root]``.
    :func:`validate_kinematic_path`'s ``image_report`` check reports exactly
    that reference-relative shift, per root and per sample, whenever it differs.

    A root that sits on a cell face is a genuine boundary case: its fractional
    coordinate is an integer up to round-off, so a plain floor would flip
    between the two neighbouring cells whenever the last bits of the
    coordinate change sign. Components within :data:`IMAGE_FACE_TOLERANCE` of an
    integer are therefore reported in the cell they round to, which keeps the
    report stable without changing any physical statement.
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
        report[slot.body_id] = tuple(
            int(np.floor(fractional[axis] + IMAGE_FACE_TOLERANCE))
            if model.pbc[axis]
            else 0
            for axis in range(3)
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
            view = _reconstructed_view(model, states[index], array)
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
                if not model.pbc[axis]:
                    continue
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


def _declares_image_offsets(constraints: Sequence[Any]) -> bool:
    """True when any supplied constraint declares a non-zero integer image."""
    for constraint in constraints:
        shift = getattr(constraint, "image_shift", None)
        if shift is not None and any(int(value) != 0 for value in shift):
            return True
        shifts = getattr(constraint, "image_shifts", None) or ()
        if any(any(int(value) != 0 for value in item) for item in shifts):
            return True
    return False


def _check_constraint_satisfaction(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    constraints: Sequence[Any],
    evaluation_errors: list[Any] | None = None,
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
    lattice_note = (
        "; declared image offsets are evaluated on the state lattice (m @ L(q))"
        if _declares_image_offsets(constraints)
        else ""
    )
    for index, state in enumerate(states):
        for constraint in constraints:
            try:
                (report,) = constraint_residuals(model, state, (constraint,))
            except NotImplementedError as exc:
                if evaluation_errors is not None:
                    evaluation_errors.append(constraint)
                messages.append(
                    f"sample {index}: a constraint could not be evaluated ({exc})"
                )
                continue
            except Exception as exc:  # noqa: BLE001 - reported, never raised
                if evaluation_errors is not None:
                    evaluation_errors.append(constraint)
                messages.append(f"sample {index}: constraint evaluation failed ({exc})")
                continue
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
            detail=("; ".join(messages[:3]) or "no constraint residual was evaluated")
            + lattice_note,
        )
    metrics, tolerance, units, label, index = worst
    detail = (
        f"{len(constraints)} constraint(s) evaluated at {len(states)} samples; "
        f"worst residual {label} = {metrics:.3e} {units} (tol {tolerance:.1e} {units})"
    )
    if messages:
        detail = "; ".join([*messages[:3], detail])
    detail += lattice_note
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


@dataclass(frozen=True)
class _ContinuationMetadata:
    """Continuation data needed for independent validation, never solver reports."""

    required: bool
    errors: tuple[str, ...] = ()
    constraints: tuple[Any, ...] = ()
    scheduled_targets: tuple[np.ndarray, ...] = ()


def _continuation_metadata(
    path: Any, model: "KinematicModel", lambdas: np.ndarray
) -> _ContinuationMetadata:
    """Validate required schedule/problem metadata and snapshot its targets."""
    from ..kinematics._task_contracts import missing_scheduled_bond_tasks
    from ..kinematics.continuation import ContinuationPath

    schedule = getattr(path, "schedule", None)
    problem = getattr(path, "problem", None)
    selected = getattr(path, "task_index", None)
    provenance = getattr(path, "provenance", None)
    required = (
        isinstance(path, ContinuationPath)
        or getattr(path, "source", None) == "constrained_sampled"
        or (
            isinstance(provenance, Mapping)
            and provenance.get("method") == "predictor_corrector"
        )
        or selected is not None
        or (problem is not None and hasattr(problem, "tasks"))
        or (
            schedule is not None
            and callable(getattr(schedule, "value", None))
            and hasattr(schedule, "observable")
        )
    )
    if not required:
        return _ContinuationMetadata(False)

    errors: list[str] = []
    constraints: tuple[Any, ...] = ()
    tasks: tuple[Any, ...] = ()
    if problem is None:
        errors.append("continuation problem is missing")
    else:
        if getattr(problem, "model", None) is not model:
            errors.append("continuation problem and path use different models")
        valid_constraints: list[Any] = []
        try:
            raw_constraints = problem.constraints
            if raw_constraints is None or isinstance(raw_constraints, (str, bytes)):
                raise TypeError("expected a constraint sequence")
            for index, item in enumerate(raw_constraints):
                try:
                    valid = (
                        callable(getattr(item, "residual", None))
                        and callable(getattr(item, "labels", None))
                        and all(
                            hasattr(item, name)
                            for name in ("name", "kind", "units", "tolerances")
                        )
                    )
                except Exception:  # noqa: BLE001 - malformed metadata is reported
                    valid = False
                if not valid:
                    errors.append(
                        f"continuation problem constraints entry {index} is invalid"
                    )
                else:
                    valid_constraints.append(item)
        except Exception as exc:  # noqa: BLE001 - validation reports malformed metadata
            errors.append(f"continuation problem constraints are invalid: {exc}")
        constraints = tuple(valid_constraints)
        try:
            raw_tasks = problem.tasks
            if raw_tasks is None or isinstance(raw_tasks, (str, bytes)):
                raise TypeError("expected a task sequence")
            tasks = tuple(raw_tasks)
            for task in tasks:
                observable = task.observable
                if (
                    task.mode not in {"hard", "soft", "diagnostic"}
                    or not callable(getattr(observable, "value", None))
                    or not callable(getattr(observable, "residual", None))
                ):
                    raise ValueError("invalid observable task")
                target = np.asarray(task.target, dtype=float).reshape(-1)
                tolerance = np.asarray(task.tolerance, dtype=float).reshape(-1)
                if (
                    not target.size
                    or not tolerance.size
                    or not np.isfinite(target).all()
                    or not np.isfinite(tolerance).all()
                    or np.any(tolerance < 0)
                ):
                    raise ValueError("invalid task target or tolerance")
        except (AttributeError, TypeError, ValueError) as exc:
            errors.append(f"continuation problem tasks are invalid: {exc}")
            tasks = ()

    if schedule is None:
        errors.append("continuation schedule is missing")
    elif not callable(getattr(schedule, "value", None)) or not hasattr(
        schedule, "observable"
    ):
        errors.append("continuation schedule is invalid")
    if (
        isinstance(selected, bool)
        or not isinstance(selected, (int, np.integer))
        or selected < 0
        or selected >= len(tasks)
    ):
        errors.append("scheduled task selection is invalid")
    elif schedule is not None:
        task = tasks[selected]
        if task.observable is not getattr(schedule, "observable", None):
            errors.append("scheduled observable differs from its task")
        if task.mode != "hard":
            errors.append("the scheduled continuation task is not hard")

    if tasks:
        try:
            missing = missing_scheduled_bond_tasks(model, tasks)
            if missing:
                errors.append(f"scheduled ring is missing hard bond tasks: {missing}")
        except (AttributeError, TypeError, ValueError) as exc:
            errors.append(f"scheduled bond task metadata is invalid: {exc}")

    targets: list[np.ndarray] = []
    if not errors:
        expected_shape = (
            np.asarray(tasks[selected].target, dtype=float).reshape(-1).shape
        )
        for index, progress in enumerate(lambdas):
            try:
                target = np.asarray(
                    schedule.value(float(progress)), dtype=float
                ).reshape(-1)
                if target.shape != expected_shape or not np.isfinite(target).all():
                    raise ValueError("target shape or values are invalid")
                targets.append(target.copy())
            except Exception as exc:  # noqa: BLE001 - validation reports malformed schedules
                errors.append(
                    f"schedule at sample {index} could not be evaluated: {exc}"
                )
                break
    return _ContinuationMetadata(required, tuple(errors), constraints, tuple(targets))


def _check_scheduled_targets(
    path: Any,
    model: "KinematicModel",
    states: Sequence[KinematicState],
    lambdas: np.ndarray,
    metadata: _ContinuationMetadata,
) -> PathCheck:
    """Independently evaluate a continuation's scheduled observable at every sample."""
    schedule = getattr(path, "schedule", None)
    problem = getattr(path, "problem", None)
    selected = getattr(path, "task_index", None)
    if metadata.errors:
        return PathCheck(
            "scheduled_targets",
            CHECK_KIND_HARD,
            False,
            float("nan"),
            "observable units",
            None,
            detail="; ".join(metadata.errors),
        )
    if schedule is None or problem is None or selected is None:
        if (getattr(model, "provenance", {}) or {}).get(
            "ring_bond_policy"
        ) == "scheduled":
            return PathCheck(
                "scheduled_targets",
                CHECK_KIND_HARD,
                False,
                float("nan"),
                "observable units",
                None,
                detail="scheduled ring requires explicit per-bond target tasks",
            )
        return PathCheck(
            "scheduled_targets",
            CHECK_KIND_DIAGNOSTIC,
            True,
            0.0,
            "dimensionless",
            None,
            detail="no scheduled observable task supplied",
        )
    from ..kinematics.observables import GeometrySnapshot

    try:
        tasks = tuple(problem.tasks)
        if (
            isinstance(selected, bool)
            or not isinstance(selected, (int, np.integer))
            or selected < 0
        ):
            raise IndexError("invalid scheduled task index")
        task = tasks[selected]
    except (IndexError, TypeError, AttributeError):
        return PathCheck(
            "scheduled_targets",
            CHECK_KIND_HARD,
            False,
            float("nan"),
            "observable units",
            None,
            detail="scheduled task selection is invalid",
        )
    if task.observable is not schedule.observable:
        return PathCheck(
            "scheduled_targets",
            CHECK_KIND_HARD,
            False,
            float("nan"),
            "observable units",
            None,
            detail="scheduled observable differs from its task",
        )
    if task.mode != "hard":
        return PathCheck(
            "scheduled_targets",
            CHECK_KIND_HARD,
            False,
            float("nan"),
            "observable units",
            None,
            detail="the scheduled continuation task is not hard",
        )
    if problem.model is not model:
        return PathCheck(
            "scheduled_targets",
            CHECK_KIND_HARD,
            False,
            float("nan"),
            "observable units",
            None,
            detail="scheduled problem and path use different models",
        )
    from ..kinematics._task_contracts import missing_scheduled_bond_tasks

    try:
        missing = missing_scheduled_bond_tasks(model, tasks)
    except (ValueError, TypeError) as exc:
        return PathCheck(
            "scheduled_targets",
            CHECK_KIND_HARD,
            False,
            float("nan"),
            "observable units",
            None,
            detail=str(exc),
        )
    if missing:
        return PathCheck(
            "scheduled_targets",
            CHECK_KIND_HARD,
            False,
            float("nan"),
            "observable units",
            None,
            detail=f"scheduled ring is missing hard bond tasks: {missing}",
        )
    worst = -float("inf")
    worst_value = 0.0
    worst_tolerance = 0.0
    worst_index = None
    unit = "observable units"
    failures = []
    for index, state in enumerate(states):
        try:
            geometry = GeometrySnapshot.from_state(model, state)
        except Exception as exc:  # noqa: BLE001 - validation must report failures
            failures.append(f"sample {index} geometry could not be checked: {exc}")
            continue
        for task_index, item in enumerate(tasks):
            if item.mode != "hard":
                continue
            label = item.name or type(item.observable).__name__
            try:
                value = np.asarray(
                    item.observable.value(geometry), dtype=float
                ).reshape(-1)
                target = np.asarray(
                    metadata.scheduled_targets[index]
                    if task_index == selected
                    else item.target,
                    dtype=float,
                ).reshape(-1)
                residual = np.abs(
                    np.asarray(
                        item.observable.residual(value, target), dtype=float
                    ).reshape(-1)
                )
                tolerance = np.broadcast_to(
                    np.asarray(item.tolerance, dtype=float).reshape(-1), residual.shape
                )
                if (
                    not np.isfinite(residual).all()
                    or not np.isfinite(tolerance).all()
                    or np.any(tolerance < 0)
                ):
                    raise ValueError("non-finite residual or invalid tolerance")
                excess = residual - tolerance
                component = int(np.argmax(excess))
                if excess[component] > worst:
                    worst = float(excess[component])
                    worst_value = float(residual[component])
                    worst_tolerance = float(tolerance[component])
                    worst_index = index
                    units = tuple(getattr(item.observable, "units", ()))
                    unit = (
                        str(units[component])
                        if len(units) == residual.size
                        else "observable units"
                    )
                if np.any(excess > 0.0):
                    failures.append(
                        f"sample {index}: hard task {label} exceeds its tolerance"
                    )
            except Exception as exc:  # noqa: BLE001 - validation must report failures
                failures.append(
                    f"sample {index}: hard task {label} could not be checked: {exc}"
                )
    detail = (
        "; ".join(failures[:3])
        if failures
        else f"all hard tasks re-evaluated at {len(states)} samples"
    )
    return PathCheck(
        "scheduled_targets",
        CHECK_KIND_HARD,
        not failures,
        worst_value,
        unit,
        worst_tolerance,
        worst_index,
        detail,
    )


def _check_severe_overlap(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    positions: Sequence[np.ndarray | None],
) -> PathCheck:
    """Check all atom/image pairs against the shared hard-clash radii rule."""
    from ..kinematics._contact_geometry import severe_overlap_report

    worst_margin = float("inf")
    worst_distance = float("inf")
    worst_limit = 0.0
    worst_index = None
    worst_pair = None
    failures = []
    for index, array in enumerate(positions):
        if array is None or not np.isfinite(array).all():
            failures.append(f"sample {index}: positions unavailable or non-finite")
            continue
        try:
            result = severe_overlap_report(model, states[index], array)
            if result["minimum_margin_A"] < worst_margin:
                worst_margin = result["minimum_margin_A"]
                worst_distance = result["distance_A"]
                worst_limit = result["limit_A"]
                worst_index, worst_pair = index, result["pair"]
        except Exception as exc:  # noqa: BLE001 - failed validation is reported
            failures.append(f"sample {index}: overlap check failed: {exc}")
    passed = not failures and worst_margin >= 0.0
    if worst_pair is not None:
        first, second, offset = worst_pair
        detail = (
            f"closest hard-clash margin for {model.atom_ids[first]}-{model.atom_ids[second]} "
            f"image {offset}: {worst_distance:.3e} A (minimum {worst_limit:.3e} A); "
            "all pairs checked, including graph-excluded pairs"
        )
    else:
        detail = "no atom/image pair requires a hard-clash check"
    if failures:
        detail = "; ".join([*failures[:3], detail])
    return PathCheck(
        "severe_overlap",
        CHECK_KIND_HARD,
        passed,
        worst_distance,
        "A",
        worst_limit,
        worst_index,
        detail,
    )


@dataclass(frozen=True)
class _ContactObservation:
    sample_index: int
    atom_ids: tuple[str, str]
    image: tuple[int, int, int]
    distance_A: float
    threshold_A: float

    @property
    def margin_A(self) -> float:
        return self.distance_A - self.threshold_A


@dataclass(frozen=True)
class _ContactScan:
    check: PathCheck
    worst: _ContactObservation | None = None
    errors: Mapping[int, str] = field(default_factory=dict)


def _check_periodic_contact(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    positions: Sequence[np.ndarray | None],
    threshold: float,
    exclusion: int,
    source: str,
    policy: Any,
) -> _ContactScan:
    """Authoritative equal-and-opposite contact screen on the flat atom list.

    Every sample is screened on its own **state** lattice: the minimum-image
    image vectors are ``m @ L(q)`` with ``L(q)`` from
    :func:`~molcrys_kit.kinematics.forward.current_lattice`, so a path whose
    bounded cell-strain slot shrinks the cell is never screened against the
    reference cell. A model without a cell slot reports its reference lattice,
    which is exactly the fixed-cell case.
    """
    from ..kinematics._contact_geometry import nearest_allowed_image

    periodic = bool(np.any(periodic_mask(model.pbc)))
    excluded = _excluded_pairs(model, exclusion)
    pairs = [
        (left, right)
        for left in range(model.view.n_atoms)
        for right in range(left if periodic else left + 1, model.view.n_atoms)
        if (left, right) not in policy.excluded_pairs
        and (periodic or (left, right) not in excluded)
    ]
    lattice_note = (
        "minimum images use each sample's state lattice L(q)"
        if periodic
        else "no periodic axis; separations are raw Cartesian distances"
    )
    sampled_only = (
        "clearance is certified at the sampled frames only, never continuously"
    )
    if not pairs:
        return _ContactScan(
            PathCheck(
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
                    f"{threshold:.4f} A from {source}; {lattice_note}; {sampled_only}"
                ),
            )
        )
    worst: _ContactObservation | None = None
    coincidence: _ContactObservation | None = None
    messages: dict[int, str] = {}
    overrides: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for first, second, offset in policy.image_thresholds:
        if (first, second) in excluded and not any(offset):
            continue
        shifts = overrides.setdefault((first, second), [])
        shifts.append(offset)
        if first == second:
            shifts.append(tuple(-value for value in offset))
    for index, array in enumerate(positions):
        if array is None or not np.isfinite(array).all():
            messages[index] = "positions unavailable or non-finite"
            continue
        try:
            lattice = current_lattice(model, states[index])
            if lattice is None and periodic:
                messages[index] = (
                    "a periodic model reported no state lattice; "
                    "minimum-image separations were not evaluated"
                )
                continue
            candidates = []
            for left, right in pairs:
                delta = array[left] - array[right]
                pair = left, right
                ignored = tuple(
                        candidate
                        for first, second, offset in policy.excluded_images
                        if (first, second) == pair
                        for candidate in (
                            (offset, tuple(-value for value in offset))
                            if left == right
                            else (offset,)
                        )
                )
                explicit = overrides.get(pair, ())
                ordinary = nearest_allowed_image(
                    delta, lattice, model.pbc, exclude_zero=(left == right or pair in excluded),
                    excluded_offsets=(*ignored, *explicit),
                )
                ids = model.atom_ids[left], model.atom_ids[right]
                if ordinary is not None:
                    distance, offset = ordinary
                    candidates.append(_ContactObservation(index, ids, offset, distance, policy.threshold(*pair)))
                for offset in explicit:
                    displacement = delta if lattice is None else delta + np.asarray(offset) @ lattice
                    distance = float(np.linalg.norm(displacement))
                    candidates.append(_ContactObservation(index, ids, offset, distance, policy.threshold(*pair, offset)))
        except (
            KinematicError,
            ValueError,
            np.linalg.LinAlgError,
            OverflowError,
        ) as exc:
            messages[index] = f"periodic images could not be evaluated ({exc})"
            continue
        if any(np.isnan(item.distance_A) for item in candidates):
            messages[index] = "non-finite pair separation"
            continue
        if not candidates:
            continue
        observation = min(candidates, key=lambda item: item.margin_A)
        if coincidence is None:
            coincidence = next((item for item in candidates if item.distance_A <= COINCIDENCE_TOLERANCE_A), None)
        if worst is None or observation.margin_A < worst.margin_A:
            worst = observation
    screened = f"{len(pairs)} atom pairs including allowed periodic images screened"
    exclusion_note = (
        f"zero-image pairs within {exclusion} bonds excluded; other images retained"
        if exclusion > 0
        else "no bond-graph exclusion requested"
    )
    if coincidence is not None:
        labels = coincidence.atom_ids
        check = PathCheck(
            name="periodic_contact",
            kind=CHECK_KIND_HARD,
            passed=False,
            worst_value=coincidence.distance_A,
            units="A",
            tolerance=threshold,
            sample_index=coincidence.sample_index,
            detail=(
                f"coincidence: atoms {labels[0]} and {labels[1]} are "
                f"{coincidence.distance_A:.3e} A apart at sample {coincidence.sample_index} "
                f"(coincidence tolerance {COINCIDENCE_TOLERANCE_A:g} A); "
                f"{screened} ({exclusion_note}, threshold {threshold:.4f} A "
                f"from {source}); {lattice_note}; {sampled_only}"
            ),
        )
        return _ContactScan(check, coincidence, messages)
    passed = not messages and (worst is None or worst.margin_A >= 0.0)
    if messages:
        first_messages = list(messages.items())[:3]
        detail = "; ".join(
            [
                *(f"sample {index}: {message}" for index, message in first_messages),
                f"{screened} ({exclusion_note}); {lattice_note}; {sampled_only}",
            ]
        )
    elif worst is not None:
        labels = worst.atom_ids
        detail = (
            f"closest screened pair {labels[0]}-{labels[1]} at sample "
            f"{worst.sample_index}, image {worst.image}, is {worst.distance_A:.3e} A apart; "
            f"{screened} ({exclusion_note}, threshold {worst.threshold_A:.4f} A from {source}); "
            f"{lattice_note}; {sampled_only}"
        )
    else:  # pragma: no cover - defensive
        detail = f"{screened} ({exclusion_note}); {sampled_only}"
    check = PathCheck(
        name="periodic_contact",
        kind=CHECK_KIND_HARD,
        passed=passed,
        worst_value=worst.distance_A if worst is not None else float("inf"),
        units="A",
        tolerance=worst.threshold_A if worst is not None else threshold,
        sample_index=worst.sample_index if worst is not None else None,
        detail=detail,
    )
    return _ContactScan(check, worst, messages)


def _interval_mesh(
    lambdas: np.ndarray, sampling: IntervalSampling
) -> list[tuple[int, float]]:
    """Check each stored interval before refining the widest remaining gaps."""
    knots = lambdas.tolist()
    pending = [
        (0, left - right, index, left, right)
        for index, (left, right) in enumerate(zip(knots[:-1], knots[1:]))
    ]
    heapify(pending)
    mesh: list[tuple[int, float]] = []
    while pending and len(mesh) < sampling.max_evaluations:
        _, _, index, left, right = heappop(pending)
        midpoint = left + (right - left) / 2
        if not left < midpoint < right:
            continue
        mesh.append((index, midpoint))
        for start, stop in ((left, midpoint), (midpoint, right)):
            if stop - start > sampling.max_step:
                heappush(pending, (1, start - stop, index, start, stop))
    return mesh


def _check_interval_contacts(
    path: Any,
    model: "KinematicModel",
    lambdas: np.ndarray,
    sampling: IntervalSampling,
    threshold: float,
    exclusion: int,
    source: str,
    policy: Any,
) -> tuple[PathCheck | None, dict[str, Any]]:
    evaluate = getattr(path, "evaluate", None)
    if not callable(evaluate):
        raise KinematicError(
            "interval sampling requires a path with evaluate(progress)"
        )

    mesh = _interval_mesh(lambdas, sampling)
    evaluated = []
    states = []
    positions = []
    errors: dict[tuple[int, float], str] = {}
    for interval, progress in mesh:
        try:
            state = evaluate(progress)
            xyz = np.asarray(model.forward(state), dtype=float)
            if xyz.shape != (len(model.atom_ids), 3) or not np.isfinite(xyz).all():
                raise KinematicError("forward positions are unavailable or non-finite")
        except Exception as exc:  # noqa: BLE001 - evaluation failures are reported
            errors[interval, progress] = f"{type(exc).__name__}: {exc}"
            continue
        evaluated.append((interval, progress))
        states.append(state)
        positions.append(xyz)

    scan = _check_periodic_contact(
        model, states, positions, threshold, exclusion, source, policy
    )
    errors.update({evaluated[index]: reason for index, reason in scan.errors.items()})
    checked = [[] for _ in range(len(lambdas) - 1)]
    for interval, progress in sorted(evaluated):
        if (interval, progress) not in errors:
            checked[interval].append(progress)
    failed_intervals = {interval for interval, _ in errors}
    unchecked = []
    for index, (left, right, points) in enumerate(
        zip(lambdas[:-1], lambdas[1:], checked)
    ):
        max_gap = float(np.max(np.diff([left, *points, right])))
        if not points or max_gap > sampling.max_step or index in failed_intervals:
            unchecked.append(
                {
                    "interval_index": index,
                    "start": float(left),
                    "end": float(right),
                    "max_sample_gap": max_gap,
                }
            )

    worst = scan.worst
    witness = None
    violated = False
    if worst is not None:
        interval, progress = evaluated[worst.sample_index]
        witness = {
            "progress": progress,
            "interval_index": interval,
            "atom_ids": worst.atom_ids,
            "image": worst.image,
            "distance_A": worst.distance_A,
            "threshold_A": worst.threshold_A,
            "margin_A": worst.margin_A,
        }
        violated = worst.margin_A < 0 or worst.distance_A <= COINCIDENCE_TOLERANCE_A
    check = None
    if violated or not unchecked:
        detail = (
            f"worst sampled contact at progress {witness['progress']:.16g}, "
            f"atoms {worst.atom_ids}, image {worst.image}"
            if worst is not None
            else "no eligible atom/image pair was found at the sampled points"
        )
        check = PathCheck(
            name="interval_contact",
            kind=CHECK_KIND_HARD,
            passed=not violated,
            worst_value=scan.check.worst_value,
            units="A",
            tolerance=worst.threshold_A if worst is not None else threshold,
            detail=detail,
        )
    return check, {
        **asdict(sampling),
        "status": "violated" if violated else "incomplete" if unchecked else "sampled",
        "coverage_complete": not unchecked,
        "evaluations": len(mesh),
        "sampled_progress": [progress for points in checked for progress in points],
        "unchecked_intervals": unchecked,
        "evaluation_failures": [
            {"interval_index": interval, "progress": progress, "reason": reason}
            for (interval, progress), reason in sorted(errors.items())
        ],
        "worst_contact": witness,
    }


def _check_state_bounds(
    model: "KinematicModel", states: Sequence[KinematicState]
) -> PathCheck:
    """Check the same joint, mode and strain bounds used by fitting and optimization."""
    from ..kinematics._feasibility import BOUND_TOLERANCE, state_bound_violations

    found = [
        (index, key, excess)
        for index, state in enumerate(states)
        for key, excess in state_bound_violations(model, state)
    ]
    if found:
        index, key, excess = max(found, key=lambda item: item[2])
        return PathCheck(
            "state_bounds",
            CHECK_KIND_HARD,
            False,
            excess,
            "coordinate units",
            BOUND_TOLERANCE,
            index,
            f"declared bound violated at sample {index}: {key}, excess {excess:.3e}",
        )
    return PathCheck(
        "state_bounds",
        CHECK_KIND_HARD,
        True,
        0.0,
        "coordinate units",
        BOUND_TOLERANCE,
        detail="all declared joint, mode and cell strain norm bounds satisfied",
    )


def _check_endpoint_cells(
    model: "KinematicModel", states: Sequence[KinematicState]
) -> PathCheck:
    """Compare both complete pair endpoints' PBC and lattices with the states."""
    lattices = getattr(model, "pair_lattices", {})
    periodicities = getattr(model, "pair_pbc", {})
    if not lattices and not periodicities:
        return PathCheck(
            "endpoint_cell",
            CHECK_KIND_DIAGNOSTIC,
            True,
            0.0,
            "relative",
            None,
            detail="no complete pair cell targets supplied",
        )
    worst = 0.0
    worst_index = None
    problems = []
    for key, index in (("initial", 0), ("final", len(states) - 1)):
        target_pbc = periodicities.get(key)
        if target_pbc is None or tuple(target_pbc) != tuple(model.pbc):
            problems.append(f"{key} pbc differs from the model or is missing")
        if key not in lattices:
            problems.append(f"{key} lattice target metadata is missing")
            continue
        target = lattices.get(key)
        try:
            achieved = current_lattice(model, states[index])
        except Exception as exc:  # noqa: BLE001 - report invalid endpoints
            problems.append(f"{key} state lattice could not be evaluated: {exc}")
            continue
        if (target is None) != (achieved is None):
            problems.append(f"{key} lattice is missing from the model or target")
        elif target is not None:
            value = _relative_lattice_residual(achieved, target, model.view.lattice)
            if not np.isfinite(value):
                problems.append(f"{key} lattice residual is non-finite")
            elif value > worst:
                worst, worst_index = value, index
    if worst > CELL_STRAIN_REL_TOL:
        problems.append(f"cell residual {worst:.3e} exceeds {CELL_STRAIN_REL_TOL:.1e}")
    return PathCheck(
        "endpoint_cell",
        CHECK_KIND_HARD,
        not problems,
        worst,
        "relative",
        CELL_STRAIN_REL_TOL,
        worst_index,
        "; ".join(problems) if problems else "endpoint PBC and lattices match",
    )


def _check_endpoints(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    positions: Sequence[np.ndarray | None],
    tolerances: KinematicTolerances,
) -> PathCheck:
    """Endpoint reconstruction against the model's mapped pair targets.

    Severity follows the declared endpoint policy: ``strict_rigid`` and
    ``bounded_flexibility`` both promise accurate endpoints *under the declared
    model*, so their residual is compared with ``tolerances.fit_position_A`` as
    a **hard** check; only an explicitly ``bounded_approximation`` model may be
    inexact, and its residual is reported as a diagnostic together with the
    actual reconstructed endpoints and their residual against the original
    targets.

    ``model.pair_targets["initial"]``/``["final"]`` are compared directly with
    the forward-kinematics positions of the stored endpoints, i.e. the check
    relies on ``KinematicModel.from_structure_pair`` storing both targets in
    ``model.atom_ids`` order. No re-permutation is applied here.
    """
    targets = getattr(model, "pair_targets", None)
    if targets is None:
        targets = {}
    policy = getattr(model, "endpoint_policy", None)
    if not isinstance(targets, Mapping):
        return PathCheck(
            name="endpoints",
            kind=CHECK_KIND_HARD,
            passed=False,
            worst_value=float("nan"),
            units="A",
            tolerance=tolerances.fit_position_A,
            detail="the model endpoint position targets are not a mapping",
        )
    if not targets:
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
    if "initial" not in targets or "final" not in targets:
        return PathCheck(
            name="endpoints",
            kind=CHECK_KIND_HARD,
            passed=False,
            worst_value=float("nan"),
            units="A",
            tolerance=tolerances.fit_position_A,
            detail="the model has incomplete endpoint position targets",
        )
    residuals: list[tuple[str, float, int]] = []
    for key, index in (("initial", 0), ("final", len(positions) - 1)):
        try:
            target = np.asarray(targets[key], dtype=float)
        except (TypeError, ValueError):
            residuals.append((key, float("nan"), index))
            continue
        achieved = positions[index]
        if (
            achieved is None
            or achieved.shape != target.shape
            or not np.isfinite(achieved).all()
            or not np.isfinite(target).all()
        ):
            residuals.append((key, float("nan"), index))
            continue
        try:
            displacement = _position_displacements(
                model, states[index], achieved, target
            )
        except (KinematicError, ValueError, np.linalg.LinAlgError):
            residuals.append((key, float("nan"), index))
            continue
        residuals.append(
            (key, float(np.linalg.norm(displacement, axis=1).max()), index)
        )
    worst_key, worst_value, worst_index = max(
        residuals, key=lambda entry: entry[1] if np.isfinite(entry[1]) else float("inf")
    )
    if not np.isfinite(worst_value):
        return PathCheck(
            name="endpoints",
            kind=CHECK_KIND_HARD,
            passed=False,
            worst_value=worst_value,
            units="A",
            tolerance=tolerances.fit_position_A,
            sample_index=worst_index,
            detail=f"{worst_key} endpoint is unavailable or non-finite",
        )
    policy_name = str(getattr(policy, "value", policy if policy is not None else "?"))
    achieved_text = ", ".join(f"{key} = {value:.3e} A" for key, value, _ in residuals)
    # Only an explicitly approximate model may be inexact; an undeclared policy
    # cannot claim that exemption, so anything else is compared hard.
    hard = policy_name != EndpointPolicy.BOUNDED_APPROXIMATION.value
    if hard:
        return PathCheck(
            name="endpoints",
            kind=CHECK_KIND_HARD,
            passed=worst_value <= tolerances.fit_position_A,
            worst_value=worst_value,
            units="A",
            tolerance=tolerances.fit_position_A,
            sample_index=worst_index,
            detail=(
                f"{policy_name} policy: endpoints are promised accurate under "
                "the declared model, so forward kinematics at the stored "
                "endpoints is compared with model.pair_targets (atom-id order); "
                f"worst endpoint {worst_key} at sample {worst_index} = "
                f"{worst_value:.3e} A (tol {tolerances.fit_position_A:.1e} A); "
                f"{achieved_text}"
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
            f"{policy_name} policy: the model is explicitly approximate, so the "
            "actual reconstructed endpoints (forward kinematics at the stored "
            "samples) and their residual against the original targets are "
            f"reported, never rejected and never snapped; worst endpoint "
            f"{worst_key} at sample {worst_index}: {achieved_text} "
            f"(fit_position_A {tolerances.fit_position_A:.1e} A is "
            "informational for this policy)"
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


@dataclass(frozen=True)
class _ApproximateAssessment:
    check: PathCheck
    incomplete: tuple[str, ...] = ()
    residual_verification: Mapping[str, str] = field(default_factory=dict)


def _check_approximate_endpoints(
    approximate: bool,
    model: "KinematicModel",
    states: Sequence[KinematicState],
    lambdas: np.ndarray,
    positions: Sequence[np.ndarray | None],
    actual_endpoints: Any,
    endpoint_residuals: Any,
    tolerances: KinematicTolerances,
) -> _ApproximateAssessment:
    """Check approximation metadata against FK and any saved mapped targets."""
    if not approximate:
        return _ApproximateAssessment(
            PathCheck(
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
        )

    incomplete: list[str] = []
    failures: list[str] = []
    verification = {"initial": "unavailable", "final": "unavailable"}
    if not isinstance(actual_endpoints, Mapping):
        incomplete.append("actual endpoint coordinates are missing or invalid")
        actual_endpoints = {}
    if not isinstance(endpoint_residuals, Mapping):
        incomplete.append("endpoint residual metadata is missing or invalid")
        endpoint_residuals = {}
    targets = getattr(model, "pair_targets", None)
    if not isinstance(targets, Mapping):
        targets = {}
    residuals: dict[str, float] = {}
    for name, value in endpoint_residuals.items():
        try:
            number = _scalar(value)
        except (TypeError, ValueError):
            number = None
        if number is None or number < 0:
            incomplete.append(
                f"{name} endpoint residual is not finite and non-negative"
            )
        else:
            residuals[str(name)] = number

    shape = (len(model.atom_ids), 3)
    tolerance = float(tolerances.position_A)
    for name, index, expected_progress in (("initial", 0, 0.0), ("final", -1, 1.0)):
        achieved = positions[index]
        if name not in actual_endpoints:
            incomplete.append(f"{name} reconstructed endpoint is missing")
        else:
            try:
                actual = np.asarray(actual_endpoints[name], dtype=float)
                if actual.shape != shape or not np.isfinite(actual).all():
                    raise ValueError("expected finite coordinates in model atom order")
                if (
                    achieved is None
                    or achieved.shape != shape
                    or not np.isfinite(achieved).all()
                ):
                    raise ValueError("forward kinematics is unavailable")
                disagreement = float(np.linalg.norm(actual - achieved, axis=1).max())
                if disagreement > tolerance:
                    failures.append(f"{name} reconstructed endpoint disagrees with FK")
            except (TypeError, ValueError) as exc:
                incomplete.append(f"{name} reconstructed endpoint is invalid: {exc}")

        if name not in residuals:
            incomplete.append(f"{name} endpoint residual is missing or invalid")
            continue
        target = targets.get(name)
        if target is None:
            verification[name] = "declared_only"
            incomplete.append(
                f"{name} original target is unavailable; residual is declared only"
            )
            continue
        if abs(float(lambdas[index]) - expected_progress) > PROGRESS_TOLERANCE:
            verification[name] = "declared_only"
            incomplete.append(f"{name} sample is not at the original endpoint progress")
            continue
        try:
            target = np.asarray(target, dtype=float)
            if (
                target.shape != shape
                or not np.isfinite(target).all()
                or achieved is None
                or achieved.shape != shape
                or not np.isfinite(achieved).all()
            ):
                raise ValueError("original target or forward kinematics is invalid")
            displacements = _position_displacements(
                model, states[index], achieved, target
            )
            recomputed = float(np.linalg.norm(displacements, axis=1).max())
            if not np.isfinite(recomputed):
                raise ValueError("recomputed residual is not finite")
            if abs(recomputed - residuals[name]) > tolerance:
                verification[name] = "mismatch"
                failures.append(
                    f"{name} endpoint residual disagrees with its original target"
                )
            else:
                verification[name] = "verified"
        except (KinematicError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
            incomplete.append(f"{name} target residual could not be verified: {exc}")

    detail = (
        "path is marked approximate: the reconstructed endpoints are not the "
        f"original targets; residuals {residuals}; "
        f"residual verification {verification}; no endpoint is snapped"
    )
    if incomplete or failures:
        detail += "; " + "; ".join([*incomplete, *failures])
    check = PathCheck(
        name="approximate_endpoints",
        kind=CHECK_KIND_HARD,
        passed=not incomplete and not failures,
        worst_value=max(residuals.values()) if residuals else float("nan"),
        units="A",
        tolerance=None,
        sample_index=None,
        detail=detail,
    )
    return _ApproximateAssessment(check, tuple(incomplete), verification)


def validate_kinematic_path(
    path: Any,
    *,
    tolerances: KinematicTolerances | None = None,
    constraints: Sequence[Any] = (),
    contact_screen: Any = None,
    checks: Sequence[str] | None = None,
    interval_sampling: IntervalSampling | None = None,
) -> PathValidationReport:
    """Validate a path independently of how it was produced.

    ``path`` is any object exposing ``model``, ``states`` and ``lambdas`` (a
    :class:`~molcrys_kit.operations.kinematic_path.KinematicPath`). Validation
    re-evaluates forward kinematics, checks identity/cell/rotation contracts,
    evaluates every hard constraint at every sample, and re-runs the
    authoritative periodic distance routine on the flat atom list. An
    approximate path is accepted only after its reconstructed coordinates
    match FK and its reported residuals match the stored original targets.
    Residuals without original targets remain declared only and incomplete.

    By default all applicable checks run, including constraints carried by the
    path and any additional ``constraints``. Explicitly selecting a subset
    yields an incomplete report if an applicable hard check was omitted.

    With ``interval_sampling``, call the path's native ``evaluate(progress)``
    and screen additional points with the effective contact policy. This
    adds a sampled contact report in ``provenance['interval_sampling']`` that
    records the evaluation budget, coverage, and worst pair/image witness.
    Coverage gaps preclude acceptance. The other checks use the stored nodes.

    Every certificate is sampled: a sampled mesh can certify clearance at its
    samples, never continuous clearance, and a rejected path is never a proof
    that no path exists. ``PathCheck.certified`` therefore stays ``False``.
    """
    if interval_sampling is not None and not isinstance(
        interval_sampling, IntervalSampling
    ):
        raise KinematicError("interval_sampling must be an IntervalSampling instance")
    model, states, lambdas = _path_parts(path)
    resolved_tolerances = tolerances if tolerances is not None else model.tolerances
    if not isinstance(resolved_tolerances, KinematicTolerances):
        raise KinematicError(
            "tolerances must be a KinematicTolerances instance, got "
            f"{type(resolved_tolerances).__name__}"
        )
    _validate_tolerances(resolved_tolerances)
    requested = _resolve_checks(checks)
    requested_set = set(requested)
    from ..kinematics._feasibility import merge_model_constraints

    metadata = _continuation_metadata(path, model, lambdas)
    carried = tuple(getattr(path, "constraints", ()) or ())
    merged_constraints = merge_model_constraints(
        model, metadata.constraints, carried, constraints
    )
    carried_contact = getattr(path, "contact_policy", None)
    effective_screen = carried_contact if contact_screen is None else contact_screen
    policy_origin = (
        "caller"
        if contact_screen is not None
        else "path"
        if carried_contact is not None
        else "default"
    )
    threshold, exclusion, screen_source = _resolve_contact_screen(effective_screen)
    from ..kinematics.contact_policy import ContactPolicy

    contact_policy = (
        effective_screen
        if isinstance(effective_screen, ContactPolicy)
        else ContactPolicy(
            default_min_separation_A=threshold,
            graph_distance_exclusion=exclusion,
        )
    )
    reactive_topology = getattr(model, "reactive_topology", None)
    if reactive_topology is not None:
        reactive_topology.validate_contact_policy(contact_policy)
    bound_contact_policy = contact_policy.bind(model)
    approximate = _path_is_approximate(model, getattr(path, "approximate", False))

    positions: list[np.ndarray | None] = []
    errors: list[str | None] = []
    for state in states:
        try:
            positions.append(np.asarray(model.forward(state), dtype=float))
            errors.append(None)
        except Exception as exc:  # noqa: BLE001 - reported as a failed check
            positions.append(None)
            errors.append(f"{type(exc).__name__}: {exc}")

    approximate_assessment = None
    if "approximate_endpoints" in requested_set:
        approximate_assessment = _check_approximate_endpoints(
            approximate,
            model,
            states,
            lambdas,
            positions,
            getattr(path, "actual_endpoints", None),
            getattr(path, "endpoint_residuals", None),
            resolved_tolerances,
        )

    constraint_evaluation_errors: list[Any] = []
    builders = {
        "fk_finite": lambda: _check_fk_finite(model, states, positions, errors),
        "proper_rotations": lambda: _check_proper_rotations(model, states),
        "cell_validity": lambda: _check_cell_validity(model, states),
        "state_bounds": lambda: _check_state_bounds(model, states),
        "identity_preservation": lambda: _check_identity_preservation(
            model, states, positions
        ),
        "continuity": lambda: _check_continuity(model, states, lambdas),
        "constraint_satisfaction": lambda: _check_constraint_satisfaction(
            model, states, merged_constraints, constraint_evaluation_errors
        ),
        "scheduled_targets": lambda: _check_scheduled_targets(
            path, model, states, lambdas, metadata
        ),
        "severe_overlap": lambda: _check_severe_overlap(model, states, positions),
        "periodic_contact": lambda: (
            _check_periodic_contact(
                model,
                states,
                positions,
                threshold,
                exclusion,
                screen_source,
                bound_contact_policy,
            ).check
        ),
        "endpoints": lambda: _check_endpoints(
            model, states, positions, resolved_tolerances
        ),
        "endpoint_cell": lambda: _check_endpoint_cells(model, states),
        "spacing": lambda: _check_spacing(positions),
        "image_report": lambda: _check_image_report(model, states),
        "approximate_endpoints": lambda: approximate_assessment.check,
    }
    reported: list[PathCheck] = []
    for name in _ALL_CHECK_NAMES:
        if name not in requested_set:
            continue
        if name == "approximate_endpoints" and not approximate:
            if checks is None:
                continue
            reported.append(approximate_assessment.check)
            continue
        reported.append(builders[name]())
    interval_report = None
    if interval_sampling is not None:
        interval_check, interval_report = _check_interval_contacts(
            path,
            model,
            lambdas,
            interval_sampling,
            threshold,
            exclusion,
            screen_source,
            bound_contact_policy,
        )
        if interval_check is not None:
            reported.append(interval_check)
    check_tuple = tuple(reported)
    passed = all(check.passed for check in check_tuple if check.kind == CHECK_KIND_HARD)
    required = set(_HARD_CHECK_NAMES)
    if approximate:
        required.add("approximate_endpoints")
    if not merged_constraints:
        required.discard("constraint_satisfaction")
    scheduled = getattr(path, "schedule", None)
    problem = getattr(path, "problem", None)
    selected = getattr(path, "task_index", None)
    if not metadata.required and (
        scheduled is None or problem is None or selected is None
    ):
        if (getattr(model, "provenance", {}) or {}).get(
            "ring_bond_policy"
        ) != "scheduled":
            required.discard("scheduled_targets")
    pair_targets = getattr(model, "pair_targets", None)
    has_pair_targets = (
        bool(pair_targets)
        if isinstance(pair_targets, Mapping)
        else pair_targets is not None
    )
    has_complete_pair_targets = isinstance(pair_targets, Mapping) and all(
        name in pair_targets and pair_targets[name] is not None
        for name in ("initial", "final")
    )
    if not has_pair_targets:
        required.discard("endpoints")
    if not getattr(model, "pair_lattices", None) and not getattr(
        model, "pair_pbc", None
    ):
        required.discard("endpoint_cell")
    missing = sorted(required - requested_set)
    if interval_report is not None and not interval_report["coverage_complete"]:
        missing.append("interval_contact")
    if metadata.errors:
        missing.append("continuation_metadata")
    failed_problem_constraints: list[Any] = []
    for constraint in metadata.constraints:
        if any(
            constraint is failed for failed in constraint_evaluation_errors
        ) and not any(
            constraint is existing for existing in failed_problem_constraints
        ):
            failed_problem_constraints.append(constraint)
    if failed_problem_constraints:
        missing.append("continuation_constraint_evaluation")
    if approximate_assessment is not None and approximate_assessment.incomplete:
        missing.append("approximate_endpoint_metadata")
    if has_pair_targets and not (
        getattr(model, "pair_lattices", None) and getattr(model, "pair_pbc", None)
    ):
        missing.append("endpoint_cell_metadata")
    accepted = passed and not missing
    status = (
        "incomplete"
        if metadata.errors
        or failed_problem_constraints
        or (approximate_assessment is not None and approximate_assessment.incomplete)
        else "invalid"
        if not passed
        else ("incomplete" if missing else ("approximate" if approximate else "valid"))
    )
    provenance = {
        "certificate": "sampled",
        "endpoint_scope": (
            "complete_structure"
            if has_complete_pair_targets
            and getattr(model, "pair_lattices", None)
            and getattr(model, "pair_pbc", None)
            else "observable_targets"
            if metadata.required and not metadata.errors
            else "unspecified"
        ),
        "tolerance_classes": asdict(resolved_tolerances),
        "requested_checks": list(requested),
        "reported_checks": [check.name for check in check_tuple],
        "omitted_hard_checks": missing,
        "continuation_metadata_errors": list(metadata.errors),
        "continuation_constraint_evaluation_errors": [
            str(getattr(constraint, "name", type(constraint).__name__))
            for constraint in failed_problem_constraints
        ],
        "contact_screen": {
            "min_separation_A": threshold,
            "graph_distance_exclusion": exclusion,
            "source": screen_source,
            "policy_origin": policy_origin,
            "policy": contact_policy.to_dict(),
        },
        "distance_routine": "fresh nearest allowed periodic image enumeration",
        "coincidence_tolerance_A": COINCIDENCE_TOLERANCE_A,
        "rotation_determinant_tolerance": ROTATION_DETERMINANT_TOLERANCE,
        "fractional_continuity_tolerance": FRACTIONAL_CONTINUITY_TOLERANCE,
        "model_policy": getattr(
            getattr(model, "endpoint_policy", None), "value", "unknown"
        ),
        "branch_policy": str(getattr(path, "branch_policy", "unknown")),
        "path_source": str(getattr(path, "source", "unknown")),
        "path_approximate": approximate,
        "approximate_endpoint_residual_verification": (
            dict(approximate_assessment.residual_verification)
            if approximate_assessment is not None and approximate
            else {"initial": "not_checked", "final": "not_checked"}
            if approximate
            else {}
        ),
        "approximate_endpoint_metadata_errors": (
            list(approximate_assessment.incomplete)
            if approximate_assessment is not None and approximate
            else []
        ),
        "independence": (
            "forward kinematics, body transforms and periodic distances are "
            "re-evaluated by this validator; stored positions and cached pair "
            "lists are never trusted"
        ),
        "failures_are_not_proofs": (
            "a rejected or missing path never proves that no path exists"
        ),
    }
    if reactive_topology is not None:
        from ..kinematics.forward import current_lattice

        distances = [
            reactive_topology.reaction_edge_distances(
                dict(zip(model.atom_ids, geometry, strict=True)), current_lattice(model, state)
            )
            for state, geometry in zip(states, positions, strict=True)
            if geometry is not None and geometry.shape == (len(model.atom_ids), 3) and np.isfinite(geometry).all()
        ]
        provenance["conserved_skeleton"] = reactive_topology.to_dict()
        provenance["sampled_reaction_geometry"] = {
            "frames_with_geometry": len(distances),
            "edges": [
                {"atom_ids": list(bond.atom_ids),
                 "model_image_of_second": list(reactive_topology.model_image(bond)),
                 "min_distance_A": min(values), "max_distance_A": max(values)}
                for bond, values in zip(reactive_topology.E_rxn, zip(*distances), strict=True)
            ] if distances else [],
        }
    if interval_report is not None:
        provenance["interval_sampling"] = interval_report
    return PathValidationReport(
        accepted=accepted,
        checks=check_tuple,
        n_frames=len(states),
        tolerances=resolved_tolerances,
        certificate="sampled",
        status=status,
        provenance=provenance,
    )


def _rotation_change_rad(first: np.ndarray, second: np.ndarray) -> float:
    """Geodesic angle between two proper rotations, in radians."""
    relative = np.asarray(first, dtype=float).T @ np.asarray(second, dtype=float)
    cosine = 0.5 * (float(np.trace(relative)) - 1.0)
    return float(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _trajectory_states(
    model: "KinematicModel",
    frames: Sequence[Any],
    *,
    mapping: Mapping[str, str] | None,
    tolerance: float | None,
    strict: bool,
) -> tuple[list[KinematicState], list["FitResult | None"]]:
    """Resolve every frame to a state; fit structures, never re-fit states."""
    states: list[KinematicState] = []
    results: list["FitResult | None"] = []
    for index, frame in enumerate(frames):
        if isinstance(frame, KinematicState):
            values = np.asarray(frame.values, dtype=float)
            if values.shape != (model.layout.size,):
                raise KinematicError(
                    f"frame {index} carries {values.shape} coordinates; the model "
                    f"layout expects ({model.layout.size},)"
                )
            states.append(frame)
            results.append(None)
            continue
        result = fit_state(
            model,
            frame,
            mapping=mapping,
            strict=bool(strict),
            tolerance=tolerance,
        )
        if strict and not result.accepted:
            raise EndpointRepresentationError(result)
        states.append(result.state)
        results.append(result)
    return states, results


def _describe_frame(
    model: "KinematicModel",
    index: int,
    lam: float,
    state: KinematicState,
    images: Mapping[str, tuple[int, int, int]],
    residual: float | None,
) -> FrameDescription:
    """Describe one state in lifted coordinates, poses and image shifts.

    A periodic root translation is reported as ``u @ L(q)`` on the **state**
    lattice (``current_lattice``), so the reported Cartesian pose is the one
    the model actually evaluates for that sample.
    """
    layout = model.layout
    lattice = current_lattice(model, state)
    root_poses: dict[str, tuple[np.ndarray, np.ndarray, tuple[int, int, int]]] = {}
    for slot in layout.roots:
        body_id = slot.body_id
        root_poses[body_id] = (
            np.array(root_rotation(state, layout, body_id), dtype=float),
            np.array(
                root_translation(state, layout, body_id, lattice=lattice),
                dtype=float,
            ),
            tuple(images.get(body_id, (0, 0, 0))),
        )
    joint_values = {
        slot.joint_id: float(
            state.values[layout.slice_for(f"joint:{slot.joint_id}")][0]
        )
        for slot in layout.joints
    }
    mode_values = {
        slot.mode_id: np.array(
            state.values[layout.slice_for(f"mode:{slot.mode_id}")], dtype=float
        )
        for slot in layout.local_modes
    }
    cell_strain = (
        None
        if layout.cell is None
        else np.array(state.values[layout.slice_for("cell")], dtype=float)
    )
    return FrameDescription(
        index=int(index),
        lam=float(lam),
        root_poses=root_poses,
        joint_values=joint_values,
        mode_values=mode_values,
        cell_strain=cell_strain,
        fit_residual_A=residual,
        image_shift={body_id: shift for body_id, shift in images.items()},
    )


def _trajectory_continuity(
    frames: Sequence[FrameDescription],
) -> dict[str, float]:
    """Largest change of every slot between consecutive described frames."""
    maxima: dict[str, float] = {}
    for left, right in zip(frames[:-1], frames[1:]):
        for body_id, (rotation, translation, shift) in left.root_poses.items():
            other_rotation, other_translation, other_shift = right.root_poses[body_id]
            key = f"root:{body_id}:rotation_rad"
            maxima[key] = max(
                maxima.get(key, 0.0),
                _rotation_change_rad(rotation, other_rotation),
            )
            key = f"root:{body_id}:translation_A"
            maxima[key] = max(
                maxima.get(key, 0.0),
                float(np.linalg.norm(other_translation - translation)),
            )
            key = f"root:{body_id}:image_shift"
            maxima[key] = max(
                maxima.get(key, 0.0),
                float(max(abs(int(b) - int(a)) for a, b in zip(shift, other_shift))),
            )
        for joint_id, value in left.joint_values.items():
            key = f"joint:{joint_id}"
            maxima[key] = max(
                maxima.get(key, 0.0), abs(right.joint_values[joint_id] - value)
            )
        for mode_id, value in left.mode_values.items():
            key = f"mode:{mode_id}"
            delta = np.abs(np.asarray(right.mode_values[mode_id]) - np.asarray(value))
            maxima[key] = max(
                maxima.get(key, 0.0), float(delta.max()) if delta.size else 0.0
            )
        if left.cell_strain is not None and right.cell_strain is not None:
            delta = np.abs(np.asarray(right.cell_strain) - np.asarray(left.cell_strain))
            maxima["cell:strain"] = max(
                maxima.get("cell:strain", 0.0),
                float(delta.max()) if delta.size else 0.0,
            )
    return maxima


def describe_trajectory(
    model: "KinematicModel",
    frames: Iterable[Any],
    *,
    mapping: Mapping[str, str] | None = None,
    tolerance: float | None = None,
    strict: bool = False,
) -> TrajectoryDescription:
    """Describe a trajectory in kinematic coordinates.

    Each external frame is fitted into the model; the description reports
    lifted joint values, bounded mode values, cell strain, root poses with
    their lattice image shifts, and the achieved fit residual. A supplied
    :class:`~molcrys_kit.kinematics.coordinates.KinematicState` is described
    without fitting (``fit_residual_A`` is ``None``): its representability was
    established by whoever produced it, not by this report.

    ``lam`` is the uniform position of the frame in the supplied order; this
    report never infers a physical progress. ``continuity`` holds the largest
    change of every slot between consecutive frames, keyed
    ``root:<id>:rotation_rad`` (radians), ``root:<id>:translation_A``
    (Angstrom), ``root:<id>:image_shift`` (lattice translations, largest
    axis), ``joint:<id>`` (radians for angular joints), ``mode:<id>``
    (Angstrom) and ``cell:strain`` (dimensionless).

    A frame the model refuses is reported with its residual and the status
    ``"partially_unrepresentable"``; ``strict=True`` raises
    :class:`~molcrys_kit.kinematics.errors.EndpointRepresentationError`
    instead of downgrading silently.
    """
    if getattr(model, "layout", None) is None:
        raise KinematicError("describe_trajectory requires a kinematic model")
    sequence = tuple(frames)
    if not sequence:
        raise KinematicError("describe_trajectory needs at least one frame")
    used_tolerance = float(
        model.tolerances.fit_position_A if tolerance is None else tolerance
    )
    states, results = _trajectory_states(
        model,
        sequence,
        mapping=mapping,
        tolerance=used_tolerance,
        strict=bool(strict),
    )
    count = len(states)
    descriptions: list[FrameDescription] = []
    for index, state in enumerate(states):
        images = dict(nearest_image_report(state, model))
        result = results[index]
        descriptions.append(
            _describe_frame(
                model,
                index,
                0.0 if count == 1 else index / (count - 1),
                state,
                images,
                None if result is None else float(result.residuals.max_atom_A),
            )
        )
    refused = [
        index
        for index, result in enumerate(results)
        if result is not None
        and (not result.accepted or result.residuals.max_atom_A > used_tolerance)
    ]
    if refused:
        status = (
            f"partially_unrepresentable ({len(refused)}/{count} frames over "
            f"tolerance {used_tolerance:.1e} A)"
        )
    else:
        status = "described"
    finite_residuals = [
        frame.fit_residual_A
        for frame in descriptions
        if frame.fit_residual_A is not None
    ]
    return TrajectoryDescription(
        model=model,
        frames=tuple(descriptions),
        status=status,
        max_fit_residual_A=float(max(finite_residuals, default=0.0)),
        continuity=_trajectory_continuity(descriptions),
    )


def _model_mismatches(
    reference_model: "KinematicModel",
    candidate_model: "KinematicModel",
) -> list[str]:
    """Differences that make a positional comparison meaningless."""
    mismatches: list[str] = []
    if reference_model.layout.size != candidate_model.layout.size:
        mismatches.append(
            f"layout sizes {reference_model.layout.size} != "
            f"{candidate_model.layout.size}"
        )
    if tuple(reference_model.atom_ids) != tuple(candidate_model.atom_ids):
        mismatches.append("atom ids differ")
    if reference_model.endpoint_policy != candidate_model.endpoint_policy:
        mismatches.append(
            f"endpoint policies {reference_model.endpoint_policy.value!r} != "
            f"{candidate_model.endpoint_policy.value!r}"
        )
    return mismatches


def _candidate_on_reference_lambdas(
    candidate: Any,
    states: Sequence[KinematicState],
    lambdas: np.ndarray,
    reference_lambdas: np.ndarray,
) -> tuple[Sequence[KinematicState] | None, str]:
    """Evaluate the candidate at the reference progress values when possible."""
    evaluate = getattr(candidate, "evaluate", None)
    if callable(evaluate):
        try:
            aligned = tuple(evaluate(float(value)) for value in reference_lambdas)
        except KinematicError as exc:
            return None, f"candidate evaluation failed ({exc})"
        return aligned, (
            "candidate evaluated at the reference lambdas (like-for-like sampling)"
        )
    if lambdas.size == reference_lambdas.size and np.allclose(
        lambdas, reference_lambdas, rtol=0.0, atol=1e-12
    ):
        return tuple(states), "stored samples share the reference lambdas"
    return None, (
        "the candidate exposes no continuous evaluation and its lambdas differ "
        "from the reference, so no like-for-like sampling exists"
    )


def _objective_text(
    model: "KinematicModel",
    states: Sequence[KinematicState],
    objective: Any,
    lambdas: Sequence[float] | np.ndarray | None = None,
) -> str:
    """Declared objective terms of one path, or why they are unavailable."""
    try:
        from ..kinematics.optimize import objective_breakdown

        breakdown = objective_breakdown(model, states, objective, lambdas=lambdas)
        terms = ", ".join(
            f"{str(key)} = {float(value):.6e}" for key, value in dict(breakdown).items()
        )
    except NotImplementedError as exc:
        return f"objective breakdown unavailable on this build ({exc})"
    except Exception as exc:  # noqa: BLE001 - reported, never raised
        return f"objective breakdown failed ({type(exc).__name__}: {exc})"
    return f"objective terms: {terms}"


def compare_kinematic_paths(
    reference: Any,
    candidate: Any,
    *,
    tolerances: KinematicTolerances | None = None,
    objective: Any = None,
) -> PathComparison:
    """Compare two paths for the same model.

    Non-unique paths are compared by physical position and by the declared
    objective, never by demanding an identical branch. The report carries the
    model compatibility, the maximum per-sample Cartesian deviation and its
    sample, the endpoint agreement, and one check per comparison. When the
    candidate is continuous it is evaluated at the reference lambdas, so the
    comparison is like-for-like regardless of the stored sampling.

    A different branch is reported as a positional divergence; it is never
    labelled invalid here, because this comparison does not validate either
    path. The deviation and endpoint checks are hard because a Cartesian
    difference is a physical discrepancy between the two paths, not a branch
    label; ``compatible`` never depends on them. ``compatible`` means only that
    layout size, atom ids and the declared endpoint policy agree, so a
    positional comparison is meaningful.
    """
    reference_model, reference_states, reference_lambdas = _path_parts(reference)
    candidate_model, candidate_states, candidate_lambdas = _path_parts(candidate)
    resolved = tolerances if tolerances is not None else DEFAULT_TOLERANCES
    if not isinstance(resolved, KinematicTolerances):
        raise KinematicError(
            "tolerances must be a KinematicTolerances instance, got "
            f"{type(resolved).__name__}"
        )
    _validate_tolerances(resolved)
    mismatches = _model_mismatches(reference_model, candidate_model)
    compatible = not mismatches
    checks: list[PathCheck] = [
        PathCheck(
            name="model_compatibility",
            kind=CHECK_KIND_HARD,
            passed=compatible,
            worst_value=float(len(mismatches)),
            units="count",
            tolerance=0.0,
            sample_index=None,
            detail=(
                "same layout size, atom ids and endpoint policy"
                if compatible
                else "not comparable: " + "; ".join(mismatches)
            ),
        )
    ]

    aligned_states: Sequence[KinematicState] | None = None
    sampling = "not evaluated"
    if compatible:
        aligned_states, sampling = _candidate_on_reference_lambdas(
            candidate,
            candidate_states,
            candidate_lambdas,
            reference_lambdas,
        )

    if aligned_states is not None:
        deviations: list[float] = []
        worst_atom = ""
        worst_value = -1.0
        for left_state, right_state in zip(reference_states, aligned_states):
            left = np.asarray(reference_model.forward(left_state), dtype=float)
            right = np.asarray(candidate_model.forward(right_state), dtype=float)
            if left.shape != right.shape:
                deviations.append(float("nan"))
                continue
            per_atom = np.abs(left - right).max(axis=1)
            deviations.append(float(per_atom.max()))
            if per_atom.size:
                offset = int(np.argmax(per_atom))
                if float(per_atom[offset]) > worst_value:
                    worst_value = float(per_atom[offset])
                    worst_atom = str(reference_model.view.atom_ids[offset])
        finite = [value for value in deviations if np.isfinite(value)]
        if finite and len(finite) == len(deviations):
            max_deviation = max(finite)
            sample_index: int | None = int(np.argmax(np.asarray(deviations)))
            detail = (
                f"{sampling}; max per-sample Cartesian deviation over "
                f"{len(deviations)} samples"
            )
            if worst_atom:
                detail += f"; worst atom {worst_atom}"
        else:
            max_deviation = float("nan")
            sample_index = None
            detail = f"{sampling}; deviation unavailable for a non-finite sample"
        checks.append(
            PathCheck(
                name="sample_deviation",
                kind=CHECK_KIND_HARD,
                passed=bool(
                    np.isfinite(max_deviation)
                    and max_deviation <= resolved.fit_position_A
                ),
                worst_value=max_deviation,
                units="A",
                tolerance=resolved.fit_position_A,
                sample_index=sample_index,
                detail=detail,
            )
        )
        endpoint_gaps: list[float] = []
        for index in (0, -1):
            left = np.asarray(
                reference_model.forward(reference_states[index]), dtype=float
            )
            right = np.asarray(
                candidate_model.forward(aligned_states[index]), dtype=float
            )
            if left.shape != right.shape:
                endpoint_gaps.append(float("nan"))
                continue
            endpoint_gaps.append(float(np.abs(left - right).max()))
        finite_gaps = [value for value in endpoint_gaps if np.isfinite(value)]
        endpoint_agreement = (
            max(finite_gaps) if len(finite_gaps) == len(endpoint_gaps) else float("nan")
        )
        if np.isfinite(endpoint_agreement):
            endpoint_index = (
                0
                if endpoint_gaps[0] >= endpoint_gaps[-1]
                else len(reference_states) - 1
            )
        else:
            endpoint_index = None
        checks.append(
            PathCheck(
                name="endpoint_agreement",
                kind=CHECK_KIND_HARD,
                passed=bool(
                    np.isfinite(endpoint_agreement)
                    and endpoint_agreement <= resolved.fit_position_A
                ),
                worst_value=endpoint_agreement,
                units="A",
                tolerance=resolved.fit_position_A,
                sample_index=endpoint_index,
                detail=(
                    f"stored endpoints compared as Cartesian structures "
                    f"(start {endpoint_gaps[0]:.3e} A, stop "
                    f"{endpoint_gaps[-1]:.3e} A)"
                    if np.isfinite(endpoint_agreement)
                    else "endpoints are not comparable"
                ),
            )
        )
    else:
        max_deviation = float("nan")
        endpoint_agreement = float("nan")
        sample_index = None
        reason = "not comparable: " + "; ".join(mismatches) if mismatches else sampling
        for name in ("sample_deviation", "endpoint_agreement"):
            checks.append(
                PathCheck(
                    name=name,
                    kind=CHECK_KIND_HARD,
                    passed=False,
                    worst_value=float("nan"),
                    units="A",
                    tolerance=resolved.fit_position_A,
                    sample_index=None,
                    detail=reason,
                )
            )

    objective_note = ""
    if objective is not None:
        if aligned_states is not None:
            reference_lambdas_for_terms = reference_lambdas
            candidate_states_for_terms = aligned_states
            candidate_lambdas_for_terms = reference_lambdas
        else:
            reference_lambdas_for_terms = reference_lambdas
            candidate_states_for_terms = candidate_states
            candidate_lambdas_for_terms = candidate_lambdas
        reference_text = _objective_text(
            reference_model,
            reference_states,
            objective,
            reference_lambdas_for_terms,
        )
        candidate_text = _objective_text(
            candidate_model,
            candidate_states_for_terms,
            objective,
            candidate_lambdas_for_terms,
        )
        objective_note = f"; reference {reference_text}; candidate {candidate_text}"
        checks.append(
            PathCheck(
                name="objective_comparison",
                kind=CHECK_KIND_DIAGNOSTIC,
                passed=True,
                worst_value=0.0,
                units="objective",
                tolerance=None,
                sample_index=None,
                detail=(
                    f"reference {reference_text}; candidate {candidate_text}; "
                    "declared objective terms describe a trade-off and are not "
                    "validity"
                ),
            )
        )

    if compatible:
        message = (
            "models are compatible (same layout size, atom ids and endpoint "
            f"policy); {sampling}; max deviation {max_deviation:.3e} A"
            + (f" at sample {sample_index}" if sample_index is not None else "")
            + f"; endpoint agreement {endpoint_agreement:.3e} A"
        )
    else:
        message = "models are incompatible (" + "; ".join(mismatches) + ")"
    message += (
        "; a positional difference is a reported divergence, not an invalidity, "
        "and neither path is validated by this comparison"
    )
    if objective_note:
        message += objective_note
    return PathComparison(
        compatible=compatible,
        max_deviation_A=float(max_deviation),
        endpoint_agreement_A=float(endpoint_agreement),
        sample_index=sample_index,
        checks=tuple(checks),
        message=message,
    )


def _fail(message: str) -> KinematicError:
    return KinematicError(message)


__all__ = [
    "IntervalSampling",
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
