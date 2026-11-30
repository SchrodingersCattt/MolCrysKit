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

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

import numpy as np

from ..kinematics.errors import KinematicError
from ..kinematics.tolerances import DEFAULT_TOLERANCES, KinematicTolerances

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..kinematics.coordinates import KinematicState
    from ..kinematics.model import KinematicModel


#: Check severities. Only ``hard`` checks can reject a path.
CHECK_KIND_HARD = "hard"
CHECK_KIND_DIAGNOSTIC = "diagnostic"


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
    authoritative periodic distance routine. An approximate path is accepted
    only with its actual endpoints and residuals reported.
    """
    raise NotImplementedError("M3: path validation is implemented in milestone M3")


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


def nearest_image_report(
    state: "KinematicState",
    model: "KinematicModel",
) -> Mapping[str, tuple[int, int, int]]:
    """Report the integer image shift of every periodic root at a state.

    The shift is derived from the unwrapped fractional root translation;
    wrapping is an output convention and never changes physical identity.
    """
    raise NotImplementedError(
        "M3: embedding diagnostics are implemented in milestone M3"
    )


def _fail(message: str) -> KinematicError:
    return KinematicError(message)


__all__ = [
    "CHECK_KIND_DIAGNOSTIC",
    "CHECK_KIND_HARD",
    "FrameDescription",
    "PathCheck",
    "PathComparison",
    "PathValidationReport",
    "TrajectoryDescription",
    "compare_kinematic_paths",
    "describe_trajectory",
    "nearest_image_report",
    "validate_kinematic_path",
]
