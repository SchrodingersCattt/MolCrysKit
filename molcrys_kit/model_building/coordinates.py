"""Reviewable coordinate changes under a fixed source cell and space group."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Literal

import numpy as np

from ..constants.config import CIF_SYMMETRY_TOLERANCE
from ..structures.records import Vector3
from .observations import AsymmetricUnit, ImageReference, _position


@dataclass(frozen=True)
class CoordinateEdit:
    """A target expressed in the specified unwrapped fractional image."""

    image: ImageReference
    fractional_position: Vector3

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "fractional_position", _position(self.fractional_position)
        )


@dataclass(frozen=True)
class SiteCoordinateChange:
    """The original and proposed ASU coordinates and any projection distance."""

    site_id: str
    source_position: Vector3
    proposed_position: Vector3
    projection_distance_A: float


@dataclass(frozen=True)
class CoordinateProposal:
    """A candidate coordinate view linked to the unchanged source observations."""

    asu: AsymmetricUnit
    edits: tuple[CoordinateEdit, ...]
    changes: tuple[SiteCoordinateChange, ...]
    symmetry_policy: Literal["strict", "project"]
    max_projection_A: float | None

    def fractional(self, image: ImageReference) -> Vector3:
        """Get a candidate image coordinate in the source setting."""
        for change in self.changes:
            if change.site_id == image.site_id:
                return self.asu._image_at(image, change.proposed_position)
        return self.asu.fractional(image)

    def cartesian(self, image: ImageReference) -> Vector3:
        """Get a candidate image coordinate in angstroms."""
        return tuple(map(float, np.asarray(self.fractional(image)) @ self.asu.lattice))


def _stabilizer_equations(asu, stabilizers):
    operations = [asu.symmetry.operations[item.operation_index] for item in stabilizers]
    matrices = np.vstack([operation.rotation - np.eye(3) for operation in operations])
    targets = np.concatenate(
        [
            -operation.translation - reference.lattice_shift
            for operation, reference in zip(operations, stabilizers)
        ]
    )
    return matrices, targets


def propose_coordinate_edits(
    asu: AsymmetricUnit,
    edits: Iterable[CoordinateEdit],
    *,
    symmetry_policy: Literal["strict", "project"] = "strict",
    max_projection_A: float | None = None,
) -> CoordinateProposal:
    """Propose changes while preserving each site's unwrapped stabilizer.

    Proposals from several images must agree in the source frame. Projection
    minimizes Cartesian distance and must fit inside a caller-supplied bound.
    An edit that would add or remove stabilizers requires a separate model.
    """
    if symmetry_policy not in ("strict", "project"):
        raise ValueError("symmetry_policy must be 'strict' or 'project'")
    if symmetry_policy == "project":
        if (
            max_projection_A is None
            or not isfinite(max_projection_A)
            or max_projection_A <= 0
        ):
            raise ValueError("projection requires a positive finite max_projection_A")
    elif max_projection_A is not None:
        raise ValueError("max_projection_A requires the 'project' symmetry policy")

    edits = tuple(edits)
    by_site: dict[str, list[Vector3]] = {}
    for edit in edits:
        site_id = edit.image.site_id
        by_site.setdefault(site_id, []).append(
            asu.source_fractional(edit.image, edit.fractional_position)
        )

    changes = []
    for site_id, positions in sorted(by_site.items()):
        requested = np.asarray(min(positions))
        if np.any(np.ptp(positions, axis=0) > CIF_SYMMETRY_TOLERANCE):
            raise ValueError(f"conflicting image edits for site {site_id!r}")
        original = asu._source_position(site_id)
        original_orbit = asu._orbit_at(site_id, original)
        coefficients, targets = _stabilizer_equations(asu, original_orbit.stabilizers)
        residual = targets - coefficients @ requested
        if (
            np.any(np.abs(residual) > CIF_SYMMETRY_TOLERANCE)
            and symmetry_policy == "strict"
        ):
            raise ValueError(f"edit violates the stabilizer of site {site_id!r}")
        projection_distance = 0.0
        if symmetry_policy == "project" and np.any(residual):
            cartesian_to_fractional = np.linalg.inv(asu.lattice.T)
            correction = np.linalg.lstsq(
                coefficients @ cartesian_to_fractional, residual, rcond=None
            )[0]
            projection_distance = float(np.linalg.norm(correction))
            if projection_distance > max_projection_A:
                raise ValueError(
                    f"stabilizer projection for site {site_id!r} exceeds max_projection_A"
                )
            requested += cartesian_to_fractional @ correction
        proposed = _position(requested)
        if asu._orbit_at(site_id, proposed).stabilizers != original_orbit.stabilizers:
            raise ValueError(f"edit changes the symmetry orbit of site {site_id!r}")
        changes.append(
            SiteCoordinateChange(site_id, original, proposed, projection_distance)
        )
    return CoordinateProposal(
        asu, edits, tuple(changes), symmetry_policy, max_projection_A
    )
