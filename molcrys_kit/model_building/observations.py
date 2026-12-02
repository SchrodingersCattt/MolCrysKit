"""Source observations and their crystallographic image identities.

Coordinates use fractional row vectors and a fixed row-vector lattice. A
source ID names one reported site within its snapshot, even if two sites
coincide. An image reference adds an operation ordinal, an integer lattice
translation, and the immutable snapshot identity of the source asymmetric unit.
Image operations preserve the source setting and operation order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ..constants.config import CIF_SYMMETRY_TOLERANCE, LATTICE_MIC_CELL_DET_EPS
from ..periodic._lattice import exact_int, exact_shift
from ..structures.records import ImageShift, Vector3
from ..structures.symmetry import CrystalSymmetry, _validate_affine_group


def _position(values) -> Vector3:
    array = np.asarray(values, dtype=float)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError("fractional position must contain three finite coordinates")
    return tuple(map(float, array))


def _snapshot_identity(asu: "AsymmetricUnit") -> str:
    """Hash the immutable source, cell, operation order, setting, and sites."""
    digest = sha256()
    digest.update(np.asarray(asu.lattice, dtype=float).tobytes())
    symmetry = asu.symmetry
    for value in (
        symmetry.space_group_number,
        symmetry.space_group_symbol,
        symmetry.hall_symbol,
        symmetry.source,
        asu.setting,
        asu.origin_choice,
        asu.basis,
    ):
        digest.update(b"\0")
        if value is not None:
            digest.update(str(value).encode())
    if asu.source is not None:
        digest.update(asu.source.format.encode())
        digest.update(b"\0")
        digest.update(asu.source.source_id.encode())
        digest.update(b"\0")
        digest.update((asu.source.sha256 or "").encode())
        digest.update(b"\0")
        digest.update((asu.source.block or "").encode())
    for operation in symmetry.operations:
        digest.update(np.rint(operation.rotation).astype(np.int64).tobytes())
        digest.update(
            np.round(np.asarray(operation.translation, dtype=float), 12).tobytes()
        )
        digest.update((operation.xyz or "").encode())
        digest.update(b"\0")
    for site in asu.sites:
        digest.update(site.site_id.encode())
        digest.update(b"\0")
        if site.fractional_position is not None:
            digest.update(
                np.round(
                    np.asarray(site.fractional_position, dtype=float), 12
                ).tobytes()
            )
    return digest.hexdigest()


@dataclass(frozen=True)
class SourceProvenance:
    """The format, source identifier and optional SHA-256 of the observed input."""

    format: str
    source_id: str
    sha256: str | None = None
    block: str | None = None


@dataclass(frozen=True)
class ObservedScalar:
    """A reported value, its optional standard uncertainty and the source token."""

    value: float | None = None
    standard_uncertainty: float | None = None
    raw: str | None = None

    def __post_init__(self) -> None:
        if self.value is not None:
            if not isfinite(self.value):
                raise ValueError("observed value must be finite or None")
            object.__setattr__(self, "value", float(self.value))
        if self.standard_uncertainty is not None:
            uncertainty = float(self.standard_uncertainty)
            if not isfinite(uncertainty) or uncertainty < 0:
                raise ValueError("standard uncertainty must be finite and nonnegative")
            object.__setattr__(self, "standard_uncertainty", uncertainty)


@dataclass(frozen=True)
class DisplacementObservation:
    """One reported scalar or six tensor components in the named source convention."""

    convention: str
    values: tuple[ObservedScalar, ...]

    def __post_init__(self) -> None:
        values = tuple(self.values)
        if not self.convention or len(values) not in (1, 6):
            raise ValueError(
                "displacement observations require a convention and 1 or 6 values"
            )
        if not all(isinstance(value, ObservedScalar) for value in values):
            raise TypeError("displacement values must be ObservedScalar records")
        object.__setattr__(self, "values", values)


@dataclass(frozen=True)
class SiteObservation:
    """A source site with optional identity, occupancy, coordinate and ADP evidence.

    Occupancy is the chemical site fraction when available, including for a
    special position. Missing and out-of-range values remain observations.
    Element candidates record supplied labels without declaring an assignment.
    """

    site_id: str
    fractional_position: Vector3 | None
    label: str | None = None
    element_candidates: tuple[str, ...] = ()
    occupancy: ObservedScalar = ObservedScalar()
    isotope: int | None = None
    formal_charge: int | None = None
    displacement: tuple[DisplacementObservation, ...] = ()
    disorder_assembly: str | None = None
    disorder_group: str | None = None
    source_line: int | None = None
    fractional_su: tuple[float | None, float | None, float | None] | None = None
    fractional_raw: tuple[str | None, str | None, str | None] | None = None
    element_raw: str | None = None
    effective_model_occupancy: float | None = None
    occupancy_provenance: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.site_id, str) or not self.site_id.strip():
            raise ValueError("site_id must be a nonempty source identifier")
        if self.fractional_position is not None:
            object.__setattr__(
                self, "fractional_position", _position(self.fractional_position)
            )
        if not isinstance(self.occupancy, ObservedScalar):
            raise TypeError("occupancy must be an ObservedScalar")
        if isinstance(self.element_candidates, str):
            raise TypeError("element_candidates must be a sequence of symbols")
        candidates = tuple(dict.fromkeys(self.element_candidates))
        if not all(isinstance(symbol, str) and symbol for symbol in candidates):
            raise ValueError("element candidates must be nonempty strings")
        object.__setattr__(self, "element_candidates", candidates)
        displacement = tuple(self.displacement)
        if not all(isinstance(item, DisplacementObservation) for item in displacement):
            raise TypeError("displacement must contain DisplacementObservation records")
        object.__setattr__(self, "displacement", displacement)
        if self.fractional_su is not None:
            uncertainties = tuple(
                ObservedScalar(standard_uncertainty=value).standard_uncertainty
                for value in self.fractional_su
            )
            if len(uncertainties) != 3:
                raise ValueError("fractional_su requires three components")
            object.__setattr__(self, "fractional_su", uncertainties)
        if self.fractional_raw is not None:
            raw = tuple(self.fractional_raw)
            if len(raw) != 3:
                raise ValueError("fractional_raw requires three components")
            object.__setattr__(self, "fractional_raw", raw)
        if self.effective_model_occupancy is not None:
            value = float(self.effective_model_occupancy)
            if not isfinite(value):
                raise ValueError("effective_model_occupancy must be finite or None")
            object.__setattr__(self, "effective_model_occupancy", value)
        elif self.occupancy.value is not None:
            object.__setattr__(
                self, "effective_model_occupancy", float(self.occupancy.value)
            )
        allowed_provenance = {"default", "explicit", "linked", "unevaluated"}
        provenance = self.occupancy_provenance
        if provenance is None:
            provenance = (
                "unevaluated" if self.effective_model_occupancy is None else "explicit"
            )
        if provenance not in allowed_provenance:
            raise ValueError(
                "occupancy_provenance must be default, explicit, linked, or unevaluated"
            )
        object.__setattr__(self, "occupancy_provenance", provenance)

    @property
    def occupancy_issue(self) -> str | None:
        """Describe unusable occupancy evidence without altering its raw value."""
        value = self.occupancy.value
        if value is None:
            return "missing_or_unevaluated"
        if not 0.0 <= value <= 1.0:
            return "outside_unit_interval"
        return None


@dataclass(frozen=True)
class ImageReference:
    """One image operator ``R x + t + n`` bound to an asymmetric-unit snapshot."""

    site_id: str
    operation_index: int
    lattice_shift: ImageShift = (0, 0, 0)
    snapshot_id: str | None = None

    def __post_init__(self) -> None:
        operation_index = exact_int(self.operation_index)
        if operation_index < 0:
            raise ValueError("operation_index must be nonnegative")
        object.__setattr__(self, "operation_index", operation_index)
        object.__setattr__(self, "lattice_shift", exact_shift(self.lattice_shift))


@dataclass(frozen=True)
class SiteOrbit:
    """One representative per unit-cell image and all stabilizing references."""

    images: tuple[ImageReference, ...]
    stabilizers: tuple[ImageReference, ...]

    @property
    def multiplicity(self) -> int:
        return len(self.images)

    @property
    def stabilizer_order(self) -> int:
        return len(self.stabilizers)


@dataclass(frozen=True, eq=False)
class AsymmetricUnit:
    """A fixed-cell snapshot of reported sites and their affine space group.

    Fields describe the source setting. The lattice is immutable and Cartesian
    image positions are derived on demand from this snapshot's cell.
    """

    lattice: np.ndarray
    symmetry: CrystalSymmetry
    sites: tuple[SiteObservation, ...]
    source: SourceProvenance | None = None
    setting: str | None = None
    origin_choice: str | None = None
    basis: str | None = None
    snapshot_id: str = field(init=False, repr=True)
    _by_id: Mapping[str, SiteObservation] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        lattice = np.asarray(self.lattice, dtype=float)
        if lattice.shape != (3, 3) or not np.all(np.isfinite(lattice)):
            raise ValueError("lattice must be a finite (3, 3) row-vector matrix")
        if abs(float(np.linalg.det(lattice))) <= LATTICE_MIC_CELL_DET_EPS:
            raise ValueError("lattice must be nondegenerate")
        if not isinstance(self.symmetry, CrystalSymmetry):
            raise TypeError("symmetry must be a CrystalSymmetry")
        _validate_affine_group(
            self.symmetry.operations, lattice, CIF_SYMMETRY_TOLERANCE
        )
        sites = tuple(self.sites)
        by_id = {site.site_id: site for site in sites}
        if len(by_id) != len(sites):
            raise ValueError("asymmetric unit has duplicate source site IDs")
        lattice = np.frombuffer(lattice.tobytes(), dtype=float).reshape(3, 3)
        object.__setattr__(self, "lattice", lattice)
        object.__setattr__(self, "sites", sites)
        object.__setattr__(self, "_by_id", MappingProxyType(by_id))
        object.__setattr__(self, "snapshot_id", _snapshot_identity(self))

    def site(self, site_id: str) -> SiteObservation:
        """Look up one observation by its source ID."""
        return self._by_id[site_id]

    def image_reference(
        self,
        site_id: str,
        operation_index: int,
        lattice_shift: ImageShift = (0, 0, 0),
    ) -> ImageReference:
        """Mint a reference bound to this snapshot and a known source site."""
        self.site(site_id)
        return ImageReference(site_id, operation_index, lattice_shift, self.snapshot_id)

    def _require_image(self, image: ImageReference) -> ImageReference:
        if not isinstance(image, ImageReference):
            raise TypeError("image must be an ImageReference")
        self.site(image.site_id)
        if image.snapshot_id != self.snapshot_id:
            raise ValueError(
                "image reference does not match this asymmetric-unit snapshot"
            )
        if image.operation_index >= len(self.symmetry.operations):
            raise ValueError("image reference operation_index is out of range")
        return image

    def _source_position(self, site_id: str) -> Vector3:
        position = self.site(site_id).fractional_position
        if position is None:
            raise ValueError(f"site {site_id!r} has no fractional position")
        return position

    def _orbit_at(self, site_id: str, position: Vector3) -> SiteOrbit:
        transformed = np.stack([op.apply(position) for op in self.symmetry.operations])
        delta = transformed - position
        shift = -np.rint(delta)
        fixed = np.all(np.abs(delta + shift) <= CIF_SYMMETRY_TOLERANCE, axis=1)
        stabilizers = tuple(
            self.image_reference(site_id, int(index), tuple(map(int, shift[index])))
            for index in np.flatnonzero(fixed)
        )
        visited = np.zeros(len(transformed), dtype=bool)
        images = []
        for index, position in enumerate(transformed):
            if visited[index]:
                continue
            delta = transformed - position
            matches = np.all(
                np.abs(delta - np.rint(delta)) <= CIF_SYMMETRY_TOLERANCE, axis=1
            )
            if np.any(visited & matches) or np.count_nonzero(matches) != len(
                stabilizers
            ):
                raise ValueError(f"ambiguous symmetry orbit for site {site_id!r}")
            visited |= matches
            images.append(
                self.image_reference(
                    site_id, index, tuple(map(int, -np.floor(position)))
                )
            )
        return SiteOrbit(tuple(images), stabilizers)

    def orbit(self, site_id: str) -> SiteOrbit:
        """Expand a source site without coalescing observations from other rows."""
        return self._orbit_at(site_id, self._source_position(site_id))

    def observed_cell_population(self, site_id: str) -> float | None:
        """Return multiplicity times a usable model occupancy for one source site."""
        site = self.site(site_id)
        value = site.effective_model_occupancy
        if value is None or not 0.0 <= value <= 1.0 or site.fractional_position is None:
            return None
        return self.orbit(site_id).multiplicity * float(value)

    def _image_at(self, image: ImageReference, position: Vector3) -> Vector3:
        image = self._require_image(image)
        operation = self.symmetry.operations[image.operation_index]
        return _position(operation.apply(position) + image.lattice_shift)

    def fractional(self, image: ImageReference) -> Vector3:
        """Map one source observation into the requested fractional image."""
        return self._image_at(image, self._source_position(image.site_id))

    def cartesian(self, image: ImageReference) -> Vector3:
        """Map one source observation into its Cartesian image in angstroms."""
        return tuple(map(float, np.asarray(self.fractional(image)) @ self.lattice))

    def source_fractional(self, image: ImageReference, position: Vector3) -> Vector3:
        """Invert the exact operation and lattice shift on an unwrapped image."""
        image = self._require_image(image)
        operation = self.symmetry.operations[image.operation_index]
        return _position(
            operation.inverse().apply(
                np.asarray(_position(position)) - image.lattice_shift
            )
        )
