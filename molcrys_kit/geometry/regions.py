"""Bounded vectorized implicit shapes shared by crystal carving operations.

An :class:`ImplicitShape` is purely geometric: ``field(x, y, z) <= 0``
denotes the interior and ``bounds`` supplies a finite Cartesian bounding box.
Material operations decide whether the interior is retained (nanoclusters) or
removed (voids); the shape itself has no topology or output semantics.
"""

from __future__ import annotations

from __future__ import annotations

import math
from dataclasses import dataclass, field as dataclass_field
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from ..constants.config import DEFAULT_SHAPE_BATCH_SIZE

if TYPE_CHECKING:
    from pymatgen.core import Lattice, Structure

    from .._bfdh_shape import CrystalSymmetry, MolecularCrystal

ShapeField = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def _positive_values(values: Sequence[float], name: str, length: int) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.shape != (length,) or not np.isfinite(array).all() or np.any(array <= 0):
        raise ValueError(f"{name} must contain {length} positive finite values.")
    return array


def _axis_vector(axis: str | Sequence[float]) -> tuple[np.ndarray, str]:
    if isinstance(axis, str):
        axis_name = axis.lower()
        if axis_name not in {"x", "y", "z"}:
            raise ValueError("axis must be 'x', 'y', 'z', or a finite non-zero 3-vector.")
        vector = np.zeros(3, dtype=float)
        vector[{"x": 0, "y": 1, "z": 2}[axis_name]] = 1.0
        return vector, axis_name

    vector = np.asarray(axis, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("axis must be 'x', 'y', 'z', or a finite non-zero 3-vector.")
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        raise ValueError("axis vector must be non-zero.")
    unit = vector / norm
    label = "_".join(f"{value:.6g}" for value in unit)
    return unit, label


@dataclass(frozen=True)
class ImplicitShape:
    """A bounded vectorized implicit shape.

    Parameters
    ----------
    field
        Callable accepting equally shaped NumPy ``x``, ``y`` and ``z`` arrays
        and returning one finite real value per point.
    bounds
        Cartesian ``((xmin, xmax), (ymin, ymax), (zmin, zmax))`` bounds in
        Angstrom relative to the shape center.
    name
        Human-readable identifier stored in output metadata.
    parameters
        Optional serializable preset parameters stored in output metadata.
    """

    field: ShapeField
    bounds: np.ndarray
    name: str = "custom"
    parameters: Mapping[str, Any] = dataclass_field(default_factory=dict)
    _metric: str | None = dataclass_field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not callable(self.field):
            raise TypeError("field must be callable.")
        bounds = np.asarray(self.bounds, dtype=float)
        if bounds.shape != (3, 2):
            raise ValueError("bounds must have shape (3, 2).")
        if not np.isfinite(bounds).all():
            raise ValueError("bounds must contain only finite values.")
        if np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("Each bounds lower limit must be smaller than its upper limit.")
        name = str(self.name).strip()
        if not name:
            raise ValueError("name must not be empty.")
        if not isinstance(self.parameters, Mapping):
            raise TypeError("parameters must be a mapping.")
        stored_bounds = bounds.copy()
        stored_bounds.setflags(write=False)
        object.__setattr__(self, "bounds", stored_bounds)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "parameters", dict(self.parameters))

    @classmethod
    def sphere(cls, radius: float) -> "ImplicitShape":
        radius_value = float(_positive_values([radius], "radius", 1)[0])
        bounds = np.repeat([[-radius_value, radius_value]], 3, axis=0)

        def field(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
            return (x * x + y * y + z * z) / (radius_value * radius_value) - 1.0

        shape = cls(field, bounds, "sphere", {"radius_A": radius_value})
        object.__setattr__(shape, "_metric", "sphere")
        return shape

    @classmethod
    def box(cls, size: Sequence[float]) -> "ImplicitShape":
        full_size = _positive_values(size, "size", 3)
        half = full_size / 2.0
        bounds = np.column_stack((-half, half))

        def field(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
            return np.maximum.reduce(
                (np.abs(x) / half[0], np.abs(y) / half[1], np.abs(z) / half[2])
            ) - 1.0

        shape = cls(field, bounds, "box", {"size_A": full_size.tolist()})
        object.__setattr__(shape, "_metric", "box")
        return shape

    @classmethod
    def ellipsoid(cls, semi_axes: Sequence[float]) -> "ImplicitShape":
        axes = _positive_values(semi_axes, "semi_axes", 3)
        bounds = np.column_stack((-axes, axes))

        def field(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
            return (x / axes[0]) ** 2 + (y / axes[1]) ** 2 + (z / axes[2]) ** 2 - 1.0

        shape = cls(field, bounds, "ellipsoid", {"semi_axes_A": axes.tolist()})
        object.__setattr__(shape, "_metric", "ellipsoid")
        return shape

    @classmethod
    def bfdh(
        cls,
        crystal_or_lattice_or_structure: MolecularCrystal
        | Lattice
        | Structure
        | np.ndarray
        | Sequence[Sequence[float]],
        max_dimension: float,
        *,
        max_index: int = 2,
        miller_indices: Iterable[Sequence[int]] | None = None,
        symmetry: CrystalSymmetry | None = None,
        extinction_filter: bool = True,
        symprec: float = 1e-5,
    ) -> "ImplicitShape":
        """Return a bounded pure-BFDH growth morphology.

        Plane-center distances are proportional to the BFDH growth-rate
        proxy ``1 / d_hkl``.  The resulting half-space intersection is scaled
        so its largest Cartesian bounding-box span equals ``max_dimension``.
        Explicit ``symmetry`` should describe the parent crystal when the
        coordinates have been disorder-resolved into a lower-symmetry model.
        """

        from .._bfdh_shape import bfdh_shape

        return bfdh_shape(
            cls, crystal_or_lattice_or_structure, max_dimension, max_index=max_index,
            miller_indices=miller_indices, symmetry=symmetry,
            extinction_filter=extinction_filter, symprec=symprec,
        )

    @classmethod
    def cylinder(
        cls,
        radius: float,
        height: float,
        axis: str | Sequence[float] = "z",
    ) -> "ImplicitShape":
        """Return a finite cylinder along a Cartesian axis or 3-vector."""
        radius_value = float(_positive_values([radius], "radius", 1)[0])
        height_value = float(_positive_values([height], "height", 1)[0])
        half_height = height_value / 2.0
        unit_axis, axis_label = _axis_vector(axis)
        # Exact axis-aligned bounding-box half extent of a capped cylinder.
        radial_extent = radius_value * np.sqrt(np.maximum(0.0, 1.0 - unit_axis**2))
        half_extent = half_height * np.abs(unit_axis) + radial_extent
        bounds = np.column_stack((-half_extent, half_extent))

        def field(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
            axial_position = x * unit_axis[0] + y * unit_axis[1] + z * unit_axis[2]
            radius_squared = np.maximum(
                0.0,
                x * x + y * y + z * z - axial_position * axial_position,
            )
            radial = radius_squared / (radius_value * radius_value) - 1.0
            axial = np.abs(axial_position) / half_height - 1.0
            return np.maximum(radial, axial)

        return cls(
            field,
            bounds,
            f"cylinder_{axis_label}",
            {
                "radius_A": radius_value,
                "height_A": height_value,
                "axis_cartesian": unit_axis.tolist(),
            },
        )

    @classmethod
    def through_cylinder(
        cls,
        radius: float,
        lattice: Sequence[Sequence[float]],
        direction_hkl: Sequence[int],
    ) -> "ImplicitShape":
        """Return one lattice-period-long cylinder along ``direction_hkl``.

        Periodic copies of the returned finite cylinder join end-to-end when
        the corresponding lattice directions are periodic.
        """
        lattice_array = np.asarray(lattice, dtype=float)
        if lattice_array.shape != (3, 3) or not np.isfinite(lattice_array).all():
            raise ValueError("lattice must be a finite 3 x 3 matrix.")
        if abs(float(np.linalg.det(lattice_array))) < 1e-12:
            raise ValueError("lattice must be non-singular.")
        raw_direction = np.asarray(direction_hkl)
        if raw_direction.shape != (3,) or not np.issubdtype(raw_direction.dtype, np.number):
            raise ValueError("direction_hkl must contain three integers.")
        direction_float = raw_direction.astype(float)
        if not np.isfinite(direction_float).all() or not np.allclose(
            direction_float, np.rint(direction_float)
        ):
            raise ValueError("direction_hkl must contain three integers.")
        direction = np.rint(direction_float).astype(int)
        if not np.any(direction):
            raise ValueError("direction_hkl must be non-zero.")
        divisor = math.gcd(*(abs(int(value)) for value in direction))
        direction //= divisor
        first_nonzero = int(direction[np.flatnonzero(direction)[0]])
        if first_nonzero < 0:
            direction *= -1
        axis = direction @ lattice_array
        height = float(np.linalg.norm(axis))
        shape = cls.cylinder(radius, height, axis=axis)
        parameters = dict(shape.parameters)
        parameters["direction_hkl"] = direction.tolist()
        return cls(shape.field, shape.bounds, "through_cylinder", parameters)


# Backward-compatible public name introduced by the nanocluster API.
NanoShape = ImplicitShape


def evaluate_shape_field(shape: ImplicitShape, local_positions: np.ndarray) -> np.ndarray:
    """Evaluate and validate one shape-field batch."""
    positions = np.asarray(local_positions, dtype=float)
    if positions.ndim != 2 or positions.shape[1:] != (3,):
        raise ValueError("local_positions must have shape (N, 3).")
    values = np.asarray(shape.field(positions[:, 0], positions[:, 1], positions[:, 2]))
    expected_shape = (len(positions),)
    if values.shape != expected_shape:
        raise ValueError(
            "shape field must return one value per input point; "
            f"expected {expected_shape}, got {values.shape}."
        )
    if np.issubdtype(values.dtype, np.bool_):
        raise TypeError("shape field must return a real-valued implicit field, not booleans.")
    if not np.issubdtype(values.dtype, np.number) or np.issubdtype(
        values.dtype, np.complexfloating
    ):
        raise TypeError("shape field must return real numeric values.")
    try:
        values = values.astype(float, copy=False)
    except (TypeError, ValueError) as exc:
        raise TypeError("shape field must return real numeric values.") from exc
    if not np.isfinite(values).all():
        raise ValueError("shape field returned non-finite values.")
    return values


def resolve_shape_center(
    lattice: np.ndarray,
    center: Sequence[float] | None,
    center_frac: Sequence[float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve mutually exclusive Cartesian/fractional shape centers."""
    if center is not None and center_frac is not None:
        raise ValueError("center and center_frac are mutually exclusive.")
    if center_frac is not None:
        fractional = np.asarray(center_frac, dtype=float)
        if fractional.shape != (3,) or not np.isfinite(fractional).all():
            raise ValueError("center_frac must contain three finite fractional values.")
        return fractional @ lattice, fractional.copy()
    if center is None:
        fractional = np.full(3, 0.5, dtype=float)
        return fractional @ lattice, fractional
    cartesian = np.asarray(center, dtype=float)
    if cartesian.shape != (3,) or not np.isfinite(cartesian).all():
        raise ValueError("center must contain three finite Cartesian values.")
    return cartesian, cartesian @ np.linalg.inv(lattice)


def merge_stable_topk(
    best_ids: np.ndarray,
    best_scores: np.ndarray,
    candidate_ids: np.ndarray,
    candidate_scores: np.ndarray,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the smallest deterministic ``(score, id)`` pairs."""
    combined_ids = np.concatenate((best_ids, candidate_ids))
    combined_scores = np.concatenate((best_scores, candidate_scores))
    order = np.lexsort((combined_ids, combined_scores))[:count]
    return combined_ids[order], combined_scores[order]


__all__ = [
    "DEFAULT_SHAPE_BATCH_SIZE",
    "ImplicitShape",
    "NanoShape",
]


@dataclass(frozen=True, eq=False)
class RegionConstraint:
    """Contain or exclude positions relative to an explicit shape and center.

    For a custom dimensionless field, supply the angstrom multiplier
    `scale_A` and, for gradient use, its Cartesian derivative. The scaled
    residual then has units of angstroms but need not be a signed distance.
    Built-in sphere and box residuals use their analytic forms. Wrapped
    coordinates use the primary cell on periodic axes only.
    """

    shape: ImplicitShape
    center: Sequence[float] = (0., 0., 0.)
    inside: bool = True
    image: str = "unwrapped"
    scale_A: float | None = None
    field_gradient: Callable[[np.ndarray], np.ndarray] | None = None

    def __post_init__(self):
        if not isinstance(self.shape, ImplicitShape):
            raise ValueError("region shape must be an ImplicitShape")
        if not isinstance(self.inside, (bool, np.bool_)):
            raise ValueError("region inside flag must be Boolean")
        center = np.array(self.center, dtype=float, copy=True)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("region center must be three finite Cartesian coordinates")
        if self.image not in {"wrapped", "unwrapped"}:
            raise ValueError("region image must be wrapped or unwrapped")
        if self.scale_A is not None and (not np.isfinite(self.scale_A) or self.scale_A <= 0):
            raise ValueError("region scale must be positive and finite")
        if self.scale_A is None and self.shape._metric is None:
            raise ValueError("custom region fields require an explicit scale_A")
        center.setflags(write=False)
        object.__setattr__(self, "center", center)

    def evaluate(
        self, positions: np.ndarray, *, cell=None, pbc=(False, False, False),
        differentiate: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return signed residuals and, when requested, Cartesian gradients."""
        points = np.asarray(positions, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("region positions must be a finite N×3 array")
        if self.image == "wrapped" and any(pbc):
            if cell is None:
                raise ValueError("wrapped regions require a lattice")
            fractional = points @ np.linalg.inv(cell)
            flags = np.asarray(pbc, dtype=bool)
            fractional[:, flags] %= 1.
            points = fractional @ cell
        local = points - self.center
        scale = self.scale_A
        gradient = None
        if scale is None and self.shape._metric == "sphere":
            norm = np.linalg.norm(local, axis=1)
            residual = norm - float(self.shape.parameters["radius_A"])
            if differentiate:
                gradient = np.divide(local, norm[:, None], out=np.zeros_like(local), where=norm[:, None] > 0)
        elif scale is None and self.shape._metric == "box":
            half = np.asarray(self.shape.parameters["size_A"]) / 2
            axis_residual = np.abs(local) - half
            axes = np.argmax(axis_residual, axis=1)
            rows = np.arange(len(local))
            residual = axis_residual[rows, axes]
            if differentiate:
                gradient = np.zeros_like(local)
                gradient[rows, axes] = np.sign(local[rows, axes])
        elif scale is None and self.shape._metric == "ellipsoid":
            axes = np.asarray(self.shape.parameters["semi_axes_A"])
            scale = min(axes) / 2
            residual = scale * evaluate_shape_field(self.shape, local)
            if differentiate:
                gradient = (2 * scale) * local / np.square(axes)
        else:
            residual = scale * evaluate_shape_field(self.shape, local)
            if differentiate and self.field_gradient is not None:
                gradient = scale * np.asarray(self.field_gradient(local), dtype=float)
                if gradient.shape != local.shape or not np.isfinite(gradient).all():
                    raise ValueError("region field_gradient must return finite N×3 values")
        if not self.inside:
            residual = -residual
            if gradient is not None:
                gradient = -gradient
        return residual, gradient
