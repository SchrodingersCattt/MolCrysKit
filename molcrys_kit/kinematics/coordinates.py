"""Coordinate charts, layout and immutable state for kinematic models.

The layer realises the product manifold described in ``docs/kinematics.md``
(section 2) as a flat ``float64`` vector plus a :class:`CoordinateLayout`.
Layout slots are always visited in one deterministic order - roots (body
order), joints, local modes, cell - so a state can be exchanged between
processes, tests and optimizers without hidden conventions.

Every value stored in a :class:`KinematicState` is *lifted*: torsions are
continuous angles (never wrapped), periodic root translations are unwrapped
fractional coordinates and rotations live in ``SO(3)``. Wrapping is an output
convention applied by :func:`wrap_angle`, never a state transition.

All lattice handling follows the row-vector convention of
:mod:`molcrys_kit.utils.geometry`: ``x_row = u_row @ L`` with lattice vectors
stored as rows of ``L``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterator, Mapping, Sequence

import numpy as np

from ..constants.config import KINEMATICS_CELL_ROTATION_GAUGE_TOL
from ..utils.geometry import (
    quaternion_slerp,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_quaternion,
)

ANGULAR_PERIOD = 2.0 * np.pi


class BranchPolicy(str, Enum):
    """How a chart chooses between equivalent interpolation branches.

    ``SHORTEST`` follows the shortest ``SO(3)`` geodesic. ``LIFT`` keeps the
    lifted values that the states already carry. Torsions and unwrapped
    fractional translations are continuous by construction, so their branch is
    fixed by the state; the direct planner never rewrites it.
    """

    SHORTEST = "shortest"
    LIFT = "lift"


def coerce_branch_policy(policy: BranchPolicy | str | None) -> BranchPolicy:
    """Resolve a public branch-policy name."""
    if policy is None:
        return BranchPolicy.SHORTEST
    if isinstance(policy, BranchPolicy):
        return policy
    try:
        return BranchPolicy(str(policy))
    except ValueError:
        raise ValueError(
            f"Unknown branch policy: {policy!r}; expected one of "
            f"{[member.value for member in BranchPolicy]}"
        ) from None


def wrap_angle(value: float, period: float = ANGULAR_PERIOD) -> float:
    """Wrap an angle into ``[-period/2, period/2)`` without losing sign."""
    if period <= 0:
        raise ValueError("period must be positive")
    return float(np.remainder(float(value) + 0.5 * period, period) - 0.5 * period)


def lift_angle(
    value: float,
    reference: float,
    period: float = ANGULAR_PERIOD,
) -> tuple[float, int]:
    """Lift ``value`` onto the branch nearest ``reference``.

    Returns the lifted angle and the integer winding separating it from the
    supplied representative, so ``value + winding * period == lifted``.
    """
    if period <= 0:
        raise ValueError("period must be positive")
    delta = float(value) - float(reference)
    winding = int(np.round(delta / period))
    lifted = float(reference) + (delta - winding * period)
    return lifted, winding


def interpolate_scalar(
    start: float,
    stop: float,
    fraction: float,
    *,
    period: float | None = None,
) -> float:
    """Interpolate one scalar coordinate on its chart.

    Lifted coordinates are continuous by construction; ``period`` documents
    the chart of periodic coordinates and never wraps the result.
    """
    del period
    return float(start) + float(fraction) * (float(stop) - float(start))


def interpolate_rotation(
    start: np.ndarray,
    stop: np.ndarray,
    fraction: float,
    *,
    policy: BranchPolicy | str | None = None,
) -> np.ndarray:
    """Interpolate two proper rotations with a quaternion geodesic."""
    resolved = coerce_branch_policy(policy)
    q0 = rotation_matrix_to_quaternion(np.asarray(start, dtype=float))
    q1 = rotation_matrix_to_quaternion(np.asarray(stop, dtype=float))
    if resolved is BranchPolicy.SHORTEST:
        if float(np.dot(q0, q1)) < 0.0:
            q1 = -q1
    return quaternion_to_rotation_matrix(quaternion_slerp(q0, q1, float(fraction)))


def _strain_generators() -> np.ndarray:
    """Return the six symmetric strain generators in Cartesian coordinates.

    Components ``0..2`` are the stretch generators ``E_aa = e_a e_a^T`` and
    components ``3..5`` the engineering-shear generators
    ``E_ab = (e_a e_b^T + e_b e_a^T) / 2`` in the order ``(01, 02, 12)``.
    """
    generators = np.zeros((6, 3, 3), dtype=float)
    axes = np.eye(3)
    index = 0
    for row in range(3):
        generators[index] = np.outer(axes[row], axes[row])
        index += 1
    for row in range(3):
        for col in range(row + 1, 3):
            generators[index] = 0.5 * (
                np.outer(axes[row], axes[col]) + np.outer(axes[col], axes[row])
            )
            index += 1
    return generators


STRAIN_GENERATORS = _strain_generators()

#: Component order of the off-diagonal (engineering-shear) strain components.
_SHEAR_COMPONENTS = ((0, 1), (0, 2), (1, 2))


@dataclass(frozen=True, eq=False)
class CellChart:
    """Bounded positive-determinant strain chart around a reference lattice.

    ``lattice(s) = reference_lattice @ expm(sum_a s_a E_a)`` with the six
    Cartesian symmetric generators :data:`STRAIN_GENERATORS`. The chart spans
    positive-definite deformations without a rotation component, so the global
    cell-rotation gauge is removed by construction and basis correspondence is
    the declared reference lattice.

    Parameterisation of the six coordinates: the first three are **stretch**
    components (the diagonal of the symmetric logarithm) and the last three are
    **engineering shear** components, i.e. ``s_ab`` is the sum of the two
    symmetric off-diagonal entries ``S_ab + S_ba`` of that logarithm, matching
    the ``(e_a e_b^T + e_b e_a^T) / 2`` generator which contributes ``s_ab / 2``
    to each off-diagonal entry of ``A(s)``. With that convention
    :meth:`strain_tensor` and :meth:`strain_from_lattice` are exact inverse maps
    on the symmetric part of the logarithm. ``max_strain`` bounds the
    dimensionless Frobenius norm ``||S||_F``, invariant under a Cartesian
    rotation; it is not the Euclidean norm of the engineering-shear vector.
    """

    reference_lattice: np.ndarray
    max_strain: float

    def __post_init__(self) -> None:
        lattice = np.asarray(self.reference_lattice, dtype=float)
        if lattice.shape != (3, 3):
            raise ValueError("reference_lattice must be a (3, 3) row matrix")
        if not np.isfinite(lattice).all():
            raise ValueError("reference_lattice must be finite")
        if np.linalg.det(lattice) <= 0.0:
            raise ValueError("reference_lattice must have positive determinant")
        if not np.isfinite(self.max_strain) or self.max_strain < 0.0:
            raise ValueError("max_strain must be a finite non-negative number")
        lattice = np.array(lattice, dtype=float, copy=True)
        lattice.setflags(write=False)
        object.__setattr__(self, "reference_lattice", lattice)

    @property
    def size(self) -> int:
        return 6

    def strain_tensor(self, strain: np.ndarray) -> np.ndarray:
        """Return ``A(s) = sum_a s_a E_a``.

        The stretch components land on the diagonal and an engineering shear
        component ``s_ab`` lands as ``s_ab / 2`` on both off-diagonal entries, so
        ``A(s)`` is symmetric with ``A(s)_ab = s_ab / 2``.
        """
        values = np.asarray(strain, dtype=float)
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError("strain must be finite and have shape (6,)")
        return np.einsum("a,aij->ij", values, STRAIN_GENERATORS)

    def strain_norm(self, strain: np.ndarray) -> float:
        """Dimensionless Frobenius norm of the Cartesian logarithmic strain."""
        return float(np.linalg.norm(self.strain_tensor(strain)))

    def strain_norm_squared_gradient(self, strain: np.ndarray) -> np.ndarray:
        """Gradient of ``||S||_F**2`` in engineering-shear coordinates."""
        tensor = self.strain_tensor(strain)
        return 2.0 * np.einsum("aij,ij->a", STRAIN_GENERATORS, tensor)

    def lattice(self, strain: np.ndarray) -> np.ndarray:
        """Evaluate the lattice at a strain value."""
        from scipy.linalg import expm

        tensor = self.strain_tensor(strain)
        if not np.any(tensor):
            return np.array(self.reference_lattice, dtype=float, copy=True)
        return self.reference_lattice @ expm(tensor)

    def strain_from_lattice(self, lattice: np.ndarray) -> np.ndarray:
        """Exact chart coordinates of a supplied lattice (symmetric-log branch).

        The deformation is ``F = inv(reference) @ lattice`` and the strain is
        the symmetric part ``S`` of ``logm(F)``; a deformation with a
        non-negligible rotational component is outside this chart's gauge and is
        refused. The three stretch components read the diagonal of ``S`` and the
        three engineering-shear components read ``S_ab + S_ba`` - the
        engineering-shear convention of :class:`CellChart`, not a scaling of the
        chart. Reading the off-diagonal entry once would return half the
        declared coordinate (the generator is the *symmetric* basis, so it
        contributes half of ``s_ab`` to each off-diagonal entry) and
        ``lattice(strain_from_lattice(L))`` would not be ``L``.

        Together with :meth:`strain_tensor` this is an exact inverse on the
        symmetric-log branch: ``lattice(strain_from_lattice(L)) == L`` for every
        ``L`` whose deformation has no rotational component. Magnitude
        (``max_strain``) is the caller's contract, not this method's.
        """
        from scipy.linalg import logm

        target = np.asarray(lattice, dtype=float)
        if target.shape != (3, 3) or not np.isfinite(target).all():
            raise ValueError("lattice must be a finite (3, 3) row matrix")
        if np.array_equal(target, self.reference_lattice):
            return np.zeros(6, dtype=float)
        determinant = float(np.linalg.det(target))
        if not np.isfinite(determinant) or determinant <= 0.0:
            raise ValueError("target lattice must have positive determinant")
        deformation = np.linalg.solve(self.reference_lattice, target)
        logarithm = logm(deformation)
        if not np.isfinite(logarithm).all():
            raise ValueError("the lattice deformation has a non-finite logarithm")
        if np.iscomplexobj(logarithm):
            if np.max(np.abs(logarithm.imag)) > KINEMATICS_CELL_ROTATION_GAUGE_TOL:
                raise ValueError("Deformation is not continuously deformable")
            logarithm = logarithm.real
        symmetric = 0.5 * (logarithm + logarithm.T)
        skew = 0.5 * (logarithm - logarithm.T)
        if np.linalg.norm(skew) > KINEMATICS_CELL_ROTATION_GAUGE_TOL * max(
            1.0, np.linalg.norm(symmetric)
        ):
            raise ValueError(
                "Lattice differs from the reference by a rotation; the strain "
                "chart does not represent cell rotations"
            )
        strain = np.empty(6, dtype=float)
        strain[:3] = np.diag(symmetric)
        for index, (row, column) in enumerate(_SHEAR_COMPONENTS, start=3):
            # Engineering shear: the symmetric generator contributes half of the
            # declared component to each off-diagonal entry, so the inverse adds
            # both entries instead of reading one.
            strain[index] = symmetric[row, column] + symmetric[column, row]
        return strain

    def jvp(self, strain: np.ndarray, strain_step: np.ndarray) -> np.ndarray:
        """Directional derivative ``dL/ds . ds`` as a ``(3, 3)`` row matrix."""
        from scipy.linalg import expm_frechet

        tensor = self.strain_tensor(strain)
        direction = self.strain_tensor(strain_step)
        if not np.any(tensor):
            return self.reference_lattice @ direction
        derivative = expm_frechet(tensor, direction, compute_expm=False)
        return self.reference_lattice @ derivative


@dataclass(frozen=True)
class RootSlot:
    """One floating root body: ``SO(3)`` pose plus translation."""

    body_id: str
    periodic: bool = False

    @property
    def size(self) -> int:
        return 7


@dataclass(frozen=True)
class JointSlot:
    """One scalar joint coordinate."""

    joint_id: str
    kind: str
    period: float | None = None
    bounds: tuple[float, float] | None = None

    @property
    def size(self) -> int:
        return 1

    @property
    def is_angular(self) -> bool:
        return self.kind in {"torsion", "revolute"}


@dataclass(frozen=True)
class LocalModeSlot:
    """One local (body-frame) deformation block with ``size`` components."""

    body_id: str
    mode_id: str
    size: int
    bounded: bool = True
    bounds: tuple[float, float] | None = None


@dataclass(frozen=True)
class CellSlot:
    """Variable-cell block backed by :class:`CellChart`."""

    chart: CellChart

    @property
    def size(self) -> int:
        return self.chart.size


@dataclass(frozen=True)
class CoordinateLayout:
    """Deterministic slot order and slicing for generalized coordinates."""

    roots: tuple[RootSlot, ...] = ()
    joints: tuple[JointSlot, ...] = ()
    local_modes: tuple[LocalModeSlot, ...] = ()
    cell: CellSlot | None = None
    _slices: Mapping[str, slice] = field(
        init=False, repr=False, compare=False, default_factory=dict
    )
    _size: int = field(init=False, repr=False, compare=False, default=0)

    def __post_init__(self) -> None:
        offsets: dict[str, slice] = {}
        cursor = 0
        for slot in self.roots:
            offsets[f"root:{slot.body_id}"] = slice(cursor, cursor + slot.size)
            cursor += slot.size
        for slot in self.joints:
            offsets[f"joint:{slot.joint_id}"] = slice(cursor, cursor + slot.size)
            cursor += slot.size
        for slot in self.local_modes:
            offsets[f"mode:{slot.mode_id}"] = slice(cursor, cursor + slot.size)
            cursor += slot.size
        if self.cell is not None:
            offsets["cell"] = slice(cursor, cursor + self.cell.size)
            cursor += self.cell.size
        object.__setattr__(self, "_slices", offsets)
        object.__setattr__(self, "_size", cursor)

    @property
    def size(self) -> int:
        """Total number of generalized coordinates."""
        return self._size

    @property
    def slices(self) -> Mapping[str, slice]:
        """Mapping of ``"root:<id>"``/``"joint:<id>"`` keys to vector slices."""
        return dict(self._slices)

    def slice_for(self, key: str) -> slice:
        """Return the slice of one slot key, raising a typed error otherwise."""
        try:
            return self._slices[key]
        except KeyError:
            raise KeyError(
                f"Unknown layout slot {key!r}; available keys: {sorted(self._slices)}"
            ) from None

    def joint_slots(self) -> Iterator[JointSlot]:
        return iter(self.joints)

    def describe(self) -> tuple[str, ...]:
        """One human-readable line per slot, in vector order."""
        lines: list[str] = []
        for slot in self.roots:
            kind = "periodic-root" if slot.periodic else "root"
            lines.append(
                f"{kind} {slot.body_id} so3+3 {self.slice_for(f'root:{slot.body_id}')}"
            )
        for slot in self.joints:
            chart = "periodic" if slot.period is not None else "bounded"
            lines.append(
                f"joint {slot.joint_id} {slot.kind}/{chart} "
                f"{self.slice_for(f'joint:{slot.joint_id}')}"
            )
        for slot in self.local_modes:
            lines.append(
                f"mode {slot.mode_id} on {slot.body_id} d={slot.size} "
                f"{self.slice_for(f'mode:{slot.mode_id}')}"
            )
        if self.cell is not None:
            lines.append(f"cell strain d=6 {self.slice_for('cell')}")
        return tuple(lines)


@dataclass(frozen=True)
class KinematicState:
    """Immutable generalized-coordinate vector in a fixed layout order.

    Values are always lifted: continuous torsions, unwrapped fractional root
    translations and proper rotations. Two states that differ only by a wrapped
    representative are *not* numerically equal; :func:`wrap_angle` and the
    diagnostics report are the places that compare modulo the period.
    """

    values: np.ndarray

    def __post_init__(self) -> None:
        values = np.array(self.values, dtype=float, copy=True)
        if values.ndim != 1:
            raise ValueError("KinematicState.values must be one-dimensional")
        if not np.isfinite(values).all():
            raise ValueError("KinematicState.values must be finite")
        values.setflags(write=False)
        object.__setattr__(self, "values", values)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, KinematicState):
            return NotImplemented
        return self.values.shape == other.values.shape and bool(
            np.array_equal(self.values, other.values)
        )

    def __hash__(self) -> int:
        return hash((self.values.shape, self.values.tobytes()))

    def __len__(self) -> int:
        return int(self.values.size)

    def as_array(self) -> np.ndarray:
        """Return a writable copy of the flat coordinate vector."""
        return np.array(self.values, dtype=float, copy=True)

    def replace_values(self, values: np.ndarray) -> "KinematicState":
        """Return a new state with a replaced coordinate vector."""
        return KinematicState(np.asarray(values, dtype=float))

    def slice(self, key: str, layout: CoordinateLayout) -> np.ndarray:
        """Return the values of one layout slot."""
        return self.values[layout.slice_for(key)]

    def is_close(self, other: "KinematicState", *, atol: float = 1e-12) -> bool:
        """Compare coordinate vectors elementwise."""
        if not isinstance(other, KinematicState):
            raise TypeError("is_close expects a KinematicState")
        return self.values.shape == other.values.shape and bool(
            np.allclose(self.values, other.values, rtol=0.0, atol=float(atol))
        )

    def describe(self, layout: CoordinateLayout) -> tuple[str, ...]:
        """Return one ``"<slot> <slice>"`` line with its current values."""
        return tuple(
            f"{line} = {np.array2string(self.values[layout.slice_for(line.split()[1])], precision=6)}"
            for line in layout.describe()
        )


def build_layout(
    *,
    roots: Sequence[RootSlot] = (),
    joints: Sequence[JointSlot] = (),
    local_modes: Sequence[LocalModeSlot] = (),
    cell: CellSlot | None = None,
) -> CoordinateLayout:
    """Convenience constructor for the decomposition builder."""
    return CoordinateLayout(
        roots=tuple(roots),
        joints=tuple(joints),
        local_modes=tuple(local_modes),
        cell=cell,
    )


def clip_state(
    state: KinematicState,
    layout: CoordinateLayout,
) -> tuple[KinematicState, tuple[str, ...]]:
    """Clip joint/mode boxes and project cell strain onto its Frobenius ball.

    Returns the clipped state and the ids of the slots that were clipped.
    Unbounded slots are never modified.
    """
    values = state.as_array()
    clipped: list[str] = []
    for key, bounds in _bounded_keys(layout):
        block = layout.slice_for(key)
        original = values[block].copy()
        values[block] = np.clip(values[block], bounds[0], bounds[1])
        if not np.array_equal(original, values[block]):
            clipped.append(key.split(":", 1)[1])
    if layout.cell is not None:
        block = layout.slice_for("cell")
        norm = layout.cell.chart.strain_norm(values[block])
        limit = float(layout.cell.chart.max_strain)
        if norm > limit:
            values[block] *= limit / norm
            clipped.append("cell")
    return KinematicState(values), tuple(clipped)


def _bounded_keys(
    layout: CoordinateLayout,
) -> Iterator[tuple[str, tuple[float, float]]]:
    for slot in layout.local_modes:
        if slot.bounds is not None:
            yield f"mode:{slot.mode_id}", slot.bounds
    for slot in layout.joints:
        if slot.bounds is not None:
            yield f"joint:{slot.joint_id}", slot.bounds


def root_slot(
    layout: CoordinateLayout,
    body_id: str,
) -> RootSlot | None:
    """Return the root slot of one body, or ``None`` when it is a child body."""
    for slot in layout.roots:
        if slot.body_id == body_id:
            return slot
    return None


def root_rotation(
    state: KinematicState,
    layout: CoordinateLayout,
    body_id: str,
) -> np.ndarray:
    """Return the root rotation matrix of one body as a ``(3, 3)`` array.

    Rotations are stored as quaternions ``(w, x, y, z)`` in the first four
    components of a root slot.
    """
    block = state.slice(f"root:{body_id}", layout)
    return quaternion_to_rotation_matrix(block[:4])


def root_translation(
    state: KinematicState,
    layout: CoordinateLayout,
    body_id: str,
    *,
    lattice: np.ndarray | None = None,
) -> np.ndarray:
    """Return the Cartesian root translation of one body.

    For a periodic root the stored components are unwrapped fractional
    coordinates, ``lattice`` is required, and the result is ``u_row @ L``.
    """
    slot = root_slot(layout, body_id)
    if slot is None:
        raise KeyError(f"body {body_id!r} has no root slot")
    block = layout.slice_for(f"root:{body_id}")
    translation = state.values[block.start + 4 : block.start + 7]
    if slot.periodic:
        if lattice is None:
            raise ValueError("periodic root translation needs a lattice")
        return translation @ np.asarray(lattice, dtype=float)
    return np.array(translation, dtype=float, copy=True)


def replace_root_pose(
    state: KinematicState,
    layout: CoordinateLayout,
    body_id: str,
    *,
    rotation: np.ndarray | None = None,
    translation: np.ndarray | None = None,
) -> KinematicState:
    """Return a new state with one root pose replaced."""
    values = state.as_array()
    block = layout.slice_for(f"root:{body_id}")
    if rotation is not None:
        values[block.start : block.start + 4] = rotation_matrix_to_quaternion(
            np.asarray(rotation, dtype=float)
        )
    if translation is not None:
        values[block.start + 4 : block.start + 7] = np.asarray(translation, dtype=float)
    return KinematicState(values)


def interpolate_states(
    layout: CoordinateLayout,
    start: KinematicState,
    stop: KinematicState,
    fraction: float,
    *,
    branch_policy: BranchPolicy | str | None = None,
) -> KinematicState:
    """Interpolate two states on their own charts, slot by slot.

    Rotations follow a quaternion geodesic, torsions stay on their lifted
    branch, unwrapped fractional translations interpolate linearly and the
    cell interpolates in strain coordinates.
    """
    if start.values.shape != stop.values.shape or start.values.shape[0] != layout.size:
        raise ValueError("states must match the layout before interpolation")
    result = start.as_array()
    fraction = float(fraction)
    policy = coerce_branch_policy(branch_policy)
    for slot in layout.roots:
        block = layout.slice_for(f"root:{slot.body_id}")
        rotation = interpolate_rotation(
            root_rotation(start, layout, slot.body_id),
            root_rotation(stop, layout, slot.body_id),
            fraction,
            policy=policy,
        )
        result[block.start : block.start + 4] = rotation_matrix_to_quaternion(rotation)
        result[block.start + 4 : block.start + 7] = start.values[
            block.start + 4 : block.start + 7
        ] + fraction * (
            stop.values[block.start + 4 : block.start + 7]
            - start.values[block.start + 4 : block.start + 7]
        )
    for slot in layout.joints:
        block = layout.slice_for(f"joint:{slot.joint_id}")
        result[block] = interpolate_scalar(
            float(start.values[block][0]),
            float(stop.values[block][0]),
            fraction,
            period=slot.period,
        )
    for slot in layout.local_modes:
        block = layout.slice_for(f"mode:{slot.mode_id}")
        result[block] = start.values[block] + fraction * (
            stop.values[block] - start.values[block]
        )
    if layout.cell is not None:
        block = layout.slice_for("cell")
        result[block] = start.values[block] + fraction * (
            stop.values[block] - start.values[block]
        )
    return KinematicState(result)


__all__ = [
    "ANGULAR_PERIOD",
    "STRAIN_GENERATORS",
    "BranchPolicy",
    "CellChart",
    "CellSlot",
    "CoordinateLayout",
    "JointSlot",
    "KinematicState",
    "LocalModeSlot",
    "RootSlot",
    "build_layout",
    "clip_state",
    "coerce_branch_policy",
    "interpolate_rotation",
    "interpolate_scalar",
    "interpolate_states",
    "lift_angle",
    "replace_root_pose",
    "root_rotation",
    "root_slot",
    "root_translation",
    "wrap_angle",
]
