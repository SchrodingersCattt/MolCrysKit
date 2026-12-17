"""Molecular-aware lifting of periodic paths and their segment geometry.

This module is a geometry layer. It does not interpolate, optimize or score a
path with an energy or a force, and it infers no mechanism. Given frames that
already exist, it answers three questions exactly:

* Which lattice image of each molecule makes the frame sequence continuous on
  the universal cover of the torus (*lifting*)?
* What is the vector, and the length under a replaceable metric, of each
  segment between consecutive lifted frames, including frames whose cells
  differ (*segment geometry*)?
* Which integer image a caller chose is preserved verbatim, never replaced by
  a minimum image (*explicit branches*).

Conventions
-----------
Cells are row-vector matrices ``L``. An integer image shift ``s`` displaces a
point by ``s @ L``. Non-periodic rows are replaced by the orthonormal
completion used by the periodic path constructor
(:func:`molcrys_kit.operations._periodic_path_geometry.complete_periodic_cell`),
so every cell used here is invertible. Fractional coordinates are
``f = x @ inv(L)``. With one periodic direction the two open rows are free, so
each later frame takes the rows of the previous one, turned by the rotation that
carries the previous periodic axis onto the new one.

A :class:`LiftingPlan` fixes the *units* of lifting. A unit is a finite
molecule: a connected component of the bond graph whose translation subgroup
has rank 0 (:func:`molcrys_kit.periodic.analyze_periodic_graph`). Its
intramolecular images are the *gauge*: integers ``g_a`` per atom such that
``x_a + g_a @ L`` places the unit in one contiguous embedding. The gauge
follows the declared image of every bond; no minimum image is taken inside a
unit, so a bond longer than half a cell stays on its declared branch.

Every frame must give each unit in the embedding the plan was built in, up to
one integer lattice translation of the whole unit. The lifted position of
atom ``a`` of unit ``u`` in frame ``k`` is::

    x_a + (g_a + N[k, u]) @ L_k

``N[k, u]`` is the unit image. It is the only thing that lifting chooses. It
is either given by the caller (*pinned*, used verbatim) or chosen so that the
unit continues the previous lifted frame: the integer that minimizes the
injected metric between the previous lifted unit and the new one, among the
images within a bounded neighbourhood of the nearest one, which is the image with
the shortest centroid segment of the chosen convention. Frame 0 is the
anchor: its unit images are zero unless pinned.

Segment convention
------------------
For frames ``k`` and ``k + 1`` with lifted fractional coordinates ``f_k``,
``f_{k+1}`` and cells ``L_k``, ``L_{k+1}``:

``SegmentConvention.MEAN_CELL`` (default)
    ``v = (f_{k+1} - f_k) @ (L_k + L_{k+1}) / 2``. The vector is the
    displacement relative to the co-deforming lattice, expressed in the mean
    cell. It does not change when a unit shifts by the same integer in both
    frames, is antisymmetric under path reversal, and equals the Cartesian
    difference when the two cells are equal.

``SegmentConvention.CARTESIAN``
    ``v = f_{k+1} @ L_{k+1} - f_k @ L_k``. This is the difference of the two
    lifted Cartesian positions, the treatment of
    :class:`molcrys_kit.operations.ArcLengthMetric` on a path. It equals the
    mean-cell vector plus the homogeneous strain drift
    ``(f_k + f_{k+1}) / 2 @ (L_{k+1} - L_k)``, which grows with the distance
    of the lifted image from the origin.

The cell part of a segment is :meth:`LiftedPath.cell_steps`. The metric
receives the two ``(positions, cell)`` points of the chosen convention, the
same call protocol as ``ArcLengthSampling.metric``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
from ase import Atoms

from ..constants.config import LATTICE_MIC_SHELL_PADDING_A
from ..constants.periodic_path import PERIODIC_PATH_CELL_TOLERANCE
from ..constants.path_lifting import (
    PATH_LIFTING_MAX_RELATIVE_CELL_STEP,
    PATH_LIFTING_STEP_MARGIN_CELL_FRACTION,
    PATH_LIFTING_TIE_TOLERANCE,
)
from ..periodic import PeriodicQuotientGraph, analyze_periodic_graph
from ..periodic._connectivity import spanning_potentials
from ..periodic._lattice import exact_shift
from ..structures.crystal import MolecularCrystal
from ..utils.lattice_mic import (
    LatticeEnumerationLimit,
    minimum_image_cartesian,
    translations_within_cartesian,
)
from ._path_core import materialize_atoms_frame
from ._periodic_path_geometry import complete_periodic_cell, records_to_edges
from .kinematic_arc import ArcLengthMetric

ImageShift = tuple[int, int, int]
Point = tuple[np.ndarray, np.ndarray]
Metric = Callable[[Point, Point], float]

_DEFAULT_METRIC: Metric = ArcLengthMetric()
_PERIODIC_COMPONENT_POLICIES = ("reject", "per_atom")


class PathLiftingError(ValueError):
    """Frames, plan or branch choices cannot define a lifted path."""


class SegmentConvention(str, Enum):
    """How the vector of a segment between two cells is defined."""

    MEAN_CELL = "mean_cell"
    CARTESIAN = "cartesian"

    @classmethod
    def coerce(cls, value: "SegmentConvention | str") -> "SegmentConvention":
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value))
        except ValueError:
            names = ", ".join(repr(item.value) for item in cls)
            raise PathLiftingError(
                f"unknown segment convention {value!r}; expected one of {names}"
            ) from None


@dataclass(frozen=True)
class LiftingConfig:
    """Metric, convention and numerical bounds of lifting.

    ``metric`` is ``None`` for the default
    :class:`~molcrys_kit.operations.ArcLengthMetric` with no cell weight,
    which is the Euclidean length of the segment vector. Any callable that
    maps two ``(positions, cell)`` points to a finite non-negative scalar can
    replace it. The lifting step and the detour ranking use the same metric.

    ``max_edge_length_change_A`` is a guard against a unit that was split by
    wrapping atoms one by one. ``None`` only reports the largest change of
    an intramolecular bond length from frame 0.

    ``step_margin_cell_fraction`` is a fraction of the shortest supplied
    periodic basis row, not of the shortest nonzero lattice vector. The
    default margin is therefore basis-dependent: a unimodular change of the
    same physical cell can change it.
    """

    metric: Metric | None = None
    convention: SegmentConvention | str = SegmentConvention.MEAN_CELL
    step_margin_cell_fraction: float = PATH_LIFTING_STEP_MARGIN_CELL_FRACTION
    max_relative_cell_step: float = PATH_LIFTING_MAX_RELATIVE_CELL_STEP
    tie_tolerance: float = PATH_LIFTING_TIE_TOLERANCE
    max_edge_length_change_A: float | None = None

    def __post_init__(self) -> None:
        if self.metric is not None and not callable(self.metric):
            raise PathLiftingError("metric must be callable or None")
        object.__setattr__(self, "convention", SegmentConvention.coerce(self.convention))
        for name in ("step_margin_cell_fraction", "tie_tolerance"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise PathLiftingError(f"{name} must be finite and non-negative")
        value = float(self.max_relative_cell_step)
        if not np.isfinite(value) or value <= 0:
            raise PathLiftingError("max_relative_cell_step must be positive and finite")
        limit = self.max_edge_length_change_A
        if limit is not None and (not np.isfinite(float(limit)) or float(limit) <= 0):
            raise PathLiftingError(
                "max_edge_length_change_A must be positive and finite or None"
            )

    @property
    def resolved_metric(self) -> Metric:
        return _DEFAULT_METRIC if self.metric is None else self.metric

    @property
    def metric_name(self) -> str:
        metric = self.resolved_metric
        return getattr(metric, "__name__", type(metric).__name__)


@dataclass(frozen=True)
class LiftingUnit:
    """Atoms that are lifted together by one integer image per frame.

    ``kind`` is ``"molecule"`` for a finite bond-graph component. It is
    ``"periodic_atom"`` for one atom of a component whose translation rank is
    positive, when the plan was built with ``periodic_components="per_atom"``;
    such a unit is not molecule-aware and ``source_rank`` records the rank of
    the component it came from.
    """

    atom_indices: tuple[int, ...]
    kind: str = "molecule"
    source_rank: int = 0


@dataclass(frozen=True, eq=False)
class LiftingPlan:
    """Units, intramolecular gauge and the bond edges they come from.

    ``gauge`` has shape ``(n_atoms, 3)``. For every edge ``(i, j, s)`` inside
    a molecule unit, ``gauge[j] - gauge[i] == s``, so ``x + gauge @ L`` is
    contiguous when ``s`` is the image of ``j`` relative to ``i`` in the
    coordinates ``x`` of the reference frame.
    """

    n_atoms: int
    pbc: tuple[bool, bool, bool]
    units: tuple[LiftingUnit, ...]
    unit_of_atom: np.ndarray
    gauge: np.ndarray
    edges: tuple[tuple[int, int, ImageShift], ...]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_edges(
        cls,
        n_atoms: int,
        edges: Iterable[tuple[int, int, Sequence[int]]],
        pbc: Sequence[bool] = (True, True, True),
        *,
        periodic_components: str = "reject",
    ) -> "LiftingPlan":
        """Build a plan from declared bond images.

        An edge ``(i, j, s)`` means that, in the reference coordinates, atom
        ``j`` sits at image ``s`` relative to atom ``i``: the bond vector is
        ``x_j + s @ L - x_i``. The shifts are the explicit periodic branch
        and are never replaced by a minimum image.

        Components with a positive translation rank are not finite molecules.
        ``periodic_components="reject"`` raises :class:`PathLiftingError` for
        them. ``"per_atom"`` lifts each of their atoms as a single-atom unit.
        """
        if periodic_components not in _PERIODIC_COMPONENT_POLICIES:
            raise PathLiftingError(
                "periodic_components must be one of "
                + ", ".join(repr(item) for item in _PERIODIC_COMPONENT_POLICIES)
            )
        count = _positive_int(n_atoms, "n_atoms")
        flags = _flags(pbc)
        rows: list[tuple[int, int, ImageShift]] = []
        for item in edges:
            try:
                first, second, shift = item
            except (TypeError, ValueError):
                raise PathLiftingError(
                    "each edge must be (atom_i, atom_j, image_shift)"
                ) from None
            first = _atom_index(first, count, "edge atom")
            second = _atom_index(second, count, "edge atom")
            image = _shift(shift, flags, "edge image shift")
            if first == second and not any(image):
                raise PathLiftingError("a self edge needs a nonzero image shift")
            rows.append((first, second, image))
        names = [str(index) for index in range(count)]
        graph_rows = [(str(i), str(j), s) for i, j, s in rows]
        graph = PeriodicQuotientGraph.from_edges(names, graph_rows, pbc=flags)
        analysis = analyze_periodic_graph(graph)
        potentials, _ = spanning_potentials(names, graph_rows)

        gauge = np.zeros((count, 3), dtype=int)
        units: list[LiftingUnit] = []
        periodic_atoms: list[int] = []
        for family in analysis.cover_families:
            members = sorted(int(node) for node in family.node_ids)
            rank = int(family.subgroup.rank)
            if rank == 0:
                for atom in members:
                    gauge[atom] = potentials[str(atom)]
                units.append(LiftingUnit(tuple(members), "molecule", 0))
                continue
            if periodic_components == "reject":
                raise PathLiftingError(
                    f"a bond-graph component of {len(members)} atoms (first atom "
                    f"{members[0]}) has translation rank {rank}; it is not a "
                    "finite molecule and cannot be lifted as one unit. Use "
                    'periodic_components="per_atom" to lift its atoms one by one'
                )
            periodic_atoms.extend(members)
            units.extend(LiftingUnit((atom,), "periodic_atom", rank) for atom in members)
        units.sort(key=lambda unit: unit.atom_indices[0])
        unit_of_atom = np.full(count, -1, dtype=int)
        for index, unit in enumerate(units):
            unit_of_atom[list(unit.atom_indices)] = index
        if np.any(unit_of_atom < 0):  # pragma: no cover - partition invariant
            raise PathLiftingError("lifting units do not cover every atom")
        gauge.setflags(write=False)
        unit_of_atom.setflags(write=False)
        return cls(
            n_atoms=count,
            pbc=flags,
            units=tuple(units),
            unit_of_atom=unit_of_atom,
            gauge=gauge,
            edges=tuple(rows),
            diagnostics={
                "unit_count": len(units),
                "molecule_count": sum(unit.kind == "molecule" for unit in units),
                "periodic_component_atoms": sorted(periodic_atoms),
                "periodic_components": periodic_components,
                "edge_count": len(rows),
                "nonzero_gauge_atoms": int(np.count_nonzero(np.any(gauge != 0, axis=1))),
            },
        )

    @classmethod
    def from_crystal(
        cls, crystal: MolecularCrystal, *, periodic_components: str = "reject"
    ) -> "LiftingPlan":
        """Build a plan from the bond records of a crystal.

        Atom order is ``crystal.to_ase()`` order. Each record is turned into
        an edge by the periodic-path adapter
        :func:`~molcrys_kit.operations._periodic_path_geometry.records_to_edges`,
        which reads the image from the stored coordinates. Frames must use
        the stored coordinates of this crystal as their reference embedding.
        """
        if not isinstance(crystal, MolecularCrystal):
            raise TypeError("crystal must be a MolecularCrystal")
        atoms = crystal.to_ase()
        positions = np.asarray(atoms.positions, dtype=float)
        pbc = np.asarray(crystal.pbc, dtype=bool)
        edges, _ = records_to_edges(
            crystal,
            positions,
            np.arange(len(positions)),
            np.asarray(crystal.lattice, dtype=float),
            pbc,
            tuple(crystal.get_bond_records()),
        )
        return cls.from_edges(
            len(positions),
            [(edge.left, edge.right, edge.shift) for edge in edges],
            tuple(bool(flag) for flag in pbc),
            periodic_components=periodic_components,
        )

    def unit_atom_arrays(self) -> list[np.ndarray]:
        return [np.asarray(unit.atom_indices, dtype=int) for unit in self.units]

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready summary of units and gauge."""
        return {
            "n_atoms": int(self.n_atoms),
            "pbc": [bool(flag) for flag in self.pbc],
            "units": [
                {
                    "atom_indices": list(unit.atom_indices),
                    "kind": unit.kind,
                    "source_rank": int(unit.source_rank),
                }
                for unit in self.units
            ],
            "gauge": self.gauge.tolist(),
            "edges": [[i, j, list(s)] for i, j, s in self.edges],
            "diagnostics": dict(self.diagnostics),
        }


@dataclass(frozen=True, eq=False)
class LiftedPath:
    """Continuous molecular lift of a frame sequence and its segment geometry.

    ``unit_images`` has shape ``(frames, units, 3)`` and ``atom_images``
    ``(frames, atoms, 3)``; the latter is the gauge plus the unit image of
    each atom, so ``positions(k)`` is the given position plus
    ``atom_images[k] @ completed_cells[k]``. ``pinned`` lists the
    ``(frame, unit)`` pairs whose image the caller chose. ``ambiguous_steps``
    lists every step whose best image was tied within the tolerance.
    """

    plan: LiftingPlan
    config: LiftingConfig
    cells: np.ndarray
    completed_cells: np.ndarray
    given_positions: np.ndarray
    fractional: np.ndarray
    unit_images: np.ndarray
    atom_images: np.ndarray
    pinned: tuple[tuple[int, int], ...]
    ambiguous_steps: tuple[dict[str, Any], ...]
    frames: tuple[Atoms, ...]
    diagnostics: dict[str, Any]

    @property
    def n_frames(self) -> int:
        return int(self.completed_cells.shape[0])

    def positions(self, frame: int | None = None) -> np.ndarray:
        """Lifted Cartesian positions of one frame, or of all frames."""
        if frame is None:
            return np.asarray([self.positions(k) for k in range(self.n_frames)])
        k = self._frame(frame)
        return self.given_positions[k] + self.atom_images[k] @ self.completed_cells[k]

    def segment_points(
        self, segment: int, convention: SegmentConvention | str | None = None
    ) -> tuple[Point, Point]:
        """The two ``(positions, cell)`` points of one segment."""
        k = self._segment(segment)
        resolved = (
            self.config.convention
            if convention is None
            else SegmentConvention.coerce(convention)
        )
        return _segment_points(
            self.fractional[k],
            self.fractional[k + 1],
            self.completed_cells[k],
            self.completed_cells[k + 1],
            resolved,
        )

    def segment_vectors(
        self, convention: SegmentConvention | str | None = None
    ) -> np.ndarray:
        """Per-atom segment vectors, shape ``(frames - 1, atoms, 3)``."""
        vectors = np.zeros((self.n_frames - 1, self.plan.n_atoms, 3))
        for k in range(self.n_frames - 1):
            first, second = self.segment_points(k, convention)
            vectors[k] = second[0] - first[0]
        return vectors

    def unit_segment_vectors(
        self, convention: SegmentConvention | str | None = None
    ) -> np.ndarray:
        """Centroid segment vector of every unit, shape ``(frames - 1, units, 3)``."""
        vectors = self.segment_vectors(convention)
        result = np.zeros((self.n_frames - 1, len(self.plan.units), 3))
        for u, atoms in enumerate(self.plan.unit_atom_arrays()):
            result[:, u, :] = vectors[:, atoms, :].mean(axis=1)
        return result

    def segment_lengths(
        self,
        metric: Metric | None = None,
        convention: SegmentConvention | str | None = None,
    ) -> np.ndarray:
        """Length of every segment under ``metric``.

        The default is the configured metric, which is the Euclidean length
        of the segment vector unless replaced.
        """
        measure = self.config.resolved_metric if metric is None else metric
        if not callable(measure):
            raise PathLiftingError("metric must be callable")
        return np.asarray(
            [
                _score(measure, *self.segment_points(k, convention))
                for k in range(self.n_frames - 1)
            ],
            dtype=float,
        )

    def cell_steps(self) -> np.ndarray:
        """Dimensionless cell change of every segment, shape ``(frames - 1, 3, 3)``.

        ``((L0)^-1 dL + (L1)^-1 dL) / 2`` with ``dL = L1 - L0``: the cell
        term of :class:`~molcrys_kit.operations.ArcLengthMetric`.
        """
        steps = np.zeros((self.n_frames - 1, 3, 3))
        for k in range(self.n_frames - 1):
            first, second = self.completed_cells[k], self.completed_cells[k + 1]
            change = second - first
            steps[k] = (
                np.linalg.solve(first, change) + np.linalg.solve(second, change)
            ) / 2.0
        return steps

    def to_atoms(self) -> list[Atoms]:
        """Lifted ASE frames. Coordinate-derived caches are dropped."""
        return [
            materialize_atoms_frame(
                frame,
                self.positions(k),
                info_updates={"path_lifted": True, "path_frame_index": int(k)},
            )
            for k, frame in enumerate(self.frames)
        ]

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready audit record: images, pins, ties and diagnostics."""
        return {
            "frame_count": self.n_frames,
            "convention": self.config.convention.value,
            "metric": self.config.metric_name,
            "unit_images": self.unit_images.tolist(),
            "pinned": [list(item) for item in self.pinned],
            "ambiguous_steps": [dict(item) for item in self.ambiguous_steps],
            "diagnostics": dict(self.diagnostics),
        }

    def _frame(self, frame: int) -> int:
        if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)):
            raise PathLiftingError("frame index must be an integer")
        k = int(frame)
        if not 0 <= k < self.n_frames:
            raise PathLiftingError(f"frame index {k} is outside 0..{self.n_frames - 1}")
        return k

    def _segment(self, segment: int) -> int:
        if isinstance(segment, bool) or not isinstance(segment, (int, np.integer)):
            raise PathLiftingError("segment index must be an integer")
        k = int(segment)
        if not 0 <= k < self.n_frames - 1:
            raise PathLiftingError(
                f"segment index {k} is outside 0..{self.n_frames - 2}"
            )
        return k


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise PathLiftingError(f"{name} must be a positive integer")
    return int(value)


def _atom_index(value: object, count: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PathLiftingError(f"{name} index must be an integer")
    index = int(value)
    if not 0 <= index < count:
        raise PathLiftingError(f"{name} index {index} is outside 0..{count - 1}")
    return index


def _flags(pbc: Sequence[bool]) -> tuple[bool, bool, bool]:
    values = tuple(pbc)
    if len(values) != 3:
        raise PathLiftingError("pbc must hold three flags")
    return tuple(bool(value) for value in values)  # type: ignore[return-value]


def _shift(value: Sequence[int], flags: Sequence[bool], name: str) -> ImageShift:
    try:
        shift = exact_shift(value, name)
    except (TypeError, ValueError) as error:
        raise PathLiftingError(str(error)) from None
    for component, periodic in zip(shift, flags):
        if component and not periodic:
            raise PathLiftingError(f"{name} {shift} is nonzero on a non-periodic axis")
    return shift


def _score(metric: Metric, first: Point, second: Point) -> float:
    value = metric(first, second)
    if np.ndim(value) != 0 or not np.isfinite(float(value)) or float(value) < 0:
        raise PathLiftingError("a metric must return a finite non-negative scalar")
    return float(value)


def _segment_points(
    first_fractional: np.ndarray,
    second_fractional: np.ndarray,
    first_cell: np.ndarray,
    second_cell: np.ndarray,
    convention: SegmentConvention,
) -> tuple[Point, Point]:
    if convention is SegmentConvention.MEAN_CELL:
        mean = 0.5 * (first_cell + second_cell)
        return (
            (first_fractional @ mean, first_cell),
            (second_fractional @ mean, second_cell),
        )
    return (
        (first_fractional @ first_cell, first_cell),
        (second_fractional @ second_cell, second_cell),
    )


@dataclass(frozen=True)
class _Prepared:
    positions: np.ndarray
    fractional: np.ndarray
    cells: np.ndarray
    completed: np.ndarray
    mask: np.ndarray
    frames: tuple[Atoms, ...]


def _prepare_frames(
    frames: Sequence[Atoms], plan: LiftingPlan, config: LiftingConfig, minimum: int = 1
) -> _Prepared:
    sequence = tuple(frames)
    if len(sequence) < minimum:
        raise PathLiftingError(f"at least {minimum} frame(s) are required")
    mask = np.asarray(plan.pbc, dtype=bool)
    positions, cells, completed = [], [], []
    numbers = None
    for index, frame in enumerate(sequence):
        if not isinstance(frame, Atoms):
            raise PathLiftingError("frames must be ASE Atoms objects")
        if len(frame) != plan.n_atoms:
            raise PathLiftingError(
                f"frame {index} has {len(frame)} atoms; the plan has {plan.n_atoms}"
            )
        if numbers is None:
            numbers = frame.numbers.copy()
        elif not np.array_equal(frame.numbers, numbers):
            raise PathLiftingError("frames must have identical atom order and elements")
        if not np.array_equal(np.asarray(frame.pbc, dtype=bool), mask):
            raise PathLiftingError(f"frame {index} periodic directions differ from the plan")
        cell = np.asarray(frame.cell[:], dtype=float)
        coordinates = np.asarray(frame.positions, dtype=float)
        if not np.all(np.isfinite(cell)) or not np.all(np.isfinite(coordinates)):
            raise PathLiftingError(f"frame {index} positions and cell must be finite")
        try:
            full = _complete_cell(cell, mask, completed[-1] if completed else None)
        except ValueError as error:
            raise PathLiftingError(f"frame {index} cell is not usable: {error}") from None
        positions.append(coordinates)
        cells.append(cell)
        completed.append(full)
    completed_array = np.asarray(completed)
    for k in range(len(sequence) - 1):
        mean = 0.5 * (completed_array[k] + completed_array[k + 1])
        try:
            relative = float(
                np.linalg.norm(
                    np.linalg.solve(mean, completed_array[k + 1] - completed_array[k])
                )
            )
        except np.linalg.LinAlgError:
            raise PathLiftingError(
                f"segment {k} has a singular mean cell: the cells of frames {k} and "
                f"{k + 1} are probably written in different lattice bases. Align the "
                "bases (for example with canonical_periodic_basis) or add frames"
            ) from None
        if relative > config.max_relative_cell_step:
            raise PathLiftingError(
                f"cells of frames {k} and {k + 1} differ by a relative change of "
                f"{relative:.3g}, above {config.max_relative_cell_step:g}; they are "
                "probably written in different lattice bases. Align the bases "
                "(for example with canonical_periodic_basis) or add frames"
            )
    position_array = np.asarray(positions)
    fractional = np.asarray(
        [
            np.linalg.solve(full.T, coordinates.T).T
            for full, coordinates in zip(completed_array, position_array)
        ]
    )
    return _Prepared(
        positions=position_array,
        fractional=fractional,
        cells=np.asarray(cells),
        completed=completed_array,
        mask=mask,
        frames=tuple(frame.copy() for frame in sequence),
    )


def _complete_cell(
    cell: np.ndarray, mask: np.ndarray, previous: np.ndarray | None
) -> np.ndarray:
    """Invertible cell of a frame whose open rows follow the previous frame.

    Two periodic axes fix the open direction. With one periodic axis any
    orthonormal pair perpendicular to it describes the same structure, and the
    canonical pair can jump between two nearly equal frames. Such a frame takes
    the previous pair turned by the minimal rotation between the two axes, so
    tilting a whole frame adds no motion and a reversed path reverses its
    segments. A twist about the axis is motion relative to the lattice.
    """
    full = complete_periodic_cell(cell, mask)
    if previous is None or int(mask.sum()) != 1:
        return full
    axis = int(np.flatnonzero(mask)[0])
    old = previous[axis] / np.linalg.norm(previous[axis])
    new = full[axis] / np.linalg.norm(full[axis])
    cosine = float(old @ new)
    if 1.0 + cosine <= PERIODIC_PATH_CELL_TOLERANCE:
        # A reversed axis has no minimal rotation; the cell-change check refuses it.
        return full
    x, y, z = np.cross(old, new)
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    rotation = np.eye(3) + skew + skew @ skew / (1.0 + cosine)
    full[~mask] = previous[~mask] @ rotation.T
    return full


def _shortest_periodic_vector(cell: np.ndarray, mask: np.ndarray) -> float:
    """Length of the shortest supplied periodic basis row.

    This is not the shortest nonzero lattice vector. A unimodular
    reparameterization of the same cell can change the value, so a default
    lifting margin built from it is basis-dependent.
    """
    rows = np.linalg.norm(cell[mask], axis=1) if mask.any() else np.zeros(0)
    return float(rows.min()) if rows.size else 0.0


def _unit_candidates(
    delta: np.ndarray,
    mean_cell: np.ndarray,
    mask: np.ndarray,
    extra_A: float,
    *,
    max_shell_evaluations: int | None = None,
) -> list[np.ndarray]:
    """Every image shift ``s`` with ``|delta + s @ cell| <= best + extra``.

    ``best`` is the exact minimum-image length. The ball carries the periodic
    neighbour tolerance as slack, so an image exactly on its boundary is kept
    whatever the rounding. The result is sorted lexicographically and always
    contains the minimum image. ``max_shell_evaluations`` bounds the shell
    walk itself; exceeding it raises :class:`PathLiftingError`.
    """
    try:
        best = minimum_image_cartesian(
            delta, mean_cell, mask, max_evaluations=max_shell_evaluations
        )
        radius = float(np.linalg.norm(best)) + extra_A + LATTICE_MIC_SHELL_PADDING_A
        found = translations_within_cartesian(
            delta,
            mean_cell,
            mask,
            radius,
            max_evaluations=max_shell_evaluations,
        )
    except LatticeEnumerationLimit as error:
        raise PathLiftingError(str(error)) from None
    return found if found else [np.zeros(3, dtype=int)]


def _tie_ordered(rows: Sequence[tuple], tolerance: float) -> list[tuple]:
    """Order ``(cost, key, ...)`` rows by cost, with ties ordered by ``key``.

    A row is tied with the lowest remaining cost when its cost is within
    ``tolerance`` of it; the tied rows are listed by ``key``, whatever their
    round-off order, and the next tie group starts at the lowest cost left.
    The first group is therefore exactly the rows from which
    :func:`lift_path` takes the smallest ``key`` (its ``_choose_image`` rule),
    so a ranked list agrees with the default lifting up to round-off.
    """
    ranked = sorted(rows, key=lambda row: (row[0], row[1]))
    ordered: list[tuple] = []
    start = 0
    while start < len(ranked):
        limit = ranked[start][0] + tolerance
        stop = start + 1
        while stop < len(ranked) and ranked[stop][0] <= limit:
            stop += 1
        ordered.extend(sorted(ranked[start:stop], key=lambda row: row[1]))
        start = stop
    return ordered


def _centroid_step(
    previous: np.ndarray,
    fresh: np.ndarray,
    first_cell: np.ndarray,
    second_cell: np.ndarray,
    convention: SegmentConvention,
) -> tuple[np.ndarray, np.ndarray]:
    """Centroid segment of a unit and the lattice its image shift moves it on.

    Shifting the unit by ``s`` adds ``s @ lattice`` to the segment vector of
    every atom, with ``lattice`` the mean cell for ``MEAN_CELL`` and the later
    cell for ``CARTESIAN``. The Euclidean metric is therefore minimized by the
    minimum image of the centroid segment on that lattice.
    """
    if convention is SegmentConvention.MEAN_CELL:
        mean = 0.5 * (first_cell + second_cell)
        return (fresh.mean(axis=0) - previous.mean(axis=0)) @ mean, mean
    return (
        fresh.mean(axis=0) @ second_cell - previous.mean(axis=0) @ first_cell,
        second_cell,
    )


def _choose_image(
    previous: np.ndarray,
    fresh: np.ndarray,
    first_cell: np.ndarray,
    second_cell: np.ndarray,
    mask: np.ndarray,
    config: LiftingConfig,
    *,
    max_shell_evaluations: int | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Image of one unit that continues ``previous`` under the metric."""
    mean = 0.5 * (first_cell + second_cell)
    delta, lattice = _centroid_step(
        previous, fresh, first_cell, second_cell, config.convention
    )
    extra = config.step_margin_cell_fraction * _shortest_periodic_vector(mean, mask)
    candidates = _unit_candidates(
        delta, lattice, mask, extra, max_shell_evaluations=max_shell_evaluations
    )
    metric = config.resolved_metric
    scores = [
        _score(
            metric,
            *_segment_points(
                previous, fresh + shift, first_cell, second_cell, config.convention
            ),
        )
        for shift in candidates
    ]
    best = min(scores)
    near = [i for i, value in enumerate(scores) if value <= best + config.tie_tolerance]
    chosen = candidates[near[0]]
    ties = [candidates[i] for i in near] if len(near) > 1 else []
    return np.asarray(chosen, dtype=int), ties


def _coerce_pins(
    pinned: Mapping[tuple[int, int], Sequence[int]] | None,
    frames: int,
    units: int,
    flags: np.ndarray,
) -> dict[tuple[int, int], np.ndarray]:
    result: dict[tuple[int, int], np.ndarray] = {}
    for key, value in dict(pinned or {}).items():
        try:
            frame, unit = key
        except (TypeError, ValueError):
            raise PathLiftingError("pinned keys must be (frame_index, unit_index)") from None
        frame = _atom_index(frame, frames, "pinned frame")
        unit = _atom_index(unit, units, "pinned unit")
        result[(frame, unit)] = np.asarray(
            _shift(value, flags, "pinned image"), dtype=int
        )
    return result


def lift_path(
    frames: Sequence[Atoms],
    plan: LiftingPlan,
    *,
    pinned: Mapping[tuple[int, int], Sequence[int]] | None = None,
    config: LiftingConfig | None = None,
) -> LiftedPath:
    """Lift a frame sequence so that every molecule moves continuously.

    ``frames`` are ASE images in the atom order of ``plan``. Cells may differ
    from frame to frame, but must be written in one lattice basis. Frame 0 is
    the anchor branch. Each later frame continues the previous one, one unit
    at a time, with the integer image that minimizes the configured metric.

    ``pinned`` maps ``(frame_index, unit_index)`` to an integer image that is
    used verbatim for that unit and frame, whatever its length. Later frames
    continue from the pinned image. A pin on frame 0 moves the anchor. The
    unit image is relative to the given coordinates: the lifted position is
    the given position plus ``(gauge + image) @ cell``.

    The result reports every pinned choice and every step whose best image
    was tied; the choice among tied images is the lexicographically smallest
    shift. Nothing is rewritten by a minimum image except the unpinned
    continuation step, which is the documented rule above.
    """
    if not isinstance(plan, LiftingPlan):
        raise TypeError("plan must be a LiftingPlan")
    config = config or LiftingConfig()
    prepared = _prepare_frames(frames, plan, config)
    count = prepared.positions.shape[0]
    units = plan.unit_atom_arrays()
    pins = _coerce_pins(pinned, count, len(units), prepared.mask)
    gauge = np.asarray(plan.gauge, dtype=int)
    base = prepared.fractional + gauge[None, :, :]
    images = np.zeros((count, len(units), 3), dtype=int)
    ambiguous: list[dict[str, Any]] = []
    for k in range(count):
        for u, atoms in enumerate(units):
            if (k, u) in pins:
                images[k, u] = pins[(k, u)]
                continue
            if k == 0:
                continue
            previous = base[k - 1, atoms] + images[k - 1, u]
            chosen, ties = _choose_image(
                previous,
                base[k, atoms],
                prepared.completed[k - 1],
                prepared.completed[k],
                prepared.mask,
                config,
            )
            images[k, u] = chosen
            if ties:
                ambiguous.append(
                    {
                        "frame": int(k),
                        "unit": int(u),
                        "tied_images": [[int(v) for v in shift] for shift in ties],
                        "chosen": [int(v) for v in chosen],
                    }
                )
    atom_images = gauge[None, :, :] + images[:, plan.unit_of_atom, :]
    fractional = prepared.fractional + atom_images
    lifted = LiftedPath(
        plan=plan,
        config=config,
        cells=prepared.cells,
        completed_cells=prepared.completed,
        given_positions=prepared.positions,
        fractional=fractional,
        unit_images=images,
        atom_images=atom_images,
        pinned=tuple(sorted(pins)),
        ambiguous_steps=tuple(ambiguous),
        frames=prepared.frames,
        diagnostics={},
    )
    diagnostics = _path_diagnostics(lifted, units)
    limit = config.max_edge_length_change_A
    if limit is not None and diagnostics["max_edge_length_change_A"] > limit:
        raise PathLiftingError(
            "an intramolecular bond changed length by "
            f"{diagnostics['max_edge_length_change_A']:.4g} A, above {limit:g} A; "
            "a unit was probably split by wrapping atoms individually"
        )
    object.__setattr__(lifted, "diagnostics", diagnostics)
    return lifted


def _path_diagnostics(lifted: LiftedPath, units: list[np.ndarray]) -> dict[str, Any]:
    plan = lifted.plan
    internal = [
        (i, j, s)
        for i, j, s in plan.edges
        if i != j and plan.unit_of_atom[i] == plan.unit_of_atom[j]
    ]
    change = 0.0
    if internal:
        left = np.asarray([edge[0] for edge in internal])
        right = np.asarray([edge[1] for edge in internal])
        # The lifted fractional difference of a bonded pair already carries
        # the declared image, because gauge[j] - gauge[i] equals the shift.
        lengths = np.asarray(
            [
                np.linalg.norm(
                    (lifted.fractional[k][right] - lifted.fractional[k][left])
                    @ lifted.completed_cells[k],
                    axis=1,
                )
                for k in range(lifted.n_frames)
            ]
        )
        change = float(np.max(np.abs(lengths - lengths[0])))
    step = 0.0
    if lifted.n_frames > 1:
        step = float(np.max(np.linalg.norm(lifted.unit_segment_vectors(), axis=2)))
    return {
        "frame_count": lifted.n_frames,
        "unit_count": len(units),
        "pinned_count": len(lifted.pinned),
        "ambiguous_step_count": len(lifted.ambiguous_steps),
        "max_unit_step_A": step,
        "max_edge_length_change_A": change,
    }


__all__ = [
    "LiftedPath",
    "LiftingConfig",
    "LiftingPlan",
    "LiftingUnit",
    "PathLiftingError",
    "SegmentConvention",
    "lift_path",
]
