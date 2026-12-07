"""Pair/image screening and the squared contact hinge at a single configuration.

IK screens afresh at each state. Trajectory optimization can freeze a superset
of these pairs and supply the lattice covered by its own restart policy.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING, Callable, NamedTuple, Sequence

import numpy as np

from ..constants.config import KINEMATICS_CONTACT_PAIR_BATCH_SIZE, KINEMATICS_POSITION_TOL_A
from ..utils.lattice_mic import translations_within_cartesian
from .contact_policy import _BoundContactPolicy
from .forward import _vjp_rows_with_context, tangent_size, tangent_slices, vjp

if TYPE_CHECKING:
    from .coordinates import KinematicState
    from .model import KinematicModel


_COINCIDENCE_TOLERANCE_A = float(KINEMATICS_POSITION_TOL_A)


@dataclass(frozen=True)
class _Pair:
    """One screened atom pair with a frozen integer image offset."""

    first: int
    second: int
    offset: tuple[int, int, int]

    @property
    def key(self) -> tuple[int, int, tuple[int, int, int]]:
        return (self.first, self.second, self.offset)


_IndexPair = tuple[int, int]


def _graph_adjacent(
    model: "KinematicModel",
    first: int,
    second: int,
    limit: int | None,
    cache: dict[_IndexPair, bool],
) -> bool:
    """True when two atoms are within ``limit`` bonds in the chemical graph.

    A bounded breadth-first search on
    :meth:`~molcrys_kit.kinematics.decomposition.StructureView.component_graph`
    (nodes are component-local indices). Atoms in different components have no
    graph path and are therefore never adjacency-excluded. The graph is used
    through its node mapping only, so no graph library API is required.
    """
    if limit is None:
        return False
    if first > second:
        first, second = second, first
    known = cache.get((first, second))
    if known is not None:
        return known
    atom_ids = model.atom_ids
    owner = model.view.component_of_atom(atom_ids[first])
    other = model.view.component_of_atom(atom_ids[second])
    if owner.index != other.index:
        cache[(first, second)] = False
        return False
    graph = model.view.component_graph(owner.index)
    source = owner.local_index(atom_ids[first])
    target = owner.local_index(atom_ids[second])
    frontier: deque[tuple[int, int]] = deque([(source, 0)])
    visited = {source}
    found = False
    while frontier:
        node, depth = frontier.popleft()
        if node == target and depth > 0:
            found = True
            break
        if depth >= limit:
            continue
        for neighbour in graph[node]:
            if neighbour not in visited:
                visited.add(neighbour)
                frontier.append((neighbour, depth + 1))
    cache[(first, second)] = found
    return found


def _lattice_offset(
    lattice: np.ndarray | None, offset: Sequence[float] | np.ndarray
) -> np.ndarray:
    """Cartesian shift of an integer image offset on one lattice.

    ``offset`` is in the lattice row convention, so the shift of the pair
    distance ``d = ||delta + m L||`` is ``m @ L``.
    """
    if lattice is None:  # pragma: no cover - offsets are zero without a lattice
        return np.zeros(3, dtype=float)
    return np.asarray(offset, dtype=float) @ np.asarray(lattice, dtype=float)


def _pair_offsets(
    delta: np.ndarray,
    lattice: np.ndarray | None,
    pbc: np.ndarray,
    radius: float,
    declared: Sequence[tuple[int, int, int]],
) -> list[tuple[int, int, int]]:
    """Offsets of one pair whose image is closer than ``radius``.

    Single convention (see the module docstring): ``delta = x_first - x_second``
    is the raw displacement and an offset ``m`` has distance
    ``||delta + m @ L||``. The automatic list is the exact Gram-Schmidt shell
    enumeration :func:`~molcrys_kit.utils.lattice_mic.translations_within_cartesian`,
    which returns every shift ``S`` with ``||delta + S @ L|| < radius`` on the
    supplied lattice; its bound is exact for that radius, so skewed cells whose
    lattice vectors cancel are handled without a per-axis range. A declared
    ``image_offsets`` set is scored on the same convention and filtered to the
    same open ball, so enumeration, storage and evaluation always describe the
    same image. The result is deterministic: the kernel returns its shifts in
    lexicographic order and a declared set is stored in validated sorted order.
    """
    if lattice is None:
        return [(0, 0, 0)] if float(np.linalg.norm(delta)) < radius else []
    if declared:
        return [
            tuple(int(value) for value in offset)
            for offset in declared
            if float(
                np.linalg.norm(
                    delta + _lattice_offset(lattice, np.asarray(offset, dtype=float))
                )
            )
            < radius
        ]
    cell = np.asarray(lattice, dtype=float)
    return [
        (int(shift[0]), int(shift[1]), int(shift[2]))
        for shift in translations_within_cartesian(delta, cell, pbc, radius)
    ]


def _pair_index_batches(n_atoms):
    """Yield bounded-size contiguous chunks of the upper triangle, including self pairs."""
    rows = np.arange(n_atoms, dtype=np.intp)
    row_offsets = rows * (2 * n_atoms - rows + 1) // 2
    total = n_atoms * (n_atoms + 1) // 2
    for offset in range(0, total, KINEMATICS_CONTACT_PAIR_BATCH_SIZE):
        flat = np.arange(offset, min(total, offset + KINEMATICS_CONTACT_PAIR_BATCH_SIZE))
        first = np.searchsorted(row_offsets, flat, side="right") - 1
        yield first, first + (flat - row_offsets[first])


def _batched_periodic_pairs(model, policy, lattice, positions, radius, pbc, cache, check_deadline=None):
    """Enumerate a reciprocal-axis-bounded image box in position batches."""
    if np.linalg.cond(lattice) > 1e6:
        return None
    inverse = np.linalg.inv(lattice)
    limits = radius * np.linalg.norm(inverse, axis=0)
    result = []
    for first, second in _pair_index_batches(len(positions)):
        if check_deadline is not None:
            check_deadline()
        chunk = _periodic_pair_chunk(model, policy, lattice, positions, radius, pbc, cache,
                                     inverse, limits, first, second, check_deadline)
        if chunk is None:
            return None
        result.extend(chunk)
    return tuple(sorted(result, key=lambda pair: pair.key))


def _periodic_pair_chunk(model, policy, lattice, positions, radius, pbc, cache, inverse, limits,
                         first, second, check_deadline):
    direct = positions[first] - positions[second]
    fractional = direct @ inverse
    if np.any(np.abs(fractional) > 2**30):
        return None
    roundoff = np.finfo(float).eps * (1 + np.max(np.abs(direct) @ np.abs(inverse), axis=0)) * 16
    width = np.where(pbc, np.floor(limits + .5 + roundoff), 0).astype(int)
    if np.prod(2 * width + 1, dtype=float) > 125:
        return None
    center = np.zeros_like(fractional, dtype=int)
    center[:, pbc] = -np.rint(fractional[:, pbc]).astype(int)
    fractional += center
    centered = direct + center @ lattice
    result = []
    for offset in product(*(range(-w, w+1) for w in width)):
        if check_deadline is not None:
            check_deadline()
        # |f_i| / ||L^{-1}[:, i]|| is a lower bound on the norm of f @ L.
        possible = np.flatnonzero((np.abs(fractional + offset) <= limits + roundoff).all(axis=1))
        vectors = centered[possible] + np.asarray(offset) @ lattice
        near = possible[np.linalg.norm(vectors, axis=1) < radius]
        for row in near:
            a, b = int(first[row]), int(second[row])
            shift = tuple(int(value) for value in center[row] + offset)
            if a == b and shift <= tuple(-value for value in shift):
                continue
            # Ordinary exclusions still enter the screen: threshold() applies the
            # severe-overlap floor so reaction images cannot pass through nuclei.
            if a != b and not any(shift) and _graph_adjacent(
                model, a, b, policy.policy.graph_distance_exclusion, cache
            ):
                continue
            result.append(_Pair(a, b, shift))
    return result


def _screen_pairs(
    model: "KinematicModel",
    policy: _BoundContactPolicy,
    lattice: np.ndarray | None,
    positions: np.ndarray,
    *,
    radius: float,
    declared: Sequence[tuple[int, int, int]],
    cache: dict[_IndexPair, bool],
    check_deadline: Callable[[], None] | None = None,
) -> tuple[_Pair, ...]:
    """Conservative pair/image superset below ``radius`` at one configuration.

    ``lattice`` is the lattice of that configuration, taken from
    :func:`~molcrys_kit.kinematics.forward.current_lattice`, so the enumeration
    never falls back to the reference lattice of the model.
    """
    pairs: list[_Pair] = []
    pbc = np.asarray(model.pbc, dtype=bool)
    if lattice is not None and pbc.any() and not declared and len(positions):
        batched = _batched_periodic_pairs(model, policy, lattice, positions, radius, pbc, cache, check_deadline)
        if batched is not None:
            return batched
    inverse = None
    if lattice is not None and pbc.any():
        try:
            inverse = np.linalg.inv(lattice)
        except np.linalg.LinAlgError:
            pass  # An exact search is still available for this periodic subgroup.
    for first_rows, second_rows in _pair_index_batches(len(positions)):
        if check_deadline is not None:
            check_deadline()
        deltas = positions[first_rows] - positions[second_rows]
        if lattice is None or not pbc.any():
            candidates = np.linalg.norm(deltas, axis=1) <= radius
        elif inverse is None:
            candidates = np.ones(len(deltas), dtype=bool)
        else:
            separated = deltas @ inverse
            separated[:, pbc] -= np.rint(separated[:, pbc])
            # Each reciprocal-axis projection is a lower bound on every
            # allowed image's Euclidean distance, including skewed cells.
            limits = radius*np.linalg.norm(inverse, axis=0)
            rounding = np.finfo(float).eps * (1 + np.abs(deltas) @ np.abs(inverse)) * 8
            candidates = (np.abs(separated) <= limits + rounding).all(axis=1)
        for first, second in zip(first_rows[candidates].tolist(), second_rows[candidates].tolist()):
            if check_deadline is not None:
                check_deadline()
            delta = positions[first] - positions[second]
            if first == second:
                offsets = [
                    offset
                    for offset in _pair_offsets(delta, lattice, pbc, radius, declared)
                    if any(offset)
                ]
                canonical = {
                    max(offset, tuple(-value for value in offset)) for offset in offsets
                }
                pair_iter = sorted(canonical)
            else:
                if (first, second) in policy.excluded_pairs:
                    continue
                bonded = _graph_adjacent(
                    model,
                    first,
                    second,
                    policy.policy.graph_distance_exclusion,
                    cache,
                )
                pair_iter = _pair_offsets(delta, lattice, pbc, radius, declared)
                if bonded:
                    pair_iter = [offset for offset in pair_iter if any(offset)]
            for offset in pair_iter:
                pairs.append(_Pair(first, second, offset))
    return tuple(pairs)


def _pair_displacement(pair: _Pair, positions: np.ndarray, lattice: np.ndarray | None):
    return (
        positions[pair.first]
        - positions[pair.second]
        + _lattice_offset(lattice, pair.offset)
    )


def _pair_distance(
    pair: _Pair, positions: np.ndarray, lattice: np.ndarray | None
) -> float:
    return float(np.linalg.norm(_pair_displacement(pair, positions, lattice)))


def _pair_energy(distance: float, threshold: float) -> float:
    """Squared hinge with a constant floor for coincident sites."""
    return max(0.0, threshold - max(distance, _COINCIDENCE_TOLERANCE_A)) ** 2


class _ChordMinimum(NamedTuple):
    pair: _Pair
    fraction: float
    distance: float
    direction: np.ndarray
    margin: float


def _cartesian_chord_minima(model, policy, first, second, adjacency, *, buffer=0., check_deadline=None):
    """Enumerate pair/image minima inside the chord's contact shell."""
    positions0, lattice0 = first
    positions1, lattice1 = second
    midpoint = (positions0 + positions1)/2
    motion = positions1 - positions0
    cutoff = policy.policy.max_threshold_A + buffer
    if lattice0 is None:
        lattice = delta_lattice = None
        radius = cutoff + np.linalg.norm(np.ptp(motion, axis=0))/2
    else:
        lattice = (lattice0 + lattice1)/2
        delta_lattice = lattice1 - lattice0
        half_cell_step = np.linalg.norm(delta_lattice, ord=2)/2
        lower_singular = np.linalg.svd(lattice, compute_uv=False)[-1] - half_cell_step
        lower_singular -= np.finfo(float).eps * max(1., np.linalg.norm(lattice, ord=2)) * 32
        if lower_singular <= 0:
            return None
        # For q the midpoint fractional displacement including the image,
        # the vector at u is q @ L(u) plus (u-1/2) times the residual motion.
        residual = motion - midpoint @ np.linalg.solve(lattice, delta_lattice)
        half_motion = np.linalg.norm(np.ptp(residual, axis=0))/2
        radius = (cutoff + half_motion)*(1 + half_cell_step/lower_singular)
    radius += np.finfo(float).eps * max(1., radius) * 16
    pairs = _screen_pairs(model, policy, lattice, midpoint, radius=radius, declared=(),
                          cache=adjacency, check_deadline=check_deadline)
    if not pairs:
        return ()
    i = np.array([pair.first for pair in pairs], dtype=np.intp)
    j = np.array([pair.second for pair in pairs], dtype=np.intp)
    start = positions0[i] - positions0[j]
    change = motion[i] - motion[j]
    if lattice is not None:
        images = np.array([pair.offset for pair in pairs], dtype=int)
        start += images @ lattice0
        change += images @ delta_lattice
    norm2 = np.einsum("ij,ij->i", change, change)
    projection = -np.einsum("ij,ij->i", start, change)
    location = np.clip(np.divide(projection, norm2, out=np.zeros_like(projection), where=norm2 > 0), 0., 1.)
    points = start + location[:, None]*change
    closest = np.linalg.norm(points, axis=1)
    thresholds = np.asarray([policy.threshold(*pair.key) for pair in pairs])
    directions = np.divide(points, closest[:, None], out=np.zeros_like(points),
                           where=closest[:, None] > _COINCIDENCE_TOLERANCE_A)
    margins = closest - thresholds
    return tuple(_ChordMinimum(pairs[index], float(location[index]), float(closest[index]),
                               directions[index], float(margins[index]))
                 for index in np.flatnonzero(margins < buffer))


def _cartesian_chord_contact_loss(model, policy, first, second, adjacency):
    """Sum contact deficits at the pair/image minima of one exported chord."""
    minima = _cartesian_chord_minima(model, policy, first, second, adjacency)
    return None if minima is None else sum(item.margin**2 for item in minima)


def _distance_gradient_rows(model, state, context, pairs, directions=None):
    """Adjoints of individual pair/image distances on one evaluated geometry."""
    positions, lattice = context.positions, context.lattice
    first = np.array([pair.first for pair in pairs], dtype=np.intp)
    second = np.array([pair.second for pair in pairs], dtype=np.intp)
    shifts = np.array([pair.offset for pair in pairs], dtype=int)
    if directions is None:
        displacements = positions[first] - positions[second]
        if lattice is not None:
            displacements += shifts @ lattice
        lengths = np.linalg.norm(displacements, axis=1)
        directions = np.divide(
            displacements, lengths[:, None], out=np.zeros_like(displacements),
            where=lengths[:, None] > _COINCIDENCE_TOLERANCE_A,
        )
    gradients = np.zeros((len(pairs), len(positions), 3))
    row = np.arange(len(pairs))
    gradients[row, first] += directions
    gradients[row, second] -= directions
    tangent = _vjp_rows_with_context(model, state, context, gradients)
    if model.cell_chart is not None and np.any(shifts):
        chart = model.cell_chart
        strain = state.values[model.layout.slice_for("cell")]
        cell = tangent_slices(model)["cell"]
        for index, step in enumerate(np.eye(chart.size)):
            image_steps = shifts @ chart.jvp(strain, step)
            tangent[:, cell.start + index] += np.einsum("ij,ij->i", directions, image_steps)
    return tangent


def _chord_gauge(positions, lattice, convention):
    if convention == "model" or lattice is None:
        return (positions, lattice), np.eye(3)
    lower = np.linalg.cholesky(lattice @ lattice.T)
    rotation = np.linalg.solve(lattice, lower)
    return (positions @ rotation, lower), rotation


def _chord_gradient_rows(model, state, context, minima, convention):
    """Differentiate the witness vectors in the declared output gauge."""
    (_, lower), rotation = _chord_gauge(context.positions, context.lattice, convention)
    normals = np.stack([record.direction for record in minima])
    pairs = [record.pair for record in minima]
    gradient = _distance_gradient_rows(model, state, context, pairs, normals @ rotation.T)
    if convention == "model" or model.cell_chart is None:
        return gradient
    lattice = context.lattice
    raw_vectors = np.stack([_pair_displacement(pair, context.positions, lattice) for pair in pairs])
    inverse_lower = np.linalg.inv(lower)
    chart = model.cell_chart
    strain = state.values[model.layout.slice_for("cell")]
    cell = tangent_slices(model)["cell"]
    for index, basis in enumerate(np.eye(chart.size)):
        derivative = chart.jvp(strain, basis)
        metric = derivative @ lattice.T + lattice @ derivative.T
        normalized = inverse_lower @ metric @ inverse_lower.T
        d_lower = lower @ (np.tril(normalized) - .5*np.diag(np.diag(normalized)))
        d_rotation = np.linalg.solve(lattice, d_lower - derivative @ rotation)
        gradient[:, cell.start+index] += np.einsum("ij,ij->i", normals, raw_vectors @ d_rotation)
    return gradient


def contact_energy_gradient(
    model: KinematicModel,
    state: KinematicState,
    positions: np.ndarray,
    lattice: np.ndarray | None,
    policy: _BoundContactPolicy,
    pairs: Sequence[_Pair],
    *,
    variable_cell: bool,
    clearance_A: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Evaluate the hinge and its state gradient for a supplied set of images."""
    total = 0.0
    cartesian = np.zeros_like(positions, dtype=float)
    lattice_gradient = np.zeros((3, 3))
    for pair in pairs:
        displacement = _pair_displacement(pair, positions, lattice)
        distance = float(np.linalg.norm(displacement))
        threshold = policy.threshold(pair.first, pair.second, pair.offset) + clearance_A
        total += _pair_energy(distance, threshold)
        if _COINCIDENCE_TOLERANCE_A < distance < threshold:
            derivative = (2.0 * (distance - threshold) / distance) * displacement
            cartesian[pair.first] += derivative
            cartesian[pair.second] -= derivative
            if variable_cell:
                lattice_gradient += np.outer(pair.offset, derivative)

    tangent = (
        vjp(model, state, cartesian)
        if np.any(cartesian)
        else np.zeros(tangent_size(model))
    )
    if variable_cell and np.any(lattice_gradient):
        # The position VJP includes atom motion. The periodic shift m @ L also
        # changes at fixed atom positions.
        chart = model.cell_chart
        strain = state.values[model.layout.slice_for("cell")]
        tangent[tangent_slices(model)["cell"]] += [
            np.sum(lattice_gradient * chart.jvp(strain, step))
            for step in np.eye(chart.size)
        ]
    return total, tangent
