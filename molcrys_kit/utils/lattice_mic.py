"""Exact minimum-image and lattice shell enumeration on general cells.

This module is core-install safe (NumPy only). It implements two separate
contracts:

* :func:`minimum_image_cartesian` returns one shortest lattice image of a
  Cartesian displacement (ties break on lexicographically smallest shift).
* :func:`minimum_image_shifts` and :func:`fractional_minimum_image` apply that
  same shift, in batches and with partial periodicity. ``pbc is None`` means
  every axis is periodic.
* :func:`translations_within_cartesian` lists every integer cell shift whose
  image lies strictly inside an open Euclidean cutoff ball.

Fractional rounding folds a displacement into the coordinate cube. That cube
is not the Wigner–Seitz cell of a general lattice, so these functions never
treat ``np.rint`` as a minimum image. A fixed 27-image stencil is not a
substitute: a non-reduced basis can put the nearest image outside it.

The Fincke–Pohst walk operates on the Gram–Schmidt form of the active lattice
rows. Non-periodic axes and zero-length rows are skipped. When the 3×3 cell
determinant is below :data:`~molcrys_kit.constants.config.LATTICE_MIC_CELL_DET_EPS`,
fractional rounding is not used as a search bound, but enumeration on usable
rows still runs when periodic axes remain.

A component-wise fold is kept only when the Gram bound in
:func:`_fast_fold_is_certified` proves that image is the unique shortest one.
The bound uses the actual displacement, including components on open axes.
Anything near a tie, or any cell that is not strictly diagonal, goes to the
general catalog. The per-axis shell is used only when the Gram off-diagonal
is a numerical zero.
"""

from __future__ import annotations

import itertools

import numpy as np

from ..constants.config import (
    LATTICE_MIC_CELL_DET_EPS,
    LATTICE_MIC_ENUM_EPS,
    LATTICE_MIC_ENUM_MARGIN,
    LATTICE_MIC_GRAM_SCHMIDT_EPS,
    LATTICE_MIC_LENGTH_EPS,
    LATTICE_MIC_MAX_DISPLACEMENT,
    LATTICE_MIC_ROW_NORM_EPS,
    LATTICE_MIC_SHELL_PADDING_A,
)


def periodic_mask(pbc) -> np.ndarray:
    """Normalize an ASE-style ``pbc`` value to three booleans."""
    if pbc is None:
        return np.zeros(3, dtype=bool)
    if isinstance(pbc, (bool, np.bool_)):
        return np.full(3, bool(pbc), dtype=bool)
    values = np.asarray(pbc, dtype=bool).reshape(-1)
    if values.size == 1:
        return np.full(3, bool(values[0]), dtype=bool)
    if values.size != 3:
        return np.zeros(3, dtype=bool)
    return values.copy()


def _gram_schmidt_rows(basis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(mu, orthogonal, norm2)`` for row vectors."""
    count = basis.shape[0]
    mu = np.zeros((count, count), dtype=float)
    orthogonal = np.zeros((count, 3), dtype=float)
    norm2 = np.zeros(count, dtype=float)
    for i in range(count):
        vector = np.array(basis[i], dtype=float, copy=True)
        for j in range(i):
            if norm2[j] <= LATTICE_MIC_GRAM_SCHMIDT_EPS:
                mu[i, j] = 0.0
                continue
            mu[i, j] = float(np.dot(basis[i], orthogonal[j]) / norm2[j])
            vector -= mu[i, j] * orthogonal[j]
        orthogonal[i] = vector
        norm2[i] = float(np.dot(vector, vector))
    return mu, orthogonal, norm2


class LatticeEnumerationLimit(ValueError):
    """The lattice-shell walk exceeded its evaluation budget."""


def translations_within_cartesian(
    delta,
    cell,
    pbc,
    radius: float,
    *,
    max_evaluations: int | None = None,
) -> list[np.ndarray]:
    """Integer shifts ``S`` with ``||delta + S @ cell|| < radius``.

    ``max_evaluations`` counts coefficients the shell walk tries. Past that
    budget the walk raises :class:`LatticeEnumerationLimit` instead of
    continuing. ``None`` does not limit it.
    """
    delta = np.asarray(delta, dtype=float).reshape(3)
    cell = np.asarray(cell, dtype=float).reshape(3, 3)
    mask = periodic_mask(pbc)
    if radius <= 0.0 or not np.any(mask):
        if float(np.linalg.norm(delta)) < radius:
            return [np.zeros(3, dtype=int)]
        return []
    active = [
        axis
        for axis in range(3)
        if mask[axis] and float(np.linalg.norm(cell[axis])) > LATTICE_MIC_ROW_NORM_EPS
    ]
    if not active:
        if float(np.linalg.norm(delta)) < radius:
            return [np.zeros(3, dtype=int)]
        return []
    basis = cell[np.asarray(active, dtype=int)]
    mu, orthogonal, norm2 = _gram_schmidt_rows(basis)
    sigma = np.zeros(len(active), dtype=float)
    parallel2 = 0.0
    for level, length2 in enumerate(norm2):
        if length2 <= LATTICE_MIC_GRAM_SCHMIDT_EPS:
            continue
        sigma[level] = float(np.dot(delta, orthogonal[level]) / length2)
        parallel2 += sigma[level] ** 2 * length2
    outside2 = max(0.0, float(np.dot(delta, delta)) - parallel2)
    limit2 = float(radius) * float(radius)
    if outside2 >= limit2:
        return []
    found: list[np.ndarray] = []
    coeffs = np.zeros(len(active), dtype=int)
    evaluated = 0

    def walk(level: int, used2: float) -> None:
        nonlocal evaluated
        if norm2[level] <= LATTICE_MIC_GRAM_SCHMIDT_EPS:
            coeffs[level] = 0
            if level == 0:
                found.append(coeffs.copy())
            else:
                walk(level - 1, used2)
            return
        extra = float(sigma[level])
        for higher in range(level + 1, len(active)):
            extra += float(coeffs[higher]) * float(mu[higher, level])
        budget = limit2 - used2
        if budget < 0.0:
            return
        reach = float(np.sqrt(budget / norm2[level]))
        low = int(np.ceil(-reach - extra - LATTICE_MIC_ENUM_MARGIN))
        high = int(np.floor(reach - extra + LATTICE_MIC_ENUM_MARGIN))
        for coeff in range(low, high + 1):
            evaluated += 1
            if max_evaluations is not None and evaluated > max_evaluations:
                raise LatticeEnumerationLimit(
                    "lattice shell enumeration exceeded "
                    f"{max_evaluations} evaluations"
                )
            coeffs[level] = coeff
            used_next = used2 + (coeff + extra) ** 2 * float(norm2[level])
            if used_next > limit2 + LATTICE_MIC_ENUM_EPS:
                continue
            if level == 0:
                found.append(coeffs.copy())
            else:
                walk(level - 1, used_next)

    walk(len(active) - 1, outside2)
    shifts = []
    for coeff in found:
        shift = np.zeros(3, dtype=int)
        for local, axis in enumerate(active):
            shift[axis] = int(coeff[local])
        vector = delta + shift @ cell
        if float(np.dot(vector, vector)) < limit2:
            shifts.append(shift)
    shifts.sort(key=lambda item: (int(item[0]), int(item[1]), int(item[2])))
    return shifts


# Squared lengths of the same image can differ by a few ulps when one path
# evaluates ``(f+S) @ cell`` and another evaluates ``delta + S @ cell``.
_SQUARED_LENGTH_ULPS = 16.0 * float(np.finfo(float).eps)


def _tie_window(length2, other) -> float:
    """Absolute window on squared length, in Å², inside which two images tie.

    The floor is :data:`~molcrys_kit.constants.config.LATTICE_MIC_LENGTH_EPS`.
    Above that, the window is float64 roundoff of the squared length, not a
    looser physical distance.
    """
    scale = max(float(length2), float(other), 1.0)
    return max(LATTICE_MIC_LENGTH_EPS, _SQUARED_LENGTH_ULPS * scale)


def _tie_window_array(length2, other) -> np.ndarray:
    other = np.where(np.isfinite(other), other, 0.0)
    scale = np.maximum(np.maximum(length2, other), 1.0)
    return np.maximum(LATTICE_MIC_LENGTH_EPS, _SQUARED_LENGTH_ULPS * scale)


def _squared_length_prefers(length2, shift, best_length2, best_shift) -> bool:
    """Whether ``(length2, shift)`` replaces the current shortest image.

    Comparison is on squared Cartesian length. A gap inside
    :func:`_tie_window` is a tie and the lexicographically smaller integer
    shift wins. The scalar search, the batch catalog, and the scalar fallback
    all use this rule.
    """
    window = _tie_window(length2, best_length2)
    if length2 < best_length2 - window:
        return True
    if abs(length2 - best_length2) > window:
        return False
    left = tuple(int(value) for value in np.asarray(shift).reshape(3))
    right = tuple(int(value) for value in np.asarray(best_shift).reshape(3))
    return left < right


def _require_reducible(values: np.ndarray) -> None:
    """Refuse NaN, Inf and magnitudes at which an integer shift has no meaning."""
    if not np.all(np.abs(values) <= LATTICE_MIC_MAX_DISPLACEMENT):
        raise ValueError(
            "displacements must be finite and at most "
            f"{LATTICE_MIC_MAX_DISPLACEMENT:g} in magnitude"
        )


def minimum_image_cartesian(
    delta, cell, pbc=None, *, max_evaluations: int | None = None
) -> np.ndarray:
    """Shortest Cartesian image of ``delta`` under the periodic lattice."""
    delta = np.asarray(delta, dtype=float).reshape(3)
    _require_reducible(delta)
    cell = np.asarray(cell, dtype=float).reshape(3, 3)
    mask = periodic_mask(True if pbc is None else pbc)
    if not np.any(mask):
        return delta.copy()
    best_shift = np.zeros(3, dtype=int)
    best_vector = delta.copy()
    best_length2 = float(np.dot(best_vector, best_vector))
    if abs(float(np.linalg.det(cell))) > LATTICE_MIC_CELL_DET_EPS:
        fractional = delta @ np.linalg.inv(cell)
        rounded = np.zeros(3, dtype=int)
        rounded[mask] = -np.rint(fractional[mask]).astype(int)
        rounded_vector = delta + rounded @ cell
        rounded_length2 = float(np.dot(rounded_vector, rounded_vector))
        if _squared_length_prefers(rounded_length2, rounded, best_length2, best_shift):
            best_shift = rounded
            best_vector = rounded_vector
            best_length2 = rounded_length2
    radius = float(np.sqrt(max(best_length2, 0.0))) + LATTICE_MIC_SHELL_PADDING_A
    for shift in translations_within_cartesian(
        delta, cell, mask, radius, max_evaluations=max_evaluations
    ):
        vector = delta + shift @ cell
        length2 = float(np.dot(vector, vector))
        if _squared_length_prefers(length2, shift, best_length2, best_shift):
            best_shift = shift
            best_vector = vector
            best_length2 = length2
    return best_vector


_CATALOG_SHIFT_LIMIT = 2048


def _active_mask(pbc) -> np.ndarray:
    """Periodic axes for the batch API. ``None`` means fully periodic."""
    if pbc is None:
        return np.ones(3, dtype=bool)
    return periodic_mask(pbc)


def _lexicographic_less(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Row-wise ``tuple(left) < tuple(right)`` for integer ``(N, 3)`` arrays."""
    less = np.zeros(left.shape[0], dtype=bool)
    pending = np.ones(left.shape[0], dtype=bool)
    for axis in range(3):
        smaller = pending & (left[:, axis] < right[:, axis])
        greater = pending & (left[:, axis] > right[:, axis])
        less |= smaller
        pending &= ~(smaller | greater)
    return less


def _shifts_via_scalar(deltas, cell, mask) -> np.ndarray:
    """Integer shifts whose images match :func:`minimum_image_cartesian`."""
    deltas = np.asarray(deltas, dtype=float).reshape(-1, 3)
    shifts = np.zeros((len(deltas), 3), dtype=int)
    active = np.flatnonzero(mask)
    if not active.size:
        return shifts
    rows = cell[active]
    for index, delta in enumerate(deltas):
        vector = minimum_image_cartesian(delta, cell, mask)
        residual = vector - delta
        coeff, *_ = np.linalg.lstsq(rows.T, residual, rcond=None)
        shifts[index, active] = np.rint(coeff).astype(int)
    return shifts


def _unimodular_reduction(cell: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Integer ``U`` with ``U @ cell`` a shorter basis of the same lattice.

    Only periodic rows are combined. The result is unimodular, or the
    identity when that cannot be certified. Reduction only shrinks the later
    shell; the radius bound, not this basis, is what makes the search complete.
    """
    active = [
        axis
        for axis in range(3)
        if mask[axis] and float(np.linalg.norm(cell[axis])) > LATTICE_MIC_ROW_NORM_EPS
    ]
    if len(active) < 2:
        return np.eye(3, dtype=int)
    basis = np.array(cell, dtype=float, copy=True)
    transform = np.eye(3, dtype=int)
    for _ in range(16):
        changed = False
        for i in active:
            for j in active:
                if i == j:
                    continue
                denom = float(np.dot(basis[j], basis[j]))
                if denom <= LATTICE_MIC_GRAM_SCHMIDT_EPS:
                    continue
                shift = int(np.rint(float(np.dot(basis[i], basis[j]) / denom)))
                if shift == 0:
                    continue
                basis[i] = basis[i] - shift * basis[j]
                transform[i] = transform[i] - shift * transform[j]
                changed = True
        if not changed:
            break
    if abs(int(round(float(np.linalg.det(transform))))) != 1:
        return np.eye(3, dtype=int)
    return transform


def _metric_is_orthogonal(cell: np.ndarray) -> bool:
    """True when distinct cell rows are close enough to try a folded candidate.

    Passing this test does not accept the candidate. :func:`_fast_fold_is_certified`
    checks each displacement. A real interaxial angle still skips the candidate.
    """
    metric = cell @ cell.T
    off = np.array(metric, copy=True)
    np.fill_diagonal(off, 0.0)
    scale = float(np.max(np.abs(np.diag(metric))))
    return bool(np.max(np.abs(off)) <= 1e-12 * max(scale, 1.0))


def _gram_off_diagonal_is_numerical_zero(cell: np.ndarray) -> bool:
    """True when ``cell @ cell.T`` is diagonal down to a few ulps."""
    metric = np.asarray(cell, dtype=float) @ np.asarray(cell, dtype=float).T
    off = np.abs(metric)
    np.fill_diagonal(off, 0.0)
    scale = max(float(np.max(np.abs(np.diag(metric)))), 1.0)
    return bool(np.max(off) <= 8.0 * np.finfo(float).eps * scale)


_CELL_CACHE: dict[tuple, tuple] = {}


def _cell_terms(cell: np.ndarray, mask: np.ndarray) -> tuple:
    """What a batch of displacements needs that only the cell sets.

    Kept per cell, since small batches would otherwise spend their time here.
    """
    matrix = np.asarray(cell, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    key = (matrix.tobytes(), mask.tobytes())
    terms = _CELL_CACHE.get(key)
    if terms is None:
        gram = matrix @ matrix.T
        periodic = mask & (np.linalg.norm(matrix, axis=1) > LATTICE_MIC_ROW_NORM_EPS)
        diagonal = np.diag(gram).copy()
        off = np.abs(gram)
        np.fill_diagonal(off, 0.0)
        bias = off @ periodic.astype(float)
        singular = abs(float(np.linalg.det(matrix))) <= LATTICE_MIC_CELL_DET_EPS
        orthogonal = _metric_is_orthogonal(matrix)
        terms = (gram, periodic, diagonal, bias, diagonal - bias, singular, orthogonal)
        if len(_CELL_CACHE) >= _GENERAL_CACHE_MAX:
            _CELL_CACHE.clear()
        _CELL_CACHE[key] = terms
    return terms


def _fast_fold_is_certified(cell: np.ndarray, mask: np.ndarray, folded: np.ndarray) -> np.ndarray:
    """Whether each folded row is the unique shortest image.

    ``G = L L.T`` and ``q = G r`` for the folded fractional row ``r``. On the
    periodic axes,

    ``d_i = G_ii - sum_{j in P, j != i} |G_ij|``.

    For every nonzero periodic integer translation ``t``,

    ``(r+t)^T G (r+t) - r^T G r >= sum_i (d_i - 2|q_i|) |t_i|``.

    A right-hand side above the roundoff of those terms and above the tie window
    of the folded squared length proves that the scalar search, which treats a
    gap inside :func:`_tie_window` as a tie, would also take the fold. Open-axis
    components of ``r`` stay in ``q`` and are not assumed to lie in
    ``[-1/2, 1/2]``.
    """
    gram, periodic, diagonal, bias, dominance = _cell_terms(cell, mask)[:5]
    query = folded @ gram
    slack = dominance - 2.0 * np.abs(query)
    guard = 32.0 * np.finfo(float).eps * (
        np.abs(diagonal) + bias + 2.0 * np.abs(query) + 1.0
    )
    length2 = np.einsum("ij,ij->i", query, folded)
    window = 2.0 * _tie_window_array(length2, length2)
    safe = slack > guard + window[:, None]
    required = np.broadcast_to(periodic, safe.shape)
    return np.all(safe | ~required, axis=1)


def _fold_is_inside_packing_radius(cell, catalog, length) -> np.ndarray:
    """Whether each length is safely below half the shortest translation ``T``.

    Then ``|r+t|^2 - |r|^2 >= T (T - 2|r|)`` for every nonzero translation
    ``t``. The margins are those of :func:`_fast_fold_is_certified`.
    """
    vectors = catalog[np.any(catalog != 0, axis=1)] @ cell
    if not len(vectors):
        return np.zeros(len(length), dtype=bool)
    shortest = float(np.sqrt(np.einsum("ij,ij->i", vectors, vectors).min()))
    length2 = length * length
    guard = 64.0 * np.finfo(float).eps * (shortest * shortest + 1.0)
    window = 2.0 * _tie_window_array(length2, length2)
    return shortest * (shortest - 2.0 * length) > guard + window


def cartesian_offsets_within(cell, pbc, radius: float) -> list[np.ndarray]:
    """Nonzero ``S @ cell`` with ``||S @ cell|| < radius``.

    A numerically diagonal Gram matrix uses the per-axis bound
    ``|n_i| < radius / ||row_i||``. Any larger cross term keeps the general
    lattice walk.
    """
    matrix = np.asarray(cell, dtype=float).reshape(3, 3)
    mask = _active_mask(pbc)
    if radius <= 0.0 or not np.any(mask):
        return []
    boxed = _orthogonal_offset_box(matrix, mask, float(radius))
    if boxed is not None:
        return boxed
    return [
        shift.astype(float) @ matrix
        for shift in translations_within_cartesian(np.zeros(3), matrix, mask, radius)
        if np.any(shift)
    ]


def _orthogonal_offset_box(cell, mask, radius):
    """Per-axis shell. Only a numerically diagonal metric may use it.

    Any larger cross term goes back to :func:`translations_within_cartesian`.
    """
    if not _gram_off_diagonal_is_numerical_zero(cell):
        return None
    ranges = []
    for axis in range(3):
        length = float(np.linalg.norm(cell[axis]))
        if not mask[axis] or length <= LATTICE_MIC_ROW_NORM_EPS:
            ranges.append((0,))
            continue
        count = int(np.floor((radius - 1.0e-15) / length))
        if count > 8:
            return None
        ranges.append(range(-count, count + 1))
    limit2 = radius * radius
    offsets = []
    for raw in itertools.product(*ranges):
        if not any(raw):
            continue
        vector = np.asarray(raw, dtype=float) @ cell
        if float(vector @ vector) < limit2:
            offsets.append(vector)
    return offsets


def _orthogonal_shifts(frac: np.ndarray, cell: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Exact shifts when the metric is orthogonal.

    ``S = -floor(f + 1/2)`` puts a half-integer on the negative residue, which
    is the lexicographically smaller tied shift.
    """
    shifts = np.zeros(frac.shape, dtype=int)
    active = np.flatnonzero(_cell_terms(cell, mask)[1])
    if active.size:
        shifts[:, active] = -np.floor(frac[:, active] + 0.5).astype(int)
    return shifts


_GENERAL_CACHE: dict[tuple, tuple] = {}
_GENERAL_CACHE_MAX = 32


def _general_catalog(cell: np.ndarray, mask: np.ndarray):
    """Reduced basis and a shift list that covers every folded fractional vector."""
    key = (
        np.ascontiguousarray(cell, dtype=np.float64).tobytes(),
        np.ascontiguousarray(mask, dtype=np.bool_).tobytes(),
    )
    cached = _GENERAL_CACHE.get(key)
    if cached is not None:
        return cached
    transform = _unimodular_reduction(cell, mask)
    try:
        inverse = np.rint(np.linalg.inv(transform)).astype(int)
    except np.linalg.LinAlgError:
        transform = np.eye(3, dtype=int)
        inverse = transform.copy()
    if not np.array_equal(inverse @ transform, np.eye(3, dtype=int)):
        transform = np.eye(3, dtype=int)
        inverse = transform.copy()
    reduced = transform @ cell
    active = np.flatnonzero(mask)
    if active.size:
        corners = np.array(
            np.meshgrid(*([[-0.5, 0.5]] * active.size), indexing="ij"),
            dtype=float,
        ).reshape(active.size, -1).T
        frac = np.zeros((len(corners), 3))
        frac[:, active] = corners
        corner_radius = float(np.max(np.linalg.norm(frac @ reduced, axis=1)))
    else:
        corner_radius = 0.0
    radius = 2.0 * corner_radius + 1.0e-4
    volume = abs(float(np.linalg.det(reduced)))
    ball = (4.0 / 3.0) * np.pi * max(radius, 0.0) ** 3
    if (
        volume <= LATTICE_MIC_CELL_DET_EPS
        or radius <= 0.0
        or ball / max(volume, LATTICE_MIC_CELL_DET_EPS) > _CATALOG_SHIFT_LIMIT
    ):
        catalog = None
    else:
        found = translations_within_cartesian(np.zeros(3), reduced, mask, radius)
        catalog = (
            np.vstack(found).astype(int, copy=False)
            if found
            else np.zeros((0, 3), dtype=int)
        )
    prepared = (transform, inverse, reduced, catalog, corner_radius)
    if len(_GENERAL_CACHE) >= _GENERAL_CACHE_MAX:
        _GENERAL_CACHE.clear()
    _GENERAL_CACHE[key] = prepared
    return prepared


def _apply_catalog(frac, cell, mask, prepared) -> np.ndarray:
    transform, inverse, reduced, catalog, corner_radius = prepared
    count = len(frac)
    if catalog is None or len(catalog) == 0:
        return _shifts_via_scalar(frac @ cell, cell, mask)
    reduced_frac = frac @ inverse
    fold_index = np.zeros(reduced_frac.shape, dtype=np.int64)
    fold_index[:, mask] = np.rint(reduced_frac[:, mask]).astype(np.int64)
    folded = reduced_frac - fold_index
    length = np.linalg.norm(folded @ reduced, axis=1)
    overflow = length > corner_radius + 1.0e-6
    # Most folds are provably the unique shortest image: search only the rest.
    certified = _fold_is_inside_packing_radius(reduced, catalog, length)
    unsure = ~certified
    if np.any(unsure):
        certified[unsure] = _fast_fold_is_certified(reduced, mask, folded[unsure])
    certified &= ~overflow
    if np.any(certified):
        shifts = -(fold_index @ np.asarray(transform, dtype=np.int64))
        shifts[:, ~mask] = 0
        shifts = shifts.astype(int)
        rest = ~certified
        if np.any(rest):
            shifts[rest] = _apply_catalog(frac[rest], cell, mask, prepared)
        return shifts
    catalog64 = np.asarray(catalog, dtype=np.int64)
    mapped = catalog64 @ np.asarray(transform, dtype=np.int64)
    shifts = np.zeros((count, 3), dtype=int)
    transform64 = np.asarray(transform, dtype=np.int64)
    # A short batch pays more for a Python shell loop than for one broadcast.
    # A long batch keeps a running minimum so it does not allocate every image.
    if count * len(catalog64) <= 65536:
        images = folded[:, None, :] + catalog64
        cartesian = images @ reduced
        length2 = np.einsum("nki,nki->nk", cartesian, cartesian)
        nearest = length2.min(axis=1)
        eligible = length2 <= nearest[:, None] + _tie_window_array(nearest, nearest)[:, None]
        origin = mapped[None, :, :] - (fold_index @ transform64)[:, None, :]
        origin[:, :, ~mask] = 0
        active = eligible
        ceiling = np.iinfo(np.int64).max
        for axis in range(3):
            values = origin[:, :, axis]
            chosen = np.where(active, values, ceiling).min(axis=1)
            active = active & (values == chosen[:, None])
        pick = np.argmax(active, axis=1)
        shifts[:] = origin[np.arange(count), pick]
    else:
        best_length2 = np.full(count, np.inf)
        for raw, raw_mapped in zip(catalog64, mapped):
            cartesian = (folded + raw) @ reduced
            length2 = np.einsum("ij,ij->i", cartesian, cartesian)
            origin = raw_mapped.reshape(1, 3) - fold_index @ transform64
            origin[:, ~mask] = 0
            window = _tie_window_array(length2, best_length2)
            shorter = ~np.isfinite(best_length2) | (length2 < best_length2 - window)
            tied = np.isfinite(best_length2) & (np.abs(length2 - best_length2) <= window)
            take = shorter | (tied & _lexicographic_less(origin, shifts))
            best_length2[take] = length2[take]
            shifts[take] = origin[take]
    if np.any(overflow):
        shifts[overflow] = _shifts_via_scalar(frac[overflow] @ cell, cell, mask)
    return shifts


def _fractional_shifts(frac, cell, mask) -> np.ndarray:
    """Additive integer shifts for fractional displacements of shape ``(N, 3)``."""
    frac = np.asarray(frac, dtype=float).reshape(-1, 3)
    count = len(frac)
    if count == 0 or not np.any(mask):
        return np.zeros((count, 3), dtype=int)
    singular, orthogonal = _cell_terms(cell, mask)[5:]
    if singular:
        return _shifts_via_scalar(frac @ cell, cell, mask)
    if orthogonal:
        shifts = _orthogonal_shifts(frac, cell, mask)
        certified = _fast_fold_is_certified(cell, mask, frac + shifts)
        if np.all(certified):
            return shifts
        shifts = np.array(shifts, copy=True)
        shifts[~certified] = _apply_catalog(
            frac[~certified], cell, mask, _general_catalog(cell, mask)
        )
        return shifts
    return _apply_catalog(frac, cell, mask, _general_catalog(cell, mask))


def _prepare_displacements(deltas, cell, pbc):
    values = np.asarray(deltas, dtype=float)
    if values.shape[-1] != 3:
        raise ValueError("displacements must have shape (..., 3)")
    _require_reducible(values)
    matrix = np.asarray(cell, dtype=float).reshape(3, 3)
    single = values.ndim == 1
    flat = values.reshape(-1, 3)
    return flat, matrix, _active_mask(pbc), single, values.shape


def minimum_image_shifts(deltas, cell, pbc=None) -> np.ndarray:
    """Integer ``S`` with ``deltas + S @ cell`` a shortest periodic image.

    ``deltas`` is a Cartesian displacement, shape ``(3,)`` or ``(..., 3)``.
    Ties use :func:`_squared_length_prefers`: the tolerance is on squared
    Cartesian length, and the lexicographically smallest ``S`` wins. That is
    the same rule as :func:`minimum_image_cartesian` and the scalar fallback.
    Non-periodic components of ``S`` are zero.
    """
    flat, matrix, mask, single, shape = _prepare_displacements(deltas, cell, pbc)
    if flat.shape[0] == 0 or not np.any(mask):
        shifts = np.zeros(flat.shape, dtype=int)
    elif abs(float(np.linalg.det(matrix))) <= LATTICE_MIC_CELL_DET_EPS:
        shifts = _shifts_via_scalar(flat, matrix, mask)
    else:
        fractional = flat @ np.linalg.inv(matrix)
        shifts = _fractional_shifts(fractional, matrix, mask)
    if single:
        return shifts[0]
    return shifts.reshape(shape[:-1] + (3,))


def minimum_image_cartesian_many(deltas, cell, pbc=None) -> np.ndarray:
    """Batch form of :func:`minimum_image_cartesian`."""
    flat, matrix, mask, single, shape = _prepare_displacements(deltas, cell, pbc)
    shifts = minimum_image_shifts(flat, matrix, mask)
    images = flat + shifts @ matrix
    if single:
        return images[0]
    return images.reshape(shape)


def fractional_minimum_image(frac_delta, cell, pbc=None) -> np.ndarray:
    """Fractional displacements moved onto one shortest Cartesian image.

    The returned array is ``frac_delta + S`` with the same ``S`` as
    :func:`minimum_image_shifts`. Axes marked non-periodic are unchanged.
    Shape matches ``frac_delta``, which is ``(3,)`` or ``(..., 3)``.
    """
    flat, matrix, mask, single, shape = _prepare_displacements(frac_delta, cell, pbc)
    shifts = _fractional_shifts(flat, matrix, mask)
    images = flat + shifts
    if single:
        return images[0]
    return images.reshape(shape)
