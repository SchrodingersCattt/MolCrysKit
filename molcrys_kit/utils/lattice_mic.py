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
"""

from __future__ import annotations

import numpy as np

from ..constants.config import (
    LATTICE_MIC_CELL_DET_EPS,
    LATTICE_MIC_ENUM_EPS,
    LATTICE_MIC_ENUM_MARGIN,
    LATTICE_MIC_GRAM_SCHMIDT_EPS,
    LATTICE_MIC_LENGTH_EPS,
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


def translations_within_cartesian(
    delta,
    cell,
    pbc,
    radius: float,
) -> list[np.ndarray]:
    """Integer shifts ``S`` with ``||delta + S @ cell|| < radius``."""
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

    def walk(level: int, used2: float) -> None:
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


def _squared_length_prefers(length2, shift, best_length2, best_shift) -> bool:
    """Whether ``(length2, shift)`` replaces the current shortest image.

    ``length2`` is the squared Cartesian length in Å².
    :data:`~molcrys_kit.constants.config.LATTICE_MIC_LENGTH_EPS` is an absolute
    tolerance on that squared length. A gap inside the tolerance is a tie and
    the lexicographically smaller integer shift wins. The scalar search, the
    batch catalog, and the scalar fallback all use this rule.
    """
    if length2 < best_length2 - LATTICE_MIC_LENGTH_EPS:
        return True
    if abs(length2 - best_length2) > LATTICE_MIC_LENGTH_EPS:
        return False
    left = tuple(int(value) for value in np.asarray(shift).reshape(3))
    right = tuple(int(value) for value in np.asarray(best_shift).reshape(3))
    return left < right


def minimum_image_cartesian(delta, cell, pbc=None) -> np.ndarray:
    """Shortest Cartesian image of ``delta`` under the periodic lattice."""
    delta = np.asarray(delta, dtype=float).reshape(3)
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
    for shift in translations_within_cartesian(delta, cell, mask, radius):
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


def _fractional_shifts(frac, cell, mask) -> np.ndarray:
    """Additive integer shifts for fractional displacements of shape ``(N, 3)``."""
    frac = np.asarray(frac, dtype=float).reshape(-1, 3)
    count = len(frac)
    if count == 0 or not np.any(mask):
        return np.zeros((count, 3), dtype=int)
    if abs(float(np.linalg.det(cell))) <= LATTICE_MIC_CELL_DET_EPS:
        return _shifts_via_scalar(frac @ cell, cell, mask)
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
    reduced_frac = frac @ inverse
    fold_index = np.zeros(reduced_frac.shape, dtype=int)
    fold_index[:, mask] = np.rint(reduced_frac[:, mask]).astype(int)
    folded = reduced_frac - fold_index
    folded_norm = np.linalg.norm(folded @ reduced, axis=1)
    max_norm = float(np.max(folded_norm))
    radius = 2.0 * max_norm + 1.0e-4
    volume = abs(float(np.linalg.det(reduced)))
    ball = (4.0 / 3.0) * np.pi * radius**3
    if volume <= LATTICE_MIC_CELL_DET_EPS or ball / volume > _CATALOG_SHIFT_LIMIT:
        return _shifts_via_scalar(frac @ cell, cell, mask)
    catalog = translations_within_cartesian(np.zeros(3), reduced, mask, radius)
    if not catalog:
        return np.zeros((count, 3), dtype=int)
    best_length2 = np.full(count, np.inf)
    best_shift = np.zeros((count, 3), dtype=int)
    for raw in catalog:
        image = folded + raw
        cartesian = image @ reduced
        length2 = np.einsum("ij,ij->i", cartesian, cartesian)
        origin = (raw.reshape(1, 3) - fold_index) @ transform
        origin = np.asarray(origin, dtype=int)
        origin[:, ~mask] = 0
        # Same squared-length tolerance as :func:`_squared_length_prefers`.
        shorter = length2 < best_length2 - LATTICE_MIC_LENGTH_EPS
        tied = np.abs(length2 - best_length2) <= LATTICE_MIC_LENGTH_EPS
        take = shorter | (tied & _lexicographic_less(origin, best_shift))
        best_length2[take] = length2[take]
        best_shift[take] = origin[take]
    return best_shift


def _prepare_displacements(deltas, cell, pbc):
    values = np.asarray(deltas, dtype=float)
    if values.shape[-1] != 3:
        raise ValueError("displacements must have shape (..., 3)")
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
