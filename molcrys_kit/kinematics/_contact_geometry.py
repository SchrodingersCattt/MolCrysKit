"""Fresh exact periodic-image distances for independent contact checks."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..constants.config import LATTICE_MIC_SHELL_PADDING_A
from ..utils.lattice_mic import minimum_image_cartesian, translations_within_cartesian


def nearest_allowed_image(
    delta: np.ndarray,
    lattice: np.ndarray | None,
    pbc: Sequence[bool],
    *,
    exclude_zero: bool,
) -> tuple[float, tuple[int, int, int]] | None:
    """Nearest image of ``delta + shift @ lattice``, optionally excluding shift zero."""
    delta = np.asarray(delta, dtype=float)
    mask = np.asarray(pbc, dtype=bool)
    if lattice is None or not mask.any():
        return None if exclude_zero else (float(np.linalg.norm(delta)), (0, 0, 0))
    cell = np.asarray(lattice, dtype=float)
    if not exclude_zero:
        vector = minimum_image_cartesian(delta, cell, mask)
        shift = np.rint((vector - delta) @ np.linalg.inv(cell)).astype(int)
        return float(np.linalg.norm(vector)), tuple(int(x) for x in shift)
    rounded = np.zeros(3, dtype=int)
    fractional = delta @ np.linalg.inv(cell)
    rounded[mask] = -np.rint(fractional[mask]).astype(int)
    candidates = []
    if np.any(rounded):
        candidates.append(rounded.copy())
    for axis in np.flatnonzero(mask):
        for sign in (-1, 1):
            unit = np.zeros(3, dtype=int)
            unit[axis] = sign
            candidates.append(unit)
            candidate = rounded + unit
            if np.any(candidate):
                candidates.append(candidate)
    radius = min(float(np.linalg.norm(delta + shift @ cell)) for shift in candidates)
    shifts = translations_within_cartesian(
        delta, cell, mask, radius + LATTICE_MIC_SHELL_PADDING_A
    )
    allowed = [shift for shift in shifts if np.any(shift)]
    if not allowed:  # Numerical fallback to a known allowed candidate.
        allowed = candidates
    shift = min(
        allowed,
        key=lambda value: (float(np.linalg.norm(delta + value @ cell)), tuple(value)),
    )
    return float(np.linalg.norm(delta + shift @ cell)), tuple(int(x) for x in shift)
