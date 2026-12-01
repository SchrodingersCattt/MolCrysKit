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
    excluded_offsets: Sequence[tuple[int, int, int]] = (),
) -> tuple[float, tuple[int, int, int]] | None:
    """Find the exact nearest image after excluding a finite set of offsets."""
    delta = np.asarray(delta, dtype=float)
    mask = np.asarray(pbc, dtype=bool)
    forbidden = {tuple(int(x) for x in offset) for offset in excluded_offsets}
    if exclude_zero:
        forbidden.add((0, 0, 0))
    if lattice is None or not mask.any():
        return (
            None
            if (0, 0, 0) in forbidden
            else (float(np.linalg.norm(delta)), (0, 0, 0))
        )
    cell = np.asarray(lattice, dtype=float)
    nearest = minimum_image_cartesian(delta, cell, mask)
    base = np.rint((nearest - delta) @ np.linalg.inv(cell)).astype(int)
    if not forbidden:
        return float(np.linalg.norm(nearest)), tuple(int(x) for x in base)
    candidates = [base]
    # A finite forbidden set cannot cover this many distinct shifts on a periodic axis.
    for axis in np.flatnonzero(mask):
        for step in range(1, len(forbidden) + 2):
            for sign in (-1, 1):
                candidate = base.copy()
                candidate[axis] += sign * step
                candidates.append(candidate)
    allowed_candidates = [
        item for item in candidates if tuple(int(x) for x in item) not in forbidden
    ]
    radius = min(
        float(np.linalg.norm(delta + shift @ cell)) for shift in allowed_candidates
    )
    shifts = translations_within_cartesian(
        delta, cell, mask, radius + LATTICE_MIC_SHELL_PADDING_A
    )
    allowed = [
        shift for shift in shifts if tuple(int(x) for x in shift) not in forbidden
    ]
    if not allowed:  # Numerical fallback to a known allowed candidate.
        allowed = allowed_candidates
    shift = min(
        allowed,
        key=lambda value: (float(np.linalg.norm(delta + value @ cell)), tuple(value)),
    )
    return float(np.linalg.norm(delta + shift @ cell)), tuple(int(x) for x in shift)


def severe_overlap_report(model, state, positions):
    """Independently screen every pair and periodic self-image for hard clashes.

    Ordinary contact-policy exclusions are deliberately not accepted here.
    The result reports the worst margin and count of atom pairs with at least
    one severe image; each distance uses the current state's lattice.
    """
    from ..constants import ATOMIC_RADII
    from ..constants.config import SANITY_CHECK_CONFIG
    from .forward import current_lattice

    array = np.asarray(positions, dtype=float)
    if array.shape != (len(model.atom_ids), 3) or not np.isfinite(array).all():
        raise ValueError(
            "severe-overlap positions must be finite and in model atom order"
        )
    periodic = bool(np.any(model.pbc))
    lattice = current_lattice(model, state)
    if periodic and lattice is None:
        raise ValueError("severe-overlap screen requires the state lattice")
    radii = [float(ATOMIC_RADII.get(symbol, 0.7)) for symbol in model.view.symbols]
    scale = float(SANITY_CHECK_CONFIG["hard_clash_scale"])
    tolerance = float(SANITY_CHECK_CONFIG["hard_clash_tolerance"])
    worst_margin = float("inf")
    worst_distance = float("inf")
    worst_limit = 0.0
    worst_pair = None
    violations = 0
    for first in range(len(radii)):
        for second in range(first if periodic else first + 1, len(radii)):
            nearest = nearest_allowed_image(
                array[first] - array[second],
                lattice,
                model.pbc,
                exclude_zero=first == second,
            )
            if nearest is None:
                continue
            distance, offset = nearest
            limit = max(0.0, scale * (radii[first] + radii[second]) - tolerance)
            margin = distance - limit
            if margin < 0:
                violations += 1
            if margin < worst_margin:
                worst_margin, worst_distance, worst_limit = margin, distance, limit
                worst_pair = (first, second, offset)
    return {
        "violation_count": violations,
        "minimum_margin_A": worst_margin,
        "distance_A": worst_distance,
        "limit_A": worst_limit,
        "pair": worst_pair,
    }
