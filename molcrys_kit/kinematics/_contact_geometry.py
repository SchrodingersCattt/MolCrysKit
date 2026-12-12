"""Fresh exact periodic-image distances for independent contact checks."""

from __future__ import annotations

import numpy as np

from ..geometry.contacts import nearest_allowed_image as nearest_allowed_image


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
