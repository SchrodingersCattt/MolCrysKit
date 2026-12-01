"""Image-distance derivative with respect to a cell-chart strain.

The coverage bound for a frozen contact screen holds the integer offset ``m``
fixed while the lattice moves. The distance that bound differentiates is
``||(x_i - x_j) + m @ L(strain)||`` with ``L`` taken from the chart.
"""

from __future__ import annotations

import numpy as np

from .coordinates import CellChart


def image_distance_strain_jvp(
    chart: CellChart,
    strain: np.ndarray,
    positions: np.ndarray,
    pair_offset: tuple[int, int, int] | np.ndarray,
    atom_i: int,
    atom_j: int,
) -> tuple[float, np.ndarray]:
    """Return an image distance and ``d(distance) / d(strain)`` in ``R^6``.

    Positions are held fixed. Each column of the derivative is the unit image
    vector contracted with ``m @ chart.jvp(strain, e_a)``. A zero distance has
    no unique direction; the gradient is then the zero vector.
    """
    values = np.asarray(strain, dtype=float)
    points = np.asarray(positions, dtype=float)
    offset = np.asarray(pair_offset, dtype=float)
    separation = (
        points[int(atom_i)] - points[int(atom_j)] + offset @ chart.lattice(values)
    )
    distance = float(np.linalg.norm(separation))
    gradient = np.zeros(6, dtype=float)
    if distance == 0.0 or not np.isfinite(distance):
        return distance, gradient
    direction = separation / distance
    for index in range(6):
        step = np.zeros(6, dtype=float)
        step[index] = 1.0
        gradient[index] = float(direction @ (offset @ chart.jvp(values, step)))
    return distance, gradient


__all__ = ["image_distance_strain_jvp"]
