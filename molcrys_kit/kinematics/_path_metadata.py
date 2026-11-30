"""Shared approximation provenance for direct and corrected paths."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .errors import KinematicError


def approximate_endpoints(
    model: Any,
    states: Sequence[Any],
    lambdas: Sequence[float],
    *,
    progress_tolerance: float,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Reconstruct available endpoints and their residuals against mapped targets."""
    from .inverse import _position_displacements

    actual: dict[str, np.ndarray] = {}
    residuals: dict[str, float] = {}
    targets = getattr(model, "pair_targets", {})
    for name, index, progress in (("initial", 0, 0.0), ("final", -1, 1.0)):
        try:
            achieved = np.asarray(model.forward(states[index]), dtype=float)
            if not np.isfinite(achieved).all():
                continue
            actual[name] = achieved.copy()
            target = targets.get(name)
            if (
                target is not None
                and abs(float(lambdas[index]) - progress) <= progress_tolerance
            ):
                displacement = _position_displacements(
                    model, states[index], achieved, np.asarray(target, dtype=float)
                )
                value = float(np.linalg.norm(displacement, axis=1).max())
                if np.isfinite(value):
                    residuals[name] = value
        except (KinematicError, ValueError, np.linalg.LinAlgError):
            # Keep an invalid state available for independent validation.
            continue
    return actual, residuals
