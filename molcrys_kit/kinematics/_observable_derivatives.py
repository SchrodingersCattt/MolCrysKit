"""Shared chain rule for a user-defined observable's residual map."""

from __future__ import annotations

from typing import Any

import numpy as np


def residual_jvp(
    observable: Any, value: np.ndarray, target: np.ndarray, direction: np.ndarray
) -> np.ndarray:
    """Differentiate the residual map in value space along one direction."""
    value = np.asarray(value, dtype=float).reshape(-1)
    direction = np.asarray(direction, dtype=float).reshape(-1)
    step = (
        np.sqrt(np.finfo(float).eps)
        * max(1.0, float(np.linalg.norm(value)))
        / max(1.0, float(np.linalg.norm(direction)))
    )
    plus = np.asarray(
        observable.residual(value + step * direction, target), dtype=float
    ).reshape(-1)
    minus = np.asarray(
        observable.residual(value - step * direction, target), dtype=float
    ).reshape(-1)
    return (plus - minus) / (2 * step)
