"""Shared Cremer–Pople geometry and Cartesian Fourier coordinates.

The ordered ring normal is the normalized cross product of the first sine and
cosine reference vectors. Paired modes are ``(cos, -sin)`` and an even ring
ends with its signed alternating mode. No phase is used internally, including
at a planar ring. All input coordinates are contiguous Cartesian positions.
"""

from __future__ import annotations

from functools import lru_cache
from numbers import Integral

import numpy as np

from ..constants.config import RING_CONFORMATION_TOLERANCE_FACTOR


class DegeneratePuckeringGeometryError(ValueError):
    """The ordered coordinates cannot define a Cremer–Pople reference plane."""


def reference_plane(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the oriented unit normal, center and centered coordinates."""
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3 or len(positions) < 3:
        raise ValueError("ring positions must have shape (N, 3) with N >= 3")
    if not np.isfinite(positions).all():
        raise DegeneratePuckeringGeometryError("Ring positions must be finite.")
    n = len(positions)
    relative = positions - positions[0]
    center_offset = relative.mean(axis=0)
    center = positions[0] + center_offset
    centered = relative - center_offset
    scale = float(np.max(np.abs(centered)))
    if scale == 0.0:
        raise DegeneratePuckeringGeometryError(
            "All ring atoms are coincident; cannot define a ring plane."
        )
    normalized = centered / scale
    tolerance = RING_CONFORMATION_TOLERANCE_FACTOR * np.finfo(float).eps * max(n, 3)
    singular_values = np.linalg.svd(normalized, compute_uv=False)
    if singular_values[0] == 0.0:
        raise DegeneratePuckeringGeometryError(
            "All ring atoms are coincident; cannot define a ring plane."
        )
    if singular_values[1] <= tolerance * singular_values[0]:
        raise DegeneratePuckeringGeometryError(
            "Ring atoms are collinear; cannot define a ring plane."
        )
    angles = 2.0 * np.pi * np.arange(n) / n
    r1 = np.sin(angles) @ normalized
    r2 = np.cos(angles) @ normalized
    normal = np.cross(r1, r2)
    norm = np.linalg.norm(normal)
    r1_norm, r2_norm = np.linalg.norm(r1), np.linalg.norm(r2)
    if (
        r1_norm <= tolerance
        or r2_norm <= tolerance
        or norm <= tolerance * r1_norm * r2_norm
    ):
        raise DegeneratePuckeringGeometryError(
            "Cremer-Pople reference plane is undefined for this ordered geometry."
        )
    return normal / norm, center, centered


@lru_cache(maxsize=128)
def fourier_matrix(ring_size: int) -> np.ndarray:
    """Orthonormal ``(N-3, N)`` matrix mapping displacements to CP vector."""
    if (
        isinstance(ring_size, (bool, np.bool_))
        or not isinstance(ring_size, Integral)
        or ring_size < 3
    ):
        raise ValueError("ring_size must be an integer >= 3")
    n = int(ring_size)
    indices = np.arange(n)
    rows = []
    for mode in range(2, (n - 1) // 2 + 1):
        angles = 2.0 * np.pi * mode * indices / n
        rows.extend(
            (np.sqrt(2.0 / n) * np.cos(angles), -np.sqrt(2.0 / n) * np.sin(angles))
        )
    if n % 2 == 0:
        rows.append((-1.0) ** indices / np.sqrt(n))
    result = np.asarray(rows, dtype=float).reshape((n - 3, n))
    result.setflags(write=False)
    return result


def cartesian_cp(
    positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return CP vector, normal displacements, normal and center from positions."""
    normal, center, centered = reference_plane(positions)
    z = centered @ normal
    return fourier_matrix(len(centered)) @ z, z, normal, center


def cp_to_polar(ring_size: int, vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert Cartesian CP coordinates to legacy amplitudes and phases."""
    fourier_matrix(ring_size)
    n = int(ring_size)
    values = np.asarray(vector, dtype=float)
    if values.shape != (n - 3,) or not np.isfinite(values).all():
        raise ValueError(f"CP vector must be finite with shape {(n - 3,)}")
    paired = max(0, (n - 1) // 2 - 1)
    amplitudes = np.empty(paired + int(n % 2 == 0), dtype=float)
    phases = np.empty_like(amplitudes)
    for index in range(paired):
        a, b = values[2 * index : 2 * index + 2]
        amplitudes[index] = np.hypot(a, b)
        phases[index] = np.arctan2(b, a) if amplitudes[index] != 0.0 else 0.0
    if n % 2 == 0:
        amplitudes[-1] = values[-1]
        phases[-1] = np.nan
    return amplitudes, phases


def polar_to_cp(
    ring_size: int, amplitudes: np.ndarray, phases: np.ndarray
) -> np.ndarray:
    """Convert legacy amplitudes/phases to Cartesian CP coordinates.

    Paired phases are finite radians; the even terminal phase must be NaN.
    """
    fourier_matrix(ring_size)
    n = int(ring_size)
    paired = max(0, (n - 1) // 2 - 1)
    amplitudes = np.asarray(amplitudes, dtype=float)
    phases = np.asarray(phases, dtype=float)
    shape = (paired + int(n % 2 == 0),)
    if amplitudes.shape != shape or phases.shape != shape:
        raise ValueError(f"amplitudes and phases must have shape {shape}")
    if not np.isfinite(amplitudes).all() or not np.isfinite(phases[:paired]).all():
        raise ValueError("amplitudes and paired phases must be finite")
    if n % 2 == 0 and not np.isnan(phases[-1]):
        raise ValueError("the even-ring terminal phase must be NaN")
    values = np.empty(n - 3, dtype=float)
    for index in range(paired):
        values[2 * index] = amplitudes[index] * np.cos(phases[index])
        values[2 * index + 1] = amplitudes[index] * np.sin(phases[index])
    if n % 2 == 0:
        values[-1] = amplitudes[-1]
    return values


def cp_jvp(positions: np.ndarray, tangent: np.ndarray) -> np.ndarray:
    """Analytic directional derivative of the Cartesian CP vector."""
    points = np.asarray(positions, dtype=float)
    direction = np.asarray(tangent, dtype=float)
    if direction.shape != points.shape or not np.isfinite(direction).all():
        raise ValueError("CP tangent must be finite and have the ring-position shape")
    normal, _, centered = reference_plane(points)
    scale = float(np.max(np.abs(centered)))
    normalized = centered / scale
    dcentered = direction - direction.mean(axis=0)
    dnormalized = dcentered / scale
    angles = 2.0 * np.pi * np.arange(len(points)) / len(points)
    sine, cosine = np.sin(angles), np.cos(angles)
    r1, r2 = sine @ normalized, cosine @ normalized
    cross = np.cross(r1, r2)
    dcross = np.cross(sine @ dnormalized, r2) + np.cross(r1, cosine @ dnormalized)
    dnormal = (dcross - normal * np.dot(normal, dcross)) / np.linalg.norm(cross)
    dz = dcentered @ normal + centered @ dnormal
    return fourier_matrix(len(points)) @ dz


def cp_vjp(positions: np.ndarray, cotangent: np.ndarray) -> np.ndarray:
    """Analytic Cartesian adjoint of :func:`cp_jvp`."""
    points = np.asarray(positions, dtype=float)
    normal, _, centered = reference_plane(points)
    matrix = fourier_matrix(len(points))
    weights = np.asarray(cotangent, dtype=float)
    if weights.shape != (matrix.shape[0],) or not np.isfinite(weights).all():
        raise ValueError(f"CP cotangent must be finite with shape {(matrix.shape[0],)}")
    z_gradient = matrix.T @ weights
    normal_gradient = centered.T @ z_gradient
    scale = float(np.max(np.abs(centered)))
    normalized = centered / scale
    angles = 2.0 * np.pi * np.arange(len(points)) / len(points)
    sine, cosine = np.sin(angles), np.cos(angles)
    r1, r2 = sine @ normalized, cosine @ normalized
    cross_gradient = (
        normal_gradient - normal * np.dot(normal, normal_gradient)
    ) / np.linalg.norm(np.cross(r1, r2))
    gradient = (
        np.outer(z_gradient, normal)
        + np.outer(sine, np.cross(r2, cross_gradient)) / scale
        + np.outer(cosine, np.cross(cross_gradient, r1)) / scale
    )
    return gradient - gradient.mean(axis=0)


__all__ = [
    "DegeneratePuckeringGeometryError",
    "cartesian_cp",
    "cp_jvp",
    "cp_to_polar",
    "cp_vjp",
    "fourier_matrix",
    "polar_to_cp",
    "reference_plane",
]
