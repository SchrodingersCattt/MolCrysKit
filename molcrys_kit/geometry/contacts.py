"""Pair/image contact rules and Cartesian clearance derivatives."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from ..constants.config import LATTICE_MIC_SHELL_PADDING_A
from ..utils.lattice_mic import minimum_image_cartesian, translations_within_cartesian
from .neighbors import Shift, iter_neighbor_images

_ZERO: Shift = (0, 0, 0)


def canonical_image(first, second, shift, *, translate_first=False):
    """Orient a contact by atom order, keeping one sign for a self-image."""
    image = tuple(shift)
    if first > second:
        return second, first, tuple(-component for component in image)
    if first == second:
        opposite = tuple(-component for component in image)
        image = max(image, opposite) if translate_first else min(image, opposite)
    return first, second, image


class ContactViolation(NamedTuple):
    first: int
    second: int
    shift: Shift
    distance_A: float
    limit_A: float

    @property
    def overlap_A(self) -> float:
        return self.limit_A - self.distance_A


@dataclass(frozen=True)
class ContactRules:
    """Clearance thresholds and exclusions, keyed by stable atom and type IDs.

    Limit priority is per-image pair, atom pair, type pair, summed radii,
    then the uniform default. Same-instance and graph-near exclusions affect
    zero-image contacts only. Image overrides use shifts of the second atom.
    """

    default_A: float = 0.
    radii_A: Mapping[str, float] = field(default_factory=dict)
    type_limits_A: Mapping[tuple[str, str], float] = field(default_factory=dict)
    pair_limits_A: Mapping[tuple[str, str], float] = field(default_factory=dict)
    image_limits_A: Mapping[tuple[str, str, Shift], float] = field(default_factory=dict)
    excluded_zero_pairs: frozenset[tuple[str, str]] = frozenset()
    excluded_images: frozenset[tuple[str, str, Shift]] = frozenset()
    exclude_same_instance_zero: bool = False
    tolerance_A: float = 0.

    def __post_init__(self):
        from types import MappingProxyType

        def thresholds(mapping, orient):
            result = {}
            for key, value in mapping.items():
                original = orient(key)
                if original in result and result[original] != value:
                    raise ValueError("conflicting contact thresholds for one pair/image")
                result[original] = _length(value)
            return MappingProxyType(result)

        _length(self.default_A)
        _length(self.tolerance_A)
        object.__setattr__(self, "radii_A", thresholds(self.radii_A, lambda key: key))
        object.__setattr__(self, "type_limits_A", thresholds(self.type_limits_A, _pair_key))
        object.__setattr__(self, "pair_limits_A", thresholds(self.pair_limits_A, _pair_key))
        object.__setattr__(self, "image_limits_A", thresholds(self.image_limits_A, _image_key))
        object.__setattr__(self, "excluded_zero_pairs", frozenset(map(_pair_key, self.excluded_zero_pairs)))
        object.__setattr__(self, "excluded_images", frozenset(map(_image_key, self.excluded_images)))

    @property
    def cutoff_A(self) -> float:
        """Conservative radius for a fresh neighbor search."""
        return max(
            self.default_A, 2 * max(self.radii_A.values(), default=0.),
            max(self.type_limits_A.values(), default=0.),
            max(self.pair_limits_A.values(), default=0.),
            max(self.image_limits_A.values(), default=0.),
        )

    def limit(self, first, second, image, first_type, second_type):
        pair = _pair_key((first, second))
        value = self.image_limits_A.get(canonical_image(first, second, image))
        if value is None:
            value = self.pair_limits_A.get(pair)
        if value is None:
            value = self.type_limits_A.get(_pair_key((first_type, second_type)))
        if value is None:
            if first_type in self.radii_A and second_type in self.radii_A:
                value = self.radii_A[first_type] + self.radii_A[second_type]
            else:
                value = self.default_A
        return value


def _length(value) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError("contact lengths must be finite nonnegative numbers")
    if not np.isfinite(value) or value < 0:
        raise ValueError("contact lengths must be finite nonnegative numbers")
    return float(value)


def _pair_key(pair):
    first, second = pair
    if not all(isinstance(atom, str) and atom for atom in (first, second)):
        raise ValueError("contact keys require nonempty IDs")
    return tuple(sorted((first, second)))


def _image_key(entry):
    from ..periodic._lattice import exact_shift

    first, second, shift = entry
    _pair_key((first, second))
    image = exact_shift(shift)
    if first == second and image == _ZERO:
        raise ValueError("a zero-image self pair is not a contact")
    return canonical_image(first, second, image)


def iter_contact_violations(
    positions, cell, pbc: Sequence[bool], *,
    atom_ids: Sequence[str], atom_types: Sequence[str], owners: Sequence[str],
    rules: ContactRules, backend: str = "numpy",
    exclude: Callable[[int, int, Shift], bool] | None = None,
    check_deadline: Callable[[], None] | None = None,
) -> Iterator[ContactViolation]:
    """Evaluate exact contact distances for a fresh position array."""
    if not len(positions) == len(atom_ids) == len(atom_types) == len(owners):
        raise ValueError("contact identities and types must align with positions")
    if len(set(atom_ids)) != len(atom_ids):
        raise ValueError("contact atom IDs must be unique")
    search_radius = max(0., rules.cutoff_A - rules.tolerance_A)
    for first, second, image, distance in iter_neighbor_images(
        positions, cell, pbc, search_radius, backend=backend, check_deadline=check_deadline,
    ):
        left, right = atom_ids[first], atom_ids[second]
        if image == _ZERO and (
            (rules.exclude_same_instance_zero and owners[first] == owners[second])
            or _pair_key((left, right)) in rules.excluded_zero_pairs
        ):
            continue
        if canonical_image(left, right, image) in rules.excluded_images:
            continue
        if exclude is not None and exclude(first, second, image):
            continue
        limit = rules.limit(left, right, image, atom_types[first], atom_types[second])
        if distance < limit - rules.tolerance_A:
            yield ContactViolation(first, second, image, distance, limit)


def contact_penalty(positions, cell, violations: Iterator[ContactViolation], *, differentiate=True):
    """Squared clearance violations and gradients for positions and lattice rows."""
    gradients = np.zeros_like(positions) if differentiate else None
    lattice_gradient = np.zeros((3, 3)) if differentiate else None
    loss = 0.
    margin = 0.
    for first, second, image, distance, limit in violations:
        overlap = limit - distance
        margin = max(margin, overlap)
        loss += overlap ** 2
        if not differentiate or distance == 0:
            continue
        delta = positions[second] - positions[first]
        if cell is not None and any(image):
            delta = delta + np.asarray(image) @ cell
        derivative = (-2 * overlap / distance) * delta
        gradients[first] -= derivative
        gradients[second] += derivative
        lattice_gradient += np.outer(image, derivative)
    return loss, margin, gradients, lattice_gradient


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
