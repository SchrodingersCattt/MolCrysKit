"""Shared immutable contact rules, independent of cached neighbour lists."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

from ..constants.config import KINEMATICS_CONTACT_MIN_SEPARATION_A
from ..geometry.contacts import canonical_image
from .errors import KinematicError


def _pair(first: Any, second: Any) -> tuple[str, str]:
    if (
        not isinstance(first, str)
        or not isinstance(second, str)
        or not first
        or not second
    ):
        raise KinematicError("contact pairs require nonempty atom IDs")
    return tuple(sorted((first, second)))


def _shift(value: Any) -> tuple[int, int, int]:
    try:
        result = tuple(value)
    except TypeError as exc:
        raise KinematicError("contact image shift must be an integer triple") from exc
    if len(result) != 3 or any(
        isinstance(item, (bool, np.bool_)) or not isinstance(item, Integral)
        for item in result
    ):
        raise KinematicError("contact image shift must be an integer triple")
    return tuple(int(item) for item in result)


def _threshold(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise KinematicError("contact thresholds must be finite and non-negative")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise KinematicError(
            "contact thresholds must be finite and non-negative"
        ) from exc
    if not np.isfinite(number) or number < 0:
        raise KinematicError("contact thresholds must be finite and non-negative")
    return number


def _canonical_image(first: Any, second: Any, shift: Any):
    low, high = _pair(first, second)
    image = _shift(shift)
    if low == high and not any(image):
        raise KinematicError("zero-image self pairs are not contacts")
    return canonical_image(first, second, image, translate_first=True)


@dataclass(frozen=True)
class ContactPolicy:
    """Rules for contact energy and independently enumerated validation.

    A pair threshold applies to every image of that unordered atom-ID pair.
    Graph-distance exclusions affect only zero-image distinct-atom pairs.
    ``excluded_atom_pairs`` excludes every image of a distinct pair;
    ``excluded_atom_image_pairs`` excludes exactly one physical pair/image.
    An offset shifts the first atom by ``m @ lattice``; reversing the atom
    order therefore reverses the offset. Self-image ``m`` and ``-m`` are one
    physical pair. These ordinary rules never disable severe-overlap checks:
    excluded reaction or covalent images still use the hard-clash floor during
    native restoration and exported chord screening.
    """

    default_min_separation_A: float = KINEMATICS_CONTACT_MIN_SEPARATION_A
    pair_thresholds: Mapping[tuple[str, str], float] = field(default_factory=dict)
    graph_distance_exclusion: int | None = 3
    excluded_atom_pairs: Sequence[tuple[str, str]] = ()
    excluded_atom_image_pairs: Sequence[tuple[str, str, Sequence[int]]] = ()
    image_pair_thresholds: Mapping[tuple[str, str, tuple[int, int, int]], float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        default = _threshold(self.default_min_separation_A)
        distance = self.graph_distance_exclusion
        if distance is not None and (
            isinstance(distance, (bool, np.bool_))
            or not isinstance(distance, Integral)
            or distance < 0
        ):
            raise KinematicError(
                "graph_distance_exclusion must be a non-negative integer or None"
            )
        if not isinstance(self.pair_thresholds, Mapping):
            raise KinematicError("pair_thresholds must map atom-ID pairs to thresholds")
        thresholds: dict[tuple[str, str], float] = {}
        for key, value in self.pair_thresholds.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise KinematicError("pair threshold keys must be atom-ID pairs")
            pair = _pair(*key)
            value = _threshold(value)
            if pair in thresholds and thresholds[pair] != value:
                raise KinematicError("conflicting thresholds for reversed atom pair")
            thresholds[pair] = value
        excluded: set[tuple[str, str]] = set()
        try:
            for entry in self.excluded_atom_pairs:
                if len(entry) != 2:
                    raise KinematicError(
                        "excluded atom pairs must contain two atom IDs"
                    )
                pair = _pair(*entry)
                if pair[0] == pair[1]:
                    raise KinematicError(
                        "all-image excluded pairs must name distinct atoms"
                    )
                excluded.add(pair)
        except TypeError as exc:
            raise KinematicError(
                "excluded atom pairs must be a sequence of pairs"
            ) from exc
        if set(thresholds) & excluded:
            raise KinematicError(
                "an all-image excluded pair cannot also have a pair threshold"
            )
        images = set()
        try:
            for entry in self.excluded_atom_image_pairs:
                if len(entry) != 3:
                    raise KinematicError(
                        "excluded atom/image pairs must contain two IDs and a shift"
                    )
                images.add(_canonical_image(*entry))
        except TypeError as exc:
            raise KinematicError(
                "excluded atom/image pairs must be a sequence of triples"
            ) from exc
        overrides = {}
        if not isinstance(self.image_pair_thresholds, Mapping):
            raise KinematicError("image_pair_thresholds must map atom-ID/image triples to thresholds")
        for entry, value in self.image_pair_thresholds.items():
            if not isinstance(entry, tuple) or len(entry) != 3:
                raise KinematicError("image threshold keys require two IDs and an integer shift")
            key = _canonical_image(*entry)
            value = _threshold(value)
            if key in overrides and overrides[key] != value:
                raise KinematicError("conflicting thresholds for the same atom/image pair")
            if key in images or key[:2] in excluded:
                raise KinematicError("an excluded atom/image pair cannot also have a threshold")
            overrides[key] = value
        object.__setattr__(self, "default_min_separation_A", default)
        object.__setattr__(
            self,
            "graph_distance_exclusion",
            None if distance is None else int(distance),
        )
        object.__setattr__(self, "pair_thresholds", MappingProxyType(thresholds))
        object.__setattr__(self, "excluded_atom_pairs", tuple(sorted(excluded)))
        object.__setattr__(self, "excluded_atom_image_pairs", tuple(sorted(images)))
        object.__setattr__(self, "image_pair_thresholds", MappingProxyType(overrides))

    @property
    def max_threshold_A(self) -> float:
        return max((self.default_min_separation_A, *self.pair_thresholds.values(), *self.image_pair_thresholds.values()))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible description of the rules, not cached pairs."""
        return {
            "default_min_separation_A": self.default_min_separation_A,
            "graph_distance_exclusion": self.graph_distance_exclusion,
            "pair_thresholds": [
                {"atom_ids": list(pair), "min_separation_A": value}
                for pair, value in sorted(self.pair_thresholds.items())
            ],
            "excluded_atom_pairs": [list(pair) for pair in self.excluded_atom_pairs],
            "excluded_atom_image_pairs": [
                {"atom_ids": [first, second], "shift": list(shift)}
                for first, second, shift in self.excluded_atom_image_pairs
            ],
            **({"image_pair_thresholds": [
                {"atom_ids": [first, second], "shift": list(shift), "min_separation_A": value}
                for (first, second, shift), value in sorted(self.image_pair_thresholds.items())
            ]} if self.image_pair_thresholds else {}),
        }

    def bind(self, model: Any) -> "_BoundContactPolicy":
        """Validate atom identities and periodic axes for one model."""
        indices = dict(model.view.index_of)
        used = {
            atom
            for pair in (*self.pair_thresholds, *self.excluded_atom_pairs)
            for atom in pair
        }
        used.update(
            atom
            for first, second, _ in (*self.excluded_atom_image_pairs, *self.image_pair_thresholds)
            for atom in (first, second)
        )
        unknown = sorted(used - set(indices))
        if unknown:
            raise KinematicError(
                f"contact policy references unknown atom ids: {unknown}"
            )
        mask = tuple(bool(x) for x in model.pbc)
        for _, _, shift in (*self.excluded_atom_image_pairs, *self.image_pair_thresholds):
            if any(value and not mask[index] for index, value in enumerate(shift)):
                raise KinematicError(
                    "contact image shift is non-zero on a non-periodic axis"
                )

        def index_pair(pair):
            return tuple(sorted(indices[item] for item in pair))

        thresholds = {
            index_pair(pair): value for pair, value in self.pair_thresholds.items()
        }
        excluded = frozenset(index_pair(pair) for pair in self.excluded_atom_pairs)
        def index_image(first, second, shift):
            return canonical_image(indices[first], indices[second], shift, translate_first=True)

        images = frozenset(index_image(*key) for key in self.excluded_atom_image_pairs)
        overrides = {index_image(*key): value for key, value in self.image_pair_thresholds.items()}
        from ..constants import ATOMIC_RADII
        from ..constants.config import SANITY_CHECK_CONFIG

        scale = float(SANITY_CHECK_CONFIG["hard_clash_scale"])
        severe_tol = float(SANITY_CHECK_CONFIG["hard_clash_tolerance"])
        symbols = getattr(model.view, "symbols", None)
        if symbols is None:
            count = 1 + max(indices.values())
            severe_radii = tuple(scale * 0.7 for _ in range(count))
        else:
            severe_radii = tuple(
                scale * float(ATOMIC_RADII.get(symbol, 0.7)) for symbol in symbols
            )
        return _BoundContactPolicy(
            self, thresholds, excluded, images, overrides, severe_radii, severe_tol,
        )


@dataclass(frozen=True)
class _BoundContactPolicy:
    policy: ContactPolicy
    thresholds: Mapping[tuple[int, int], float]
    excluded_pairs: frozenset[tuple[int, int]]
    excluded_images: frozenset[tuple[int, int, tuple[int, int, int]]]
    image_thresholds: Mapping[tuple[int, int, tuple[int, int, int]], float]
    severe_radii_A: tuple[float, ...]
    severe_tolerance_A: float

    @property
    def max_threshold_A(self) -> float:
        """Screening radius that includes the non-exempt exclusion floor."""
        ordinary = self.policy.max_threshold_A
        if not self.excluded_pairs and not self.excluded_images:
            return ordinary
        largest = max(self.severe_radii_A, default=0.)
        return max(ordinary, 2 * largest - self.severe_tolerance_A)

    def severe_threshold(self, first: int, second: int) -> float:
        """Hard-clash floor that remains active under ordinary exclusions."""
        return max(0.0, self.severe_radii_A[first] + self.severe_radii_A[second] - self.severe_tolerance_A)

    def threshold(self, first: int, second: int, shift: tuple[int, int, int] | None = None) -> float:
        if shift is not None and self.excludes(first, second, shift):
            return self.severe_threshold(first, second)
        if shift is not None:
            if first == second:
                shift = max(shift, tuple(-value for value in shift))
            key = first, second, shift
            if key in self.image_thresholds:
                return self.image_thresholds[key]
        return self.thresholds.get(
            (first, second), self.policy.default_min_separation_A
        )

    def excludes(self, first: int, second: int, shift: tuple[int, int, int]) -> bool:
        if first == second:
            shift = max(shift, tuple(-item for item in shift))
        return (first, second) in self.excluded_pairs or (
            first,
            second,
            shift,
        ) in self.excluded_images


__all__ = ["ContactPolicy"]
