"""Bounded, auditable search for molecular detour images between two frames.

A *detour* is a lattice image of a molecule at the end frame other than the
one nearest to its start. The nearest image is the straight route inside the
periodic cell; every other image sends the molecule around another way. The
search is independent of :func:`~molcrys_kit.operations.interpolate_periodic_paths`
and of the lifting step of :func:`~molcrys_kit.operations.lift_path`. It builds
no path, runs no optimizer and uses no energy. It only lists integer image
choices for the end frame, ranked by a replaceable metric, with a record of
what was and was not searched.

Family
------
Each unit ``u`` has its own image list: every lattice shift whose centroid
displacement is no longer than the shortest image plus a configured extra
length (a fraction of the shortest periodic cell vector of the mean cell),
with the periodic neighbour tolerance as slack on the boundary.
The list is ranked by the metric on the unit's atoms and cut to
``max_images_per_unit``. Images whose cost is within the tie tolerance of the
lowest remaining cost are tied and listed by lexicographic shift, the rule
that :func:`~molcrys_kit.operations.lift_path` uses to choose among them, so
round-off cannot reorder a tie. The *base* assignment puts every unit on its
first image, which is therefore the default choice of ``lift_path`` for that
segment. The searched family is every assignment in
which at most ``max_changed_units`` units leave their best image for another
listed image. Its exact size is reported; members are visited in a fixed
order, which is the number of changed units, then the unit indices, then the
image ranks.

Whole assignments are scored by the metric on the entire structure, so a
non-additive metric ranks them correctly; assignments tied within the same
tolerance are listed by image order. At most ``max_evaluations`` members
are scored; if the family is larger the report says so. At most
``max_candidates`` best members are returned.

No candidate is selected. The result is a ranked list; ranks are not a
recommendation. Ties, units whose best images are tied, and the extent of
the search are all in the report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, product
from typing import Any, Sequence

import numpy as np
from ase import Atoms

from ..constants.path_lifting import (
    PATH_DETOUR_CANDIDATES,
    PATH_DETOUR_EXTRA_LENGTH_CELL_FRACTION,
    PATH_DETOUR_MAX_CHANGED_UNITS,
    PATH_DETOUR_MAX_CHANGED_UNITS_LIMIT,
    PATH_DETOUR_MAX_EVALUATIONS,
    PATH_DETOUR_MAX_IMAGES_PER_UNIT,
)
from .path_lifting import (
    LiftingConfig,
    LiftingPlan,
    PathLiftingError,
    _prepare_frames,
    _score,
    _segment_points,
    _shortest_periodic_vector,
    _tie_ordered,
    _unit_candidates,
)

ImageShift = tuple[int, int, int]


@dataclass(frozen=True)
class DetourConfig:
    """Bounds of the detour search.

    ``max_extra_length_A`` is the extra length, beyond the shortest image of a
    unit, out to which images are listed. ``None`` uses
    ``extra_length_cell_fraction`` times the shortest periodic cell vector of
    the mean cell, which reaches the neighbouring images of any unit.
    """

    max_candidates: int = PATH_DETOUR_CANDIDATES
    max_images_per_unit: int = PATH_DETOUR_MAX_IMAGES_PER_UNIT
    max_changed_units: int = PATH_DETOUR_MAX_CHANGED_UNITS
    max_extra_length_A: float | None = None
    extra_length_cell_fraction: float = PATH_DETOUR_EXTRA_LENGTH_CELL_FRACTION
    max_evaluations: int = PATH_DETOUR_MAX_EVALUATIONS

    def __post_init__(self) -> None:
        for name, minimum in (
            ("max_candidates", 1),
            ("max_images_per_unit", 1),
            ("max_changed_units", 0),
            ("max_evaluations", 1),
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < minimum
            ):
                raise PathLiftingError(f"{name} must be an integer >= {minimum}")
        if self.max_changed_units > PATH_DETOUR_MAX_CHANGED_UNITS_LIMIT:
            raise PathLiftingError(
                f"max_changed_units may not exceed {PATH_DETOUR_MAX_CHANGED_UNITS_LIMIT}"
            )
        if self.max_extra_length_A is not None and (
            not np.isfinite(float(self.max_extra_length_A))
            or float(self.max_extra_length_A) < 0
        ):
            raise PathLiftingError("max_extra_length_A must be finite and non-negative")
        value = float(self.extra_length_cell_fraction)
        if not np.isfinite(value) or value < 0:
            raise PathLiftingError("extra_length_cell_fraction must be finite and non-negative")


@dataclass(frozen=True)
class DetourCandidate:
    """One end-frame image assignment and what it costs.

    ``unit_images`` holds one integer image per unit, relative to the given
    end coordinates, in the convention of
    :attr:`~molcrys_kit.operations.LiftedPath.unit_images`. ``cost`` is the
    configured metric of the whole segment from the start frame.
    ``changed_units`` lists the units that are not on their best image.
    ``tied_with_best`` marks a cost within the tie tolerance of the lowest
    evaluated cost; such candidates are listed in image order, so the rank
    among them is not a preference. The rank is a position in a list, not a
    choice.
    """

    rank: int
    unit_images: tuple[ImageShift, ...]
    cost: float
    changed_units: tuple[int, ...]
    is_base: bool
    tied_with_best: bool
    max_unit_displacement_A: float

    def pinned_images(self, frame: int = 1) -> dict[tuple[int, int], ImageShift]:
        """The ``pinned`` mapping that makes ``lift_path`` use this assignment."""
        return {(frame, unit): shift for unit, shift in enumerate(self.unit_images)}

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "unit_images": [list(shift) for shift in self.unit_images],
            "cost": self.cost,
            "changed_units": list(self.changed_units),
            "is_base": self.is_base,
            "tied_with_best": self.tied_with_best,
            "max_unit_displacement_A": self.max_unit_displacement_A,
        }


@dataclass(frozen=True)
class DetourSearchResult:
    """Ranked detour candidates and an account of the search.

    ``family_unique_count`` is the exact number of assignments in the searched
    family, ``evaluated_count`` how many were scored, ``returned_count`` how
    many are listed. ``truncated`` is true when the family is larger than
    ``max_candidates``. ``evaluation_truncated`` is true when the scoring
    budget ended the walk through the family early.
    ``search_complete_within_family`` is true only when every member was
    scored. ``ambiguous_units`` lists the units with more than one image tied,
    within the tie tolerance, with their lowest cost, counted over every image
    considered, before the per-unit cap. Nothing outside the family was
    searched.
    """

    candidates: tuple[DetourCandidate, ...]
    family_scope: str
    family_unique_count: int
    evaluated_count: int
    max_candidates: int
    truncated: bool
    evaluation_truncated: bool
    units: tuple[dict[str, Any], ...]
    ambiguous_units: tuple[int, ...]
    convention: str
    metric: str
    config: DetourConfig = field(default_factory=DetourConfig)

    @property
    def returned_count(self) -> int:
        return len(self.candidates)

    @property
    def search_complete_within_family(self) -> bool:
        return not self.evaluation_truncated

    def to_dict(self) -> dict[str, Any]:
        return {
            "family_scope": self.family_scope,
            "family_unique_count": self.family_unique_count,
            "evaluated_count": self.evaluated_count,
            "returned_count": self.returned_count,
            "max_candidates": self.max_candidates,
            "enumeration_truncated": self.truncated,
            "evaluation_truncated": self.evaluation_truncated,
            "search_complete_within_family": self.search_complete_within_family,
            "ambiguous_units": list(self.ambiguous_units),
            "convention": self.convention,
            "metric": self.metric,
            "units": [dict(item) for item in self.units],
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }


def _family_size(alternatives: Sequence[int], limit: int) -> int:
    """Number of assignments with at most ``limit`` units off their best image."""
    table = [1] + [0] * limit
    for count in alternatives:
        for changed in range(limit, 0, -1):
            table[changed] += table[changed - 1] * count
    return int(sum(table))


def search_path_detours(
    start: Atoms,
    end: Atoms,
    plan: LiftingPlan,
    *,
    detour: DetourConfig | None = None,
    lifting: LiftingConfig | None = None,
) -> DetourSearchResult:
    """List bounded end-frame image assignments between two frames.

    ``start`` defines the anchor branch (given coordinates plus the plan's
    gauge). ``end`` is given in the same reference embedding, up to one
    integer image per unit; the candidates are images relative to those given
    end coordinates. The two cells may differ but must share a lattice basis.
    The metric and the segment convention come from ``lifting``.

    A candidate converts to a lifted path with
    ``lift_path([start, end], plan, pinned=candidate.pinned_images())``.
    """
    if not isinstance(plan, LiftingPlan):
        raise TypeError("plan must be a LiftingPlan")
    detour = detour or DetourConfig()
    lifting = lifting or LiftingConfig()
    prepared = _prepare_frames([start, end], plan, lifting, minimum=2)
    mask = prepared.mask
    first_cell, second_cell = prepared.completed[0], prepared.completed[1]
    mean = 0.5 * (first_cell + second_cell)
    metric = lifting.resolved_metric
    convention = lifting.convention
    gauge = np.asarray(plan.gauge, dtype=int)
    start_fractional = prepared.fractional[0] + gauge
    end_fractional = prepared.fractional[1] + gauge
    unit_atoms = plan.unit_atom_arrays()
    extra = (
        float(detour.max_extra_length_A)
        if detour.max_extra_length_A is not None
        else detour.extra_length_cell_fraction * _shortest_periodic_vector(mean, mask)
    )

    ranked: list[list[tuple[float, np.ndarray]]] = []
    unit_reports: list[dict[str, Any]] = []
    ambiguous: list[int] = []
    for index, atoms in enumerate(unit_atoms):
        delta = (end_fractional[atoms].mean(axis=0) - start_fractional[atoms].mean(axis=0)) @ mean
        shifts = _unit_candidates(delta, mean, mask, extra)
        scored = []
        for shift in shifts:
            first, second = _segment_points(
                start_fractional[atoms],
                end_fractional[atoms] + shift,
                first_cell,
                second_cell,
                convention,
            )
            scored.append((_score(metric, first, second), np.asarray(shift, dtype=int)))
        ordered = _tie_ordered(
            [(cost, tuple(int(v) for v in shift), shift) for cost, shift in scored],
            lifting.tie_tolerance,
        )
        scored = [(cost, shift) for cost, _key, shift in ordered]
        considered = len(scored)
        kept = scored[: detour.max_images_per_unit]
        lowest = min(cost for cost, _shift in scored)
        if sum(cost <= lowest + lifting.tie_tolerance for cost, _shift in scored) > 1:
            ambiguous.append(index)
        ranked.append(kept)
        unit_reports.append(
            {
                "unit": index,
                "images_considered": considered,
                "images_kept": len(kept),
                "truncated": considered > len(kept),
                "best_image": [int(v) for v in kept[0][1]],
                "best_cost": float(kept[0][0]),
            }
        )

    movable = [index for index, kept in enumerate(ranked) if len(kept) > 1]
    alternatives = [len(ranked[index]) - 1 for index in movable]
    limit = min(detour.max_changed_units, len(movable))
    family_count = _family_size(alternatives, limit)
    base_images = np.asarray([kept[0][1] for kept in ranked], dtype=int).reshape(
        (len(ranked), 3)
    )

    def assignment_cost(images: np.ndarray) -> float:
        atom_images = images[plan.unit_of_atom]
        first, second = _segment_points(
            start_fractional,
            end_fractional + atom_images,
            first_cell,
            second_cell,
            convention,
        )
        return _score(metric, first, second)

    def members():
        yield (), base_images
        for changed in range(1, limit + 1):
            for chosen in combinations(range(len(movable)), changed):
                units = tuple(movable[i] for i in chosen)
                pools = [range(1, len(ranked[u])) for u in units]
                for ranks in product(*pools):
                    images = base_images.copy()
                    for unit, rank in zip(units, ranks):
                        images[unit] = ranked[unit][rank][1]
                    yield units, images

    evaluated: list[tuple[float, tuple[int, ...], tuple[int, ...], np.ndarray]] = []
    exhausted = True
    for units, images in members():
        if len(evaluated) >= detour.max_evaluations:
            exhausted = False
            break
        evaluated.append(
            (assignment_cost(images), tuple(int(v) for v in images.ravel()), units, images)
        )
    best_cost = min(item[0] for item in evaluated)
    chosen = _tie_ordered(evaluated, lifting.tie_tolerance)[: detour.max_candidates]
    candidates = []
    for rank, (cost, _key, units, images) in enumerate(chosen):
        displacement = 0.0
        for index, atoms in enumerate(unit_atoms):
            vector = (
                end_fractional[atoms].mean(axis=0)
                + images[index]
                - start_fractional[atoms].mean(axis=0)
            ) @ mean
            displacement = max(displacement, float(np.linalg.norm(vector)))
        candidates.append(
            DetourCandidate(
                rank=rank,
                unit_images=tuple(tuple(int(v) for v in row) for row in images),
                cost=float(cost),
                changed_units=tuple(int(u) for u in units),
                is_base=not units,
                tied_with_best=cost <= best_cost + lifting.tie_tolerance,
                max_unit_displacement_A=displacement,
            )
        )
    scope = (
        "per-unit lattice images within the shortest image plus "
        f"{extra:.6g} A, at most {detour.max_images_per_unit} images per unit, "
        f"with at most {limit} unit(s) off their best image"
    )
    return DetourSearchResult(
        candidates=tuple(candidates),
        family_scope=scope,
        family_unique_count=family_count,
        evaluated_count=len(evaluated),
        max_candidates=detour.max_candidates,
        truncated=family_count > detour.max_candidates,
        evaluation_truncated=not exhausted,
        units=tuple(unit_reports),
        ambiguous_units=tuple(ambiguous),
        convention=convention.value,
        metric=lifting.metric_name,
        config=detour,
    )


__all__ = [
    "DetourCandidate",
    "DetourConfig",
    "DetourSearchResult",
    "search_path_detours",
]
