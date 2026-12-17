"""Bounded detour search between two frames, on synthetic cells only."""

import json
from itertools import product

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.constants.config import LATTICE_MIC_SHELL_PADDING_A
from molcrys_kit.operations import (
    ArcLengthMetric,
    DetourConfig,
    LiftingConfig,
    LiftingPlan,
    PathLiftingError,
    lift_path,
    search_path_detours,
)

SHAPE = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
CUBE = np.eye(3) * 10.0


def _molecules(centers, cell=CUBE, pbc=(True, True, True)):
    positions = np.vstack([np.asarray(c, dtype=float) + SHAPE for c in centers])
    return Atoms("OHH" * len(centers), positions=positions, cell=cell, pbc=pbc)


def _plan(n_molecules, pbc=(True, True, True)):
    edges = []
    for m in range(n_molecules):
        edges += [(3 * m, 3 * m + 1, (0, 0, 0)), (3 * m, 3 * m + 2, (0, 0, 0))]
    return LiftingPlan.from_edges(3 * n_molecules, edges, pbc)


def _images_inside(displacement, cell, radius, slack=LATTICE_MIC_SHELL_PADDING_A, reach=4):
    """Brute force: lattice shifts whose displaced vector is within the ball.

    ``slack`` is the padding the library adds to the radius, so that an image
    exactly on the boundary is kept whatever the rounding.
    """
    found = []
    for shift in product(range(-reach, reach + 1), repeat=3):
        vector = np.asarray(displacement) + np.asarray(shift) @ cell
        if np.linalg.norm(vector) < radius + slack:
            found.append(shift)
    return found


def _pair(first_center, second_center, cell=CUBE):
    return _molecules([first_center], cell), _molecules([second_center], cell)


def test_images_listed_for_a_unit_are_exactly_those_inside_the_extra_length():
    start, end = _pair([1.0, 5.0, 5.0], [5.0, 5.0, 5.0])  # nearest image: 4 A along +x
    plan = _plan(1)
    # The next image is 6 A away along -x, so 1.9 A of extra length excludes it.
    narrow = search_path_detours(start, end, plan, detour=DetourConfig(max_extra_length_A=1.9))
    assert narrow.family_unique_count == 1 and narrow.returned_count == 1
    assert narrow.candidates[0].is_base and narrow.search_complete_within_family
    wide = search_path_detours(start, end, plan, detour=DetourConfig(max_extra_length_A=2.5))
    assert [c.unit_images for c in wide.candidates] == [((0, 0, 0),), ((-1, 0, 0),)]
    assert wide.units[0]["images_considered"] == 2

    for extra in (0.0, 2.5, 7.0, 9.5):
        result = search_path_detours(
            start,
            end,
            plan,
            detour=DetourConfig(
                max_extra_length_A=extra, max_images_per_unit=500, max_candidates=500
            ),
        )
        expected = _images_inside([4.0, 0.0, 0.0], CUBE, 4.0 + extra)
        assert result.units[0]["images_considered"] == len(expected)
        assert {c.unit_images[0] for c in result.candidates} == set(expected)
        assert not result.truncated and result.search_complete_within_family


MARGIN_A = 2.0e-6  # two orders of magnitude above the padding the library gives the ball


def test_the_margin_used_below_is_decisive_whatever_the_padding():
    assert MARGIN_A > 100 * LATTICE_MIC_SHELL_PADDING_A


@pytest.mark.parametrize(
    "margin_A, listed",
    [
        pytest.param(-MARGIN_A, False, id="strictly-outside"),
        pytest.param(0.0, True, id="on-the-boundary"),
        pytest.param(MARGIN_A, True, id="strictly-inside"),
    ],
)
def test_the_image_at_the_ball_boundary_is_kept_and_one_just_outside_is_not(margin_A, listed):
    # Nearest image 4 A along +x; the image (1, 0, 0) is 14 A away, i.e. 10 A farther.
    start, end = _pair([1.0, 5.0, 5.0], [5.0, 5.0, 5.0])
    result = search_path_detours(
        start,
        end,
        _plan(1),
        detour=DetourConfig(
            max_extra_length_A=10.0 + margin_A, max_images_per_unit=500, max_candidates=500
        ),
    )
    images = {c.unit_images[0] for c in result.candidates}
    assert ((1, 0, 0) in images) is listed
    radius = 4.0 + 10.0 + margin_A
    assert images == set(_images_inside([4.0, 0.0, 0.0], CUBE, radius))
    if margin_A:
        # Away from the boundary the padding plays no part.
        assert images == set(_images_inside([4.0, 0.0, 0.0], CUBE, radius, slack=0.0))


def test_the_default_extra_length_is_one_shortest_cell_vector_with_the_padding():
    start, end = _pair([1.0, 5.0, 5.0], [4.0, 5.0, 5.0])
    result = search_path_detours(
        start, end, _plan(1), detour=DetourConfig(max_candidates=50, max_images_per_unit=50)
    )
    radius = 3.0 + DetourConfig().extra_length_cell_fraction * 10.0  # (1, 0, 0) lies exactly on it
    expected = _images_inside([3.0, 0.0, 0.0], CUBE, radius)
    assert (1, 0, 0) in expected
    assert len(expected) == len(_images_inside([3.0, 0.0, 0.0], CUBE, radius, slack=0.0)) + 1
    assert result.units[0]["images_considered"] == len(expected) == 11
    assert {c.unit_images[0] for c in result.candidates} == set(expected)


def test_candidates_are_sorted_bounded_and_never_hide_a_truncation():
    start, end = _pair([1.0, 5.0, 5.0], [4.0, 5.0, 5.0])
    plan = _plan(1)
    extra = 9.5  # every listed image is at least 0.5 A inside the ball, every other one outside
    size = len(_images_inside([3.0, 0.0, 0.0], CUBE, 3.0 + extra))
    assert size == len(_images_inside([3.0, 0.0, 0.0], CUBE, 3.0 + extra, slack=0.0)) == 10
    config = DetourConfig(max_candidates=5, max_images_per_unit=12, max_extra_length_A=extra)
    result = search_path_detours(start, end, plan, detour=config)
    assert result.returned_count == 5 <= result.max_candidates
    assert result.truncated and result.family_unique_count == size
    assert result.search_complete_within_family  # truncation of the list is not of the search
    costs = [c.cost for c in result.candidates]
    assert costs == sorted(costs)
    assert [c.rank for c in result.candidates] == list(range(5))
    assert result.candidates[0].is_base and result.candidates[0].unit_images == ((0, 0, 0),)
    assert not result.candidates[0].changed_units
    assert all(c.changed_units == (0,) for c in result.candidates[1:])
    # The "family size" is the size of what was searched, however many were returned.
    assert result.evaluated_count == size
    assert "at most 12 images per unit" in result.family_scope

    complete = search_path_detours(
        start,
        end,
        plan,
        detour=DetourConfig(max_candidates=50, max_images_per_unit=12, max_extra_length_A=extra),
    )
    assert not complete.truncated and complete.returned_count == size

    # A cap below the family size is itself reported: 10 images, 4 kept per unit.
    capped = search_path_detours(
        start,
        end,
        plan,
        detour=DetourConfig(max_candidates=50, max_images_per_unit=4, max_extra_length_A=extra),
    )
    assert capped.units[0]["images_considered"] == size
    assert capped.units[0]["images_kept"] == 4 and capped.units[0]["truncated"]
    assert capped.family_unique_count == 4


def test_the_family_size_is_exact_for_one_and_two_changed_units():
    start, end = (
        _molecules([[1.0, 2.0, 2.0], [1.0, 7.0, 7.0]]),
        _molecules([[3.5, 2.0, 2.0], [3.0, 7.0, 7.0]]),
    )
    plan = _plan(2)
    for changed in (0, 1, 2):
        detour = DetourConfig(
            max_candidates=1,
            max_images_per_unit=4,
            max_changed_units=changed,
            max_extra_length_A=9.0,
        )
        result = search_path_detours(start, end, plan, detour=detour)
        a, b = (item["images_kept"] - 1 for item in result.units)
        assert (a, b) == (3, 3)
        expected = {0: 1, 1: 1 + a + b, 2: 1 + a + b + a * b}[changed]
        assert result.family_unique_count == expected
        assert result.evaluated_count == expected
        assert result.truncated is (expected > 1)
        assert f"at most {changed} unit(s)" in result.family_scope


def test_the_family_is_cut_by_the_evaluation_budget_and_says_so():
    start, end = _pair([1.0, 5.0, 5.0], [4.0, 5.0, 5.0])
    plan = _plan(1)
    detour = DetourConfig(
        max_candidates=20, max_images_per_unit=12, max_evaluations=4, max_extra_length_A=9.5
    )
    result = search_path_detours(start, end, plan, detour=detour)
    assert result.family_unique_count == 10
    assert result.evaluated_count == 4 and result.returned_count == 4
    assert result.evaluation_truncated and not result.search_complete_within_family
    assert result.to_dict()["search_complete_within_family"] is False
    # The unevaluated members are not silently dropped from the account.
    assert result.truncated is False
    assert result.family_unique_count > result.evaluated_count


# Round-off sized changes of the end frame: far below the tie tolerance, but enough to
# change which of two mathematically equal costs is the smaller float.
ROUND_OFF = 1.0e-13
PERTURBATION_SCALES = {  # name: (end coordinates scale, end cell scale)
    "exact": (1.0, 1.0),
    "cell-up": (1.0, 1.0 + ROUND_OFF),
    "cell-down": (1.0, 1.0 - ROUND_OFF),
    "coordinates-and-cell-up": (1.0 + ROUND_OFF, 1.0 + ROUND_OFF),
    "coordinates-and-cell-down": (1.0 - ROUND_OFF, 1.0 - ROUND_OFF),
}
PERTURBATIONS = [pytest.param(*scales, id=name) for name, scales in PERTURBATION_SCALES.items()]


def _perturbed_pair(first_center, second_center, coordinate_scale, cell_scale):
    start = _molecules([first_center])
    end = _molecules([second_center], CUBE * cell_scale)
    end.set_positions(end.positions * coordinate_scale)
    return start, end


def _tuples(rows):
    return tuple(tuple(int(v) for v in row) for row in rows)


@pytest.mark.parametrize("coordinate_scale, cell_scale", PERTURBATIONS)
def test_a_half_cell_tie_is_reported_not_resolved(coordinate_scale, cell_scale):
    # +5 A or -5 A: equal cost up to round-off, which the perturbation changes.
    start, end = _perturbed_pair([2.0, 5.0, 5.0], [7.0, 5.0, 5.0], coordinate_scale, cell_scale)
    plan = _plan(1)
    tolerance = LiftingConfig().tie_tolerance
    result = search_path_detours(
        start, end, plan, detour=DetourConfig(max_extra_length_A=0.5, max_candidates=4)
    )
    first, second = result.candidates[:2]
    assert result.returned_count == 2
    # What is unique: the two tied images, both reported as tied with the best.
    assert {first.unit_images[0], second.unit_images[0]} == {(-1, 0, 0), (0, 0, 0)}
    assert first.tied_with_best and second.tied_with_best
    assert abs(first.cost - second.cost) <= tolerance
    assert result.ambiguous_units == (0,)
    # Ties are listed in image order, never in round-off order.
    assert [first.unit_images[0], second.unit_images[0]] == [(-1, 0, 0), (0, 0, 0)]
    assert (first.rank, second.rank) == (0, 1)
    # The base candidate is the image that lift_path chooses by default, and lift_path
    # reports the same two images as its own tie.
    lifted = lift_path([start, end], plan)
    base = next(c for c in result.candidates if c.is_base)
    assert base.unit_images == _tuples(lifted.unit_images[1])
    (step,) = lifted.ambiguous_steps
    assert {tuple(image) for image in step["tied_images"]} == {(-1, 0, 0), (0, 0, 0)}
    assert tuple(step["chosen"]) == base.unit_images[0]


def test_every_tie_group_in_the_list_is_in_image_order_whatever_the_round_off():
    # The two nearest images (+/-5 A) are one tie group; the eight images that also move
    # one cell along y or z (11.18 A) are the next one. Neither group may be reordered.
    displacement = np.array([5.0, 0.0, 0.0])
    inside = _images_inside(displacement, CUBE, 5.0 + 7.0, slack=0.0)
    assert len(inside) == 10
    expected = sorted(
        inside, key=lambda s: (round(float(np.linalg.norm(displacement + np.asarray(s) @ CUBE)), 6), s)
    )
    detour = DetourConfig(max_extra_length_A=7.0, max_images_per_unit=16, max_candidates=16)
    reports = []
    for coordinate_scale, cell_scale in PERTURBATION_SCALES.values():
        start, end = _perturbed_pair([2.0, 5.0, 5.0], [7.0, 5.0, 5.0], coordinate_scale, cell_scale)
        result = search_path_detours(start, end, _plan(1), detour=detour)
        assert [c.unit_images[0] for c in result.candidates] == expected
        assert [c.tied_with_best for c in result.candidates] == [True, True] + [False] * 8
        assert result.ambiguous_units == (0,)
        reports.append([c.unit_images for c in result.candidates])
    assert all(report == reports[0] for report in reports)


def test_a_candidate_is_the_pinned_lift_of_the_same_segment():
    cell_end = np.array([[10.4, 0.3, 0.0], [0.1, 10.2, 0.2], [0.0, 0.0, 10.6]])
    start = _molecules([[1.0, 2.0, 2.0], [6.0, 7.0, 7.0]])
    end = _molecules([[4.0, 2.5, 2.0], [8.5, 7.0, 6.0]], cell_end)
    plan = _plan(2)
    detour = DetourConfig(max_candidates=20, max_images_per_unit=3, max_changed_units=2)
    result = search_path_detours(start, end, plan, detour=detour)
    assert result.returned_count == result.family_unique_count == 1 + 2 + 2 + 2 * 2
    for candidate in result.candidates:
        lifted = lift_path([start, end], plan, pinned=candidate.pinned_images())
        np.testing.assert_array_equal(lifted.unit_images[1], candidate.unit_images)
        assert lifted.segment_lengths()[0] == pytest.approx(candidate.cost, abs=1e-9)
        displacement = np.linalg.norm(lifted.unit_segment_vectors()[0], axis=1).max()
        assert candidate.max_unit_displacement_A == pytest.approx(displacement, abs=1e-9)
    # The images are relative to the given end coordinates: the explicit shift is applied.
    far = result.candidates[-1]
    lifted = lift_path([start, end], plan, pinned=far.pinned_images())
    shift = np.asarray(far.unit_images)[plan.unit_of_atom]
    np.testing.assert_allclose(lifted.positions(1), end.positions + shift @ cell_end, atol=1e-12)


def test_the_search_is_deterministic_and_does_not_touch_its_inputs():
    start, end = _pair([1.0, 2.0, 2.0], [4.0, 2.5, 2.0])
    before = (start.positions.copy(), end.positions.copy(), np.array(end.cell[:]))
    plan = _plan(1)
    first = search_path_detours(start, end, plan)
    second = search_path_detours(start, end, plan)
    assert first.to_dict() == second.to_dict()
    np.testing.assert_array_equal(before[0], start.positions)
    np.testing.assert_array_equal(before[1], end.positions)
    np.testing.assert_array_equal(before[2], np.array(end.cell[:]))
    json.dumps(first.to_dict())


def test_the_default_metric_is_the_arc_length_metric():
    start, end = _pair([1.0, 2.0, 2.0], [4.0, 2.5, 2.0], CUBE)
    plan = _plan(1)
    default = search_path_detours(start, end, plan)
    explicit = search_path_detours(
        start, end, plan, lifting=LiftingConfig(metric=ArcLengthMetric())
    )
    assert default.to_dict() == explicit.to_dict()
    atom_displacement = end.positions - start.positions
    assert default.candidates[0].cost == pytest.approx(np.linalg.norm(atom_displacement))


def test_a_non_additive_metric_ranks_whole_assignments():
    start = _molecules([[1.0, 2.0, 2.0], [1.0, 7.0, 7.0]])
    end = _molecules([[3.5, 2.0, 2.0], [3.0, 7.0, 7.0]])
    plan = _plan(2)

    def longest_atom_step(first, second):
        return float(np.max(np.linalg.norm(second[0] - first[0], axis=1)))

    result = search_path_detours(
        start,
        end,
        plan,
        detour=DetourConfig(
            max_candidates=200, max_images_per_unit=3, max_changed_units=2, max_extra_length_A=9.0
        ),
        lifting=LiftingConfig(metric=longest_atom_step),
    )
    assert result.metric == "longest_atom_step"
    for candidate in result.candidates:
        lifted = lift_path(
            [start, end],
            plan,
            pinned=candidate.pinned_images(),
            config=LiftingConfig(metric=longest_atom_step),
        )
        assert candidate.cost == pytest.approx(
            float(np.linalg.norm(lifted.segment_vectors()[0], axis=1).max()), abs=1e-9
        )
    # Moving the shorter unit elsewhere cannot lower a maximum already set by the other.
    base = result.candidates[0]
    assert base.is_base
    ties = [c for c in result.candidates if c.cost <= base.cost + 1e-9]
    assert len(ties) >= 1 and all(c.tied_with_best for c in ties)


def test_search_does_not_leave_a_non_periodic_direction():
    pbc = (True, True, False)
    cell = np.diag([10.0, 10.0, 0.0])
    start, end = _molecules([[1.0, 5.0, 3.0]], cell, pbc), _molecules([[4.0, 5.0, 9.0]], cell, pbc)
    result = search_path_detours(
        start, end, _plan(1, pbc), detour=DetourConfig(max_extra_length_A=12.0, max_candidates=30)
    )
    assert result.returned_count > 1
    assert all(candidate.unit_images[0][2] == 0 for candidate in result.candidates)


def test_a_variable_cell_pair_reports_the_convention_it_used():
    start = _molecules([[1.0, 2.0, 2.0]])
    end = _molecules([[2.0, 2.0, 2.0]], CUBE * 1.05)
    plan = _plan(1)
    mean = search_path_detours(start, end, plan)
    cartesian = search_path_detours(
        start, end, plan, lifting=LiftingConfig(convention="cartesian")
    )
    assert (mean.convention, cartesian.convention) == ("mean_cell", "cartesian")
    assert mean.to_dict()["convention"] == "mean_cell"
    assert mean.candidates[0].cost != pytest.approx(cartesian.candidates[0].cost)
    for result, convention in ((mean, "mean_cell"), (cartesian, "cartesian")):
        lifted = lift_path(
            [start, end],
            plan,
            pinned=result.candidates[0].pinned_images(),
            config=LiftingConfig(convention=convention),
        )
        assert lifted.segment_lengths()[0] == pytest.approx(result.candidates[0].cost)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"max_candidates": 0}, "max_candidates"),
        ({"max_candidates": True}, "max_candidates"),
        ({"max_images_per_unit": 0}, "max_images_per_unit"),
        ({"max_changed_units": -1}, "max_changed_units"),
        ({"max_changed_units": 4}, "may not exceed"),
        ({"max_evaluations": 0}, "max_evaluations"),
        ({"max_shell_evaluations": 0}, "max_shell_evaluations"),
        ({"max_shell_evaluations": True}, "max_shell_evaluations"),
        ({"max_extra_length_A": -1.0}, "max_extra_length_A"),
        ({"max_extra_length_A": float("nan")}, "max_extra_length_A"),
        ({"extra_length_cell_fraction": -0.1}, "extra_length_cell_fraction"),
    ],
)
def test_detour_bounds_are_validated(kwargs, message):
    with pytest.raises(PathLiftingError, match=message):
        DetourConfig(**kwargs)


def _prefer_long(first, second):
    """Lower cost for a longer atom step, still finite and non-negative."""
    step = float(np.max(np.linalg.norm(np.asarray(second[0]) - np.asarray(first[0]), axis=1)))
    return 40.0 - step


def test_the_base_image_is_the_lifting_choice_under_a_custom_metric():
    """A wider detour shell must not replace the image lift_path chooses."""
    start, end = _pair([5.0, 5.0, 5.0], [6.0, 5.0, 5.0])
    plan = _plan(1)
    # Default lifting margin is 5 A. The next image is 8 A past the shortest,
    # so lift_path stays on (0, 0, 0) even though the metric prefers a long step.
    narrow_lift = LiftingConfig(metric=_prefer_long)
    wide_shell = DetourConfig(
        max_extra_length_A=12.0, max_candidates=30, max_images_per_unit=30
    )
    listed = search_path_detours(start, end, plan, detour=wide_shell, lifting=narrow_lift)
    lifted = lift_path([start, end], plan, config=narrow_lift)
    base = next(candidate for candidate in listed.candidates if candidate.is_base)
    assert base.unit_images == _tuples(lifted.unit_images[1]) == ((0, 0, 0),)
    assert any(
        not candidate.is_base and candidate.cost < base.cost - 1.0
        for candidate in listed.candidates
    )
    assert listed.units[0]["best_image"] == [0, 0, 0]

    # A lifting margin that reaches the long image, and a detour shell that does
    # not: the base is still that lifting image, and the short image is only an alternative.
    wide_lift = LiftingConfig(metric=_prefer_long, step_margin_cell_fraction=1.2)
    narrow_shell = DetourConfig(
        max_extra_length_A=0.5, max_candidates=10, max_images_per_unit=10
    )
    listed = search_path_detours(start, end, plan, detour=narrow_shell, lifting=wide_lift)
    lifted = lift_path([start, end], plan, config=wide_lift)
    base = next(candidate for candidate in listed.candidates if candidate.is_base)
    assert base.unit_images == _tuples(lifted.unit_images[1])
    assert base.unit_images != ((0, 0, 0),)
    assert any(
        candidate.unit_images == ((0, 0, 0),) and not candidate.is_base
        for candidate in listed.candidates
    )


def test_lattice_shell_enumeration_has_its_own_budget():
    start, end = _pair([1.0, 5.0, 5.0], [4.0, 5.0, 5.0])
    plan = _plan(1)
    with pytest.raises(PathLiftingError, match="shell"):
        search_path_detours(
            start,
            end,
            plan,
            detour=DetourConfig(max_extra_length_A=9.5, max_shell_evaluations=1),
        )
    # The scoring budget can end the family walk without touching the shell budget.
    scored = search_path_detours(
        start,
        end,
        plan,
        detour=DetourConfig(
            max_extra_length_A=9.5,
            max_shell_evaluations=10_000,
            max_evaluations=1,
            max_images_per_unit=12,
            max_candidates=12,
        ),
    )
    assert scored.evaluation_truncated
    assert scored.family_unique_count > scored.evaluated_count


def test_inputs_are_validated():
    start, end = _pair([1.0, 2.0, 2.0], [4.0, 2.0, 2.0])
    with pytest.raises(TypeError):
        search_path_detours(start, end, object())
    with pytest.raises(PathLiftingError, match="atoms"):
        search_path_detours(start, _molecules([[1, 1, 1], [5, 5, 5]]), _plan(1))
    other = end.copy()
    other.set_chemical_symbols(["N", "H", "H"])
    with pytest.raises(PathLiftingError, match="identical atom order"):
        search_path_detours(start, other, _plan(1))


def test_cartesian_detours_start_from_the_shortest_step_far_from_the_origin():
    cell_end = np.diag([10.2, 10.0, 10.0])
    start = _molecules([[501.0, 1.0, 1.0]])
    end = _molecules([[501.1, 1.0, 1.0]], cell_end)
    plan = _plan(1)
    lifting = LiftingConfig(convention="cartesian")
    result = search_path_detours(start, end, plan, lifting=lifting)
    base = result.candidates[0]
    assert base.is_base
    # Nine whole cells of 0.2 A strain drift separate the two conventions' nearest image.
    assert base.cost < 0.5 * np.sqrt(len(start)) * 0.2 + 1.0
    lifted = lift_path([start, end], plan, config=lifting)
    np.testing.assert_array_equal(lifted.unit_images[1], base.unit_images)
    for candidate in result.candidates:
        pinned = lift_path(
            [start, end], plan, pinned=candidate.pinned_images(), config=lifting
        )
        step = np.linalg.norm(pinned.unit_segment_vectors()[0], axis=1).max()
        assert candidate.max_unit_displacement_A == pytest.approx(step, abs=1e-9)
