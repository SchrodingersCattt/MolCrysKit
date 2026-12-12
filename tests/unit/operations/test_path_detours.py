"""Bounded detour search between two frames, on synthetic cells only."""

import json
from itertools import product

import numpy as np
import pytest
from ase import Atoms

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


SLACK_A = 1.0e-8  # the periodic neighbour tolerance the image ball is padded by


def _images_inside(displacement, cell, radius, reach=4):
    """Brute force: lattice shifts whose displaced vector is within the ball."""
    found = []
    for shift in product(range(-reach, reach + 1), repeat=3):
        vector = np.asarray(displacement) + np.asarray(shift) @ cell
        if np.linalg.norm(vector) < radius + SLACK_A:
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

    for extra in (0.0, 2.5, 7.0, 10.0):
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


def test_candidates_are_sorted_bounded_and_never_hide_a_truncation():
    start, end = _pair([1.0, 5.0, 5.0], [4.0, 5.0, 5.0])
    plan = _plan(1)
    size = len(_images_inside([3.0, 0.0, 0.0], CUBE, 3.0 + 10.0))  # default extra: one cell
    assert size == 11
    config = DetourConfig(max_candidates=5, max_images_per_unit=12)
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
        start, end, plan, detour=DetourConfig(max_candidates=50, max_images_per_unit=12)
    )
    assert not complete.truncated and complete.returned_count == size

    # A cap below the family size is itself reported: 11 images, 4 kept per unit.
    capped = search_path_detours(
        start, end, plan, detour=DetourConfig(max_candidates=50, max_images_per_unit=4)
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
    detour = DetourConfig(max_candidates=20, max_images_per_unit=12, max_evaluations=4)
    result = search_path_detours(start, end, plan, detour=detour)
    assert result.family_unique_count == 11
    assert result.evaluated_count == 4 and result.returned_count == 4
    assert result.evaluation_truncated and not result.search_complete_within_family
    assert result.to_dict()["search_complete_within_family"] is False
    # The unevaluated members are not silently dropped from the account.
    assert result.truncated is False
    assert result.family_unique_count > result.evaluated_count


def test_a_half_cell_tie_is_reported_not_resolved():
    start, end = _pair([2.0, 5.0, 5.0], [7.0, 5.0, 5.0])  # +5 A or -5 A: identical cost
    result = search_path_detours(
        start, end, _plan(1), detour=DetourConfig(max_extra_length_A=0.5, max_candidates=4)
    )
    assert result.ambiguous_units == (0,)
    assert [c.unit_images[0] for c in result.candidates[:2]] == [(-1, 0, 0), (0, 0, 0)]
    assert all(c.tied_with_best for c in result.candidates[:2])
    assert result.candidates[0].cost == pytest.approx(result.candidates[1].cost)
    # Only the lexicographic order separates them, and the record shows that.
    assert result.candidates[0].rank == 0 and result.candidates[1].rank == 1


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
        ({"max_extra_length_A": -1.0}, "max_extra_length_A"),
        ({"max_extra_length_A": float("nan")}, "max_extra_length_A"),
        ({"extra_length_cell_fraction": -0.1}, "extra_length_cell_fraction"),
    ],
)
def test_detour_bounds_are_validated(kwargs, message):
    with pytest.raises(PathLiftingError, match=message):
        DetourConfig(**kwargs)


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
