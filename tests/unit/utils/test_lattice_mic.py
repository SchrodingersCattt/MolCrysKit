"""Regression tests for exact minimum-image lattice search."""

from __future__ import annotations

import itertools
import time

import numpy as np
import pytest
from ase.geometry import cellpar_to_cell

from molcrys_kit.utils.geometry import frac_to_cart, minimum_image_vector
from molcrys_kit.utils.lattice_mic import (
    LatticeEnumerationLimit,
    fractional_minimum_image,
    minimum_image_cartesian,
    minimum_image_shifts,
    periodic_mask,
    translations_within_cartesian,
)


def _exhaustive_minimum_cartesian(delta, cell, pbc):
    """Independent shortest-image oracle with an interplanar shift bound."""
    delta = np.asarray(delta, dtype=float).reshape(3)
    cell = np.asarray(cell, dtype=float).reshape(3, 3)
    periodic = np.asarray(pbc, dtype=bool)
    ranges = []
    raw = float(np.linalg.norm(delta))
    for axis in range(3):
        if not periodic[axis]:
            ranges.append([0])
            continue
        other = np.cross(cell[(axis + 1) % 3], cell[(axis + 2) % 3])
        height = abs(float(np.dot(cell[axis], other))) / (
            float(np.linalg.norm(other)) + 1e-15
        )
        count = int(np.ceil(raw / max(height, 1e-8))) + 1
        ranges.append(range(-count, count + 1))
    best_vector = delta.copy()
    best_length = raw
    best_shift = (0, 0, 0)
    for shift in itertools.product(*ranges):
        vector = delta + np.asarray(shift, dtype=float) @ cell
        length = float(np.linalg.norm(vector))
        if length < best_length - 1e-12 or (
            abs(length - best_length) <= 1e-12 and shift < best_shift
        ):
            best_vector = vector
            best_length = length
            best_shift = shift
    return best_vector, best_length


def _oracle_from_fractional(frac_delta, lattice):
    cart = frac_to_cart(frac_delta, lattice)
    return _exhaustive_minimum_cartesian(cart, lattice, np.ones(3, dtype=bool))


def test_issue_237_skew_flat_cell_reproduction():
    lattice = cellpar_to_cell([5.108, 2.895, 4.291, 73.19, 79.94, 153.04])
    frac_delta = np.array([0.161, 1.476, 1.494])
    cart_delta = frac_to_cart(frac_delta, lattice)
    mic = minimum_image_vector(frac_delta, lattice)
    expected, expected_len = _oracle_from_fractional(frac_delta, lattice)
    assert np.linalg.norm(mic) == pytest.approx(expected_len, abs=1e-8)
    np.testing.assert_allclose(mic, expected, atol=1e-8)
    assert np.linalg.norm(mic) < 0.35
    assert np.linalg.norm(mic) == pytest.approx(0.18965033508813575, rel=0, abs=1e-6)
    # Integer cell shift S in ``cart_mic = cart_delta + S @ lattice`` (add convention).
    minimizing_shift = np.array([-1, -3, -1])
    np.testing.assert_allclose(
        cart_delta + minimizing_shift @ lattice, mic, atol=1e-8
    )
    wrong_shift = np.array([1, 3, 1])
    assert np.linalg.norm(cart_delta + wrong_shift @ lattice) == pytest.approx(
        16.822563027509837, rel=0, abs=1e-6
    )


def test_large_unwrapped_fractional_displacement_matches_oracle():
    lattice = cellpar_to_cell([4.0, 5.0, 6.0, 78.0, 82.0, 98.0])
    frac_delta = np.array([18.37, -12.4, 7.15])
    mic = minimum_image_vector(frac_delta, lattice)
    expected, _ = _oracle_from_fractional(frac_delta, lattice)
    np.testing.assert_allclose(mic, expected, atol=1e-8)


def test_batch_preserves_shape_and_matches_oracle():
    lattice = np.diag([8.0, 9.0, 10.0])
    deltas = np.array([[0.8, 0.0, 0.0], [0.0, -0.9, 0.0], [4.2, 3.3, -5.1]])
    batch = minimum_image_vector(deltas, lattice)
    assert batch.shape == (3, 3)
    for row, frac_delta in enumerate(deltas):
        single = minimum_image_vector(frac_delta, lattice)
        np.testing.assert_allclose(batch[row], single, atol=1e-10)
        expected, _ = _oracle_from_fractional(frac_delta, lattice)
        np.testing.assert_allclose(batch[row], expected, atol=1e-8)


def test_equal_length_tie_breaks_on_lexicographic_shift():
    """At a half-cell displacement, shifts ``(0,0,0)`` and ``(-1,0,0)`` tie in length."""
    lattice = np.diag([10.0, 10.0, 10.0])
    delta = np.array([5.0, 0.0, 0.0])
    zero_shift = np.zeros(3, dtype=int)
    tying_shift = np.array([-1, 0, 0], dtype=int)
    length_zero = float(np.linalg.norm(delta + zero_shift @ lattice))
    length_minus_one = float(np.linalg.norm(delta + tying_shift @ lattice))
    assert length_zero == pytest.approx(5.0)
    assert length_minus_one == pytest.approx(5.0)
    assert tying_shift.tolist() < zero_shift.tolist()
    vector = minimum_image_cartesian(delta, lattice, np.ones(3, dtype=bool))
    np.testing.assert_allclose(vector, [-5.0, 0.0, 0.0], atol=1e-10)
    oracle_vector, _ = _exhaustive_minimum_cartesian(
        delta, lattice, np.ones(3, dtype=bool)
    )
    np.testing.assert_allclose(vector, oracle_vector, atol=1e-10)


def test_partial_pbc_matches_path_core_contract():
    cell = np.eye(3) * 10.0
    delta = np.array([-8.0, -8.0, 0.0])
    mask = periodic_mask((False, True, False))
    vector = minimum_image_cartesian(delta, cell, mask)
    np.testing.assert_allclose(vector, [-8.0, 2.0, 0.0], atol=1e-10)


def test_degenerate_cell_row_skips_wrap_along_that_axis():
    cell = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 0.0]])
    delta = np.array([3.0, 0.0, 4.0])
    mask = np.array([True, True, False])
    vector = minimum_image_cartesian(delta, cell, mask)
    np.testing.assert_allclose(vector, [-2.0, 0.0, 4.0], atol=1e-10)


def test_enumeration_lists_only_strict_ball_members():
    cell = np.array([[4.0, 0.0, 0.0], [1.5, 3.0, 0.0], [0.2, -0.4, 5.0]])
    delta = np.array([1.5, -0.5, 0.3])
    radius = 2.5
    pbc = np.array([True, True, True])
    shifts = translations_within_cartesian(delta, cell, pbc, radius)
    for shift in shifts:
        length = float(np.linalg.norm(delta + shift @ cell))
        assert length < radius


def test_shell_enumeration_stops_at_its_own_budget():
    cell = np.eye(3) * 4.0
    delta = np.array([0.2, 0.0, 0.0])
    periodic = np.ones(3, dtype=bool)
    with pytest.raises(LatticeEnumerationLimit, match="shell"):
        translations_within_cartesian(delta, cell, periodic, 30.0, max_evaluations=1)
    shifts = translations_within_cartesian(
        delta, cell, periodic, 2.0, max_evaluations=1000
    )
    assert shifts


class _CountingNumpy:
    """Stand-in for a module's ``np`` that counts ``np.dot`` calls.

    In :mod:`molcrys_kit.utils.lattice_mic` every squared length (Gram-Schmidt
    rows, enumerated candidate images, kept images) is one ``np.dot`` call, so
    the count is a deterministic measure of the enumeration work.
    """

    def __init__(self):
        self.dot_calls = 0

    def dot(self, *args, **kwargs):
        self.dot_calls += 1
        return np.dot(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(np, name)


class _CountingRange:
    """Module-level ``range`` for ``lattice_mic``: counts every loop iteration.

    This includes each integer coefficient the lattice walk tries at each
    level, so it measures the enumeration itself, pruned candidates included.
    """

    def __init__(self):
        self.iterations = 0

    def __call__(self, *args):
        values = range(*args)
        self.iterations += len(values)
        return values


def _skew_batch():
    lattice = cellpar_to_cell([13.2, 13.1, 13.8, 80.0, 75.0, 62.0])
    rng = np.random.default_rng(237)
    return lattice, rng.normal(size=(256, 3))


def _assert_batch_is_exact_minimum(vectors, deltas, lattice):
    assert vectors.shape == deltas.shape
    for vector, delta in zip(vectors, deltas):
        cartesian = frac_to_cart(delta, lattice)
        _expected, expected_length = _oracle_from_fractional(delta, lattice)
        assert float(np.linalg.norm(vector)) == pytest.approx(expected_length, abs=1e-9)
        shift = np.linalg.solve(lattice.T, vector - cartesian)
        np.testing.assert_allclose(shift, np.rint(shift), atol=1e-8)


def test_minimum_image_batch_stays_within_enumeration_budget(monkeypatch):
    """Deterministic work budget for 256 skew-cell queries (no wall clock).

    The batch may build one shared shift catalog instead of one walk per
    query. Squared-length evaluations, loop iterations and shell images stay
    under a fixed multiple of the query count. A fixed ``{-1, 0, 1}^3``
    stencil alone costs 27 per query; a loosened search shell multiplies
    the candidate count.
    """
    from molcrys_kit.utils import lattice_mic

    lattice, deltas = _skew_batch()
    counter = _CountingNumpy()
    loops = _CountingRange()
    enumerations = {"calls": 0, "shifts": 0}
    original = lattice_mic.translations_within_cartesian

    def counted(*args, **kwargs):
        shifts = original(*args, **kwargs)
        enumerations["calls"] += 1
        enumerations["shifts"] += len(shifts)
        return shifts

    monkeypatch.setattr(lattice_mic, "np", counter)
    monkeypatch.setattr(lattice_mic, "range", loops, raising=False)
    monkeypatch.setattr(lattice_mic, "translations_within_cartesian", counted)
    vectors = minimum_image_vector(deltas, lattice)
    monkeypatch.undo()

    _assert_batch_is_exact_minimum(vectors, deltas, lattice)
    # One shared catalog is enough. The bound is the work, not the call count.
    assert enumerations["calls"] <= len(deltas)
    assert enumerations["shifts"] <= 4 * len(deltas), enumerations
    assert counter.dot_calls <= 32 * len(deltas), counter.dot_calls
    assert loops.iterations <= 40 * len(deltas), loops.iterations


@pytest.mark.performance
def test_minimum_image_batch_performance_smoke():
    """Smoke wall-time guard only; not a regression benchmark."""
    lattice, deltas = _skew_batch()
    started = time.perf_counter()
    vectors = minimum_image_vector(deltas, lattice)
    elapsed = time.perf_counter() - started
    assert elapsed < 2.0, f"256 skew-cell MIC queries took {elapsed:.2f}s"
    _assert_batch_is_exact_minimum(vectors, deltas, lattice)

@pytest.mark.parametrize(
    "cell, pbc, fraction",
    [
        (np.diag([10.0, 10.0, 1000.0]), (True, True, True), (0.5 - 1e-12, 0.0, 0.25)),
        (np.diag([10.0, 10.0, 10.0]), (True, False, False), (0.5 - 1e-12, 100.0, 0.0)),
    ],
)
def test_batch_shifts_follow_the_scalar_tie_rule_for_long_images(cell, pbc, fraction):
    """A gap inside the scalar tie window must not be certified by the fast fold."""
    delta = np.asarray(fraction) @ cell
    image = minimum_image_cartesian(delta, cell, pbc)
    expected = np.rint((image - delta) @ np.linalg.inv(cell)).astype(int)
    np.testing.assert_array_equal(minimum_image_shifts(delta, cell, pbc), expected)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 1e19])
@pytest.mark.parametrize(
    "cell", [np.eye(3) * 10.0, np.array([[10.0, 0, 0], [4.0, 9.0, 0], [0, 0, 8.0]])]
)
def test_unusable_displacements_are_refused_instead_of_corrupting_others(cell, bad):
    deltas = np.array([[0.1, 0.2, 0.3], [bad, 0.2, 0.3]])
    for function in (minimum_image_shifts, fractional_minimum_image):
        with pytest.raises(ValueError, match="finite"):
            function(deltas, cell)
    with pytest.raises(ValueError, match="finite"):
        minimum_image_cartesian(deltas[1], cell)
