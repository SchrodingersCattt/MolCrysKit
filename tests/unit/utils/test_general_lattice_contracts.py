"""General-lattice minimum-image contracts.

Fractional rounding and a fixed 27-image stencil are not the minimum image on
a non-reduced triclinic cell. These tests compare call sites with an
enumeration that does not use the production search.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.disorder.graph import DisorderGraphBuilder
from molcrys_kit.analysis.disorder.info import DisorderInfo
from molcrys_kit.analysis.disorder.policy import _Metric, _pairs_within
from molcrys_kit.analysis.disorder.solver import DisorderSolver
from molcrys_kit.analysis.volume import min_distance_to_boundary
from molcrys_kit.io.cif import _minimum_image_squared
from molcrys_kit.operations.cluster import _seed_group_offsets
from molcrys_kit.structures.bond import infer_bond_pairs
from molcrys_kit.utils.lattice_mic import (
    fractional_minimum_image,
    minimum_image_cartesian,
    minimum_image_shifts,
)

SKEW = np.array([[10.0, 0.0, 0.0], [9.0, 3.0, 0.0], [1.0, 2.0, 12.0]])
FRACTIONAL = np.array([0.49, 0.49, 0.0])
MIC_LENGTH = 1.561089363233252


def _enumerate_minimum(frac, cell, pbc, span=8):
    """Independent shortest image. ``span`` is the integer half-width."""
    frac = np.asarray(frac, dtype=float).reshape(3)
    cell = np.asarray(cell, dtype=float).reshape(3, 3)
    periodic = np.ones(3, dtype=bool) if pbc is None else np.asarray(pbc, dtype=bool)
    ranges = [
        range(-span, span + 1) if periodic[axis] else range(1) for axis in range(3)
    ]
    best_vector = None
    best_length = np.inf
    best_shift = None
    optimal = []
    for shift in itertools.product(*ranges):
        vector = (frac + np.asarray(shift, dtype=float)) @ cell
        length = float(np.linalg.norm(vector))
        if length < best_length - 1e-8:
            best_vector = vector
            best_length = length
            best_shift = shift
            optimal = [vector]
        elif abs(length - best_length) <= 1e-8:
            optimal.append(vector)
            if shift < best_shift:
                best_vector = vector
                best_shift = shift
    return best_vector, best_length, best_shift, optimal


def _skew_info(frac_coords, pbc=(True, True, True)):
    coords = np.asarray(frac_coords, dtype=float)
    count = len(coords)
    return DisorderInfo(
        labels=[f"C{index}" for index in range(count)],
        symbols=["C"] * count,
        frac_coords=coords,
        occupancies=[1.0] * count,
        disorder_groups=[0] * count,
        pbc=tuple(pbc),
    )


def test_fractional_rounding_counterexample_matches_enumeration():
    rounded = float(np.linalg.norm((FRACTIONAL - np.round(FRACTIONAL)) @ SKEW))
    assert rounded == pytest.approx(9.425, abs=1e-3)
    image = fractional_minimum_image(FRACTIONAL, SKEW)
    expected, length, shift, optimal = _enumerate_minimum(FRACTIONAL, SKEW, None)
    assert length == pytest.approx(MIC_LENGTH, abs=1e-8)
    assert length < rounded / 6.0
    np.testing.assert_allclose(image @ SKEW, expected, atol=1e-8)
    assert shift == (0, -1, 0)
    assert any(np.allclose(image @ SKEW, item, atol=1e-8) for item in optimal)


def test_fixed_27_image_stencil_misses_nonreduced_basis():
    change = np.array([[1.0, 0.0, 0.0], [5.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    cell = change @ SKEW
    short = np.array([0.49, -0.51, 0.0])
    fractional = short @ np.linalg.inv(change) + np.array([3.0, -1.0, 0.0])
    stencil = min(
        float(np.linalg.norm((fractional - np.array(shift, dtype=float)) @ cell))
        for shift in itertools.product([-1, 0, 1], repeat=3)
    )
    _vector, length, shift, _optimal = _enumerate_minimum(fractional, cell, None)
    assert shift == (-3, 1, 0)
    assert max(abs(value) for value in shift) > 1
    assert stencil > 19.0
    assert length == pytest.approx(MIC_LENGTH, abs=1e-8)
    got = fractional_minimum_image(fractional, cell) @ cell
    assert float(np.linalg.norm(got)) == pytest.approx(length, abs=1e-8)


def test_unimodular_basis_change_preserves_distance():
    change = np.array([[1, 2, 0], [0, 1, 0], [1, 0, 1]], dtype=float)
    assert abs(round(float(np.linalg.det(change)))) == 1
    transformed = change @ SKEW
    fractional = np.array([0.2, -0.4, 0.7])
    original = fractional_minimum_image(fractional, SKEW) @ SKEW
    mapped = fractional @ np.linalg.inv(change)
    rotated = fractional_minimum_image(mapped, transformed) @ transformed
    np.testing.assert_allclose(rotated, original, atol=1e-8)


def test_cartesian_rotation_covariant_distance_invariant():
    rotation = np.array(
        [
            [0.36, -0.8, 0.48],
            [0.8, 0.0, -0.6],
            [0.48, 0.6, 0.64],
        ]
    )
    # Orthonormalize so the fixture is a rotation even if the seed is not exact.
    rotation, _ = np.linalg.qr(rotation)
    if np.linalg.det(rotation) < 0:
        rotation = rotation.copy()
        rotation[:, 0] *= -1
    fractional = np.array([0.31, -0.22, 0.4])
    original = fractional_minimum_image(fractional, SKEW) @ SKEW
    cell = SKEW @ rotation
    # Same fractional coordinates describe the rotated Cartesian displacement.
    rotated = fractional_minimum_image(fractional, cell) @ cell
    np.testing.assert_allclose(np.linalg.norm(rotated), np.linalg.norm(original))
    np.testing.assert_allclose(rotated, original @ rotation, atol=1e-8)


def test_integer_lattice_translation_does_not_change_image():
    shift = np.array([4.0, -2.0, 7.0])
    original = fractional_minimum_image(FRACTIONAL, SKEW)
    translated = fractional_minimum_image(FRACTIONAL + shift, SKEW)
    np.testing.assert_allclose(translated @ SKEW, original @ SKEW, atol=1e-8)


def test_partial_pbc_does_not_wrap_open_axis():
    cell = np.diag([10.0, 10.0, 12.0])
    fractional = np.array([0.49, 0.2, 0.9])
    image = fractional_minimum_image(fractional, cell, (True, True, False))
    assert image[2] == pytest.approx(0.9)
    cartesian = image @ cell
    assert cartesian[2] == pytest.approx(10.8)
    wrapped = minimum_image_cartesian(fractional @ cell, cell, (True, True, False))
    np.testing.assert_allclose(wrapped, cartesian, atol=1e-8)


def test_short_contact_is_unchanged_in_a_supercell():
    """A displacement already inside both Voronoi cells keeps its Cartesian image.

    A conventional supercell is a coarser lattice, so a primitive-cell image
    that is not a supercell translation can become longer. Local contacts that
    do not need that image stay the same.
    """
    fractional = np.array([0.04, -0.03, 0.02])
    primitive = fractional_minimum_image(fractional, SKEW) @ SKEW
    scale = np.diag([2.0, 1.0, 1.0])
    supercell = scale @ SKEW
    mapped = fractional @ np.linalg.inv(scale)
    super_image = fractional_minimum_image(mapped, supercell) @ supercell
    np.testing.assert_allclose(super_image, primitive, atol=1e-8)
    assert float(np.linalg.norm(primitive)) < 2.0


def test_degenerate_minimum_image_accepts_either_optimal_vector():
    cell = np.diag([10.0, 10.0, 10.0])
    delta = np.array([5.0, 0.0, 0.0])
    _vector, length, _shift, optimal = _enumerate_minimum(
        delta @ np.linalg.inv(cell), cell, None, span=1
    )
    assert length == pytest.approx(5.0)
    assert len(optimal) >= 2
    chosen = minimum_image_cartesian(delta, cell, (True, True, True))
    assert any(np.allclose(chosen, item, atol=1e-8) for item in optimal)


def test_explicit_lattice_image_is_not_the_minimum_image():
    """A caller-chosen bond image can be longer than the minimum image."""
    cell = np.diag([10.0, 10.0, 10.0])
    displacement = np.array([1.2, 0.0, 0.0])
    explicit = np.array([1, 0, 0])
    minimum = minimum_image_shifts(displacement, cell)
    assert not np.array_equal(minimum, explicit)
    explicit_vector = displacement + explicit @ cell
    minimum_vector = displacement + minimum @ cell
    assert np.linalg.norm(explicit_vector) > np.linalg.norm(minimum_vector) + 1.0


def test_bond_perception_keeps_skew_minimum_image():
    positions = np.vstack([np.zeros(3), FRACTIONAL @ SKEW])
    batch = infer_bond_pairs(
        positions,
        np.asarray([6, 6]),
        cell=SKEW,
        pbc=(True, True, True),
    )
    assert batch.pairs.tolist() == [[0, 1]]
    np.testing.assert_allclose(batch.distances, [MIC_LENGTH], atol=1e-5)


def test_disorder_distance_matrix_uses_minimum_image():
    info = _skew_info(np.vstack([np.zeros(3), FRACTIONAL]))
    builder = DisorderGraphBuilder(info, SKEW)
    assert builder.dist_matrix[0, 1] == pytest.approx(MIC_LENGTH, abs=1e-8)
    solver = DisorderSolver(info, builder.graph, SKEW)
    assert solver._minimum_image_distance(0, 1) == pytest.approx(MIC_LENGTH, abs=1e-8)


def test_batched_disorder_contacts_follow_position_repairs():
    info = _skew_info(np.vstack([np.zeros(3), FRACTIONAL, [0.0, 0.0, 0.5]]))
    solver = DisorderSolver(info, DisorderGraphBuilder(info, SKEW).graph, SKEW)
    selected = {0, 1, 2}
    assert solver._bonded_neighbors(0, {0}) == []
    assert solver._bonded_neighbors(0, selected) == [1]
    info.frac_coords[[1, 2]] = info.frac_coords[[2, 1]]
    assert solver._bonded_neighbors(0, selected) == [2]


def test_disorder_valence_preserves_neighbours_and_original_indices():
    from types import SimpleNamespace

    from molcrys_kit.analysis.disorder.diagnostics import check_valence_completeness

    # The first N has a carbon neighbour across the boundary. Only the
    # second N is isolated, with one hydrogen across the same boundary.
    atoms = Atoms(
        "CNHN",
        positions=[[9.8, 0, 0], [0.2, 0, 0], [9.8, 5, 0], [0.8, 5, 0]],
        cell=[10, 10, 10],
        pbc=True,
    )
    crystal = SimpleNamespace(to_ase=lambda: atoms)
    info = SimpleNamespace(labels=[], symbols=[])
    results = check_valence_completeness(crystal, info)
    assert [(item.atom_idx, item.observed) for item in results] == [(3, 1)]


def test_disorder_partial_pbc_keeps_open_axis():
    cell = np.diag([10.0, 10.0, 10.0])
    info = _skew_info(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.9]]),
        pbc=(True, True, False),
    )
    builder = DisorderGraphBuilder(info, cell)
    assert builder.dist_matrix[0, 1] == pytest.approx(9.0, abs=1e-8)


def test_policy_vectors_and_neighbor_shell_on_nonreduced_cell():
    change = np.array([[1.0, 0.0, 0.0], [5.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    cell = change @ SKEW
    short = np.array([0.49, -0.51, 0.0])
    fractional = short @ np.linalg.inv(change) + np.array([3.0, -1.0, 0.0])
    metric = _Metric(cell=cell, pbc=(True, True, True))
    vector = metric.vectors(fractional @ cell)
    assert float(np.linalg.norm(vector)) == pytest.approx(MIC_LENGTH, abs=1e-8)
    points = np.vstack([np.zeros(3), fractional @ cell])
    assert _pairs_within(points, 2.0, metric) == [(0, 1)]


def test_boundary_distance_and_cluster_seed_use_minimum_image():
    query = (FRACTIONAL @ SKEW).reshape(1, 3)
    distance = min_distance_to_boundary(
        query,
        np.zeros((1, 3)),
        lattice=SKEW,
        pbc=(True, True, True),
    )
    np.testing.assert_allclose(distance, [MIC_LENGTH], atol=1e-8)
    atoms = Atoms(
        symbols=["C", "C"],
        positions=np.vstack([np.zeros(3), FRACTIONAL @ SKEW]),
        cell=SKEW,
        pbc=True,
    )
    offsets = _seed_group_offsets(atoms, [0, 1], SKEW)
    assert offsets[0] == (0, 0, 0)
    assert offsets[1] == (0, -1, 0)


def test_legacy_cif_coincidence_uses_minimum_image():
    change = np.array([[1.0, 0.0, 0.0], [5.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    cell = change @ SKEW * (0.005 / MIC_LENGTH)
    short = np.array([0.49, -0.51, 0.0])
    fractional = short @ np.linalg.inv(change)
    squared = float(_minimum_image_squared(fractional, cell))
    assert squared == pytest.approx(0.005**2, rel=1e-8)
    assert squared < 0.01**2


def test_legacy_coincidence_prunes_only_impossible_images(monkeypatch):
    from molcrys_kit.io import cif

    # A shear makes the short image require a shift outside the 27 neighbours.
    cell = np.array([[1.0, 0.0, 0.0], [500.0, 1.0, 0.0], [0.0, 0.0, 10.0]])
    deltas = np.array([[0.0, 0.006, 0.0], [0.0, 0.012, 0.0], [1.0, 0.0, 0.0]])
    limit = cif._legacy_fractional_limit(cell)
    assert cif._legacy_coincidence_mask(deltas, cell, limit).tolist() == [
        True,
        False,
        True,
    ]
    assert np.isinf(cif._legacy_fractional_limit(np.diag([1.0, 1.0, 0.0])))

    def unexpected_search(*args):
        pytest.fail("well-separated sites should bypass the lattice search")

    monkeypatch.setattr(cif, "_minimum_image_squared", unexpected_search)
    cell = np.eye(3)
    far = np.array([[0.1, 0.0, 0.0], [0.0, 0.8, 0.0]])
    assert not cif._legacy_coincidence_mask(
        far, cell, cif._legacy_fractional_limit(cell)
    ).any()


def test_variable_cell_path_unwraps_with_the_match_metric():
    from molcrys_kit.operations.interpolation import interpolate_crystal_vc
    from molcrys_kit.structures.crystal import MolecularCrystal
    from molcrys_kit.structures.molecule import CrystalMolecule

    def crystal_at(fractional):
        atoms = Atoms(
            "C", positions=(np.asarray(fractional, dtype=float) @ SKEW).reshape(1, 3)
        )
        molecule = CrystalMolecule(atoms=atoms, check_pbc=False)
        return MolecularCrystal(SKEW.copy(), [molecule], (True, True, True))

    frames = interpolate_crystal_vc(
        crystal_at(np.zeros(3)),
        crystal_at(FRACTIONAL),
        n_images=2,
        include_endpoints=True,
    )
    end = np.asarray(frames[-1].molecules[0].get_positions(), dtype=float)[0]
    assert float(np.linalg.norm(end)) == pytest.approx(MIC_LENGTH, abs=1e-6)


def test_orthogonal_cells_match_scalar_search():
    """Ordinary orthogonal cells agree with the scalar minimum image."""
    rng = np.random.default_rng(11)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation = rotation.copy()
        rotation[:, 0] *= -1
    cells = [
        np.diag([10.0, 12.0, 15.0]),
        np.diag([10.0, 12.0, 8.0]) @ rotation,
    ]
    fractionals = np.vstack(
        [
            rng.normal(size=(24, 3)),
            [[0.5, 0.0, 0.0], [-0.5, 0.5, -0.5], [1.5, -2.5, 18.37]],
        ]
    )
    mask = np.ones(3, dtype=bool)
    for cell in cells:
        got = fractional_minimum_image(fractionals, cell)
        for row, fractional in enumerate(fractionals):
            reference = minimum_image_cartesian(fractional @ cell, cell, mask)
            np.testing.assert_allclose(got[row] @ cell, reference, atol=1e-8)
    slab = fractional_minimum_image(
        np.array([0.8, -1.4, 3.2]), np.diag([10.0, 10.0, 20.0]), (True, True, False)
    )
    assert slab[2] == pytest.approx(3.2)
    assert slab[0] == pytest.approx(-0.2)


@pytest.mark.performance
def test_orthogonal_batch_stays_on_the_fast_path():
    """Timing smoke for a diagonal cell. Correctness is the test above."""
    import time

    rng = np.random.default_rng(11)
    packed = rng.random((160, 160, 3))
    started = time.perf_counter()
    fractional_minimum_image(packed, np.diag([10.0, 12.0, 15.0]))
    elapsed = time.perf_counter() - started
    assert elapsed < 0.2, f"orthogonal 160^2 MIC took {elapsed:.3f}s"


def _integer_shift(fractional, image):
    return np.rint(np.asarray(image, dtype=float) - np.asarray(fractional, dtype=float)).astype(int)


def test_anisotropic_near_orthogonal_cell_keeps_the_shorter_image():
    """A long unused axis must not certify a short-axis tie.

    ``L = [[10, 0, 0], [5e-12, 10, 0], [0, 0, 1000]]`` and ``f = (0.5, -0.25, 0)``
    have Gram off-diagonal 5e-11. The component-wise shift ``(-1, 0, 0)`` has
    squared length 31.2500000000125; shift ``(0, 0, 0)`` has 31.249999999987505.
    """
    cell = np.array([[10.0, 0.0, 0.0], [5.0e-12, 10.0, 0.0], [0.0, 0.0, 1000.0]])
    fractional = np.array([0.5, -0.25, 0.0])
    folded = (fractional + np.array([-1.0, 0.0, 0.0])) @ cell
    direct = fractional @ cell
    assert float(folded @ folded) == pytest.approx(31.2500000000125, abs=1e-12)
    assert float(direct @ direct) == pytest.approx(31.249999999987505, abs=1e-12)

    image = fractional_minimum_image(fractional, cell)
    np.testing.assert_array_equal(_integer_shift(fractional, image), [0, 0, 0])
    reference = minimum_image_cartesian(direct, cell)
    np.testing.assert_allclose(image @ cell, reference, atol=1e-9)
    np.testing.assert_allclose(image @ cell, direct, atol=1e-9)


def test_open_axis_component_is_not_assumed_inside_half_a_cell():
    """An unfolder open coordinate can reverse a half-cell image.

    ``L = [[10, 0, 0], [5e-12, 10, 0], [0, 0, 10]]``, ``f = (0.5 - 4e-13, 2, 0)``,
    and ``pbc = (True, False, False)``. The component-wise image is shift
    ``(0, 0, 0)`` at squared length 425.00000000006. The shorter image is
    ``(-1, 0, 0)`` at 424.99999999994003, and the open coordinate stays 2.
    """
    cell = np.array([[10.0, 0.0, 0.0], [5.0e-12, 10.0, 0.0], [0.0, 0.0, 10.0]])
    fractional = np.array([0.5 - 4.0e-13, 2.0, 0.0])
    pbc = (True, False, False)
    direct = fractional @ cell
    shorter = (fractional + np.array([-1.0, 0.0, 0.0])) @ cell
    assert float(direct @ direct) == pytest.approx(425.00000000006, abs=1e-9)
    assert float(shorter @ shorter) == pytest.approx(424.99999999994003, abs=1e-9)

    image = fractional_minimum_image(fractional, cell, pbc)
    np.testing.assert_array_equal(_integer_shift(fractional, image), [-1, 0, 0])
    assert image[1] == pytest.approx(2.0)
    reference = minimum_image_cartesian(direct, cell, pbc)
    np.testing.assert_allclose(image @ cell, reference, atol=1e-9)
    np.testing.assert_allclose(image @ cell, shorter, atol=1e-9)


def test_exact_orthogonal_tie_and_near_orthogonal_split_agree():
    """An exact half-cell stays a lexicographic tie; a skewed one does not."""
    from molcrys_kit.utils.lattice_mic import _shifts_via_scalar, minimum_image_shifts

    cubic = np.diag([10.0, 12.0, 8.0])
    half = np.array([0.5, 0.2, -0.3])
    exact = fractional_minimum_image(half, cubic)
    np.testing.assert_array_equal(_integer_shift(half, exact), [-1, 0, 0])
    scalar = minimum_image_cartesian(half @ cubic, cubic)
    np.testing.assert_allclose(exact @ cubic, scalar, atol=1e-12)
    fallback = _shifts_via_scalar(half.reshape(1, 3) @ cubic, cubic, np.ones(3, dtype=bool))
    np.testing.assert_array_equal(fallback[0], [-1, 0, 0])
    batch = minimum_image_shifts(np.vstack([half @ cubic, half @ cubic]), cubic)
    np.testing.assert_array_equal(batch, [[-1, 0, 0], [-1, 0, 0]])

    skewed = np.array([[10.0, 0.0, 0.0], [5.0e-12, 10.0, 0.0], [0.0, 0.0, 1000.0]])
    fractional = np.array([0.5, -0.25, 0.0])
    image = fractional_minimum_image(fractional, skewed)
    np.testing.assert_array_equal(_integer_shift(fractional, image), [0, 0, 0])


def test_scalar_batch_and_fallback_share_the_shortest_image():
    from molcrys_kit.utils.lattice_mic import _active_mask, _shifts_via_scalar

    cells = (
        np.array([[10.0, 0.0, 0.0], [5.0e-12, 10.0, 0.0], [0.0, 0.0, 1000.0]]),
        np.array([[10.0, 0.0, 0.0], [5.0e-12, 10.0, 0.0], [0.0, 0.0, 10.0]]),
        np.diag([10.0, 12.0, 8.0]),
    )
    rows = np.array([
        [0.5, -0.25, 0.0],
        [0.5 - 4.0e-13, 2.0, 0.0],
        [0.5, 0.5, 0.5],
        [1.5, -2.5, 0.1],
        [0.2, -0.3, 4.0],
    ])
    masks = (
        None,
        (True, True, True),
        (True, True, False),
        (True, False, True),
        (False, True, True),
        (True, False, False),
        (False, False, True),
    )
    for lattice in cells:
        for pbc in masks:
            batch = fractional_minimum_image(rows, lattice, pbc)
            mask = _active_mask(True if pbc is None else pbc)
            fallback = _shifts_via_scalar(rows @ lattice, lattice, mask)
            for row, sample in enumerate(rows):
                scalar = minimum_image_cartesian(sample @ lattice, lattice, pbc)
                np.testing.assert_array_equal(
                    _integer_shift(sample, batch[row]),
                    fallback[row],
                )
                np.testing.assert_allclose(batch[row] @ lattice, scalar, atol=1e-9)
                via_fallback = sample @ lattice + fallback[row] @ lattice
                np.testing.assert_allclose(via_fallback, scalar, atol=1e-9)
                if pbc is not None:
                    open_axes = np.flatnonzero(~np.asarray(pbc, dtype=bool))
                    np.testing.assert_allclose(batch[row, open_axes], sample[open_axes])


def test_near_orthogonal_shell_uses_the_exact_walk():
    from molcrys_kit.utils.lattice_mic import (
        cartesian_offsets_within,
        translations_within_cartesian,
    )

    cell = np.array([[10.0, 0.0, 0.0], [5.0e-12, 10.0, 0.0], [0.0, 0.0, 10.0]])
    radius = 15.0
    mask = np.ones(3, dtype=bool)
    shell = cartesian_offsets_within(cell, mask, radius)
    walked = [
        shift.astype(float) @ cell
        for shift in translations_within_cartesian(np.zeros(3), cell, mask, radius)
        if np.any(shift)
    ]
    assert len(shell) == len(walked)

    def _rounded(item):
        return tuple(np.round(item, 8))

    for left, right in zip(sorted(shell, key=_rounded), sorted(walked, key=_rounded)):
        np.testing.assert_allclose(left, right, atol=1e-8)


def test_exact_orthogonal_batch_skips_the_general_walk(monkeypatch):
    from molcrys_kit.utils import lattice_mic

    def refuse(*_args, **_kwargs):
        raise AssertionError("an exact orthogonal cell must not walk the general shell")

    monkeypatch.setattr(lattice_mic, "translations_within_cartesian", refuse)
    images = fractional_minimum_image(
        np.array([[0.2, -0.3, 0.1], [1.2, -0.4, 0.1]]),
        np.diag([10.0, 12.0, 8.0]),
    )
    np.testing.assert_allclose(images[0], [0.2, -0.3, 0.1])
    np.testing.assert_allclose(images[1], [0.2, -0.4, 0.1])


def test_replica_site_image_survives_a_later_miss():
    """A worse candidate must not replace the integer shift already chosen."""
    from molcrys_kit.operations.builders import _site_images
    from molcrys_kit.structures.crystal import MolecularCrystal
    from molcrys_kit.structures.molecule import CrystalMolecule

    cell = np.diag([10.0, 10.0, 10.0])

    def crystal(positions):
        molecules = [
            CrystalMolecule(atoms=Atoms("C", positions=[pos]), check_pbc=False)
            for pos in positions
        ]
        return MolecularCrystal(cell, molecules, (True, True, True))

    reference = crystal([[2.0, 5.0, 5.0], [5.0, 5.0, 5.0]])
    replica = crystal([[12.0, 5.0, 5.0]])
    images = _site_images(replica, reference, cell)
    np.testing.assert_array_equal(images[0], [1, 0, 0])

    unmatched = _site_images(
        crystal([[5.0, 5.0, 5.0]]),
        crystal([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        cell,
    )
    np.testing.assert_array_equal(unmatched[0], [0, 0, 0])


def test_squared_length_tie_is_shared_by_scalar_batch_and_fallback():
    from molcrys_kit.utils.lattice_mic import (
        _shifts_via_scalar,
        _squared_length_prefers,
        minimum_image_shifts,
    )

    # 5 Å image. A 1e-8 Å² gap is a real improvement. A few ulps of the
    # squared length are still a tie, so the integer shift decides.
    best2 = 25.0
    shorter = best2 - 1.0e-8
    assert _squared_length_prefers(shorter, (0, 0, 0), best2, (-1, 0, 0))
    assert _squared_length_prefers(best2, (-1, 0, 0), best2, (0, 0, 0))
    assert not _squared_length_prefers(best2, (0, 0, 0), best2, (-1, 0, 0))
    tied = best2 + 4.0 * np.finfo(float).eps * best2
    assert _squared_length_prefers(tied, (-1, 0, 0), best2, (0, 0, 0))
    assert not _squared_length_prefers(tied, (1, 0, 0), best2, (0, 0, 0))

    cubic = np.diag([10.0, 10.0, 10.0])
    samples = [
        (np.array([5.0, 0.0, 0.0]), cubic),
        (np.array([5.0, 5.0, 0.0]), cubic),
        (FRACTIONAL @ SKEW, SKEW),
        (np.array([1.25, -4.0, 3.5]), SKEW),
    ]
    mask = np.ones(3, dtype=bool)
    for delta, cell in samples:
        batch = minimum_image_shifts(delta, cell)
        fallback = _shifts_via_scalar(
            np.asarray(delta, dtype=float).reshape(1, 3), cell, mask
        )[0]
        vector = minimum_image_cartesian(delta, cell, mask)
        np.testing.assert_array_equal(batch, fallback)
        np.testing.assert_allclose(delta + batch @ cell, vector, atol=1e-8)


def test_partial_pbc_wrap_leaves_the_open_axis():
    import networkx as nx

    from molcrys_kit.analysis.disorder.solver import DisorderSolver

    cell = np.diag([10.0, 10.0, 20.0])
    info = _skew_info(
        np.array([[0.1, 0.2, 2.4], [0.1, 0.2, 2.6]]),
        pbc=(True, True, False),
    )
    solver = DisorderSolver(info, nx.Graph(), cell)
    solver._snap_atom_to_partner(0, 1)
    np.testing.assert_allclose(solver.info.frac_coords[0], [0.1, 0.2, 2.5])

    placed = _skew_info(
        np.array([[0.0, 0.0, 2.2], [0.0, 0.0, 2.0]]),
        pbc=(True, True, False),
    )
    placed.symbols = ["H", "C"]
    placed.labels = ["H1", "C1"]
    hydrogen = DisorderSolver(placed, nx.Graph(), cell)
    hydrogen._place_h_away_from_anchor_neighbors(0, 1, {0, 1})
    assert hydrogen.info.frac_coords[0, 2] > 1.5
    assert 0.0 <= hydrogen.info.frac_coords[0, 0] < 1.0
