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
