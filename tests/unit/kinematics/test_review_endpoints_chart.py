"""Adversarial-review follow-up: the cell strain chart is an exact inverse.

``CellChart.strain_from_lattice`` used to read a single off-diagonal entry of
the symmetric logarithm while ``STRAIN_GENERATORS`` stores the *engineering*
shear basis ``(e_a e_b^T + e_b e_a^T) / 2``, so a shear component came back
halved and ``lattice(strain_from_lattice(L)) != L``. These tests pin the exact
inverse on the symmetric-log branch, the engineering-shear convention itself,
and the consistency of ``jvp`` with the generators.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from molcrys_kit.kinematics import STRAIN_GENERATORS, CellChart

#: Row-lattice of an orthorhombic reference cell.
ORTHORHOMBIC = np.diag([12.0, 9.0, 7.0])
#: Row-lattice of a triclinic reference cell (skew rows, positive determinant).
TRICLINIC = np.array([[8.0, 0.0, 0.0], [2.5, 7.0, 0.0], [1.0, 0.5, 6.0]], dtype=float)

#: Stretch-only, shear-only and mixed chart coordinates. The shear components
#: are engineering shears (``s_ab`` is the sum of both symmetric off-diagonal
#: entries of the logarithm).
STRETCH = np.array([0.02, -0.01, 0.015, 0.0, 0.0, 0.0])
SHEAR = np.array([0.0, 0.0, 0.0, 0.02, -0.03, 0.01])
MIXED = np.array([0.01, 0.012, -0.008, 0.02, 0.015, -0.025])
DEFORMATIONS = {"stretch": STRETCH, "shear": SHEAR, "mixed": MIXED}


def chart(reference: np.ndarray = ORTHORHOMBIC, max_strain: float = 0.05) -> CellChart:
    return CellChart(reference_lattice=reference, max_strain=max_strain)


def relative_error(achieved: np.ndarray, expected: np.ndarray) -> float:
    scale = float(np.max(np.abs(expected)))
    scale = scale if scale > 0.0 else 1.0
    return float(np.max(np.abs(np.asarray(achieved) - np.asarray(expected))) / scale)


# ── the engineering-shear convention itself ──────────────────────────


def test_generators_are_stretch_then_engineering_shear():
    assert STRAIN_GENERATORS.shape == (6, 3, 3)
    for index in range(3):
        expected = np.zeros((3, 3))
        expected[index, index] = 1.0
        assert np.array_equal(STRAIN_GENERATORS[index], expected)
    for index, (row, column) in enumerate(((0, 1), (0, 2), (1, 2)), start=3):
        expected = np.zeros((3, 3))
        expected[row, column] = 0.5
        expected[column, row] = 0.5
        assert np.array_equal(STRAIN_GENERATORS[index], expected)


def test_strain_tensor_places_half_of_each_engineering_shear():
    cell = chart()
    tensor = cell.strain_tensor(MIXED)

    assert tensor[0, 0] == pytest.approx(MIXED[0])
    assert tensor[1, 1] == pytest.approx(MIXED[1])
    assert tensor[2, 2] == pytest.approx(MIXED[2])
    for index, (row, column) in enumerate(((0, 1), (0, 2), (1, 2)), start=3):
        assert tensor[row, column] == pytest.approx(MIXED[index] / 2.0)
        assert tensor[column, row] == pytest.approx(MIXED[index] / 2.0)
    assert np.allclose(tensor, tensor.T, atol=0.0)


# ── exact inverse on the symmetric-log branch ────────────────────────


@pytest.mark.parametrize("reference", [ORTHORHOMBIC, TRICLINIC])
@pytest.mark.parametrize("name", sorted(DEFORMATIONS))
def test_strain_from_lattice_inverts_lattice(name: str, reference: np.ndarray):
    cell = chart(reference)
    strain = DEFORMATIONS[name]

    target = cell.lattice(strain)
    recovered = cell.strain_from_lattice(target)

    assert relative_error(recovered, strain) <= 1e-12
    assert relative_error(cell.lattice(recovered), target) <= 1e-12


@pytest.mark.parametrize("reference", [ORTHORHOMBIC, TRICLINIC])
def test_shear_round_trip_is_not_halved(reference: np.ndarray):
    """The regression: a pure engineering shear must come back in full."""
    cell = chart(reference)

    recovered = cell.strain_from_lattice(cell.lattice(SHEAR))

    assert recovered[3] == pytest.approx(SHEAR[3], rel=1e-12)
    assert recovered[4] == pytest.approx(SHEAR[4], rel=1e-12)
    assert recovered[5] == pytest.approx(SHEAR[5], rel=1e-12)


def test_inverse_is_exact_near_the_declared_max_strain():
    cell = chart(max_strain=0.05)
    strain = np.array([0.02, 0.02, 0.02, 0.02, 0.01, 0.01])
    assert np.linalg.norm(strain) <= cell.max_strain

    target = cell.lattice(strain)
    recovered = cell.strain_from_lattice(target)

    assert relative_error(recovered, strain) <= 1e-12
    assert relative_error(cell.lattice(recovered), target) <= 1e-12


def test_reference_lattice_maps_to_zero_strain():
    cell = chart()
    recovered = cell.strain_from_lattice(np.asarray(cell.reference_lattice))
    assert np.allclose(recovered, 0.0, atol=1e-15)
    assert np.array_equal(cell.strain_tensor(recovered), np.zeros((3, 3)))


def test_rotation_gauge_is_still_refused():
    """Cartesian cell rotation remains outside the symmetric strain gauge."""
    cell = chart()
    rotation = Rotation.from_rotvec([0.0, 0.0, np.radians(10.0)]).as_matrix()

    with pytest.raises(ValueError, match="rotation"):
        cell.strain_from_lattice(np.asarray(cell.reference_lattice) @ rotation)


# ── jvp stays consistent with the generators ────────────────────────


@pytest.mark.parametrize(
    "direction",
    [
        np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        np.array([0.3, -0.2, 0.1, 0.8, 0.4, -0.2]),
    ],
)
@pytest.mark.parametrize("start", [np.zeros(6), MIXED])
def test_jvp_matches_central_differences_along_shear_directions(
    direction: np.ndarray, start: np.ndarray
):
    cell = chart(max_strain=0.2)
    step = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    step = step * 0.005

    analytic = cell.jvp(start, step)
    h = 1e-6
    numeric = (cell.lattice(start + h * step) - cell.lattice(start - h * step)) / (
        2.0 * h
    )

    assert float(np.linalg.norm(analytic - numeric) / np.linalg.norm(numeric)) <= 1e-5


def test_lattice_jvp_matches_the_strain_tensor_at_zero_strain():
    """At the reference the chart derivative is exactly the generator action."""
    cell = chart()
    step = MIXED

    analytic = cell.jvp(np.zeros(6), step)

    assert np.allclose(analytic, ORTHORHOMBIC @ cell.strain_tensor(step), atol=1e-15)
