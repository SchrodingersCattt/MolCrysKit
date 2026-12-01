"""Adversarial-review regressions: the partial-pbc fit residual (P1-5).

``_position_displacements`` used to zero every displacement component along a
non-periodic axis and then round the fractional coordinates of the periodic
ones. A 5 A slab displacement therefore reported a 0 A residual, and a skewed
triclinic cell reported the nearest *fractional* image instead of the true
minimum image. The corrected kernel delegates to
:func:`~molcrys_kit.utils.lattice_mic.minimum_image_cartesian`: the residual
admits a legal lattice translation on periodic axes only and preserves the full
error on non-periodic axes.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import KinematicModel
from molcrys_kit.kinematics.inverse import _position_displacements
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.utils.lattice_mic import minimum_image_cartesian


def zigzag(n_atoms: int = 4, length: float = 1.5, bend_deg: float = 35.0) -> np.ndarray:
    positions = np.zeros((n_atoms, 3), dtype=float)
    for index in range(1, n_atoms):
        angle = np.radians(bend_deg if index % 2 else -bend_deg)
        positions[index] = positions[index - 1] + length * np.array(
            [np.cos(angle), np.sin(angle), 0.0]
        )
    return positions


def model_with(lattice: np.ndarray, pbc: tuple[bool, bool, bool]) -> KinematicModel:
    crystal = MolecularCrystal(
        np.asarray(lattice, dtype=float),
        [Atoms("C4", positions=zigzag(4))],
        pbc=pbc,
    )
    return KinematicModel.from_structure(crystal)


#: A skewed triclinic cell with a non-periodic third axis.
SKEW_LATTICE = np.array(
    [[4.0, 0.0, 0.0], [3.0, 1.5, 0.0], [0.0, 0.0, 20.0]], dtype=float
)

#: Displacement whose nearest *fractional* image is not the true minimum image
#: (found by scanning the skewed cell in :data:`SKEW_LATTICE`).
SKEW_DELTA = np.array([-4.0, -3.74, 0.0], dtype=float)


def test_slab_z_displacement_is_reported_in_full():
    model = model_with(np.diag([12.0, 12.0, 12.0]), (True, True, False))
    reconstructed = np.array(model.positions, dtype=float)
    target = np.array(model.positions, dtype=float)
    reconstructed[0] = reconstructed[0] + np.array([0.0, 0.0, 5.0])

    displacements = _position_displacements(
        model, model.reference_state(), reconstructed, target
    )

    assert np.linalg.norm(displacements[0]) == pytest.approx(5.0, abs=1e-12)
    assert np.linalg.norm(displacements[1:], axis=1).max() == pytest.approx(0.0)


def test_slab_pbc_only_admits_lattice_translations_on_periodic_axes():
    model = model_with(np.diag([12.0, 12.0, 12.0]), (True, True, False))
    target = np.array(model.positions, dtype=float)
    # A whole cell along a periodic axis is the same structure; the same shift
    # along the non-periodic axis is a real 12 A error.
    periodic = np.array(target, dtype=float)
    periodic[:, 0] += 12.0
    aperiodic = np.array(target, dtype=float)
    aperiodic[:, 2] += 12.0

    assert np.linalg.norm(
        _position_displacements(model, model.reference_state(), periodic, target),
        axis=1,
    ).max() == pytest.approx(0.0, abs=1e-9)
    assert np.linalg.norm(
        _position_displacements(model, model.reference_state(), aperiodic, target),
        axis=1,
    ).max() == pytest.approx(12.0, abs=1e-9)


def test_skewed_partial_cell_reports_the_true_minimum_image():
    model = model_with(SKEW_LATTICE, (True, True, False))
    target = np.zeros((model.view.n_atoms, 3), dtype=float)
    reconstructed = np.tile(SKEW_DELTA, (model.view.n_atoms, 1))

    displacements = _position_displacements(
        model, model.reference_state(), reconstructed, target
    )

    expected = minimum_image_cartesian(SKEW_DELTA, SKEW_LATTICE, (True, True, False))
    assert np.allclose(displacements[0], expected, atol=1e-12)
    # The residual must be shorter than the naive fractional rounding would
    # give, otherwise the regression would be invisible.
    fractional = SKEW_DELTA @ np.linalg.inv(SKEW_LATTICE)
    naive = (fractional - np.round(fractional)) @ SKEW_LATTICE
    assert np.linalg.norm(expected) < np.linalg.norm(naive) - 1e-9
    assert np.linalg.norm(displacements[0]) == pytest.approx(
        float(np.linalg.norm(expected)), abs=1e-12
    )


@pytest.mark.parametrize(
    "pbc",
    [(True, True, True), (True, True, False), (True, False, False)],
)
def test_partial_and_full_periodicity_agree_with_the_authoritative_kernel(
    pbc: tuple[bool, bool, bool],
):
    model = model_with(SKEW_LATTICE, pbc)
    delta = np.array([1.3, -2.4, 0.7], dtype=float)
    reconstructed = np.tile(delta, (model.view.n_atoms, 1))
    target = np.zeros((model.view.n_atoms, 3), dtype=float)

    displacements = _position_displacements(
        model, model.reference_state(), reconstructed, target
    )

    expected = minimum_image_cartesian(delta, SKEW_LATTICE, pbc)
    assert np.allclose(displacements[0], expected, atol=1e-10)
    # The non-periodic component of the error is preserved exactly.
    for axis in range(3):
        if not pbc[axis]:
            assert displacements[0][axis] == pytest.approx(delta[axis], abs=1e-12)


def test_fully_periodic_case_is_unchanged():
    model = model_with(np.diag([12.0, 12.0, 12.0]), (True, True, True))
    delta = np.array([7.4, -6.1, 0.3], dtype=float)
    reconstructed = np.tile(delta, (model.view.n_atoms, 1))
    target = np.zeros((model.view.n_atoms, 3), dtype=float)

    displacements = _position_displacements(
        model, model.reference_state(), reconstructed, target
    )

    expected = minimum_image_cartesian(delta, np.diag([12.0, 12.0, 12.0]), True)
    assert np.allclose(displacements, expected, atol=1e-12)
    assert np.linalg.norm(expected) == pytest.approx(
        np.linalg.norm(delta - np.round(delta / 12.0) * 12.0), abs=1e-12
    )


def test_aperiodic_model_keeps_the_raw_cartesian_error():
    model = KinematicModel.from_structure(Atoms("C4", positions=zigzag(4)))
    target = np.array(model.positions, dtype=float)
    reconstructed = target + np.array([3.0, -4.0, 5.0])

    displacements = _position_displacements(
        model, model.reference_state(), reconstructed, target
    )

    assert np.allclose(displacements, [3.0, -4.0, 5.0], atol=1e-12)


def test_fit_residual_uses_the_partial_pbc_metric_end_to_end():
    """The reported fit residual follows the same partial-pbc kernel."""
    model = model_with(np.diag([12.0, 12.0, 12.0]), (True, True, False))
    assert model.view.pbc == (True, True, False)

    target = np.array(model.positions, dtype=float)
    target[:, 0] += 12.0  # a whole cell along a periodic axis
    from molcrys_kit.kinematics import fit_state

    result = fit_state(model, (tuple(model.atom_ids), target))

    assert result.status is not None
    assert result.diagnostics["residual_metric"] == "minimum_image"
    assert result.residuals.max_atom_A <= model.tolerances.fit_position_A
