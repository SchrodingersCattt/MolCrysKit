"""Adversarial-review regressions: the variable-cell endpoint contract (P1-1).

``fit_state`` used to fit positions while the lattice silently stayed at strain
zero, so a variable-cell model could report a successful reconstruction while
``L(q) != L_target``. These tests pin the corrected contract: the cell slot is
fitted in closed form before the positional stages, the dimensionless cell
residual is reported next to the positional one and gates ``REPRESENTABLE``, a
lattice the strain chart refuses is a typed ``UNSUPPORTED_TARGET`` refusal, a
pbc mismatch on a periodic axis is refused, and a fixed-cell model never claims
a cell it does not have.

The fixtures are hand-built: one molecule in a slab cell (``pbc`` on x only) and
one molecule in a cubic cell with a variable cell slot.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import (
    FitStatus,
    KinematicModel,
    current_lattice,
    evaluate_positions,
    fit_state,
)
from molcrys_kit.kinematics.decomposition import (
    CellPolicy,
    DecompositionPolicy,
)
from molcrys_kit.kinematics.inverse import CELL_STRAIN_REL_TOL
from molcrys_kit.structures.crystal import MolecularCrystal


def zigzag(n_atoms: int = 4, length: float = 1.5, bend_deg: float = 35.0) -> np.ndarray:
    positions = np.zeros((n_atoms, 3), dtype=float)
    for index in range(1, n_atoms):
        angle = np.radians(bend_deg if index % 2 else -bend_deg)
        positions[index] = positions[index - 1] + length * np.array(
            [np.cos(angle), np.sin(angle), 0.0]
        )
    return positions


def slab_model(*, cell: CellPolicy | None = None) -> KinematicModel:
    crystal = MolecularCrystal(
        np.diag([12.0, 12.0, 12.0]),
        [Atoms("C4", positions=zigzag(4))],
        pbc=(True, False, False),
    )
    return KinematicModel.from_structure(crystal, cell=cell or CellPolicy())


def fixed_cell_model() -> KinematicModel:
    """Slab model *without* a cell slot: the lattice is fixed."""
    crystal = MolecularCrystal(
        np.diag([12.0, 12.0, 12.0]),
        [Atoms("C4", positions=zigzag(4))],
        pbc=(True, False, False),
    )
    return KinematicModel.from_structure(
        crystal, decomposition=DecompositionPolicy(rotatable_policy="none")
    )


def rigid_molecule_model() -> KinematicModel:
    return KinematicModel.from_structure(
        Atoms("C4", positions=zigzag(4)),
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )


def strained_target(
    model: KinematicModel, strain: np.ndarray, *, shift: float = 0.05
) -> tuple[np.ndarray, MolecularCrystal]:
    """A structure whose lattice carries *strain* and whose positions follow it."""
    values = model.reference_state().as_array()
    values[model.layout.slice_for("cell")] = strain
    root = model.bodies[0].body_id
    values[model.layout.slice_for(f"root:{root}")][4] += shift
    state = model.state_from_array(values)
    positions = evaluate_positions(model, state)
    lattice = current_lattice(model, state)
    crystal = MolecularCrystal(
        lattice, [Atoms("C4", positions=positions)], pbc=model.pbc
    )
    return positions, crystal


# ── the endpoint contract now covers the cell ────────────────────────


def test_variable_cell_endpoint_fits_the_target_lattice():
    model = slab_model()
    strain = np.array([0.02, -0.01, 0.0, 0.0, 0.0, 0.0])
    positions, target = strained_target(model, strain)

    result = fit_state(model, target)

    assert result.status is FitStatus.REPRESENTABLE
    assert result.accepted is True
    assert result.residuals.max_atom_A <= model.tolerances.fit_position_A
    assert result.residuals.cell_strain_residual <= CELL_STRAIN_REL_TOL
    achieved = current_lattice(model, result.state)
    assert np.allclose(achieved, target.lattice, atol=1e-12)
    assert np.abs(result.positions() - positions).max() <= 1e-10
    # The cell was really fitted, not left at strain zero.
    block = model.layout.slice_for("cell")
    assert np.allclose(result.state.values[block], strain, atol=1e-12)
    assert result.diagnostics["cell"]["fitted"] is True
    assert result.diagnostics["cell_strain_residual"] == pytest.approx(
        result.residuals.cell_strain_residual
    )
    assert result.diagnostics["cell_strain_residual_tolerance"] == pytest.approx(
        CELL_STRAIN_REL_TOL
    )


def test_cell_residual_is_reported_next_to_the_positional_residual():
    model = slab_model()
    _, target = strained_target(model, np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.0]))
    result = fit_state(model, target)

    residuals = result.residuals
    assert np.isfinite(residuals.cell_strain_residual)
    assert "closed form" in result.diagnostics["cell"]["note"]
    assert residuals.cell_strain_residual == pytest.approx(
        result.diagnostics["cell"]["strain_residual"], abs=1e-15
    )
    # The reported value is exactly the relative Frobenius mismatch of the
    # achieved lattice, recomputed independently here.
    achieved = current_lattice(model, result.state)
    expected = float(
        np.linalg.norm(achieved - np.asarray(target.lattice, dtype=float))
        / np.linalg.norm(model.view.lattice)
    )
    assert residuals.cell_strain_residual == pytest.approx(expected, abs=1e-15)


def test_sheared_target_cell_is_fitted_and_accepted():
    """A mixed stretch/shear target inside the chart is representable.

    Before ``CellChart.strain_from_lattice`` returned the engineering-shear
    coordinates halved, so this fit reported a relative lattice mismatch of
    ~1e-2; the chart inverse is exact now and the endpoint contract accepts the
    cell with a cell residual at the numerical level.
    """
    model = slab_model()
    strain = np.array([0.012, -0.006, 0.0, 0.017, -0.009, 0.004])
    _, target = strained_target(model, strain)

    result = fit_state(model, target)

    assert result.status is FitStatus.REPRESENTABLE
    assert result.accepted is True
    assert result.residuals.max_atom_A <= model.tolerances.fit_position_A
    assert result.residuals.cell_strain_residual <= CELL_STRAIN_REL_TOL
    achieved = current_lattice(model, result.state)
    assert np.allclose(achieved, np.asarray(target.lattice, dtype=float), atol=1e-12)
    assert np.allclose(
        result.state.values[model.layout.slice_for("cell")], strain, atol=1e-12
    )
    # The reported value is exactly the relative Frobenius mismatch of the
    # achieved lattice, recomputed independently here.
    computed = float(
        np.linalg.norm(achieved - np.asarray(target.lattice, dtype=float))
        / np.linalg.norm(model.view.lattice)
    )
    assert result.residuals.cell_strain_residual == pytest.approx(computed, rel=1e-9)


# ── typed refusals instead of silently ignoring the lattice ──────────


def test_rotated_target_cell_is_refused_by_the_gauge_and_reports_the_fit():
    from scipy.spatial.transform import Rotation

    model = slab_model()
    rotation = Rotation.from_rotvec([0.0, 0.0, np.radians(20.0)]).as_matrix()
    rotated_lattice = rotation @ np.asarray(model.view.lattice, dtype=float)
    rotated_positions = np.asarray(model.positions, dtype=float) @ rotation.T
    target = MolecularCrystal(
        rotated_lattice, [Atoms("C4", positions=rotated_positions)], pbc=model.pbc
    )

    result = fit_state(model, target)

    assert result.status is FitStatus.UNSUPPORTED_TARGET
    assert result.accepted is False
    assert "rotation" in result.reason
    assert "positional residual" in result.reason
    # The positional stage really did fit the rotated molecule; the refusal is
    # about the lattice gauge and says so with the achieved residual.
    assert result.residuals.max_atom_A <= model.tolerances.fit_position_A
    assert result.residuals.cell_strain_residual > CELL_STRAIN_REL_TOL
    assert result.diagnostics["cell"]["fitted"] is False
    assert result.diagnostics["cell_refusal"]


def test_target_cell_beyond_the_declared_strain_bound_is_refused():
    model = slab_model(cell=CellPolicy(max_strain=0.001))
    _, target = strained_target(model, np.array([0.02, 0.0, 0.0, 0.0, 0.0, 0.0]))

    result = fit_state(model, target)

    assert result.status is FitStatus.UNSUPPORTED_TARGET
    assert "max_strain" in result.reason
    assert "positional residual" in result.reason
    assert result.residuals.max_atom_A <= model.tolerances.fit_position_A
    assert result.residuals.cell_strain_residual > CELL_STRAIN_REL_TOL


def test_pbc_mismatch_on_a_periodic_axis_is_an_unsupported_target():
    model = slab_model()
    flat = MolecularCrystal(
        np.diag([12.0, 12.0, 12.0]),
        [Atoms("C4", positions=np.array(model.positions, dtype=float))],
        pbc=(False, False, False),
    )

    result = fit_state(model, flat)

    assert result.status is FitStatus.UNSUPPORTED_TARGET
    assert "non-periodic" in result.reason
    assert result.diagnostics["pbc_conflict_axes"] == (0,)


def test_non_periodic_model_accepts_a_periodic_target_pointwise():
    """The reverse case is supported: periodicity is a label, not a requirement."""
    model = rigid_molecule_model()
    target = MolecularCrystal(
        np.diag([30.0, 30.0, 30.0]),
        [Atoms("C4", positions=np.array(model.positions, dtype=float))],
        pbc=(True, True, True),
    )

    result = fit_state(model, target)

    assert result.status is FitStatus.REPRESENTABLE
    assert result.residuals.cell_strain_residual == 0.0
    assert "no lattice" in result.diagnostics["cell"]["note"]


# ── the fixed-cell contract stays positional ─────────────────────────


def test_fixed_cell_model_notes_the_lattice_mismatch_and_never_claims_it():
    model = fixed_cell_model()
    assert model.layout.cell is None
    target = MolecularCrystal(
        np.diag([20.0, 20.0, 12.0]),
        [Atoms("C4", positions=np.array(model.positions, dtype=float))],
        pbc=model.pbc,
    )

    result = fit_state(model, target)

    assert result.status is FitStatus.REPRESENTABLE
    assert result.residuals.cell_strain_residual == 0.0
    stage = result.diagnostics["cell"]
    assert stage["target_cell_supplied"] is True
    assert stage["model_cell_slot"] is False
    assert stage["reference_mismatch_rel"] > CELL_STRAIN_REL_TOL
    assert "fixed" in stage["note"] and "positional only" in stage["note"]


def test_fixed_cell_model_keeps_its_lattice_after_the_fit():
    model = fixed_cell_model()
    reference = np.asarray(model.view.lattice, dtype=float)
    target = MolecularCrystal(
        np.diag([20.0, 20.0, 12.0]),
        [Atoms("C4", positions=np.array(model.positions, dtype=float))],
        pbc=model.pbc,
    )

    result = fit_state(model, target)

    assert np.array_equal(current_lattice(model, result.state), reference)
    assert np.abs(result.positions() - model.positions).max() <= 1e-10


def test_explicit_pair_target_records_that_it_carries_no_cell():
    model = slab_model()
    pair = (tuple(model.atom_ids), np.array(model.positions, dtype=float))

    result = fit_state(model, pair)

    assert result.status is FitStatus.REPRESENTABLE
    assert result.residuals.cell_strain_residual == 0.0
    assert result.diagnostics["cell"]["target_cell_supplied"] is False
    assert "no cell information" in result.diagnostics["cell"]["note"]


def test_cell_stage_keeps_fractional_roots_consistent_with_the_strained_cell():
    """A strain plus a root translation is recovered, not traded against itself."""
    model = slab_model()
    strain = np.array([0.0, 0.015, 0.0, 0.0, 0.0, 0.0])
    positions, target = strained_target(model, strain, shift=0.11)

    result = fit_state(model, target)

    assert result.status is FitStatus.REPRESENTABLE
    assert result.residuals.cell_strain_residual <= CELL_STRAIN_REL_TOL
    assert result.residuals.max_atom_A <= model.tolerances.fit_position_A
    assert np.abs(result.positions() - positions).max() <= 1e-10


def test_refinement_keeps_the_fitted_lattice():
    """The positional refinement must not trade the fitted cell for positions."""
    model = slab_model()
    strain = np.array([0.02, -0.01, 0.0, 0.0, 0.0, 0.0])
    _, target = strained_target(model, strain)

    refined = fit_state(model, target, refine=True)
    plain = fit_state(model, target, refine=False)

    assert refined.diagnostics["refined"] in (True, False)
    for result in (refined, plain):
        assert result.residuals.cell_strain_residual <= CELL_STRAIN_REL_TOL
        assert np.allclose(
            current_lattice(model, result.state), target.lattice, atol=1e-12
        )
    assert np.allclose(
        refined.state.values[model.layout.slice_for("cell")], strain, atol=1e-9
    )
