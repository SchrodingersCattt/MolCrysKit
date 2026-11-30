"""Review fix P1-3: the periodic contact screen uses each sample's state lattice.

The fixture is a hand-built cubic cell with two one-atom components ``10 A``
apart along ``x``. Their separation is exactly half a cell vector, so the
minimum-image distance is ``0.5 * L_x(q)`` and every expected value below is
hand-computed from the state lattice ``L(q)`` - no stored distance is reused.

The screen is checked against the declared separation threshold: a shrunken
strained cell below the threshold is a failure, and strained samples above it
pass, in both cases where the reference lattice would have reported ``10 A``.
A model without a cell slot reports its reference lattice, so the fixed-cell
case is asserted to be unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.path_diagnostics import (
    CHECK_KIND_HARD,
    validate_kinematic_path,
)
from molcrys_kit.kinematics import DecompositionPolicy, KinematicModel
from molcrys_kit.kinematics.decomposition import CellPolicy
from molcrys_kit.operations.kinematic_path import KinematicPath
from molcrys_kit.structures.crystal import MolecularCrystal

CELL_A = 20.0
SEPARATION_A = 10.0
FIXED_DECOMPOSITION = DecompositionPolicy(rotatable_policy="none")


def pair_crystal() -> MolecularCrystal:
    """Two one-atom components ``10 A`` apart along ``x`` in a 20 A cube."""
    return MolecularCrystal(
        np.diag([CELL_A, CELL_A, CELL_A]),
        [
            Atoms("C", positions=[[0.0, 0.0, 0.0]]),
            Atoms("C", positions=[[SEPARATION_A, 0.0, 0.0]]),
        ],
        pbc=(True, True, True),
    )


def pair_model(*, with_cell: bool, max_strain: float = 0.05) -> KinematicModel:
    """Pair model with an optional bounded cell-strain slot."""
    return KinematicModel.from_structure(
        pair_crystal(),
        decomposition=FIXED_DECOMPOSITION,
        cell=CellPolicy(max_strain=max_strain) if with_cell else None,
    )


def xx_strain(value: float) -> list[float]:
    """``s_xx = value`` in the strain-chart component order."""
    return [value, 0.0, 0.0, 0.0, 0.0, 0.0]


def strained_state(model: KinematicModel, strain):
    """Reference state with the six declared strain components (cell slot)."""
    values = model.reference_state().as_array()
    values[model.layout.slice_for("cell")] = np.asarray(strain, dtype=float).reshape(6)
    return model.state_from_array(values)


def translated_root(model: KinematicModel, fraction: float):
    """Reference state with the ``x`` fractional root of body001 shifted."""
    values = model.reference_state().as_array()
    block = model.layout.slice_for("root:body001")
    values[block.start + 4] += fraction
    return model.state_from_array(values)


def path_of(model: KinematicModel, *states) -> KinematicPath:
    """Two-sample path holding the supplied states."""
    return KinematicPath(
        model=model, states=states, lambdas=np.linspace(0.0, 1.0, len(states))
    )


def test_periodic_contact_fails_on_a_strained_cell_the_reference_screen_would_pass():
    """The reference screen passes at 10 A; the shrunken cell is below threshold."""
    model = pair_model(with_cell=True)
    reference = model.reference_state()
    strained = strained_state(model, xx_strain(-0.02))
    threshold = 9.9
    expected = 0.5 * CELL_A * np.exp(-0.02)
    assert 0.5 * CELL_A >= threshold > expected

    report = validate_kinematic_path(
        path_of(model, reference, strained),
        checks=["periodic_contact"],
        contact_screen={"min_separation_A": threshold},
    )
    check = report.check("periodic_contact")
    assert check.kind == CHECK_KIND_HARD
    assert not check.passed
    assert check.sample_index == 1
    assert check.worst_value == pytest.approx(expected, abs=1e-9)
    assert "state lattice" in check.detail
    assert "sampled frames only" in check.detail
    assert not report.accepted


def test_periodic_contact_passes_on_strained_samples_the_reference_lattice_would_reject():
    """Both samples are strained: the reference lattice would report 10 A."""
    model = pair_model(with_cell=True)
    first = strained_state(model, xx_strain(0.02))
    second = strained_state(model, xx_strain(0.04))
    threshold = 10.1
    assert 0.5 * CELL_A < threshold
    report = validate_kinematic_path(
        path_of(model, first, second),
        checks=["periodic_contact"],
        contact_screen={"min_separation_A": threshold},
    )
    check = report.check("periodic_contact")
    assert check.passed
    assert not report.accepted and report.status == "incomplete"
    assert check.worst_value == pytest.approx(0.5 * CELL_A * np.exp(0.02), abs=1e-9)
    assert check.worst_value >= threshold
    assert check.sample_index == 0
    assert "state lattice" in check.detail


def test_periodic_contact_is_unchanged_for_a_fixed_cell_model():
    """Without a cell slot the screen still reports the reference-shell distances."""
    model = pair_model(with_cell=False)
    reference = model.reference_state()
    moved = translated_root(model, -0.02)
    report = validate_kinematic_path(
        path_of(model, reference, moved), checks=["periodic_contact"]
    )
    check = report.check("periodic_contact")
    assert check.passed
    assert check.worst_value == pytest.approx(0.48 * CELL_A, abs=1e-9)
    assert check.sample_index == 1
    assert "state lattice" in check.detail
