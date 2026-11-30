"""Review fix P1-3: periodic constraint image vectors use the state lattice.

The fixture is a hand-built cubic cell with two one-atom components ``10 A``
apart along ``x``. Their separation is exactly half a cell vector, so every
expected value below is hand-computed from the state lattice ``L(q)`` - no
stored distance or cached image is reused.

The periodic distance contract verified here is
``d = ||x_j(q) - x_i(q) + m @ L(q)||``: the declared integer offset ``m`` stays
part of the constraint declaration, while its Cartesian image follows the
*state* lattice. A model without a cell slot reports its reference lattice, so
the fixed-cell case is asserted to be unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import (
    DecompositionPolicy,
    DistanceConstraint,
    KinematicModel,
    SymmetryCouplingConstraint,
    current_lattice,
)
from molcrys_kit.kinematics.decomposition import CellPolicy
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.structures.symmetry import FractionalAffineOperation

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


def xy_shear(value: float) -> list[float]:
    """``s_xy = value`` in the strain-chart component order."""
    return [0.0, 0.0, 0.0, value, 0.0, 0.0]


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


def test_distance_image_constraint_uses_the_state_lattice():
    """``m = (1, 0, 0)`` images the pair on the strained cell, not the reference."""
    model = pair_model(with_cell=True)
    reference = model.reference_state()
    strained = strained_state(model, xx_strain(-0.02))
    reference_lattice = np.asarray(model.lattice, dtype=float)
    strain_lattice = current_lattice(model, strained)
    assert np.allclose(
        strain_lattice, np.diag([CELL_A * np.exp(-0.02), CELL_A, CELL_A])
    )

    constraint = DistanceConstraint(
        atom_id_a=model.atom_ids[0],
        atom_id_b=model.atom_ids[1],
        tolerance=1e-6,
        target=0.0,
        image_shift=(1, 0, 0),
    )
    shift = np.array([1.0, 0.0, 0.0])
    at_reference = model.forward(reference)
    at_strain = model.forward(strained)
    delta_reference = at_reference[1] - at_reference[0]
    delta_strain = at_strain[1] - at_strain[0]
    assert np.allclose(delta_reference, [SEPARATION_A, 0.0, 0.0])
    assert np.linalg.norm(delta_strain) == pytest.approx(
        0.5 * CELL_A * np.exp(-0.02), abs=1e-9
    )
    # Reference state: the state lattice is the reference lattice exactly.
    assert constraint.residual(model, reference)[0] == pytest.approx(
        float(np.linalg.norm(delta_reference + shift @ reference_lattice)), abs=1e-12
    )
    # Strained state: d = ||x_j(q) - x_i(q) + m @ L(q)||, hand-computed.
    expected = float(np.linalg.norm(delta_strain + shift @ strain_lattice))
    assert expected == pytest.approx(1.5 * CELL_A * np.exp(-0.02), abs=1e-9)
    assert constraint.residual(model, strained)[0] == pytest.approx(expected, abs=1e-12)
    # The reference-lattice image would have answered differently.
    reference_convention = float(
        np.linalg.norm(delta_strain + shift @ reference_lattice)
    )
    assert abs(expected - reference_convention) > 0.1
    assert "state lattice" in constraint.describe()


def test_distance_image_constraint_keeps_the_reference_lattice_without_a_cell_slot():
    """A fixed-cell model is the degenerate case: one convention, same values."""
    model = pair_model(with_cell=False)
    reference = model.reference_state()
    moved = translated_root(model, 0.05)
    reference_lattice = np.asarray(model.lattice, dtype=float)
    for state in (reference, moved):
        assert np.array_equal(current_lattice(model, state), reference_lattice)

    constraint = DistanceConstraint(
        atom_id_a=model.atom_ids[0],
        atom_id_b=model.atom_ids[1],
        tolerance=1e-6,
        target=0.0,
        image_shift=(1, 0, 0),
    )
    for state in (reference, moved):
        delta = model.forward(state)[1] - model.forward(state)[0]
        expected = float(
            np.linalg.norm(delta + np.array([1.0, 0.0, 0.0]) @ reference_lattice)
        )
        assert constraint.residual(model, state)[0] == pytest.approx(
            expected, abs=1e-12
        )


def test_symmetry_coupling_declared_offsets_follow_the_state_lattice():
    """The mapped fractional shift and the declared image use ``L(q)``."""
    model = pair_model(with_cell=True)
    reference = model.reference_state()
    strained = strained_state(model, xx_strain(-0.02))
    lattice = current_lattice(model, strained)
    source = model.atom_ids[0]  # sits at the fractional origin
    image_shift = SymmetryCouplingConstraint(
        pairs=((source, source),),
        operation=FractionalAffineOperation(np.eye(3), np.zeros(3)),
        tolerance=1e-6,
        image_shifts=((1, 0, 0),),
    )
    translated = SymmetryCouplingConstraint(
        pairs=((source, source),),
        operation=FractionalAffineOperation(np.eye(3), np.array([0.25, 0.0, 0.0])),
        tolerance=1e-6,
    )
    assert np.allclose(image_shift.residual(model, reference), [-CELL_A, 0.0, 0.0])
    assert np.allclose(
        image_shift.residual(model, strained), [-lattice[0, 0], 0.0, 0.0]
    )
    assert np.allclose(
        translated.residual(model, reference), [-0.25 * CELL_A, 0.0, 0.0]
    )
    assert np.allclose(
        translated.residual(model, strained), [-0.25 * lattice[0, 0], 0.0, 0.0]
    )
    assert (
        np.abs(
            image_shift.residual(model, strained)
            - image_shift.residual(model, reference)
        ).max()
        > 1e-2
    )
    assert "state lattice" in image_shift.describe()


def two_atom_molecule_model() -> KinematicModel:
    """One two-atom component: its atoms do not scale with the cell."""
    crystal = MolecularCrystal(
        np.diag([CELL_A, CELL_A, CELL_A]),
        [Atoms("C2", positions=[[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])],
        pbc=(True, True, True),
    )
    return KinematicModel.from_structure(
        crystal,
        decomposition=FIXED_DECOMPOSITION,
        cell=CellPolicy(max_strain=0.05),
    )


def test_symmetry_fractional_map_uses_the_state_lattice():
    """A mirror maps fractional coordinates of the strained cell.

    The shear makes the fractional coordinate genuinely strain-dependent, so
    the reference-lattice conversion would report a different residual.
    """
    model = two_atom_molecule_model()
    mirror = np.diag([-1.0, 1.0, 1.0])
    constraint = SymmetryCouplingConstraint(
        pairs=((model.atom_ids[1], model.atom_ids[0]),),
        operation=FractionalAffineOperation(mirror, np.zeros(3)),
        tolerance=1e-6,
    )
    source = model.global_index(model.atom_ids[1])
    target = model.global_index(model.atom_ids[0])
    reference = model.reference_state()
    strained = strained_state(model, xy_shear(0.05))
    assert np.allclose(constraint.residual(model, reference)[:3], [1.0, -1.0, 0.0])

    lattice = current_lattice(model, strained)
    positions = model.forward(strained)
    fractional = positions[source] @ np.linalg.inv(lattice)
    expected = positions[target] - (fractional @ mirror.T) @ lattice
    assert np.allclose(constraint.residual(model, strained)[:3], expected, atol=1e-12)
    assert np.linalg.norm(constraint.residual(model, strained)[3:]) > 0.0

    reference_lattice = np.asarray(model.lattice, dtype=float)
    fractional_reference = positions[source] @ np.linalg.inv(reference_lattice)
    reference_convention = (
        positions[target] - (fractional_reference @ mirror.T) @ reference_lattice
    )
    assert (
        np.abs(constraint.residual(model, strained)[:3] - reference_convention).max()
        > 1e-2
    )
    assert "state lattice" in constraint.describe()
