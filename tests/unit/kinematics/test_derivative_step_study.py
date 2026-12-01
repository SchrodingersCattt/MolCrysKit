"""Central-difference step study for coupled FK and Cartesian cell strain."""

import numpy as np
from ase import Atoms

from molcrys_kit.kinematics import (
    CellPolicy,
    KinematicModel,
    apply_tangent,
    current_lattice,
    tangent_size,
    tangent_slices,
)
from molcrys_kit.structures.crystal import MolecularCrystal


def test_coupled_fk_and_lattice_jvp_central_difference_step_study():
    lattice = np.array([[12.0, 0.0, 0.0], [2.0, 11.0, 0.0], [1.0, 1.5, 10.0]])
    points = np.array(
        [[2.0, 2.0, 2.0], [3.5, 2.0, 2.0], [4.1, 3.3, 2.0], [5.2, 3.8, 3.0]]
    )
    crystal = MolecularCrystal(lattice, [Atoms("C4", positions=points)])
    model = KinematicModel.from_structure(crystal, cell=CellPolicy(max_strain=0.2))
    assert model.layout.joints
    values = model.reference_state().as_array()
    values[model.layout.slice_for("cell")] = [0.02, -0.01, 0.01, 0.01, -0.006, 0.004]
    values[model.layout.slice_for(f"joint:{model.layout.joints[0].joint_id}")] = 0.3
    state = model.state_from_array(values)
    direction = np.random.default_rng(9821).normal(size=tangent_size(model))
    direction /= np.linalg.norm(direction)
    analytic_positions = model.jvp(state, direction)
    cell_tangent = tangent_slices(model)["cell"]
    analytic_lattice = model.cell_chart.jvp(
        state.values[model.layout.slice_for("cell")], direction[cell_tangent]
    )

    errors = []
    for step in (1e-2, 1e-3, 1e-4, 1e-5):
        plus = apply_tangent(model, state, step * direction)
        minus = apply_tangent(model, state, -step * direction)
        numeric_positions = (model.forward(plus) - model.forward(minus)) / (2 * step)
        numeric_lattice = (
            current_lattice(model, plus) - current_lattice(model, minus)
        ) / (2 * step)
        error = max(
            np.linalg.norm(numeric_positions - analytic_positions)
            / max(1.0, np.linalg.norm(analytic_positions)),
            np.linalg.norm(numeric_lattice - analytic_lattice)
            / max(1.0, np.linalg.norm(analytic_lattice)),
        )
        errors.append(error)
    # In the truncation-dominated regime, reducing h by ten gives the
    # characteristic O(h²) central-difference convergence. The last two
    # sizes independently meet the documented mixed error threshold.
    assert errors[1] < errors[0] / 30
    assert errors[2] < errors[1] / 30
    assert max(errors[2:]) < 1e-5
