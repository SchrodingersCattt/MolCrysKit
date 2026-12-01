"""The fixed optimizer metric retains cell motion and regularizes gauge DOFs."""

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.constants.config import KINEMATICS_REFERENCE_METRIC_FLOOR_A
from molcrys_kit.kinematics import (
    KinematicModel,
    apply_tangent,
    tangent_size,
    tangent_slices,
)
from molcrys_kit.kinematics.decomposition import CellPolicy
from molcrys_kit.kinematics.forward import current_lattice
from molcrys_kit.kinematics.optimize import (
    TrajectoryObjective,
    _metric_scale,
    _weighting,
    objective_breakdown,
    optimize_kinematic_states,
)
from molcrys_kit.structures.crystal import MolecularCrystal


def _cell_model(lattice=None, position=(0.0, 0.0, 0.0)):
    if lattice is None:
        lattice = np.diag([10.0, 10.0, 10.0])
    crystal = MolecularCrystal(
        lattice, [Atoms("Na", positions=[position])], pbc=(True, True, True)
    )
    return KinematicModel.from_structure(crystal, cell=CellPolicy(max_strain=0.2))


def _state(model, *, strain=None, rotation=None):
    step = np.zeros(tangent_size(model))
    blocks = tangent_slices(model)
    if strain is not None:
        step[blocks["cell"]] = strain
    if rotation is not None:
        root = model.layout.roots[0].body_id
        step[blocks[f"root:{root}"].start : blocks[f"root:{root}"].start + 3] = rotation
    return apply_tangent(model, model.reference_state(), step)


def test_single_atom_cell_motion_has_positive_metric_and_optimizer_diagnostics():
    model = _cell_model()
    reference = model.reference_state()
    middle = _state(model, strain=[0.05, 0, 0, 0, 0, 0])
    objective = TrajectoryObjective(w_smoothness=0, w_deformation=0, w_contact=0)
    scale = _metric_scale(model, reference, _weighting(model, objective))
    cell = tangent_slices(model)["cell"]
    assert scale[:3] == pytest.approx([KINEMATICS_REFERENCE_METRIC_FLOOR_A] * 3)
    assert scale[cell] == pytest.approx(
        [10, 10, 10, np.sqrt(50), np.sqrt(50), np.sqrt(50)]
    )
    assert np.linalg.norm(current_lattice(model, middle) - model.lattice) > 0.5
    terms = objective_breakdown(model, (reference, middle, reference), objective)
    assert terms["length"] == pytest.approx(1.0)
    assert terms["total"] > 0
    assert terms["metric_scale_floor_count"] == 3
    assert terms["metric_scale_min_dof_A"] == KINEMATICS_REFERENCE_METRIC_FLOOR_A
    result = optimize_kinematic_states(
        model, (reference, middle, reference), objective=objective
    )
    assert result.converged, result.message
    assert result.initial_value == pytest.approx(1.0)
    assert result.final_value < result.initial_value
    assert result.contact_report["reference_metric_floor_indices"] == (0, 1, 2)
    assert len(result.contact_report["reference_metric_floor_labels"]) == 3
    assert (
        result.contact_report["reference_metric_floor_A"]
        == KINEMATICS_REFERENCE_METRIC_FLOOR_A
    )


def test_all_zero_atom_weights_keep_every_metric_scale_strictly_positive():
    model = KinematicModel.from_structure(Atoms("Na", positions=[[0, 0, 0]]))
    reference = model.reference_state()
    moved = _state(model, rotation=[0.25, 0, 0])
    objective = TrajectoryObjective(
        reference_weighting=np.zeros(1), w_smoothness=0, w_deformation=0, w_contact=0
    )
    scale = _metric_scale(model, reference, _weighting(model, objective))
    assert np.all(scale == KINEMATICS_REFERENCE_METRIC_FLOOR_A)
    terms = objective_breakdown(model, (reference, moved, reference), objective)
    assert terms["length"] == pytest.approx(
        4 * (0.25 * KINEMATICS_REFERENCE_METRIC_FLOOR_A) ** 2
    )
    assert terms["length"] > 0
    assert terms["metric_scale_floor_count"] == tangent_size(model)


def test_cell_metric_columns_match_six_finite_differences_at_strained_q0():
    lattice = np.array([[8.0, 0, 0], [1.2, 7.2, 0], [0.8, 1.1, 9.0]])
    model = _cell_model(lattice)
    state = _state(model, strain=[0.02, -0.01, 0.015, 0.03, -0.02, 0.01])
    weighting = np.zeros(1)  # Isolate the explicit cell term from atom motion.
    actual = _metric_scale(model, state, weighting)[tangent_slices(model)["cell"]]
    reference = current_lattice(model, state)
    length = np.cbrt(np.linalg.det(reference))
    h = 1e-6
    for index in range(6):
        direction = np.zeros(tangent_size(model))
        direction[tangent_slices(model)["cell"].start + index] = 1
        derivative = (
            current_lattice(model, apply_tangent(model, state, direction, scale=h))
            - current_lattice(model, apply_tangent(model, state, direction, scale=-h))
        ) / (2 * h)
        expected = length * np.linalg.norm(np.linalg.solve(reference, derivative))
        assert actual[index] == pytest.approx(expected, rel=1e-7, abs=1e-8)


@pytest.mark.parametrize("position", [(0.0, 0.0, 0.0), (1.0, 2.0, 3.0)])
def test_cell_metric_and_pure_cell_objective_are_skew_basis_invariant(position):
    lattice = np.array([[8.0, 0, 0], [1.2, 7.2, 0], [0.8, 1.1, 9.0]])
    change = np.array([[1, 2, 0], [0, 1, 1], [0, 0, 1]])
    assert round(np.linalg.det(change)) == 1
    models = (_cell_model(lattice, position), _cell_model(change @ lattice, position))
    start = np.array([0.02, -0.01, 0.015, 0.03, -0.02, 0.01])
    step = np.array([0.01, 0, 0, 0.005, 0, 0])
    scales, values = [], []
    objective = TrajectoryObjective(w_smoothness=0, w_deformation=0, w_contact=0)
    for model in models:
        first, last = _state(model, strain=start), _state(model, strain=start + step)
        scales.append(
            _metric_scale(model, first, np.ones(1))[tangent_slices(model)["cell"]]
        )
        values.append(objective_breakdown(model, (first, last), objective)["length"])
    np.testing.assert_allclose(scales[0], scales[1], rtol=1e-12, atol=1e-12)
    assert values[0] == pytest.approx(values[1], rel=1e-12)


def test_cell_metric_objective_derivative_and_nonuniform_mesh_are_consistent():
    model = _cell_model()
    reference = model.reference_state()
    cell = tangent_slices(model)["cell"]
    objective = TrajectoryObjective(w_smoothness=0, w_deformation=0, w_contact=0)
    scales = _metric_scale(model, reference, np.ones(1))[cell]

    def value(middle):
        state = _state(model, strain=middle)
        return objective_breakdown(model, (reference, state, reference), objective)[
            "length"
        ]

    h = 1e-6
    for index, axis in enumerate(np.eye(6)):
        numeric = (value((0.02 + h) * axis) - value((0.02 - h) * axis)) / (2 * h)
        assert numeric == pytest.approx(8 * scales[index] ** 2 * 0.02, rel=1e-9)
    meshes = ([0.0, 0.5, 1.0], [0.0, 0.07, 0.2, 0.55, 0.9, 1.0])
    lengths = []
    for mesh in meshes:
        states = tuple(_state(model, strain=[0.04 * t, 0, 0, 0, 0, 0]) for t in mesh)
        lengths.append(
            objective_breakdown(model, states, objective, lambdas=mesh)["length"]
        )
    assert lengths[0] == pytest.approx(scales[0] ** 2 * 0.04**2, rel=1e-11)
    assert lengths[1] == pytest.approx(lengths[0], rel=1e-11)
