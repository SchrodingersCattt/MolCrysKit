"""Variable-cell contact coverage: strain ball, shared skin, lattice derivative."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.constants.config import KINEMATICS_CELL_CONTACT_STRAIN_SKIN
from molcrys_kit.kinematics import (
    CellPolicy,
    KinematicModel,
    apply_tangent,
    current_lattice,
    evaluate_positions,
    tangent_size,
    tangent_slices,
)
from molcrys_kit.kinematics.cell_contact import image_distance_strain_jvp
from molcrys_kit.kinematics.coordinates import CellChart
from molcrys_kit.kinematics.optimize import (
    SolverBudget,
    SolverStatus,
    TrajectoryObjective,
    optimize_kinematic_states,
)
from molcrys_kit.kinematics import optimize as optimization
from molcrys_kit.structures.crystal import MolecularCrystal


def _nonperiodic_pair() -> KinematicModel:
    crystal = MolecularCrystal(
        np.diag([40.0, 40.0, 40.0]),
        [
            Atoms("C1", positions=[[0.0, 0.0, 0.0]]),
            Atoms("C1", positions=[[8.0, 0.0, 0.0]]),
        ],
        pbc=(False, False, False),
    )
    return KinematicModel.from_structure(crystal)


def _separated_cell_model() -> KinematicModel:
    """Two atoms far inside a large cell, with a variable-cell slot."""
    crystal = MolecularCrystal(
        np.diag([40.0, 40.0, 40.0]),
        [
            Atoms("C1", positions=[[0.0, 0.0, 0.0]]),
            Atoms("C1", positions=[[18.0, 0.0, 0.0]]),
        ],
    )
    return KinematicModel.from_structure(crystal, cell=CellPolicy(max_strain=0.2))


def _image_pair_model(*, length: float, gap: float) -> KinematicModel:
    """Two atoms whose closest image lies ``gap`` Angstrom across ``+a``."""
    crystal = MolecularCrystal(
        np.diag([length, length, length]),
        [
            Atoms("C1", positions=[[0.2, 1.0, 0.0]]),
            Atoms("C1", positions=[[0.2 - gap + length, 1.0, 0.0]]),
        ],
    )
    return KinematicModel.from_structure(crystal, cell=CellPolicy(max_strain=0.2))


def _strain_state(model: KinematicModel, stretch: float):
    step = np.zeros(tangent_size(model))
    step[tangent_slices(model)["cell"]] = np.array([stretch, 0.0, 0.0, 0.0, 0.0, 0.0])
    return apply_tangent(model, model.reference_state(), step)


def _offset_drift(anchor: np.ndarray, lattice: np.ndarray, offsets) -> float:
    delta = np.asarray(lattice, dtype=float) - np.asarray(anchor, dtype=float)
    return max(
        float(np.linalg.norm(np.asarray(offset, dtype=float) @ delta))
        for offset in offsets
    )


def test_fixed_cell_coverage_is_half_the_contact_skin():
    model = _nonperiodic_pair()
    state = model.reference_state()
    positions = evaluate_positions(model, state)
    objective = TrajectoryObjective(contact_skin_A=0.5, w_contact=1.0)
    frame = (0, state, positions)
    screen = optimization._build_screen(model, objective, (frame,))
    assert screen.variable_cell is False
    half = 0.5 * objective.contact_skin_A
    below = np.array(positions, dtype=float, copy=True)
    below[0, 0] += half - 1e-6
    covered, moved = optimization._screen_coverage(
        model, objective, screen, ((0, state, below),)
    )
    assert covered
    assert moved == pytest.approx(half - 1e-6)
    above = np.array(positions, dtype=float, copy=True)
    above[0, 0] += half + 1e-4
    covered, moved = optimization._screen_coverage(
        model, objective, screen, ((0, state, above),)
    )
    assert not covered
    assert moved > half


def test_variable_cell_contact_is_not_refused_for_a_vanishing_strain():
    model = _separated_cell_model()
    state = model.reference_state()
    states = (state, state, state)
    result = optimize_kinematic_states(
        model,
        states,
        objective=TrajectoryObjective(w_contact=1.0),
        budget=SolverBudget(max_iterations=3),
    )
    assert "statable coverage bound" not in result.message
    assert "variable-cell strain slot" not in result.message
    assert result.contact_report["lattice_source"] == "current_state_lattice"
    assert result.contact_report["cell_strain_skin"] == pytest.approx(
        KINEMATICS_CELL_CONTACT_STRAIN_SKIN
    )
    assert result.contact_report["clearance_certificate"] == "sampled_mesh_only"
    quiet = optimize_kinematic_states(
        model,
        states,
        objective=TrajectoryObjective(w_contact=0.0),
        budget=SolverBudget(max_iterations=3),
    )
    assert quiet.status is not SolverStatus.UNSUPPORTED


def test_strain_outside_the_frozen_ball_is_not_covered():
    model = _separated_cell_model()
    reference = model.reference_state()
    positions = evaluate_positions(model, reference)
    objective = TrajectoryObjective(w_contact=1.0)
    screen = optimization._build_screen(model, objective, ((0, reference, positions),))
    assert screen.variable_cell is True
    assert screen.anchor_strain is not None
    assert np.allclose(screen.anchor_strain, 0.0)
    on_the_ball = _strain_state(model, KINEMATICS_CELL_CONTACT_STRAIN_SKIN)
    assert optimization._screen_coverage(
        model, objective, screen, ((0, on_the_ball, positions),)
    )[0]
    outside = _strain_state(model, KINEMATICS_CELL_CONTACT_STRAIN_SKIN + 1e-4)
    assert not optimization._screen_coverage(
        model, objective, screen, ((0, outside, positions),)
    )[0]


def test_image_drift_shares_half_the_skin_with_atom_motion():
    skin = 0.2
    model = _image_pair_model(length=30.0, gap=3.0)
    reference = model.reference_state()
    positions = evaluate_positions(model, reference)
    objective = TrajectoryObjective(contact_skin_A=skin, w_contact=1.0)
    screen = optimization._build_screen(model, objective, ((0, reference, positions),))
    offsets = {pair.offset for pair in screen.pairs}
    assert any(offset != (0, 0, 0) for offset in offsets)
    half = 0.5 * skin

    far = _strain_state(model, 0.005)
    far_lattice = current_lattice(model, far)
    far_drift = _offset_drift(screen.lattice, far_lattice, offsets)
    assert model.cell_chart.strain_norm(far.values[model.layout.slice_for("cell")]) <= (
        KINEMATICS_CELL_CONTACT_STRAIN_SKIN
    )
    assert far_drift > half
    covered, moved = optimization._screen_coverage(
        model, objective, screen, ((0, far, positions),)
    )
    assert moved == pytest.approx(0.0)
    assert not covered

    near = _strain_state(model, 0.002)
    near_lattice = current_lattice(model, near)
    near_drift = _offset_drift(screen.lattice, near_lattice, offsets)
    assert near_drift <= half
    allowance = half - near_drift
    assert allowance > 1e-3
    assert optimization._screen_coverage(
        model, objective, screen, ((0, near, positions),)
    )[0]
    inside = np.array(positions, dtype=float, copy=True)
    inside[0, 0] += allowance - 1e-6
    assert optimization._screen_coverage(
        model, objective, screen, ((0, near, inside),)
    )[0]
    outside = np.array(positions, dtype=float, copy=True)
    outside[0, 0] += allowance + 1e-4
    assert not optimization._screen_coverage(
        model, objective, screen, ((0, near, outside),)
    )[0]


def test_endpoint_cell_breathing_uses_each_frames_own_anchor():
    """A 5% endpoint strain is outside one shared skin and inside frame anchors."""
    lattice = np.array(
        [[12.0, 0.0, 0.0], [1.4, 10.0, 0.0], [0.3, 0.5, 9.0]], dtype=float
    )
    gap = 1.2
    crystal = MolecularCrystal(
        lattice,
        [
            Atoms("C", positions=[[0.2, 1.0, 0.4]]),
            Atoms("C", positions=[[0.2 - gap + 12.0, 1.2, 0.4]]),
        ],
    )
    model = KinematicModel.from_structure(crystal, cell=CellPolicy(max_strain=0.2))
    start = model.reference_state()
    middle = _strain_state(model, 0.02)
    end = _strain_state(model, 0.05)
    assert 0.05 > KINEMATICS_CELL_CONTACT_STRAIN_SKIN
    states = (start, middle, end)
    objective = TrajectoryObjective(
        w_length=0.2,
        w_smoothness=0.0,
        w_deformation=0.0,
        w_contact=1.0,
        contact_min_separation_A=1.6,
        contact_cutoff_A=3.0,
        contact_skin_A=0.4,
    )
    frames = optimization._path_frames(model, states)
    screen = optimization._build_screen(model, objective, frames)
    assert len(screen.anchor_strains) == 3
    assert len(screen.anchor_lattices) == 3
    assert screen.anchor_strains[0][0] == pytest.approx(0.0)
    assert screen.anchor_strains[2][0] == pytest.approx(0.05)
    assert optimization._screen_coverage(model, objective, screen, frames)[0]
    assert any(any(pair.offset) for pair in screen.pairs)
    step = np.zeros(tangent_size(model))
    step[tangent_slices(model)["cell"].start] = (
        KINEMATICS_CELL_CONTACT_STRAIN_SKIN + 1e-3
    )
    jumped = (start, apply_tangent(model, middle, step), end)
    assert not optimization._screen_coverage(
        model, objective, screen, optimization._path_frames(model, jumped)
    )[0]
    result = optimize_kinematic_states(
        model,
        states,
        objective=objective,
        budget=SolverBudget(max_iterations=3),
    )
    assert "input path does not fit" not in result.message
    assert result.contact_report["lattice_source"] == "current_state_lattice"
    assert result.contact_report["clearance_certificate"] == "sampled_mesh_only"


def test_variable_cell_contact_optimization_clears_a_midframe_conflict():
    """Legal endpoints, a close middle image, then a converged independent check."""
    from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
    from molcrys_kit.operations.kinematic_path import (
        optimize_kinematic_path,
        path_from_states,
    )
    from molcrys_kit.utils.lattice_mic import minimum_image_cartesian

    lattice = np.array(
        [[12.0, 0.0, 0.0], [1.4, 10.0, 0.0], [0.3, 0.5, 9.0]], dtype=float
    )
    gap = 3.0
    crystal = MolecularCrystal(
        lattice,
        [
            Atoms("C", positions=[[0.2, 1.0, 0.4]]),
            Atoms("C", positions=[[0.2 - gap + 12.0, 1.2, 0.4]]),
        ],
    )
    model = KinematicModel.from_structure(crystal, cell=CellPolicy(max_strain=0.2))
    start = model.reference_state()
    end = _strain_state(model, 0.05)
    middle = _strain_state(model, 0.02)
    root = model.layout.roots[1].body_id
    step = np.zeros(tangent_size(model))
    step[tangent_slices(model)[f"root:{root}"].start + 3] = 1.7 / 12.0
    middle = apply_tangent(model, middle, step)

    def separation(state) -> float:
        positions = evaluate_positions(model, state)
        cell = current_lattice(model, state)
        return float(
            np.linalg.norm(
                minimum_image_cartesian(positions[0] - positions[1], cell, model.pbc)
            )
        )

    assert separation(start) > 2.4
    assert separation(end) > 2.4
    assert 1.05 < separation(middle) < 1.6
    assert 0.05 > KINEMATICS_CELL_CONTACT_STRAIN_SKIN
    objective = TrajectoryObjective(
        w_length=0.05,
        w_smoothness=0.0,
        w_deformation=0.0,
        w_contact=30.0,
        contact_min_separation_A=1.6,
        contact_cutoff_A=4.0,
        contact_skin_A=2.0,
    )
    path = path_from_states(model, (start, middle, end))
    result = optimize_kinematic_path(
        path,
        objective=objective,
        budget=SolverBudget(max_iterations=80, max_pair_list_rebuilds=8),
    )
    assert result.converged, result.message
    assert separation(result.path.states[1]) >= 1.6
    report = validate_kinematic_path(result.path)
    assert report.accepted, report.summary()
    assert report.certificate == "sampled"
    assert report.check("periodic_contact").passed
    assert report.check("severe_overlap").passed


def test_variable_cell_distances_use_the_current_lattice():
    model = _image_pair_model(length=10.0, gap=0.4)
    reference = model.reference_state()
    positions = evaluate_positions(model, reference)
    objective = TrajectoryObjective(w_contact=1.0)
    screen = optimization._build_screen(model, objective, ((0, reference, positions),))
    strained = _strain_state(model, 0.004)
    lattice = current_lattice(model, strained)

    def closest(cell: np.ndarray) -> float:
        return min(
            float(
                np.linalg.norm(
                    positions[pair.first]
                    - positions[pair.second]
                    + np.asarray(pair.offset, dtype=float) @ cell
                )
            )
            for pair in screen.pairs
        )

    on_anchor = closest(np.asarray(screen.lattice, dtype=float))
    on_current = closest(lattice)
    assert abs(on_current - on_anchor) > 1e-3
    _energy, diagnostics = optimization._contact_sum(
        model, objective, ((0, strained, positions),), screen
    )
    assert diagnostics["minimum_distance_A"] == pytest.approx(on_current, rel=1e-9)


def test_image_distance_strain_jvp_matches_a_central_difference():
    lattice = np.array(
        [
            [4.0, 0.3, 0.1],
            [-1.2, 3.5, 0.4],
            [0.2, -0.5, 6.0],
        ]
    )
    chart = CellChart(lattice, max_strain=0.2)
    strain = np.array([0.01, -0.02, 0.015, 0.03, -0.01, 0.02])
    positions = np.array([[0.2, -0.4, 0.1], [1.5, 0.3, -0.2]], dtype=float)
    offset = (1, -1, 1)
    distance, gradient = image_distance_strain_jvp(
        chart, strain, positions, offset, 0, 1
    )
    expected = float(
        np.linalg.norm(
            positions[0]
            - positions[1]
            + np.asarray(offset, dtype=float) @ chart.lattice(strain)
        )
    )
    assert distance == pytest.approx(expected, rel=1e-12)
    assert distance > 0.1
    step = 1e-6
    numeric = np.zeros(6)
    for index in range(6):
        direction = np.zeros(6)
        direction[index] = step
        ahead, _gradient = image_distance_strain_jvp(
            chart, strain + direction, positions, offset, 0, 1
        )
        behind, _gradient = image_distance_strain_jvp(
            chart, strain - direction, positions, offset, 0, 1
        )
        numeric[index] = (ahead - behind) / (2.0 * step)
    assert gradient == pytest.approx(numeric, rel=1e-5, abs=1e-6)
