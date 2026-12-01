"""Regression cases for review round three's acknowledged contracts."""

import itertools
from io import StringIO

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.kinematics import (
    CellPolicy,
    DecompositionPolicy,
    FitStatus,
    KinematicModel,
    SymmetryCouplingConstraint,
    constraint_jacobian,
    constraint_residuals,
    fit_state,
)
from molcrys_kit.kinematics.errors import ConstraintError, KinematicError
from molcrys_kit.kinematics.optimize import (
    TrajectoryObjective,
    _authoritative_screen,
    contact_energy,
    optimize_kinematic_states,
)
from molcrys_kit.operations.kinematic_bridge import (
    crystal_frames_from_path,
    path_to_ase_images,
)
from molcrys_kit.operations.kinematic_path import (
    interpolate_kinematic,
    optimize_kinematic_path,
    resample_kinematic_path,
)
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.structures.symmetry import FractionalAffineOperation


def two_atoms(gap):
    crystal = MolecularCrystal(
        np.diag([20.0, 20.0, 20.0]),
        [Atoms("C", positions=[[0, 0, 0]]), Atoms("C", positions=[[gap, 0, 0]])],
    )
    return KinematicModel.from_structure(crystal)


def gap_state(model, gap):
    values = model.reference_state().as_array()
    root = model.layout.slice_for(f"root:{model.layout.roots[1].body_id}")
    values[root.start + 4] = gap / 20.0
    return model.state_from_array(values)


def test_contact_penalty_is_monotone_repulsive_and_c1_at_the_threshold():
    model = two_atoms(2.0)
    threshold = 1.6
    gaps = np.array([0.8, 1.0, 1.3, 1.5, 1.6, 2.0, 3.5, 4.0])
    energies = np.array(
        [contact_energy(model, gap_state(model, gap))[0] for gap in gaps]
    )
    assert np.allclose(energies, np.maximum(0.0, threshold - gaps) ** 2, atol=1e-12)
    assert np.all(np.diff(energies) <= 0.0)
    h = 1e-6
    left = contact_energy(model, gap_state(model, threshold - h))[0] / h
    right = contact_energy(model, gap_state(model, threshold + h))[0] / h
    assert left == pytest.approx(right, abs=2e-6)


def test_independent_contact_screen_uses_collision_threshold_not_search_cutoff():
    model = two_atoms(2.0)
    objective = TrajectoryObjective(contact_cutoff_A=4.0, contact_min_separation_A=1.6)
    safe = gap_state(model, 2.0)
    collision = gap_state(model, 1.5)
    safe_report = _authoritative_screen(
        model, objective, [(0, safe, model.forward(safe))]
    )
    collision_report = _authoritative_screen(
        model, objective, [(0, collision, model.forward(collision))]
    )
    assert safe_report["screened_pair_count"] > 0
    assert safe_report["violation_count"] == 0
    assert collision_report["violation_count"] == 1
    assert collision_report["collision_threshold_A"] == 1.6
    result = optimize_kinematic_states(model, (safe, safe, safe), objective=objective)
    assert result.contact_report["independent_violations"] == 0
    with pytest.raises(KinematicError, match="cover"):
        TrajectoryObjective(contact_cutoff_A=1.0, contact_min_separation_A=1.6)


@pytest.mark.parametrize(
    "name",
    ["contact_cutoff_A", "contact_min_separation_A", "contact_skin_A", "w_contact"],
)
def test_contact_parameters_reject_nonfinite_values(name):
    with pytest.raises(KinematicError, match="finite"):
        TrajectoryObjective(**{name: float("nan")})


def symmetry_fixture():
    crystal = MolecularCrystal(
        np.diag([10.0, 10.0, 10.0]), [Atoms("C", positions=[[0, 0, 0]])]
    )
    model = KinematicModel.from_structure(crystal, cell=CellPolicy(max_strain=0.1))
    swap = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    operation = FractionalAffineOperation(swap, np.zeros(3))
    constraint = SymmetryCouplingConstraint(
        pairs=((model.atom_ids[0], model.atom_ids[0]),),
        operation=operation,
        tolerance=1e-6,
    )
    values = model.reference_state().as_array()
    values[model.layout.slice_for("cell")][0] = 0.02
    return model, constraint, model.state_from_array(values)


def test_symmetry_metric_is_checked_on_each_state_even_when_atom_mapping_matches():
    model, constraint, strained = symmetry_fixture()
    reference = model.reference_state()
    assert not constraint_residuals(model, reference, (constraint,))[0].violated()
    report = constraint_residuals(model, strained, (constraint,))[0]
    assert np.allclose(report.residuals[:3], 0.0)
    assert report.violated()
    assert "A^2" in report.units
    assert any(label.startswith("lattice_metric") for label in report.labels)
    path = interpolate_kinematic(
        model, reference, strained, n_images=2, constraints=(constraint,)
    )
    assert not validate_kinematic_path(path).check("constraint_satisfaction").passed
    # Off-symmetry finite-difference states remain evaluable for IK and optimization.
    jacobian = constraint_jacobian(model, reference, constraint)
    assert np.isfinite(jacobian).all()
    assert np.linalg.norm(jacobian[3:]) > 0.0


def test_opaque_symmetry_is_only_available_as_explicit_geometric_coupling():
    model, _, _ = symmetry_fixture()
    source = model.atom_ids[0]
    operation = lambda fractional: fractional  # noqa: E731
    claimed = SymmetryCouplingConstraint(
        pairs=((source, source),), operation=operation, tolerance=1e-6
    )
    with pytest.raises(ConstraintError, match="verifiable"):
        constraint_residuals(model, model.reference_state(), (claimed,))
    geometric = SymmetryCouplingConstraint(
        pairs=((source, source),),
        operation=operation,
        tolerance=1e-6,
        crystallographic=False,
    )
    assert np.allclose(geometric.residual(model, model.reference_state()), 0.0)
    assert "general geometric coupling" in geometric.describe()
    assert geometric.name == "geometric_coupling"


def test_crystallographic_metric_uses_column_rotation_on_a_skewed_cell():
    lattice = np.array([[4.0, 0, 0], [-2.0, 2.0 * np.sqrt(3), 0], [0, 0, 10]])
    crystal = MolecularCrystal(lattice, [Atoms("C", positions=[[0, 0, 0]])])
    model = KinematicModel.from_structure(crystal, cell=CellPolicy(max_strain=0.1))
    rotation = np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]])
    constraint = SymmetryCouplingConstraint(
        pairs=(), operation=(rotation, np.zeros(3)), tolerance=1e-6
    )
    reference = model.reference_state()
    assert not constraint_residuals(model, reference, (constraint,))[0].violated()
    values = reference.as_array()
    values[model.layout.slice_for("cell")][0] = 0.02
    assert constraint_residuals(model, model.state_from_array(values), (constraint,))[
        0
    ].violated()


def test_metric_constraint_is_optimizable_with_variable_cell():
    model, original, strained = symmetry_fixture()
    constraint = SymmetryCouplingConstraint(
        pairs=(), operation=original.operation, tolerance=1e-6
    )
    reference = model.reference_state()
    result = optimize_kinematic_states(
        model,
        (reference, strained, reference),
        objective=TrajectoryObjective(w_contact=0.0),
        constraints=(constraint,),
    )
    assert result.converged, result.message
    assert all(not report.violated() for report in result.constraint_reports)


def test_triclinic_root_lift_uses_cartesian_minimum_image_on_periodic_axes():
    lattice = np.array([[10.0, 0.0, 0.0], [8.0, 3.0, 0.0], [0.0, 0.0, 15.0]])
    crystal = MolecularCrystal(
        lattice, [Atoms("C", positions=[[0, 0, 0]])], pbc=(True, True, False)
    )
    model = KinematicModel.from_structure(crystal)
    target_fractional = np.array([0.49, 0.49, 0.65])
    result = fit_state(
        model, (model.atom_ids, np.array([target_fractional @ lattice])), refine=False
    )
    assert result.status is FitStatus.POSITIONALLY_REPRESENTABLE
    block = model.layout.slice_for(f"root:{model.layout.roots[0].body_id}")
    lifted = result.state.values[block.start + 4 : block.start + 7]
    distances = [
        np.linalg.norm((target_fractional + [i, j, 0]) @ lattice)
        for i, j in itertools.product(range(-3, 4), repeat=2)
    ]
    assert np.linalg.norm(lifted @ lattice) == pytest.approx(min(distances))
    assert np.linalg.norm(lifted @ lattice) < np.linalg.norm(
        target_fractional @ lattice
    )
    assert lifted[2] == pytest.approx(target_fractional[2])


def test_approximation_metadata_survives_path_validation_resampling_and_exports():
    positions = np.array([[2.0, 2.0, 2.0], [3.4, 2.0, 2.0], [4.8, 2.0, 2.0]])
    initial = MolecularCrystal(np.diag([15.0] * 3), [Atoms("C3", positions=positions)])
    target = positions.copy()
    target[2, 1] += 0.2
    final = MolecularCrystal(np.diag([15.0] * 3), [Atoms("C3", positions=target)])
    model = KinematicModel.from_structure_pair(
        initial,
        final,
        flexibility="approximate",
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )
    start = fit_state(model, initial)
    stop = fit_state(model, final)
    assert stop.status is FitStatus.APPROXIMATE
    path = interpolate_kinematic(model, start.state, stop.state, n_images=3)
    assert path.approximate
    assert path.endpoint_residuals["final"] == pytest.approx(stop.residuals.max_atom_A)
    assert np.allclose(path.actual_endpoints["final"], model.forward(stop.state))
    report = validate_kinematic_path(path)
    assert report.accepted and report.status == "approximate"
    resampled = resample_kinematic_path(path, n_images=5)
    assert resampled.approximate
    assert resampled.endpoint_residuals == pytest.approx(path.endpoint_residuals)
    optimized = optimize_kinematic_path(
        path, objective=TrajectoryObjective(w_contact=0.0)
    ).path
    assert optimized.approximate
    assert optimized.endpoint_residuals == pytest.approx(path.endpoint_residuals)
    images = path_to_ase_images(resampled)
    for frame in images:
        assert frame.info["kinematic_approximate"] is True
        assert frame.info["kinematic_endpoint_residuals"] == pytest.approx(
            path.endpoint_residuals
        )
        assert np.allclose(
            frame.info["kinematic_actual_endpoints"]["final"],
            path.actual_endpoints["final"],
        )
    stream = StringIO()
    write(stream, images, format="extxyz")
    stream.seek(0)
    restored = read(stream, index=":", format="extxyz")
    assert all(frame.info["kinematic_approximate"] for frame in restored)
    assert restored[-1].info["kinematic_endpoint_residuals"] == pytest.approx(
        path.endpoint_residuals
    )
    for frame in crystal_frames_from_path(resampled):
        assert frame.metadata["kinematic_approximate"] is True
        assert frame.metadata["kinematic_endpoint_residuals"] == pytest.approx(
            path.endpoint_residuals
        )
    model.endpoint_policy = "bounded_approximation"
    string_policy = interpolate_kinematic(model, start.state, stop.state, n_images=2)
    assert string_policy.approximate
    assert string_policy.endpoint_residuals == pytest.approx(path.endpoint_residuals)
