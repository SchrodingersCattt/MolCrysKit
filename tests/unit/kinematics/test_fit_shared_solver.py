"""Endpoint fitting keeps its full contract while using generic task-space IK."""

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import (
    CellPolicy,
    DecompositionPolicy,
    FitStatus,
    KinematicModel,
    apply_tangent,
    current_lattice,
    fit_state,
    tangent_size,
    tangent_slices,
)
from molcrys_kit.kinematics.constraints import FixedAtomsConstraint
from molcrys_kit.kinematics.observables import GeometrySnapshot, GeometryTangent
from molcrys_kit.kinematics import solver
from molcrys_kit.kinematics.inverse import _PositionFitObservable
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.utils.lattice_mic import minimum_image_cartesian


def zigzag():
    return np.array([[0, 0, 0], [1.2, 0.8, 0], [2.4, 0, 0], [3.6, 0.8, 0]])


def test_fit_refinement_invokes_the_shared_solver_and_reconstructs_target(monkeypatch):
    model = KinematicModel.from_structure(Atoms("C4", positions=zigzag()))
    assert model.joints
    step = np.zeros(tangent_size(model))
    step[tangent_slices(model)[f"joint:{model.joints[0].joint_id}"]] = 0.6
    target = model.forward(apply_tangent(model, model.reference_state(), step))
    calls = []
    original = solver.solve_kinematic_ik

    def capture(problem):
        calls.append(problem)
        return original(problem)

    monkeypatch.setattr(solver, "solve_kinematic_ik", capture)
    result = fit_state(model, Atoms("C4", positions=target), tolerance=1e-14)
    assert calls
    assert result.status is FitStatus.REPRESENTABLE
    assert result.residuals.max_atom_A <= 1e-14
    assert result.diagnostics["unified_ik_stages"] == ("positions",)
    assert calls[0].tasks[0].name == "mapped_endpoint_positions"


def test_refine_false_without_hard_constraints_never_invokes_shared_solver(monkeypatch):
    model = KinematicModel.from_structure(Atoms("C4", positions=zigzag()))

    def forbidden(_problem):
        raise AssertionError("a no-refinement fit must not invoke the solver")

    monkeypatch.setattr(solver, "solve_kinematic_ik", forbidden)
    result = fit_state(model, Atoms("C4", positions=model.positions), refine=False)
    assert result.status is FitStatus.REPRESENTABLE
    assert result.diagnostics["iterations"] == 0
    assert result.diagnostics["unified_ik_stages"] == ()


def test_constrained_fit_keeps_fitted_cell_and_nonperiodic_displacement(monkeypatch):
    crystal = MolecularCrystal(
        np.diag([10.0, 10.0, 10.0]),
        [Atoms("C", positions=[[1, 1, 1]])],
        pbc=(True, False, False),
    )
    model = KinematicModel.from_structure(crystal, cell=CellPolicy(max_strain=0.2))
    values = model.reference_state().as_array()
    values[model.layout.slice_for("cell")][0] = 0.05
    root = model.layout.slice_for(f"root:{model.layout.roots[0].body_id}")
    values[root.start + 4 : root.start + 7] += [0.1, 0.7, 0]
    target_state = model.state_from_array(values)
    lattice = current_lattice(model, target_state)
    target_positions = model.forward(target_state) + lattice[0]
    target = MolecularCrystal(
        lattice, [Atoms("C", positions=target_positions)], pbc=model.pbc
    )
    invariant = FixedAtomsConstraint(atom_ids=(model.atom_ids[0],), tolerance=1e-7)
    model.invariants = (invariant,)
    calls = []
    original = solver.solve_kinematic_ik

    def capture(problem):
        calls.append(problem)
        return original(problem)

    monkeypatch.setattr(solver, "solve_kinematic_ik", capture)
    result = fit_state(model, target, constraints=(), refine=False)
    assert calls
    cell_block = tangent_slices(model)["cell"]
    assert all(
        not any(
            cell_block.start <= index < cell_block.stop for index in problem.active_dofs
        )
        for problem in calls
    )
    assert np.allclose(current_lattice(model, result.state), lattice, atol=1e-12)
    assert result.constraint_reports and not result.constraint_reports[0].violated()
    assert result.residuals.max_atom_A > 1.0
    assert result.status is FitStatus.RESIDUAL_EXCEEDS_TOLERANCE


def test_endpoint_observable_uses_current_lattice_for_partial_pbc_and_jvp():
    lattice = np.array([[8.0, 0, 0], [3.0, 9.0, 0], [0, 0, 10.0]])
    target = np.array([[1.2, 2.0, 3.0]])
    positions = target + lattice[0] + np.array([0.2, 0.1, 2.0])
    geometry = GeometrySnapshot(("a",), positions, lattice, (True, False, False))
    observable = _PositionFitObservable(
        geometry.atom_ids, geometry.pbc, geometry.lattice
    )
    residual = observable.residual(observable.value(geometry), target.reshape(-1))
    expected = minimum_image_cartesian(positions[0] - target[0], lattice, geometry.pbc)
    assert np.allclose(residual, expected)
    assert residual[2] == pytest.approx(2.0)
    tangent = GeometryTangent(np.array([[0.3, -0.2, 0.1]]), np.zeros((3, 3)))
    step = observable.jvp(geometry, tangent)
    epsilon = 1e-6
    value = observable.value(geometry)
    numerical = (
        observable.residual(value + epsilon * step, target.reshape(-1))
        - observable.residual(value - epsilon * step, target.reshape(-1))
    ) / (2 * epsilon)
    assert np.allclose(numerical, tangent.positions.reshape(-1), atol=1e-8)
    cotangent = np.array([0.1, -0.4, 0.8])
    pulled = observable.vjp(geometry, cotangent)
    assert np.dot(observable.jvp(geometry, tangent), cotangent) == pytest.approx(
        np.sum(tangent.positions * pulled.positions)
    )


def test_approximate_fit_with_exhausted_budget_is_not_claimed_converged():
    initial = Atoms("C3", positions=[[0, 0, 0], [1.4, 0, 0], [2.8, 0, 0]])
    final = initial.copy()
    values = final.get_positions()
    values[2, 1] += 0.2
    final.set_positions(values)
    model = KinematicModel.from_structure_pair(
        initial,
        final,
        flexibility="approximate",
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )
    result = fit_state(model, final, max_iterations=0)
    assert not result.accepted
    assert result.status is FitStatus.RESIDUAL_EXCEEDS_TOLERANCE
    assert "did not converge" in result.reason
    assert result.diagnostics["unified_ik_status"] == "budget_exhausted"
