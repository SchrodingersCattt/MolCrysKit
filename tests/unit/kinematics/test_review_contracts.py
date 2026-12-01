"""Regression cases for complete endpoints, state feasibility and periodic images."""

from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.kinematics import (
    CellPolicy,
    KinematicModel,
    apply_tangent,
    current_lattice,
    fit_state,
    tangent_slices,
    tangent_size,
)
from molcrys_kit.kinematics.constraints import (
    ConstraintKind,
    ConstraintResidual,
    FixedAtomsConstraint,
)
from molcrys_kit.kinematics.errors import ConstraintError, KinematicError
from molcrys_kit.kinematics.optimize import (
    SolverStatus,
    TrajectoryObjective,
    _authoritative_screen,
    contact_energy,
    optimize_kinematic_states,
)
from molcrys_kit.operations.kinematic_path import interpolate_kinematic
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.structures.molecule import CrystalMolecule


def crystal(length=8.0, symbols="C", positions=None):
    if positions is None:
        positions = [[0.2, 1.0, 0.0]]
    return MolecularCrystal(
        np.diag([length, 20.0, 20.0]),
        [Atoms(symbols, positions=positions)],
        pbc=(True, False, False),
    )


def strained(model, strain):
    values = model.reference_state().as_array()
    values[model.layout.slice_for("cell")] = strain
    return model.state_from_array(values)


def test_default_validation_checks_carried_constraints_and_pair_endpoints():
    initial = Atoms("C", positions=[[0.0, 0.0, 0.0]])
    final = Atoms("C", positions=[[0.3, 0.0, 0.0]])
    model = KinematicModel.from_structure_pair(initial, final)
    start = model.reference_state()
    step = np.zeros(tangent_size(model))
    step[3] = 0.1
    stop = apply_tangent(model, start, step)
    constraint = FixedAtomsConstraint(atom_ids=(model.atom_ids[0],), tolerance=1e-6)
    path = interpolate_kinematic(
        model, start, stop, n_images=3, constraints=(constraint,)
    )
    report = validate_kinematic_path(path)
    assert not report.accepted
    assert {check.name for check in report.failures} >= {
        "constraint_satisfaction",
        "endpoints",
    }
    subset = validate_kinematic_path(path, checks=["fk_finite"])
    assert not subset.accepted and subset.status == "incomplete"
    assert {"constraint_satisfaction", "endpoints"} <= set(
        subset.provenance["omitted_hard_checks"]
    )


def test_endpoint_lattice_is_checked_even_when_positions_are_exact():
    model = KinematicModel.from_structure_pair(crystal(8.0), crystal(9.0))
    state = model.reference_state()
    report = validate_kinematic_path(
        interpolate_kinematic(model, state, state, n_images=2)
    )
    assert report.check("endpoints").passed
    assert not report.check("endpoint_cell").passed
    assert not report.accepted


def test_endpoint_tolerance_uses_maximum_atom_displacement_norm():
    atom = Atoms("C", positions=[[0.0, 0.0, 0.0]])
    model = KinematicModel.from_structure_pair(atom, atom.copy())
    state = model.reference_state()
    step = np.zeros(tangent_size(model))
    step[3:5] = 0.8 * model.tolerances.fit_position_A
    shifted = apply_tangent(model, state, step)
    report = validate_kinematic_path(
        interpolate_kinematic(model, state, shifted, n_images=2)
    )
    assert not report.check("endpoints").passed
    assert report.check("endpoints").worst_value == pytest.approx(
        np.linalg.norm(step[3:5])
    )


def test_strained_slab_fit_uses_current_cell_and_does_not_wrap_nonperiodic_axis():
    model = KinematicModel.from_structure(crystal(), cell=CellPolicy(max_strain=0.2))
    values = strained(model, [0.05, 0, 0, 0, 0, 0]).as_array()
    root = model.layout.slice_for(f"root:{model.layout.roots[0].body_id}")
    values[root.start + 5] = 0.85
    state = model.state_from_array(values)
    lattice = current_lattice(model, state)
    positions = model.forward(state) + lattice[0]
    target = MolecularCrystal(lattice, [Atoms("C", positions=positions)], pbc=model.pbc)
    result = fit_state(model, target, refine=False)
    assert result.accepted
    assert result.residuals.max_atom_A < 1e-9
    assert result.state.values[root.start + 5] == pytest.approx(0.85)
    path = interpolate_kinematic(model, model.reference_state(), state, n_images=2)
    assert (
        validate_kinematic_path(path, checks=["continuity"]).check("continuity").passed
    )


def test_complete_mapping_requires_all_target_atoms_and_matching_elements():
    initial = Atoms("CO", positions=[[0, 0, 0], [1.2, 0, 0]])
    extra = Atoms("COH", positions=[[0, 0, 0], [1.2, 0, 0], [3, 0, 0]])
    model = KinematicModel.from_structure(initial)
    with pytest.raises(KinematicError, match="bijection"):
        fit_state(model, extra)
    with pytest.raises(KinematicError, match="bijection"):
        KinematicModel.from_structure_pair(initial, extra)
    with pytest.raises(KinematicError, match="element mismatch"):
        KinematicModel.from_structure_pair(
            initial, initial.copy(), mapping={"m0:a0": "m0:a1", "m0:a1": "m0:a0"}
        )


def test_complete_mapping_rejects_incompatible_supplied_topology():
    initial = CrystalMolecule(
        Atoms("C3", positions=[[0, 0, 0], [1.4, 0, 0], [2.8, 0, 0]])
    )
    final = CrystalMolecule(
        Atoms("C3", positions=[[0, 0, 0], [1.4, 0, 0], [2.8, 0, 0]])
    )
    initial._graph = nx.Graph([(0, 1), (1, 2)])
    final._graph = nx.Graph([(0, 1), (0, 2)])
    with pytest.raises(KinematicError, match="topology"):
        KinematicModel.from_structure_pair(initial, final)


def test_complete_mapping_compares_geometry_inferred_bonds_for_ase_targets():
    initial = Atoms("C2", positions=[[0, 0, 0], [1.4, 0, 0]])
    separated = Atoms("C2", positions=[[0, 0, 0], [4.0, 0, 0]])
    model = KinematicModel.from_structure(initial)
    with pytest.raises(KinematicError, match="topology"):
        fit_state(model, separated)
    with pytest.raises(KinematicError, match="topology"):
        KinematicModel.from_structure_pair(initial, separated)


def test_mapping_uses_the_same_covalent_role_rules_as_decomposition():
    initial = CrystalMolecule(Atoms("Cu2", positions=[[0, 0, 0], [2.2, 0, 0]]))
    final = CrystalMolecule(Atoms("Cu2", positions=[[0, 0, 0], [2.2, 0, 0]]))
    initial._graph = nx.Graph()
    initial._graph.add_nodes_from(range(2))
    initial._graph.add_edge(0, 1, distance=2.2)
    final._graph = nx.Graph()
    final._graph.add_nodes_from(range(2))
    model = KinematicModel.from_structure(initial)
    assert fit_state(model, final).accepted


def test_pair_mapping_does_not_permute_the_original_endpoint():
    initial = Atoms("C2", positions=[[0, 0, 0], [1.4, 0, 0]])
    final = Atoms("C2", positions=[[1.4, 0, 0], [0, 0, 0]])
    model = KinematicModel.from_structure_pair(
        initial, final, mapping={"m0:a0": "m0:a1", "m0:a1": "m0:a0"}
    )
    result = fit_state(model, initial)
    assert result.accepted
    assert result.mapping == {"m0:a0": "m0:a0", "m0:a1": "m0:a1"}
    assert result.residuals.max_atom_A < 1e-9


def test_approximate_model_is_never_reported_as_an_exact_valid_path():
    initial = Atoms("C", positions=[[0, 0, 0]])
    final = Atoms("C", positions=[[0.3, 0, 0]])
    model = KinematicModel.from_structure_pair(
        initial, final, flexibility="approximate"
    )
    state = model.reference_state()
    report = validate_kinematic_path(
        interpolate_kinematic(model, state, state, n_images=2)
    )
    assert report.accepted
    assert report.status == "approximate"


def test_approximate_model_rejects_nonfinite_endpoint_and_missing_cell_metadata():
    atom = Atoms("C", positions=[[0, 0, 0]])
    model = KinematicModel.from_structure_pair(
        atom, atom.copy(), flexibility="approximate"
    )
    state = model.reference_state()
    path = interpolate_kinematic(model, state, state, n_images=2)
    model.pair_targets["final"][:] = np.nan
    report = validate_kinematic_path(path)
    assert not report.check("endpoints").passed
    assert not report.accepted
    model.pair_targets["final"][:] = 0.0
    model.pair_lattices = {"initial": None}
    report = validate_kinematic_path(path)
    assert not report.check("endpoint_cell").passed
    assert not report.accepted


@pytest.mark.parametrize(
    "symbols,positions,length,expected_pair",
    [
        ("C", [[0, 0, 0]], 1.2, ("m0:a0", "m0:a0")),
        ("CC", [[0, 0, 0], [1.4, 0, 0]], 2.6, ("m0:a0", "m0:a1")),
    ],
)
def test_independent_contact_screens_include_self_and_bonded_periodic_images(
    symbols, positions, length, expected_pair
):
    model = KinematicModel.from_structure(
        crystal(8.0, symbols, positions), cell=CellPolicy(max_strain=2.0)
    )
    state = strained(model, [np.log(length / 8.0), 0, 0, 0, 0, 0])
    path = interpolate_kinematic(model, state, state, n_images=2)
    check = validate_kinematic_path(path).check("periodic_contact")
    assert not check.passed
    assert check.worst_value == pytest.approx(1.2)
    objective = TrajectoryObjective()
    report = _authoritative_screen(model, objective, [(0, state, model.forward(state))])
    assert expected_pair in report["violations"]
    assert any(
        first == expected_pair[0] and second == expected_pair[1] and any(offset)
        for first, second, offset in report["violating_images"]
    )
    _, scoring = contact_energy(model, state, objective, include_pairs=True)
    assert any(
        (first, second) == expected_pair and any(offset)
        for first, second, offset in scoring["pairs"]
    )


def test_strain_norm_is_checked_by_validator_and_optimizer(monkeypatch):
    model = KinematicModel.from_structure(crystal(), cell=CellPolicy(max_strain=0.1))
    bad = strained(model, [0.08, 0.08, 0, 0, 0, 0])
    reference = model.reference_state()
    report = validate_kinematic_path(
        interpolate_kinematic(model, reference, bad, n_images=2)
    )
    assert not report.check("state_bounds").passed
    objective = TrajectoryObjective(w_contact=0.0)
    refused = optimize_kinematic_states(
        model, (reference, bad, reference), objective=objective
    )
    assert refused.status is SolverStatus.UNSUPPORTED

    seen = []

    def fake_minimize(fun, x0, **kwargs):
        assert kwargs["method"] == "SLSQP"
        x = np.array(x0, copy=True)
        cell = tangent_slices(model)["cell"]
        x[cell.start : cell.start + 2] = 0.08
        seen.append(kwargs["constraints"][-1]["fun"](x))
        return SimpleNamespace(x=x, fun=fun(x), success=True, message="mock", nit=1)

    monkeypatch.setattr("scipy.optimize.minimize", fake_minimize)
    result = optimize_kinematic_states(
        model, (reference, reference, reference), objective=objective
    )
    assert seen[0][0] < 0
    assert result.status is not SolverStatus.CONVERGED
    assert result.contact_report["bounds_remaining_violations"] > 0


def test_cell_strain_bound_is_respected_by_a_real_solver():
    model = KinematicModel.from_structure(crystal(), cell=CellPolicy(max_strain=0.1))
    reference = model.reference_state()
    middle = strained(model, [0.08, 0.05, 0, 0, 0, 0])
    result = optimize_kinematic_states(
        model,
        (reference, middle, reference),
        objective=TrajectoryObjective(w_contact=0.0),
    )
    assert result.status is not SolverStatus.UNSUPPORTED
    for state in result.states:
        assert (
            model.cell_chart.strain_norm(state.values[model.layout.slice_for("cell")])
            <= 0.1 + 1e-12
        )


@pytest.mark.parametrize(
    "residual,tolerance",
    [(np.nan, 0.0), (np.inf, 0.0), (0.0, np.nan), (0.0, -1.0), (0.0, np.inf)],
)
def test_constraint_residual_rejects_nonfinite_values_and_invalid_tolerances(
    residual, tolerance
):
    with pytest.raises(ConstraintError):
        ConstraintResidual(
            "bad", ConstraintKind.EQUALITY, np.array([residual]), ("A",), (tolerance,)
        )
