"""Fixed-reference path metrics, mesh integrals, and guarded contact trials."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import (
    DecompositionPolicy,
    FlexibilityPolicy,
    KinematicModel,
    SolverBudget,
    SolverStatus,
    TrajectoryObjective,
    apply_tangent,
    tangent_size,
    tangent_slices,
)
from molcrys_kit.kinematics import optimize as optimization
from molcrys_kit.kinematics.optimize import (
    deformation_energy,
    objective_breakdown,
    optimize_kinematic_states,
)
from molcrys_kit.structures.crystal import MolecularCrystal


def _chain_model(*, modes=False):
    points = np.array(
        [[0.0, 0.0, 0.0], [1.2, 0.86, 0.0], [2.4, 0.0, 0.0], [3.6, 0.86, 0.0]]
    )
    if modes:
        return KinematicModel.from_structure(
            Atoms("C4", positions=points),
            flexibility=FlexibilityPolicy(
                mode="free", free_basis={"m0:a3": np.array([0.0, 0.0, 0.05])}
            ),
        )
    return KinematicModel.from_structure(
        Atoms("C4", positions=points),
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )


def _translation_path(model, mesh, value):
    initial = model.reference_state()
    root = model.layout.roots[0].body_id
    index = tangent_slices(model)[f"root:{root}"].start + 3
    result = []
    for t in mesh:
        step = np.zeros(tangent_size(model))
        step[index] = value(float(t))
        result.append(apply_tangent(model, initial, step))
    return tuple(result)


def test_fixed_reference_metric_does_not_follow_rotated_intermediate_frames(
    monkeypatch,
):
    model = _chain_model()
    initial = model.reference_state()
    root = model.layout.roots[0].body_id
    block = tangent_slices(model)[f"root:{root}"]
    direction = np.zeros(tangent_size(model))
    direction[block.start + 2] = np.pi / 2
    turned = apply_tangent(model, initial, direction)
    weighting = np.ones(model.view.n_atoms)
    initial_scale = optimization._metric_scale(model, initial, weighting)
    changed_scale = optimization._metric_scale(model, turned, weighting)
    assert np.linalg.norm(initial_scale - changed_scale) > 0.1
    _inc, scales, _ = optimization._scaled_increments(
        model, (initial, turned, initial), weighting
    )
    np.testing.assert_allclose(scales, np.tile(initial_scale, (2, 1)), atol=1e-12)

    calls = []
    original = optimization._metric_scale

    def counted(m, state, weights):
        calls.append(state.values.copy())
        return original(m, state, weights)

    monkeypatch.setattr(optimization, "_metric_scale", counted)
    optimize_kinematic_states(
        model,
        (initial, turned, initial),
        objective=TrajectoryObjective(w_contact=0),
        budget=SolverBudget(max_iterations=3),
    )
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], initial.values)


def test_reference_atom_weights_are_snapshotted_from_the_caller():
    model = _chain_model()
    declared = np.ones(model.view.n_atoms)
    resolved = optimization._weighting(
        model, TrajectoryObjective(reference_weighting=declared)
    )
    declared[0] = 9.0
    np.testing.assert_array_equal(resolved, np.ones(model.view.n_atoms))
    assert not resolved.flags.writeable


def test_nonuniform_resampling_preserves_linear_length_and_quadratic_smoothness():
    model = _chain_model()
    meshes = (
        (0.0, 0.2, 1.0),
        (0.0, 0.07, 0.2, 0.55, 0.9, 1.0),
        tuple(np.linspace(0.0, 1.0, 13)),
    )
    objective = TrajectoryObjective(
        w_length=1, w_smoothness=1, w_deformation=0, w_contact=0
    )
    linear = []
    quadratic = []
    for mesh in meshes:
        linear.append(
            objective_breakdown(
                model,
                _translation_path(model, mesh, lambda t: 2 * t),
                objective,
                lambdas=mesh,
            )
        )
        quadratic.append(
            objective_breakdown(
                model,
                _translation_path(model, mesh, lambda t: 0.6 * t * t),
                objective,
                lambdas=mesh,
            )
        )
    for terms in linear:
        assert terms["length"] == pytest.approx(4 * model.view.n_atoms, abs=1e-10)
        assert terms["smoothness"] == pytest.approx(0.0, abs=1e-20)
    expected = 4 * 0.6**2 * model.view.n_atoms
    for terms in quadratic:
        assert terms["smoothness"] == pytest.approx(expected, rel=1e-11, abs=1e-11)


def test_trapezoidal_node_energies_include_fixed_endpoints_and_do_not_scale_with_images():
    model = _chain_model(modes=True)
    values = model.reference_state().as_array()
    values[model.layout.slice_for(f"mode:{model.modes[0].mode_id}")] = 0.5
    state = model.state_from_array(values)
    objective = TrajectoryObjective(
        w_length=0, w_smoothness=0, w_deformation=1, w_contact=0
    )
    expected = deformation_energy(model, state, objective)
    assert expected > 0
    for mesh in (
        (0.0, 0.5, 1.0),
        (0.0, 0.02, 0.1, 0.6, 1.0),
        tuple(np.linspace(0.0, 1.0, 11)),
    ):
        result = objective_breakdown(
            model, (state,) * len(mesh), objective, lambdas=mesh
        )
        assert result["deformation"] == pytest.approx(expected, abs=1e-12)

    crystal = MolecularCrystal(
        np.eye(3) * 20,
        [
            Atoms("C", positions=[[0.0, 0.0, 0.0]]),
            Atoms("C", positions=[[1.2, 0.0, 0.0]]),
        ],
        pbc=(False, False, False),
    )
    model = KinematicModel.from_structure(crystal)
    state = model.reference_state()
    objective = TrajectoryObjective(
        w_length=0, w_smoothness=0, w_deformation=0, w_contact=1
    )
    expected = (0.4) ** 2
    for mesh in (
        (0.0, 0.5, 1.0),
        (0.0, 0.03, 0.25, 0.9, 1.0),
        tuple(np.linspace(0.0, 1.0, 9)),
    ):
        result = objective_breakdown(
            model, (state,) * len(mesh), objective, lambdas=mesh
        )
        assert result["contact"] == pytest.approx(expected, abs=1e-12)


def _two_fragment_path():
    crystal = MolecularCrystal(
        np.eye(3) * 30,
        [
            Atoms("C", positions=[[0.0, 0.0, 0.0]]),
            Atoms("C", positions=[[6.0, 0.0, 0.0]]),
        ],
        pbc=(False, False, False),
    )
    model = KinematicModel.from_structure(crystal)
    start = model.reference_state()
    root = model.layout.roots[1].body_id
    index = tangent_slices(model)[f"root:{root}"].start + 3
    step = np.zeros(tangent_size(model))
    step[index] = 1.0
    middle = apply_tangent(model, start, step)
    return model, (start, middle, start), index


def test_trial_outside_skin_is_never_scored_and_forces_budgeted_restart(monkeypatch):
    model, states, index = _two_fragment_path()
    original_contact = optimization._contact_sum
    evaluated = []

    def audited(model_, objective, frames, screen, **kwargs):
        if screen is not None:
            covered, moved = optimization._screen_coverage(
                model_, objective, screen, frames
            )
            assert covered, f"contact energy called without coverage, moved={moved}"
            evaluated.append(tuple(frame[2].copy() for frame in frames))
        return original_contact(model_, objective, frames, screen, **kwargs)

    monkeypatch.setattr(optimization, "_contact_sum", audited)
    calls = []

    def fake_minimize(fun, x0, **kwargs):
        calls.append(np.array(x0, copy=True))
        if len(calls) == 1:
            trial = np.array(x0, copy=True)
            trial[index] -= 10.0
            fun(trial)  # Must abort before _contact_sum uses the old list.
            raise AssertionError("uncovered trial was evaluated")
        value = float(fun(x0))
        return SimpleNamespace(
            x=np.array(x0), fun=value, success=True, message="done", nit=1
        )

    monkeypatch.setattr("scipy.optimize.minimize", fake_minimize)
    result = optimize_kinematic_states(
        model,
        states,
        objective=TrajectoryObjective(w_contact=1),
        budget=SolverBudget(max_iterations=3, max_pair_list_rebuilds=2),
    )
    assert len(calls) == 2
    assert result.pair_list_rebuilds == 1
    assert result.contact_report["coverage_exhaustion_events"] == 1
    assert result.iterations == 2
    assert result.status is SolverStatus.CONVERGED
    assert len(evaluated) >= 2
    assert result.contact_report["authoritative"]["sampled_frames"] == len(states)


def test_coverage_rebuild_limit_aborts_without_scoring_trial(monkeypatch):
    model, states, index = _two_fragment_path()
    original_contact = optimization._contact_sum

    def audited(model_, objective, frames, screen, **kwargs):
        if screen is not None:
            assert optimization._screen_coverage(model_, objective, screen, frames)[0]
        return original_contact(model_, objective, frames, screen, **kwargs)

    monkeypatch.setattr(optimization, "_contact_sum", audited)

    def fake_minimize(fun, x0, **kwargs):
        trial = np.array(x0, copy=True)
        trial[index] -= 10.0
        fun(trial)
        raise AssertionError("uncovered trial was evaluated")

    monkeypatch.setattr("scipy.optimize.minimize", fake_minimize)
    result = optimize_kinematic_states(
        model,
        states,
        objective=TrajectoryObjective(w_contact=1),
        budget=SolverBudget(max_iterations=3, max_pair_list_rebuilds=0),
    )
    assert result.status is SolverStatus.BUDGET_EXHAUSTED
    assert result.pair_list_rebuilds == 0 and result.iterations == 1
    assert "rebuild_budget" in result.contact_report["termination_reasons"]
    for actual, expected in zip(result.states, states):
        np.testing.assert_array_equal(actual.values, expected.values)


def test_missing_active_pair_is_detected_even_with_no_motion():
    model, states, _ = _two_fragment_path()
    objective = TrajectoryObjective(contact_min_separation_A=8.0, contact_cutoff_A=8.0)
    frames = optimization._path_frames(model, states)
    complete = optimization._build_screen(model, objective, frames)
    assert complete.pairs
    missing = replace(complete, pairs=())
    assert not optimization._screen_coverage(model, objective, missing, frames)[0]


def test_final_independent_screen_includes_frozen_endpoints(monkeypatch):
    crystal = MolecularCrystal(
        np.eye(3) * 30,
        [
            Atoms("C", positions=[[0.0, 0.0, 0.0]]),
            Atoms("C", positions=[[1.2, 0.0, 0.0]]),
        ],
        pbc=(False, False, False),
    )
    model = KinematicModel.from_structure(crystal)
    end = model.reference_state()
    root = model.layout.roots[1].body_id
    step = np.zeros(tangent_size(model))
    step[tangent_slices(model)[f"root:{root}"].start + 3] = 4.8
    middle = apply_tangent(model, end, step)

    def fake_minimize(fun, x0, **kwargs):
        return SimpleNamespace(
            x=np.array(x0), fun=fun(x0), success=True, message="done", nit=1
        )

    monkeypatch.setattr("scipy.optimize.minimize", fake_minimize)
    result = optimize_kinematic_states(
        model, (end, middle, end), objective=TrajectoryObjective(w_contact=1)
    )
    assert result.status is SolverStatus.MODEL_INADEQUATE
    assert result.contact_report["authoritative"]["sampled_frames"] == 3
    assert result.contact_report["independent_violations"] >= 2


def test_high_level_optimization_carries_contact_policy_and_default_validation():
    from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
    from molcrys_kit.kinematics.contact_policy import ContactPolicy
    from molcrys_kit.operations.kinematic_path import (
        optimize_kinematic_path,
        path_from_states,
    )

    crystal = MolecularCrystal(
        np.eye(3) * 30,
        [
            Atoms("C", positions=[[0.0, 0.0, 0.0]]),
            Atoms("C", positions=[[1.2, 0.0, 0.0]]),
        ],
        pbc=(False, False, False),
    )
    model = KinematicModel.from_structure(crystal)
    ids = model.atom_ids
    policy = ContactPolicy(pair_thresholds={(ids[0], ids[1]): 1.0})
    state = model.reference_state()
    path = path_from_states(model, (state, state, state))
    result = optimize_kinematic_path(
        path, objective=TrajectoryObjective(contact_policy=policy)
    )
    assert result.converged, result.message
    assert result.path.contact_policy == policy
    report = validate_kinematic_path(result.path)
    assert report.accepted
    assert report.check("severe_overlap").passed
    assert report.check("periodic_contact").passed
    assert result.solver.contact_report["independent_severe_overlap_violations"] == 0


def test_severe_overlap_cannot_be_hidden_by_ordinary_contact_exclusion(monkeypatch):
    from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
    from molcrys_kit.kinematics.contact_policy import ContactPolicy
    from molcrys_kit.operations.kinematic_path import (
        optimize_kinematic_path,
        path_from_states,
    )

    crystal = MolecularCrystal(
        np.eye(3) * 30,
        [
            Atoms("C", positions=[[0.0, 0.0, 0.0]]),
            Atoms("C", positions=[[0.5, 0.0, 0.0]]),
        ],
        pbc=(False, False, False),
    )
    model = KinematicModel.from_structure(crystal)
    ids = model.atom_ids
    policy = ContactPolicy(excluded_atom_pairs=((ids[0], ids[1]),))
    state = model.reference_state()
    path = path_from_states(model, (state, state, state))

    def fake_minimize(fun, x0, **kwargs):
        return SimpleNamespace(
            x=np.array(x0), fun=fun(x0), success=True, message="done", nit=1
        )

    monkeypatch.setattr("scipy.optimize.minimize", fake_minimize)
    result = optimize_kinematic_path(
        path, objective=TrajectoryObjective(contact_policy=policy)
    )
    assert not result.converged
    assert result.status is SolverStatus.MODEL_INADEQUATE
    assert result.solver.contact_report["independent_violations"] == 0
    assert result.solver.contact_report["independent_severe_overlap_violations"] >= 3
    report = validate_kinematic_path(result.path)
    assert not report.accepted and not report.check("severe_overlap").passed


def test_coverage_uses_pair_thresholds_instead_of_only_default():
    from molcrys_kit.kinematics.contact_policy import ContactPolicy

    crystal = MolecularCrystal(
        np.eye(3) * 20,
        [
            Atoms("C", positions=[[0.0, 0.0, 0.0]]),
            Atoms("C", positions=[[1.2, 0.0, 0.0]]),
        ],
        pbc=(False, False, False),
    )
    model = KinematicModel.from_structure(crystal)
    ids = model.atom_ids
    frames = optimization._path_frames(model, (model.reference_state(),) * 3)
    active = TrajectoryObjective(
        contact_policy=ContactPolicy(
            default_min_separation_A=0.5, pair_thresholds={(ids[0], ids[1]): 1.5}
        )
    )
    complete = optimization._build_screen(model, active, frames)
    assert complete.pairs
    assert not optimization._screen_coverage(
        model, active, replace(complete, pairs=()), frames
    )[0]
    allowed = TrajectoryObjective(
        contact_policy=ContactPolicy(
            default_min_separation_A=1.6, pair_thresholds={(ids[0], ids[1]): 1.0}
        )
    )
    screen = optimization._build_screen(model, allowed, frames)
    # The omitted pair is inside the broad default radius but outside its own
    # allowed threshold, so its contribution is exactly zero.
    assert optimization._screen_coverage(
        model, allowed, replace(screen, pairs=()), frames
    )[0]


def test_large_contact_gradient_is_backtracked_within_skin_and_keeps_hard_constraints(
    monkeypatch,
):
    """A real SLSQP step must not restart 60 A from its screened anchor."""
    from molcrys_kit.kinematics.constraints import ConstraintKind

    crystal = MolecularCrystal(
        np.eye(3) * 30,
        [
            Atoms("C", positions=[[0.0, 0.0, 0.0]]),
            Atoms("C", positions=[[-4.0, 0.0, 0.0]]),
        ],
        pbc=(False, False, False),
    )
    model = KinematicModel.from_structure(crystal)
    reference = model.reference_state()
    step = np.zeros(tangent_size(model))
    root = model.layout.roots[1].body_id
    step[tangent_slices(model)[f"root:{root}"].start + 3] = 3.0
    middle = apply_tangent(model, reference, step)
    objective = TrajectoryObjective(
        w_length=1e-4, w_smoothness=0, w_deformation=0, w_contact=100
    )
    budget = SolverBudget(max_iterations=200, max_pair_list_rebuilds=8)

    class FirstAtomX:
        name = "first_atom_x"
        kind = ConstraintKind.EQUALITY
        units = ("A",)
        tolerances = (1e-6,)

        def residual(self, model, state):
            return np.array([model.forward(state)[0, 0]])

        def labels(self):
            return ("x",)

    original_build = optimization._build_screen
    original_contact = optimization._contact_sum
    anchors = []
    evaluations = []

    def audited_build(model_, objective_, frames, **kwargs):
        anchors.append(np.array(frames[1][2], copy=True))
        return original_build(model_, objective_, frames, **kwargs)

    def audited_contact(model_, objective_, frames, screen, **kwargs):
        if screen is not None:
            assert optimization._screen_coverage(model_, objective_, screen, frames)[0]
            evaluations.append(1)
        return original_contact(model_, objective_, frames, screen, **kwargs)

    monkeypatch.setattr(optimization, "_build_screen", audited_build)
    monkeypatch.setattr(optimization, "_contact_sum", audited_contact)
    result = optimize_kinematic_states(
        model,
        (reference, middle, reference),
        constraints=(FirstAtomX(),),
        objective=objective,
        budget=budget,
    )
    assert result.converged, result.message
    assert 1 <= result.pair_list_rebuilds <= budget.max_pair_list_rebuilds
    assert result.iterations <= budget.max_iterations
    assert evaluations
    assert all(
        np.linalg.norm(after - before, axis=1).max()
        <= objective.contact_skin_A / 2 + 1e-10
        for before, after in zip(anchors, anchors[1:])
    )
    assert abs(model.forward(result.states[1])[0, 0]) <= 1e-6
    assert not any(report.violated() for report in result.constraint_reports)
    assert result.contact_report["independent_violations"] == 0
    assert result.contact_report["independent_severe_overlap_violations"] == 0


@pytest.mark.parametrize("perturbation", [0.0, 0.001])
def test_skew_cell_straight_and_bent_paths_converge_with_covered_probes(
    monkeypatch, perturbation
):
    """Central probes distinguish a stationary path from a real bend."""
    water = np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.9295, 0]])
    crystal = MolecularCrystal(
        [[14, 0, 0], [2, 13, 0], [1, 1.5, 12]],
        [
            Atoms("OH2", positions=water + [2, 2, 2]),
            Atoms("OH2", positions=water + [8, 8, 6]),
        ],
        pbc=(True, True, True),
    )
    model = KinematicModel.from_structure(
        crystal, decomposition=DecompositionPolicy(rotatable_policy="none")
    )
    states = list(_translation_path(model, np.linspace(0, 1, 4), lambda t: 0.02 * t))
    direction = np.zeros(tangent_size(model))
    root = model.layout.roots[0].body_id
    direction[tangent_slices(model)[f"root:{root}"].start + 3] = perturbation
    states[1] = apply_tangent(model, states[1], direction)
    objective = TrajectoryObjective(contact_min_separation_A=1.5)
    initial = objective_breakdown(model, states, objective)["total"]
    original_contact = optimization._contact_sum
    probes = []

    def audited_contact(model_, objective_, frames, screen, **kwargs):
        if screen is not None:
            assert optimization._screen_coverage(model_, objective_, screen, frames)[0]
            probes.append(1)
        return original_contact(model_, objective_, frames, screen, **kwargs)

    monkeypatch.setattr(optimization, "_contact_sum", audited_contact)
    result = optimize_kinematic_states(
        model, states, objective=objective, budget=SolverBudget(max_iterations=30)
    )
    assert result.converged, result.message
    assert result.pair_list_rebuilds == 0
    assert result.contact_report["independent_violations"] == 0
    assert result.contact_report["independent_severe_overlap_violations"] == 0
    assert len(probes) > 1
    if perturbation:
        assert result.final_value < initial - 1e-3
    else:
        assert result.final_value == pytest.approx(initial, abs=1e-10)


def test_coverage_boundary_recenters_on_last_accepted_iterate(monkeypatch):
    model, states, index = _two_fragment_path()
    calls = []
    positions = []
    original_contact = optimization._contact_sum
    scale = []

    def capture(model_, objective_, frames, screen, **kwargs):
        if screen is not None:
            positions.append(float(frames[1][2][1, 0]))
        return original_contact(model_, objective_, frames, screen, **kwargs)

    monkeypatch.setattr(optimization, "_contact_sum", capture)

    def fake_minimize(fun, x0, **kwargs):
        calls.append(np.array(x0, copy=True))
        if len(calls) == 1:
            fun(x0)
            baseline = positions[-1]
            probe = np.array(x0, copy=True)
            probe[index] -= 0.01
            fun(probe)
            scale.append((baseline - positions[-1]) / 0.01)
            boundary = np.array(x0, copy=True)
            boundary[index] -= (0.25 - 1e-10) / scale[0]
            fun(boundary)
            kwargs["callback"](boundary)
            outside = boundary.copy()
            outside[index] -= 10.0
            fun(outside)
            raise AssertionError("uncovered trial was evaluated")
        return SimpleNamespace(
            x=np.array(x0), fun=fun(x0), success=True, message="done", nit=1
        )

    monkeypatch.setattr("scipy.optimize.minimize", fake_minimize)
    result = optimize_kinematic_states(
        model,
        states,
        objective=TrajectoryObjective(w_contact=1),
        budget=SolverBudget(max_iterations=4, max_pair_list_rebuilds=2),
    )
    assert result.converged, result.message
    assert result.pair_list_rebuilds == 1
    assert calls[1][index] * scale[0] == pytest.approx(-0.25, abs=1e-9)


def test_zero_weights_and_null_rotation_do_not_amplify_search_offsets(monkeypatch):
    model, states, index = _two_fragment_path()
    original_contact = optimization._contact_sum
    positions = []

    def capture(model_, objective_, frames, screen, **kwargs):
        if screen is not None:
            positions.append(float(frames[1][2][1, 0]))
        return original_contact(model_, objective_, frames, screen, **kwargs)

    def fake_minimize(fun, x0, **kwargs):
        value = float(fun(x0))
        trial = np.array(x0, copy=True)
        trial[index] += 1.0
        fun(trial)
        return SimpleNamespace(
            x=np.array(x0), fun=value, success=True, message="done", nit=1
        )

    monkeypatch.setattr(optimization, "_contact_sum", capture)
    monkeypatch.setattr("scipy.optimize.minimize", fake_minimize)
    result = optimize_kinematic_states(
        model,
        states,
        objective=TrajectoryObjective(reference_weighting=np.zeros(2), w_contact=1),
    )
    assert result.converged, result.message
    assert 0.0 < positions[2] - positions[1] <= 1.0
    assert result.contact_report["search_offset_scale_min"] >= np.sqrt(
        np.finfo(float).eps
    )
    assert result.contact_report["search_offset_scale_max"] == 1.0


def test_restart_can_improve_infeasible_hard_constraint_uphill(monkeypatch):
    """A feasible endpoint branch can require increasing the path energy."""
    from molcrys_kit.kinematics.constraints import ConstraintKind

    model, (start, middle, _), index = _two_fragment_path()
    displacement = np.zeros(tangent_size(model))
    displacement[index] = 2.0
    end = apply_tangent(model, start, displacement)

    class EndpointBranches:
        name = "endpoint_branches"
        kind = ConstraintKind.EQUALITY
        units = ("A^2",)
        tolerances = (1e-8,)

        def residual(self, model, state):
            x = float(model.forward(state)[1, 0]) - 6.0
            return np.array([x * (x - 2.0)])

        def labels(self):
            return ("branch",)

    calls = []

    def fake_minimize(fun, x0, **kwargs):
        calls.append(np.array(x0, copy=True))
        if len(calls) == 1:
            trial = np.array(x0, copy=True)
            trial[index] += 100.0
            fun(trial)
            raise AssertionError("uncovered trial was evaluated")
        return SimpleNamespace(
            x=np.array(x0), fun=fun(x0), success=True, message="done", nit=1
        )

    monkeypatch.setattr("scipy.optimize.minimize", fake_minimize)
    result = optimize_kinematic_states(
        model,
        (start, middle, end),
        constraints=(EndpointBranches(),),
        objective=TrajectoryObjective(w_contact=1),
        budget=SolverBudget(max_iterations=4, max_pair_list_rebuilds=2),
    )
    assert len(calls) == 3
    np.testing.assert_array_equal(calls[2], calls[1])
    assert result.contact_report["constraint_precision_refinements"] == 1
    assert result.pair_list_rebuilds == 1
    assert result.final_value > result.initial_value
    assert model.forward(result.states[1])[1, 0] > 7.0
    assert result.status is SolverStatus.INFEASIBLE_CONSTRAINTS
