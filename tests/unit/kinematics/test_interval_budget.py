"""Budget, contact evidence, and derivative contracts for interval optimisation."""

import numpy as np
import pytest
from ase import Atoms
from ase.geometry import find_mic

from molcrys_kit.analysis.path_diagnostics import IntervalSampling, validate_kinematic_path
from molcrys_kit.kinematics import (
    CellPolicy,
    ContactPolicy,
    DecompositionPolicy,
    DistanceConstraint,
    FlexibilityPolicy,
    KinematicModel,
    SolverBudget,
    apply_tangent,
    constraints_satisfied,
    current_lattice,
    tangent_size,
    tangent_slices,
)
from molcrys_kit.kinematics._contact_objective import (
    _Pair, _cartesian_chord_minima, _chord_gauge, _chord_gradient_rows, _distance_gradient_rows,
    _pair_distance, _pair_energy, contact_energy_gradient,
)
from molcrys_kit.kinematics.forward import _build_context
from molcrys_kit.kinematics.optimize import SolverStatus, TrajectoryObjective
from molcrys_kit.operations import IntervalContactOptions, KinematicPath, optimize_kinematic_path, path_from_states
from molcrys_kit.operations.kinematic_interval import (
    _IntervalScan, _VolumeGuard, _known_witnesses_can_improve, _linear_contact_system, _pullback,
    _restoration_loss, _scan_detail,
)
from molcrys_kit.operations.kinematic_path import _interpolate_slots
from molcrys_kit.structures.crystal import MolecularCrystal


def _crossing(height, *, periodic=False):
    lattice = np.array([[12., 0., 0.], [2., 12., 0.], [-1., 1., 12.]])
    molecules = [Atoms("C", positions=[[0., 0., 0.]]), Atoms("C", positions=[[-2., height, 0.]])]
    if periodic:
        molecules.extend([Atoms("C", positions=[[0., 5., 0.]]), Atoms("C", positions=[[-2., 5. + height, 0.]])])
    model = KinematicModel.from_structure(
        MolecularCrystal(lattice, molecules, pbc=(periodic,) * 3), cell=CellPolicy() if periodic else None,
    )
    slices = tangent_slices(model)
    pair_ids = [(model.atom_ids[0], model.atom_ids[1])]
    if periodic:
        pair_ids.append((model.atom_ids[2], model.atom_ids[3]))
    policy = ContactPolicy(default_min_separation_A=.1, pair_thresholds=dict.fromkeys(pair_ids, 1.))
    states = []
    for dx, shear in zip([0., .8, 3.2, 4.], [0., -.04, .04, .08], strict=True):
        offset = np.zeros(tangent_size(model))
        for root in model.layout.roots[1::2]:
            offset[slices[f"root:{root.body_id}"].start + 3] = dx / lattice[0, 0] if periodic else dx
        if periodic:
            offset[slices["cell"].start + 3] = shear
        states.append(apply_tangent(model, model.reference_state(), offset))
    return path_from_states(model, states, lambdas=[0., .2, .8, 1.], contact_policy=policy)


@pytest.mark.parametrize("budget", [SolverBudget(), SolverBudget(max_wall_seconds=0.)])
@pytest.mark.parametrize("feasibility_only", [False, True])
def test_interval_scan_budget_stops_before_inner_solve(monkeypatch, budget, feasibility_only):
    path = _crossing(.4)

    def unexpected(*args, **kwargs):
        pytest.fail("an exhausted scan cannot start an inner solve")

    monkeypatch.setattr("molcrys_kit.operations.kinematic_interval.optimize_kinematic_states", unexpected)
    result = optimize_kinematic_path(
        path, budget=budget,
        interval_contacts=IntervalContactOptions(.1, max_evaluations=1, feasibility_only=feasibility_only),
    )
    report = result.solver.contact_report["interval_contacts"]
    expected = "wall_clock" if budget.max_wall_seconds == 0 else "sample_budget"
    assert result.solver.status is SolverStatus.BUDGET_EXHAUSTED
    assert result.path.states == path.states
    assert report["status"] == "incomplete"
    assert report["evaluations"] == (0 if expected == "wall_clock" else 1)
    assert report["unfinished_intervals"] == dict.fromkeys(range(3), expected)
    assert report["max_sample_gap"] > report["max_step"]


@pytest.mark.parametrize("feasibility_only", [False, True])
def test_off_node_coincidence_refuses_zero_separating_gradient(feasibility_only):
    path = _crossing(0.)
    result = optimize_kinematic_path(path, interval_contacts=IntervalContactOptions(.1, feasibility_only=feasibility_only))
    detail = result.solver.contact_report["interval_contacts"]
    assert result.solver.status is SolverStatus.MODEL_INADEQUATE
    assert result.solver.iterations == 0
    assert result.path.states == path.states
    assert detail["status"] == "coincident_contact"
    assert detail["coincident_contact"]["distance_A"] < 1e-7


def test_restoration_refuses_an_off_node_bond_violation():
    path = _crossing(.4)
    guard = DistanceConstraint(*path.model.atom_ids, tolerance=0., bounds=(1., 3.), name="bond")
    assert all(constraints_satisfied(path.model, state, [guard]) for state in path.states)
    result = optimize_kinematic_path(
        path, objective=TrajectoryObjective(contact_policy=ContactPolicy(.1)),
        constraints=[guard],
        interval_contacts=IntervalContactOptions(.1, feasibility_only=True),
    )
    detail = result.solver.contact_report["interval_contacts"]
    assert result.solver.status is SolverStatus.INFEASIBLE_CONSTRAINTS
    assert result.path.states == path.states
    failures = detail["sampled_distance_guards"]["failures"]
    assert any(row["name"] == "bond" and .2 < row["progress"] < .8 for row in failures)


def test_volume_guard_preserves_shape_and_bounds_the_interpolated_curve():
    path = _crossing(1.5, periodic=True)
    model = path.model
    high = np.zeros(tangent_size(model))
    high[tangent_slices(model)["cell"]] = [.027, .020, .020, .016, 0., 0.]
    candidate = apply_tangent(model, model.reference_state(), high)
    guard = _VolumeGuard(model, (.96, 1.03))
    projected = guard.retract(candidate, candidate)
    assert guard.trace(projected) == pytest.approx(np.log(1.03))
    assert model.cell_chart.strain_norm(projected.values[guard.cell]) <= model.cell_chart.max_strain
    assert not np.isclose(projected.values[guard.cell][3], 0.)
    seeded = path_from_states(
        model, (path.start, projected, path.stop), contact_policy=path.contact_policy,
    )
    settings = IntervalContactOptions(.1, feasibility_only=True, volume_ratio_bounds=(.96, 1.03))
    solved = optimize_kinematic_path(seeded, interval_contacts=settings)
    report = solved.solver.contact_report["interval_contacts"]["volume_guard"]
    assert report["curve_ratio_range"] == pytest.approx([1., 1.03])
    reference = np.linalg.det(model.view.lattice)
    ratios = [np.linalg.det(current_lattice(model, solved.path.evaluate(s)))/reference
              for s in np.linspace(0, 1, 31)]
    assert max(ratios) == pytest.approx(1.03)
    assert solved.path.start is seeded.start and solved.path.stop is seeded.stop


def test_known_contact_lower_bound_rejects_a_worse_trial_without_a_shell_scan():
    path = _crossing(.4)
    scanner = _IntervalScan(
        path.contact_policy.bind(path.model), IntervalContactOptions(.1, feasibility_only=True), np.inf
    )
    scanner.free_frames = frozenset((1, 2))
    scanner.scan(path)
    before = _restoration_loss(scanner)
    evaluations = scanner.evaluations
    root = tangent_slices(path.model)[f"root:{path.model.layout.roots[1].body_id}"]
    step = np.zeros(tangent_size(path.model))
    step[root.start + 4] = -.2
    states = list(path.states)
    for index in scanner.free_frames:
        states[index] = apply_tangent(path.model, states[index], step)
    worse = path_from_states(path.model, tuple(states), lambdas=path.lambdas, contact_policy=path.contact_policy)
    assert not _known_witnesses_can_improve(worse, scanner, before)
    assert scanner.evaluations == evaluations


def test_coarse_probe_phase_reserves_and_checks_all_final_probes(monkeypatch):
    path = _crossing(.4)
    probes = (.071, .173, .379, .627, .83, .931)
    seen = []
    evaluate = KinematicPath.evaluate

    def record(self, progress):
        seen.append(progress)
        return evaluate(self, progress)

    monkeypatch.setattr(KinematicPath, "evaluate", record)
    options = IntervalContactOptions(
        .1, max_evaluations=170, feasibility_only=True, probe_progress=probes, trial_probe_stride=3,
    )
    result = optimize_kinematic_path(path, interval_contacts=options)
    detail = result.solver.contact_report["interval_contacts"]
    phases = detail["restoration_probe_phases"]
    assert [phase["stride"] for phase in phases] == [3, 1]
    assert [phase["objective_regime"] for phase in phases] == ["coarse_probes", "full_probes"]
    assert set(probes) <= set(seen)
    assert detail["coverage_complete"]
    assert detail["evaluations"] == sum(phase["evaluations"] for phase in phases) <= options.max_evaluations
    assert sum(phase["cycles"] for phase in phases) <= options.max_cycles
    assert phases[0]["reserved_full_scan_evaluations"] >= len(probes)
    coarse_loss = phases[0]["loss_A2"]
    full_loss = phases[1]["loss_A2"]
    expected_history = list(coarse_loss)
    if expected_history and full_loss and expected_history[-1] == full_loss[0]:
        expected_history.extend(full_loss[1:])
    else:
        expected_history.extend(full_loss)
    # Analytic seed loss: (1 A threshold + 0.005 A clearance - 0.4 A seed distance)^2.
    assert result.solver.initial_value == pytest.approx(0.366025, abs=1e-6)
    assert result.objective_history[0] == pytest.approx(0.366025, abs=1e-6)
    assert list(result.objective_history) == expected_history
    assert detail["restoration_loss_A2"] == expected_history
    # The restoration search is an internal detail; its exact cycle count and
    # round-off floor are not the contract. What must hold is feasibility.
    assert result.solver.status is SolverStatus.CONVERGED
    assert result.path.start is path.start and result.path.stop is path.stop
    assert 1 <= result.iterations == detail["restoration_cycles"] <= options.max_cycles
    # Each witness contributes (clearance - margin)^2, so a total loss of at most
    # clearance^2 means no sampled witness has a negative contact margin.
    assert result.objective_history[-1] <= options.clearance_A**2
    assert detail["clearance_target_reached"]
    # Independent revalidation of the returned path off the stored nodes.
    threshold = path.contact_policy.pair_thresholds[tuple(path.model.atom_ids[:2])]
    lattice = path.model.view.lattice
    worst = np.inf
    for progress in np.linspace(0., 1., 1001):
        positions = result.path.model.forward(result.path.evaluate(float(progress)))
        _, distance = find_mic(positions[1] - positions[0], lattice, pbc=False)
        worst = min(worst, float(distance))
    assert worst >= threshold
    report = validate_kinematic_path(result.path, interval_sampling=IntervalSampling(.01, 400))
    assert report.accepted


def test_witness_skin_keeps_nonviolating_pairs_as_linear_slack():
    path = _crossing(1.08)
    policy = path.contact_policy.bind(path.model)
    free = (1, 2)
    scanner = _IntervalScan(policy, IntervalContactOptions(.1, feasibility_only=True, witness_skin_A=.1), np.inf)
    scanner.free_frames = frozenset(free)
    reports = scanner.scan(path)
    assert _scan_detail(path.model, scanner, reports)["status"] == "sampled"
    assert _restoration_loss(scanner) == 0.
    _, gaps = _linear_contact_system(path, free, scanner)
    assert gaps.max() == pytest.approx(.005 - .08)


def test_canonical_chord_witness_pulls_back_cell_shear_between_knots():
    path = _crossing(.4, periodic=True)
    model = path.model
    first, second = path.states[1:3]
    policy = path.contact_policy.bind(model)
    pair = _Pair(0, 1, (0, 0, 0))

    def corresponding_minimum(left, right):
        first_frame, last_frame = (
            _chord_gauge(model.forward(state), current_lattice(model, state), "canonical_lower")[0]
            for state in (left, right)
        )
        return next(item for item in _cartesian_chord_minima(model, policy, first_frame, last_frame, {})
                    if item.pair == pair)

    witness = corresponding_minimum(first, second)
    gradient = _chord_gradient_rows(model, first, _build_context(model, first), [witness], "canonical_lower")[0]
    assert 0. < witness.fraction < 1.
    step = np.zeros(tangent_size(model))
    index = tangent_slices(model)["cell"].start+3
    step[index] = 1e-6
    plus = corresponding_minimum(apply_tangent(model, first, step), second).distance
    minus = corresponding_minimum(apply_tangent(model, first, -step), second).distance
    assert (1.-witness.fraction)*gradient[index] == pytest.approx((plus-minus)/2e-6, abs=1e-7)


def test_cartesian_chord_guard_uses_a_complete_budgeted_scan():
    path = _crossing(.4)
    options = IntervalContactOptions(.1, max_evaluations=200, feasibility_only=True, chord_gauge="model")
    result = optimize_kinematic_path(path, interval_contacts=options)
    detail = result.solver.contact_report["interval_contacts"]
    assert detail["coverage_complete"]
    assert detail["cartesian_chords"]["gauge"] == "model"
    assert detail["evaluations"] <= options.max_evaluations
    assert result.path.start is path.start and result.path.stop is path.stop


def test_variable_cell_scan_keeps_multiple_contact_witnesses_and_reports_spacing():
    path = _crossing(.4, periodic=True)
    options = IntervalContactOptions(.1, feasibility_only=True)
    scanner = _IntervalScan(path.contact_policy.bind(path.model), options, np.inf)
    scanner.free_frames = frozenset({1, 2})
    detail = _scan_detail(path.model, scanner, scanner.scan(path))
    assert detail["status"] == "violated"
    assert detail["coverage_complete"]
    assert detail["max_sample_gap"] <= options.max_step + 1e-12
    assert detail["unfinished_intervals"] == {}
    assert detail["certificate_scope"] == "sampled_contacts_only"
    assert {pair.key for pair in scanner.witnesses[1]} == {(0, 1, (0, 0, 0)), (2, 3, (0, 0, 0))}


@pytest.mark.parametrize("angle", [.2, .01])
def test_interval_contact_pullback_matches_rotation_mode_and_cell_finite_differences(angle):
    lattice = np.array([[7., 0., 0.], [1.3, 8., 0.], [.7, -.5, 9.]])
    start = Atoms("C3", positions=[[0., 0., 0.], [1.4, .1, 0.], [2.1, 1.1, .1]], cell=lattice, pbc=True)
    target = start.copy()
    target.positions[2] += [.05, -.02, .03]
    model = KinematicModel.from_structure_pair(
        start, target, flexibility=FlexibilityPolicy(mode="bounded_exact"),
        decomposition=DecompositionPolicy(rotatable_policy="none"), cell=CellPolicy(),
    )
    slices = tangent_slices(model)
    root = slices[f"root:{model.layout.roots[0].body_id}"]
    cell = slices["cell"]
    mode = slices[f"mode:{model.modes[0].mode_id}"]
    shift = np.zeros(tangent_size(model))
    shift[root.start:root.start+3] = [angle, -.2 * angle, .15 * angle]
    shift[cell] = [.01, -.02, .02, .04, -.01, .03]
    shift[mode] = .7
    left = model.reference_state()
    right = apply_tangent(model, left, shift)
    pair = _Pair(0, 2, (1, -1, 0))
    policy = ContactPolicy(default_min_separation_A=20.).bind(model)
    u = .37

    def interpolated(a, b):
        state, _ = _interpolate_slots(model, a, b, u, "shortest")
        return state, model.forward(state), current_lattice(model, state)

    def energy(a, b):
        _, positions, current = interpolated(a, b)
        return _pair_energy(_pair_distance(pair, positions, current), 20.)

    state, positions, current = interpolated(left, right)
    _, upstream = contact_energy_gradient(model, state, positions, current, policy, [pair], variable_cell=True)
    context = _build_context(model, state)
    self_image = _Pair(0, 0, (1, 0, 0))
    rows = _distance_gradient_rows(model, state, context, [pair, self_image])
    for individual, row in zip((pair, self_image), rows, strict=True):
        _, expected = contact_energy_gradient(
            model, state, positions, current, policy, [individual], variable_cell=True
        )
        gap = 20. - _pair_distance(individual, positions, current)
        np.testing.assert_allclose(row, expected/(-2*gap), atol=1e-11)
    gradients = _pullback(model, left, right, u, upstream)
    for endpoint in range(2):
        for index in (*range(root.start, root.stop), *range(cell.start, cell.stop), mode.start):
            tangent = np.zeros(tangent_size(model))
            tangent[index] = 1e-6
            plus = [left, right]
            minus = [left, right]
            plus[endpoint] = apply_tangent(model, plus[endpoint], tangent)
            minus[endpoint] = apply_tangent(model, minus[endpoint], -tangent)
            numeric = (energy(*plus) - energy(*minus)) / (2e-6)
            assert gradients[endpoint][index] == pytest.approx(numeric, abs=1e-5)
