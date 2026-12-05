"""Sample the path itself, including intervals whose stored nodes are clear."""

import json

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis import IntervalSampling, validate_kinematic_path
from molcrys_kit.kinematics import (
    AtomPosition,
    CellPolicy,
    ContactPolicy,
    IKProblem,
    KinematicError,
    KinematicModel,
    ObservableSchedule,
    ObservableTarget,
    apply_tangent,
    plan_kinematic_continuation,
    tangent_size,
    tangent_slices,
)
from molcrys_kit.operations import IntervalContactOptions, KinematicPath, optimize_kinematic_path, path_from_states, path_to_ase_images
from molcrys_kit.operations.kinematic_interval import _IntervalScan
from molcrys_kit.structures.crystal import MolecularCrystal


def _translating_pair(height):
    crystal = MolecularCrystal(
        np.diag([20.0] * 3),
        [Atoms("C", positions=[[0, 0, 0]]), Atoms("C", positions=[[-2, height, 0]])],
        pbc=(False, False, False),
    )
    model = KinematicModel.from_structure(crystal)
    reference = model.reference_state()
    body = model.layout.roots[1].body_id
    translation = tangent_slices(model)[f"root:{body}"].start + 3
    states = []
    for x in (-2.0, -1.2, 1.2, 2.0):
        step = np.zeros(tangent_size(model))
        step[translation] = x + 2.0
        states.append(apply_tangent(model, reference, step))
    return path_from_states(
        model,
        states,
        lambdas=[0.0, 0.2, 0.8, 1.0],
        contact_policy=ContactPolicy(
            default_min_separation_A=0.2,
            pair_thresholds={model.atom_ids: 1.0},
        ),
    )


def test_interval_contact_finds_a_crossing_and_keeps_output_nodes(monkeypatch):
    path = _translating_pair(0.4)
    evaluate = KinematicPath.evaluate
    calls = []

    def record(path, progress):
        calls.append(progress)
        return evaluate(path, progress)

    monkeypatch.setattr(KinematicPath, "evaluate", record)
    coarse = validate_kinematic_path(path)
    assert coarse.accepted and not calls
    assert "interval_sampling" not in coarse.to_dict()

    report = validate_kinematic_path(path, interval_sampling=IntervalSampling(0.2, 7))
    sampling = report.to_dict()["interval_sampling"]
    assert not report.accepted and report.status == "invalid"
    assert report.certificate == "sampled" and report.n_frames == 4
    assert not report.check("interval_contact").passed
    assert sampling["coverage_complete"] and sampling["evaluations"] == len(calls) == 5
    worst = sampling["worst_contact"]
    assert worst["progress"] == 0.5 and worst["interval_index"] == 1
    assert worst["atom_ids"] == path.model.atom_ids
    assert worst["image"] == (0, 0, 0)
    assert worst["distance_A"] == pytest.approx(0.4)
    assert worst["threshold_A"] == pytest.approx(1.0)
    assert len(path_to_ase_images(path)) == 4
    json.dumps(sampling, allow_nan=False)


@pytest.mark.parametrize("feasibility_only", [False, True])
def test_interval_active_set_repairs_crossing_with_unchanged_endpoints(feasibility_only):
    path = _translating_pair(0.4)
    result = optimize_kinematic_path(path, interval_contacts=IntervalContactOptions(max_step=.08, feasibility_only=feasibility_only))
    report = result.solver.contact_report["interval_contacts"]
    assert report["active_contacts"] > 0
    assert report["status"] == "sampled"
    assert validate_kinematic_path(result.path, interval_sampling=IntervalSampling(.02, 200)).accepted
    assert result.path.start is path.start and result.path.stop is path.stop


def test_restoration_uses_contact_targets_after_a_flat_hinge_step(monkeypatch):
    from molcrys_kit.operations import kinematic_interval

    path = _translating_pair(0.4)

    def flat_step(matrix, gaps, seed, free, scanner):
        return np.zeros(matrix.shape[1])

    monkeypatch.setattr(kinematic_interval, "_hinge_step", flat_step)
    options = IntervalContactOptions(max_step=.08, max_evaluations=200, feasibility_only=True)
    result = optimize_kinematic_path(path, interval_contacts=options)
    detail = result.solver.contact_report["interval_contacts"]
    assert result.solver.converged
    assert set(detail["accepted_step_models"]) == {"target"}
    assert detail["rejected_trials"]["contact_loss"] == 4
    assert detail["evaluations"] <= options.max_evaluations
    assert result.path.start is path.start and result.path.stop is path.stop


def test_interval_scan_invalidates_only_segments_touching_a_changed_node():
    path = _translating_pair(0.4)
    scanner = _IntervalScan(path.contact_policy.bind(path.model), IntervalContactOptions(.2), np.inf)
    scanner.scan(path)
    displacement = np.zeros(tangent_size(path.model))
    displacement[3] = .06
    states = list(path.states)
    states[1] = apply_tangent(path.model, states[1], displacement)
    scanner.scan(path_from_states(path.model, states, lambdas=path.lambdas))
    assert scanner.rescanned == [(0, 1, 2), (0, 1)]


def test_restoration_does_not_require_extra_clearance_at_frozen_nodes():
    clear = _translating_pair(1.001)
    result = optimize_kinematic_path(clear, free_frames=(), interval_contacts=IntervalContactOptions(
        max_step=.1, feasibility_only=True, clearance_A=.02))
    report = result.solver.contact_report["interval_contacts"]
    assert report["status"] == "sampled"
    assert report["clearance_target_reached"]
    assert result.path.states == clear.states


def test_interval_scanner_also_evaluates_explicit_probe_progress(monkeypatch):
    path = _translating_pair(.4)
    evaluate = KinematicPath.evaluate
    seen = []

    def record(self, progress):
        seen.append(progress)
        return evaluate(self, progress)

    monkeypatch.setattr(KinematicPath, "evaluate", record)
    scanner = _IntervalScan(path.contact_policy.bind(path.model),
                           IntervalContactOptions(.2, probe_progress=(.321, .654)), np.inf)
    scanner.scan(path)
    assert {.321, .654} <= set(seen)


@pytest.mark.parametrize("height, status", [(0.4, "invalid"), (1.4, "incomplete")])
def test_spent_budget_preserves_witnesses_and_names_unchecked_intervals(height, status):
    path = _translating_pair(height)
    report = validate_kinematic_path(path, interval_sampling=IntervalSampling(0.2, 1))
    sampling = report.provenance["interval_sampling"]
    assert not report.accepted and report.status == status
    assert not sampling["coverage_complete"] and sampling["evaluations"] == 1
    assert sampling["sampled_progress"] == [0.5]
    assert [row["interval_index"] for row in sampling["unchecked_intervals"]] == [
        0,
        1,
        2,
    ]
    assert sampling["worst_contact"]["distance_A"] == pytest.approx(height)


def test_failed_native_evaluation_is_incomplete(monkeypatch):
    path = _translating_pair(1.4)
    evaluate = KinematicPath.evaluate

    def fail_at_middle(path, progress):
        if progress == 0.5:
            raise KinematicError("correction failed")
        return evaluate(path, progress)

    monkeypatch.setattr(KinematicPath, "evaluate", fail_at_middle)
    report = validate_kinematic_path(path, interval_sampling=IntervalSampling(0.2, 7))
    sampling = report.provenance["interval_sampling"]
    assert report.status == "incomplete" and not report.accepted
    assert sampling["evaluations"] == 5 and 0.5 not in sampling["sampled_progress"]
    assert sampling["unchecked_intervals"][0]["interval_index"] == 1
    assert sampling["evaluation_failures"] == [
        {
            "interval_index": 1,
            "progress": 0.5,
            "reason": "KinematicError: correction failed",
        }
    ]


def test_interval_contact_uses_current_cell_for_periodic_self_images():
    crystal = MolecularCrystal(
        np.diag([3.99, 20.0, 20.0]),
        [Atoms("C", positions=[[0, 0, 0]])],
        pbc=(True, False, False),
    )
    model = KinematicModel.from_structure(crystal, cell=CellPolicy(max_strain=0.2))
    reference = model.reference_state()
    step = np.zeros(tangent_size(model))
    # Opposite engineering shears give 4.02 A self-images at both ends.
    step[tangent_slices(model)["cell"].start + 3] = np.arccosh((4.02 / 3.99) ** 2)
    path = path_from_states(
        model,
        (apply_tangent(model, reference, -step), apply_tangent(model, reference, step)),
        contact_policy=ContactPolicy(default_min_separation_A=4.0),
    )
    assert validate_kinematic_path(path).accepted
    report = validate_kinematic_path(path, interval_sampling=IntervalSampling(0.5, 1))
    witness = report.provenance["interval_sampling"]["worst_contact"]
    assert report.status == "invalid" and witness["progress"] == 0.5
    assert witness["image"] in {(-1, 0, 0), (1, 0, 0)}
    assert witness["atom_ids"] == model.atom_ids * 2
    assert witness["distance_A"] == pytest.approx(3.99)
    assert witness["threshold_A"] == 4.0


def test_interval_sampling_accepts_continuation_paths():
    model = KinematicModel.from_structure(Atoms("C", positions=[[0, 0, 0]]))
    atom = AtomPosition(model.atom_ids[0])
    schedule = ObservableSchedule(atom, [0, 0, 0], [0.1, 0, 0])
    problem = IKProblem(
        model,
        model.reference_state(),
        tasks=(ObservableTarget(atom, [0.1, 0, 0]),),
    )
    path = plan_kinematic_continuation(problem, schedule, n_images=2).path
    report = validate_kinematic_path(path, interval_sampling=IntervalSampling(0.5, 1))
    assert report.accepted
    assert report.provenance["interval_sampling"]["sampled_progress"] == [0.5]


@pytest.mark.parametrize(
    "step, count", [(0, 1), (float("nan"), 1), (0.2, True), (0.2, -1)]
)
def test_interval_sampling_rejects_invalid_budgets(step, count):
    with pytest.raises(KinematicError, match="interval"):
        IntervalSampling(step, count)
