"""Generic continuation corrects and independently checks new samples."""

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.kinematics import FixedAtomsConstraint, KinematicModel, tangent_slices
from molcrys_kit.kinematics.continuation import (
    ContinuationError,
    ContinuationPath,
    plan_kinematic_continuation,
    resample_continuation,
)
from molcrys_kit.kinematics.observables import AtomPosition
from molcrys_kit.kinematics.errors import KinematicError
from molcrys_kit.kinematics.schedules import ObservableSchedule
from molcrys_kit.kinematics.solver import IKProblem, IKStatus, solve_kinematic_ik
from molcrys_kit.kinematics.tasks import ObservableTarget
from molcrys_kit.operations import ArcLengthSchedule, UniformProgressSampling, path_to_ase_images
from molcrys_kit.operations.kinematic_path import (
    optimize_kinematic_path,
    resample_kinematic_path,
)
from molcrys_kit.structures.crystal import MolecularCrystal


def position_problem(*, frozen=False):
    model = KinematicModel.from_structure(Atoms("C", positions=[[1.0, 0.0, 0.0]]))
    observable = AtomPosition(model.atom_ids[0])
    root = tangent_slices(model)[f"root:{model.layout.roots[0].body_id}"]
    active = () if frozen else tuple(range(root.start + 3, root.start + 6))
    task = ObservableTarget(observable, [1.0, 0.0, 0.0], tolerance=1e-8, mode="hard")
    problem = IKProblem(
        model, model.reference_state(), tasks=(task,), active_dofs=active
    )
    schedule = ObservableSchedule(
        observable, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], method="arc"
    )
    return problem, schedule


def test_exports_correct_off_grid_samples_and_propagate_typed_ik_failure(monkeypatch):
    problem, schedule = position_problem()
    path = plan_kinematic_continuation(problem, schedule, n_images=2).path
    assert path is not None
    arc = ArcLengthSchedule((0., 0.25, 0.5, 0.75, 1.), np.pi / 2, 0., 0.)
    for sampling in (UniformProgressSampling(5), arc):
        images = path_to_ase_images(path, sampling=sampling)
        assert [image.info["path_sampling"]["source_index"] for image in images] == [0, None, None, None, 1]
        assert [image.info.get("kinematic_node_role") for image in images] == ["output", None, None, None, "output"]
        for image, progress in zip(images, arc.s_grid, strict=True):
            np.testing.assert_allclose(image.positions[0], schedule.value(progress), atol=1e-8)

    failed = replace(path.reports[0], status=IKStatus.TARGET_NOT_REACHED)
    monkeypatch.setattr("molcrys_kit.kinematics.solver.solve_kinematic_ik", lambda problem: failed)
    for sampling in (UniformProgressSampling(5), arc):
        with pytest.raises(ContinuationError) as caught:
            path_to_ase_images(path, sampling=sampling)
        assert caught.value.progress == 0.25
        assert caught.value.result is failed


def test_predictor_corrector_and_queries_reach_each_scheduled_target():
    problem, schedule = position_problem()
    result = plan_kinematic_continuation(problem, schedule, n_images=3)
    assert result.accepted and result.path is not None
    path = result.path
    assert path.n_frames == 3
    assert path.provenance["certificate"] == "sampled"
    for index, value in enumerate(path.lambdas):
        assert np.allclose(
            path.model.forward(path.states[index])[0], schedule.value(value), atol=1e-8
        )
    off_grid = path.evaluate(0.25)
    assert np.allclose(path.model.forward(off_grid)[0], schedule.value(0.25), atol=1e-8)
    report = validate_kinematic_path(path)
    assert report.accepted and report.check("scheduled_targets").passed


def test_resampling_corrects_new_nodes_and_can_request_exact_image_count():
    problem, schedule = position_problem()
    path = plan_kinematic_continuation(problem, schedule, n_images=5).path
    assert path is not None
    exact = resample_kinematic_path(path, n_images=4, preserve_knots=False)
    assert isinstance(exact, ContinuationPath)
    assert exact.n_frames == 4
    assert exact.provenance["requested_frame_count"] == 4
    for state, progress in zip(exact.states, exact.lambdas):
        assert np.allclose(
            exact.model.forward(state)[0], schedule.value(progress), atol=1e-8
        )
    preserved = resample_continuation(path, n_images=4, preserve_knots=True)
    assert preserved.n_frames == 7
    assert preserved.provenance["stored_frame_count"] == 7


def test_explicit_image_count_and_progress_must_agree():
    problem, schedule = position_problem()
    with pytest.raises(KinematicError, match="must match"):
        plan_kinematic_continuation(
            problem, schedule, n_images=5, progress=[0.0, 0.5, 1.0]
        )
    path = plan_kinematic_continuation(problem, schedule, progress=[0.0, 0.5, 1.0]).path
    assert path is not None and path.n_frames == 3
    with pytest.raises(KinematicError, match="must match"):
        resample_continuation(
            path, n_images=7, progress=[0.0, 1.0], preserve_knots=False
        )
    with pytest.raises(KinematicError, match="must match"):
        resample_kinematic_path(
            path, n_images=7, schedule=[0.0, 1.0], preserve_knots=False
        )


def test_independent_validation_does_not_trust_cached_solver_reports():
    problem, schedule = position_problem()
    path = plan_kinematic_continuation(problem, schedule, n_images=3).path
    assert path is not None
    corrupted = replace(path, states=(path.states[0], path.states[0], path.states[2]))
    report = validate_kinematic_path(corrupted)
    assert not report.accepted
    assert not report.check("scheduled_targets").passed
    with pytest.raises(KinematicError, match="differs from its solver report"):
        resample_continuation(corrupted, n_images=3)


def test_validator_rechecks_every_hard_task_not_only_the_scheduled_one():
    crystal = MolecularCrystal(
        np.diag([20.0] * 3),
        [Atoms("C", positions=[[0, 0, 0]]), Atoms("C", positions=[[5, 0, 0]])],
    )
    model = KinematicModel.from_structure(crystal)
    first = AtomPosition(model.atom_ids[0])
    second = AtomPosition(model.atom_ids[1])
    tasks = (
        ObservableTarget(first, [0, 0, 0], mode="hard"),
        ObservableTarget(second, [5, 0, 0], mode="hard", name="held_b"),
    )
    problem = IKProblem(model, model.reference_state(), tasks=tasks, active_dofs=())
    schedule = ObservableSchedule(first, [0, 0, 0], [0, 0, 0])
    path = plan_kinematic_continuation(problem, schedule, n_images=3).path
    assert path is not None
    values = path.states[1].as_array()
    block = model.layout.slice_for(f"root:{model.layout.roots[1].body_id}")
    values[block.start + 4] += 0.05
    corrupted = replace(
        path, states=(path.states[0], model.state_from_array(values), path.states[2])
    )
    report = validate_kinematic_path(corrupted)
    assert not report.accepted
    assert not report.check("scheduled_targets").passed
    assert "held_b" in report.check("scheduled_targets").detail


def test_unreachable_scheduled_target_returns_a_typed_incomplete_result():
    problem, schedule = position_problem(frozen=True)
    result = plan_kinematic_continuation(problem, schedule, n_images=3)
    assert not result.accepted
    assert result.path is None
    assert result.failed_index == 1
    assert len(result.reports) == 2
    assert result.reports[-1].status.value in {"target_not_reached", "budget_exhausted"}


@pytest.mark.parametrize("mode", ["soft", "diagnostic"])
def test_continuation_never_labels_a_nonhard_schedule_as_achieved(mode):
    problem, schedule = position_problem(frozen=True)
    problem = replace(problem, tasks=(replace(problem.tasks[0], mode=mode),))
    with pytest.raises(KinematicError, match="must be hard"):
        plan_kinematic_continuation(problem, schedule, n_images=3)


def test_validator_rejects_a_forged_nonhard_schedule():
    problem, schedule = position_problem()
    path = plan_kinematic_continuation(problem, schedule, n_images=3).path
    assert path is not None
    forged = replace(
        path,
        problem=replace(problem, tasks=(replace(problem.tasks[0], mode="diagnostic"),)),
    )
    report = validate_kinematic_path(forged)
    assert not report.accepted
    assert not report.check("scheduled_targets").passed


def test_optimizer_refuses_to_drop_a_continuation_schedule():
    problem, schedule = position_problem()
    path = plan_kinematic_continuation(problem, schedule, n_images=3).path
    assert path is not None
    with pytest.raises(KinematicError, match="cannot enforce.*target schedule"):
        optimize_kinematic_path(path)


def test_problem_snapshots_caller_lists_and_cached_nodes_recheck_model_invariants():
    problem, schedule = position_problem()
    extra = []
    problem = replace(problem, constraints=extra)
    path = plan_kinematic_continuation(problem, schedule, n_images=3).path
    assert path is not None
    anchor = FixedAtomsConstraint(atom_ids=(problem.model.atom_ids[0],), tolerance=1e-6)
    extra.append(anchor)
    assert path.problem.constraints == ()
    assert np.allclose(
        problem.model.forward(path.evaluate(1.0))[0], schedule.value(1.0)
    )
    problem.model.invariants = (anchor,)
    with pytest.raises(KinematicError, match="violates a hard constraint"):
        path.evaluate(1.0)
    assert not validate_kinematic_path(path).accepted


@pytest.mark.parametrize("source", ["model", "problem", "path"])
def test_off_grid_and_resampling_enforce_every_carried_hard_constraint(source):
    problem, original = position_problem()
    schedule = ObservableSchedule(
        original.observable,
        original.start,
        original.start,
        waypoints=(original.stop,),
    )
    path = plan_kinematic_continuation(problem, schedule, n_images=2).path
    assert path is not None
    anchor = FixedAtomsConstraint(atom_ids=(problem.model.atom_ids[0],), tolerance=1e-7)
    if source == "model":
        problem.model.invariants = (anchor,)
    elif source == "problem":
        path = replace(path, problem=replace(problem, constraints=(anchor,)))
    else:
        path = replace(path, constraints=(anchor,))

    # Both cached endpoints are valid; the scheduled waypoint is incompatible.
    assert path.evaluate_result(0.0).accepted
    assert path.evaluate_result(1.0).accepted
    assert not path.evaluate_result(0.5).accepted
    with pytest.raises(ContinuationError):
        path.evaluate(0.5)
    with pytest.raises(ContinuationError):
        resample_continuation(path, n_images=3)
    with pytest.raises(ContinuationError):
        resample_kinematic_path(path, n_images=3)


def test_cached_nodes_recheck_constraints_carried_by_the_path():
    problem, schedule = position_problem()
    path = plan_kinematic_continuation(problem, schedule, n_images=2).path
    assert path is not None
    wrong_anchor = FixedAtomsConstraint(
        atom_ids=(problem.model.atom_ids[0],),
        tolerance=1e-7,
        targets=np.array([[10.0, 0.0, 0.0]]),
    )
    path = replace(path, constraints=(wrong_anchor,))
    with pytest.raises(KinematicError, match="violates a hard constraint"):
        path.evaluate_result(0.0)
    with pytest.raises(KinematicError, match="violates a hard constraint"):
        resample_continuation(path, n_images=3)


def test_continuation_snapshots_the_caller_constraint_list():
    problem, schedule = position_problem()
    original = plan_kinematic_continuation(problem, schedule, n_images=2).path
    assert original is not None
    constraints = []
    path = replace(original, constraints=constraints)
    constraints.append(
        FixedAtomsConstraint(atom_ids=(problem.model.atom_ids[0],), tolerance=1e-7)
    )
    assert path.constraints == ()
    assert path.evaluate_result(0.5).accepted


def test_soft_objective_totals_include_all_tasks_with_the_same_name():
    problem, schedule = position_problem()
    observable = schedule.observable
    targets = (
        ObservableTarget(observable, [1.0, 0.0, 0.0], mode="soft", name="same"),
        ObservableTarget(observable, [-1.0, 0.0, 0.0], mode="soft", name="same"),
    )
    result = solve_kinematic_ik(replace(problem, tasks=(), objectives=targets))
    assert result.accepted
    assert result.objective_values["same"] == pytest.approx(
        sum(report.objective for report in result.task_reports)
    )
