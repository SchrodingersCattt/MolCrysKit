"""Adaptive continuation nodes stay sampled and are not a continuous certificate."""

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.constants.config import KINEMATICS_CONTINUATION_MAX_SUBDIVISIONS
from molcrys_kit.kinematics import KinematicModel, tangent_slices
from molcrys_kit.kinematics import solver as ik_solver
from molcrys_kit.kinematics.continuation import (
    plan_kinematic_continuation,
    resample_continuation,
)
from molcrys_kit.kinematics.errors import KinematicError
from molcrys_kit.kinematics.observables import AtomPosition
from molcrys_kit.kinematics.schedules import ObservableSchedule
from molcrys_kit.kinematics.solver import IKProblem
from molcrys_kit.kinematics.tasks import ObservableTarget
from molcrys_kit.operations import UniformIndexSampling, UniformProgressSampling, path_to_ase_images


# Corrector budget of the adaptive scenarios. The coarse failure there comes
# from refuse_wide_corrections, so these tests do not depend on this value.
CORRECTOR_BUDGET = 200


def position_problem(*, frozen=False, max_iterations=200):
    model = KinematicModel.from_structure(Atoms("C", positions=[[1.0, 0.0, 0.0]]))
    observable = AtomPosition(model.atom_ids[0])
    root = tangent_slices(model)[f"root:{model.layout.roots[0].body_id}"]
    active = () if frozen else tuple(range(root.start + 3, root.start + 6))
    task = ObservableTarget(observable, [1.0, 0.0, 0.0], tolerance=1e-8, mode="hard")
    problem = IKProblem(
        model,
        model.reference_state(),
        tasks=(task,),
        active_dofs=active,
        max_iterations=max_iterations,
    )
    schedule = ObservableSchedule(
        observable, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], method="arc"
    )
    return problem, schedule


def refuse_wide_corrections(monkeypatch, schedule):
    """Make every corrector step longer than half the schedule span fail.

    The adaptive tests need a full-span correction that fails while a half-span
    correction succeeds. Instead of relying on the corrector's iteration budget
    landing on that boundary, a correction whose initial guess is farther from
    its target than the half-span chord is solved with no active degrees of
    freedom, which is an honest, unaccepted solver result. The real solver
    handles every other correction with the problem's own budget.
    """
    real = ik_solver.solve_kinematic_ik
    # Half-span chord of the quarter arc (0.765 A); the full span is 1.414 A.
    # The 1e-9 relative allowance only absorbs round-off in the two norms.
    reach = float(np.linalg.norm(schedule.value(0.5) - schedule.value(0.0)))
    refused = []

    def gated(problem):
        start = problem.model.forward(problem.initial_state)[0]
        target = np.asarray(problem.tasks[0].target, dtype=float)
        if np.linalg.norm(target - start) > reach * (1.0 + 1e-9):
            refused.append(target)
            result = real(replace(problem, active_dofs=()))
            assert not result.accepted
            return result
        return real(problem)

    monkeypatch.setattr(ik_solver, "solve_kinematic_ik", gated)
    return refused


def test_default_plan_keeps_image_count_and_sampled_certificate():
    problem, schedule = position_problem()
    n_images = 4
    result = plan_kinematic_continuation(problem, schedule, n_images=n_images)
    assert result.accepted and result.path is not None
    path = result.path
    assert path.n_frames == n_images
    assert path.provenance["certificate"] == "sampled"
    assert path.provenance["continuous_certificate"] is False
    assert path.provenance["method"] == "predictor_corrector"
    assert path.node_roles == ("output",) * n_images
    assert path.provenance["internal_progress"] == ()
    assert "adaptive" not in path.provenance


def test_waypoint_is_an_output_node_with_a_sampled_certificate():
    problem, schedule = position_problem()
    result = plan_kinematic_continuation(
        problem, schedule, progress=(0.0, 1.0), waypoints=(0.5,)
    )
    assert result.accepted and result.path is not None
    path = result.path
    assert path.node_roles == ("output", "waypoint", "output")
    np.testing.assert_allclose(path.lambdas, [0.0, 0.5, 1.0])
    waypoint = path.states[1]
    assert np.allclose(path.model.forward(waypoint)[0], schedule.value(0.5), atol=1e-8)
    assert path.provenance["certificate"] == "sampled"
    assert path.provenance["continuous_certificate"] is False
    assert path.provenance["method"] == "predictor_corrector"
    assert 0.5 in path.provenance["output_progress"]
    assert path.provenance["internal_progress"] == ()

    overlapped = plan_kinematic_continuation(
        problem, schedule, progress=(0.0, 0.5, 1.0), waypoints=(0.5, 0.5)
    ).path
    assert overlapped is not None
    assert overlapped.n_frames == 3
    assert overlapped.node_roles == ("output", "waypoint", "output")


def test_adaptive_subdivision_inserts_an_internal_node(monkeypatch):
    problem, schedule = position_problem(max_iterations=CORRECTOR_BUDGET)
    refused = refuse_wide_corrections(monkeypatch, schedule)
    coarse = plan_kinematic_continuation(problem, schedule, n_images=2)
    assert coarse.path is None and not coarse.accepted
    assert refused

    result = plan_kinematic_continuation(
        problem, schedule, n_images=2, adaptive=True, max_subdivisions=1
    )
    assert result.accepted and result.path is not None
    path = result.path
    assert path.node_roles == ("output", "internal", "output")
    np.testing.assert_allclose(path.lambdas, [0.0, 0.5, 1.0])
    assert path.provenance["method"] == "adaptive_predictor_corrector"
    assert path.provenance["adaptive"] is True
    assert path.provenance["subdivisions_used"] == 1
    assert path.provenance["subdivision_budget"] == 1
    assert path.provenance["certificate"] == "sampled"
    assert path.provenance["continuous_certificate"] is False
    assert path.provenance["internal_progress"] == (0.5,)
    assert path.provenance["output_progress"] == (0.0, 1.0)
    for state, progress, role in zip(path.states, path.lambdas, path.node_roles):
        if role in {"output", "waypoint"}:
            assert np.allclose(
                path.model.forward(state)[0],
                schedule.value(float(progress)),
                atol=1e-8,
            )
    report = validate_kinematic_path(path)
    assert report.accepted
    assert report.certificate == "sampled"
    assert path.provenance["continuous_certificate"] is False
    kept = resample_continuation(path, n_images=2, preserve_knots=True)
    assert kept.node_roles == ("output", "internal", "output")
    assert kept.provenance["certificate"] == "sampled"
    assert kept.provenance["continuous_certificate"] is False
    assert kept.provenance["internal_progress"] == (0.5,)
    from molcrys_kit.operations.kinematic_bridge import path_to_ase_images

    exported = path_to_ase_images(path)
    assert len(exported) == 2
    assert [frame.info["kinematic_node_role"] for frame in exported] == [
        "output",
        "output",
    ]
    assert [frame.info["kinematic_lambda"] for frame in exported] == [0.0, 1.0]
    assert exported[0].info["kinematic_clearance_certificate"] == "sampled"
    assert exported[0].info["kinematic_continuous_certificate"] is False
    stored = path_to_ase_images(path, nodes="stored")
    assert len(stored) == 3
    assert stored[1].info["kinematic_node_role"] == "internal"
    exact = resample_continuation(path, n_images=2, preserve_knots=False)
    assert exact.n_frames == 2
    assert "internal" not in exact.node_roles


def test_sampled_continuation_exports_keep_source_roles_and_full_path_report(
    monkeypatch,
):
    problem, schedule = position_problem(max_iterations=CORRECTOR_BUDGET)
    refused = refuse_wide_corrections(monkeypatch, schedule)
    result = plan_kinematic_continuation(
        problem, schedule, n_images=2, adaptive=True, max_subdivisions=1
    )
    path = result.path
    assert path is not None
    assert refused and path.node_roles == ("output", "internal", "output")
    baseline = validate_kinematic_path(path)
    reports, roles = path.reports, path.node_roles

    thinned = path_to_ase_images(path, sampling=UniformIndexSampling(2))
    assert [frame.info["kinematic_frame_index"] for frame in thinned] == [0, 2]
    assert [frame.info["kinematic_node_role"] for frame in thinned] == ["output", "output"]
    assert thinned[0].info["path_sampling"]["eligible_frame_count"] == 2
    assert thinned[0].info["path_sampling"]["stored_frame_count"] == 3
    with pytest.raises(KinematicError, match="3 output images from 2 eligible frames"):
        path_to_ase_images(path, sampling=UniformIndexSampling(3))
    stored = path_to_ase_images(path, nodes="stored", sampling=UniformIndexSampling(3))
    assert stored[1].info["kinematic_node_role"] == "internal"

    assert result.accepted and path.node_roles is roles and path.reports is reports
    assert validate_kinematic_path(path) == baseline


def test_sampled_export_checks_required_waypoints():
    problem, schedule = position_problem()
    path = plan_kinematic_continuation(problem, schedule, n_images=2, waypoints=(0.5,)).path
    assert path is not None
    for strategy in (UniformIndexSampling, UniformProgressSampling):
        thinned = path_to_ase_images(path, sampling=strategy(2))
        assert thinned[0].info["path_sampling"]["requested_frame_count"] == 2
        assert thinned[0].info["path_sampling"]["eligible_frame_count"] == 3
        with pytest.raises(KinematicError, match="omits required waypoints"):
            path_to_ase_images(path, sampling=strategy(2), require_waypoints=True)
        kept = path_to_ase_images(path, sampling=strategy(3), require_waypoints=True)
        assert kept[1].info["kinematic_node_role"] == "waypoint"


def test_crystal_export_keeps_waypoints_and_drops_internal_nodes(monkeypatch):
    from molcrys_kit.operations.kinematic_bridge import crystal_frames_from_path
    from molcrys_kit.structures.crystal import MolecularCrystal

    crystal = MolecularCrystal(
        np.eye(3) * 20.0,
        [Atoms("C", positions=[[1.0, 0.0, 0.0]])],
        pbc=(False, False, False),
    )
    model = KinematicModel.from_structure(crystal)
    observable = AtomPosition(model.atom_ids[0])
    root = tangent_slices(model)[f"root:{model.layout.roots[0].body_id}"]
    task = ObservableTarget(observable, [1.0, 0.0, 0.0], tolerance=1e-8, mode="hard")
    problem = IKProblem(
        model,
        model.reference_state(),
        tasks=(task,),
        active_dofs=tuple(range(root.start + 3, root.start + 6)),
        max_iterations=CORRECTOR_BUDGET,
    )
    schedule = ObservableSchedule(
        observable, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], method="arc"
    )
    refused = refuse_wide_corrections(monkeypatch, schedule)
    adaptive = plan_kinematic_continuation(
        problem, schedule, n_images=2, adaptive=True, max_subdivisions=1
    )
    assert adaptive.path is not None
    assert refused
    assert "internal" in adaptive.path.node_roles
    frames = crystal_frames_from_path(adaptive.path)
    assert len(frames) == 2
    assert [frame.metadata["kinematic_node_role"] for frame in frames] == [
        "output",
        "output",
    ]
    assert frames[0].metadata["kinematic_clearance_certificate"] == "sampled"
    assert frames[0].metadata["kinematic_continuous_certificate"] is False
    stored = crystal_frames_from_path(adaptive.path, nodes="stored")
    assert len(stored) == len(adaptive.path.states)
    report = validate_kinematic_path(adaptive.path)
    assert report.accepted
    assert report.n_frames == len(adaptive.path.states)

    monkeypatch.undo()  # the waypoint plan below uses the unrestricted solver
    problem = replace(problem, max_iterations=200)
    marked = plan_kinematic_continuation(
        problem, schedule, progress=(0.0, 1.0), waypoints=(0.5,)
    )
    assert marked.path is not None
    assert marked.path.provenance["requested_frame_count"] == 3
    assert len(crystal_frames_from_path(marked.path)) == 3


def test_requested_resample_keeps_a_former_internal_knot(monkeypatch):
    """An exact image count that lands on an internal knot is still exported."""
    from molcrys_kit.operations.kinematic_bridge import (
        crystal_frames_from_path,
        path_to_ase_images,
    )
    from molcrys_kit.structures.crystal import MolecularCrystal

    crystal = MolecularCrystal(
        np.eye(3) * 20.0,
        [Atoms("C", positions=[[1.0, 0.0, 0.0]])],
        pbc=(False, False, False),
    )
    model = KinematicModel.from_structure(crystal)
    observable = AtomPosition(model.atom_ids[0])
    root = tangent_slices(model)[f"root:{model.layout.roots[0].body_id}"]
    task = ObservableTarget(observable, [1.0, 0.0, 0.0], tolerance=1e-8, mode="hard")
    problem = IKProblem(
        model,
        model.reference_state(),
        tasks=(task,),
        active_dofs=tuple(range(root.start + 3, root.start + 6)),
        max_iterations=CORRECTOR_BUDGET,
    )
    schedule = ObservableSchedule(
        observable, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], method="arc"
    )
    refused = refuse_wide_corrections(monkeypatch, schedule)
    adaptive = plan_kinematic_continuation(
        problem, schedule, n_images=2, adaptive=True, max_subdivisions=1
    )
    path = adaptive.path
    assert path is not None
    assert refused
    assert path.node_roles == ("output", "internal", "output")
    np.testing.assert_allclose(path.lambdas, [0.0, 0.5, 1.0])

    def exported_count(resampled) -> tuple[int, int]:
        return (
            len(path_to_ase_images(resampled)),
            len(crystal_frames_from_path(resampled)),
        )

    for preserve in (False, True):
        resampled = resample_continuation(path, n_images=3, preserve_knots=preserve)
        assert resampled.n_frames == 3
        assert resampled.node_roles == ("output", "resampled", "output")
        assert 0.5 in resampled.provenance["promoted_internal_progress"]
        assert "internal" not in resampled.node_roles
        assert exported_count(resampled) == (3, 3)
        assert len(path_to_ase_images(resampled, nodes="stored")) == 3
        assert (
            path_to_ase_images(resampled)[1].info["kinematic_clearance_certificate"]
            == "sampled"
        )
        assert (
            path_to_ase_images(resampled)[1].info["kinematic_continuous_certificate"]
            is False
        )

    wider = resample_continuation(path, n_images=4, preserve_knots=False)
    assert wider.node_roles == ("output", "resampled", "resampled", "output")
    assert exported_count(wider) == (4, 4)

    kept = resample_continuation(path, n_images=4, preserve_knots=True)
    assert kept.node_roles == (
        "output",
        "resampled",
        "internal",
        "resampled",
        "output",
    )
    assert exported_count(kept) == (4, 4)
    assert len(path_to_ase_images(kept, nodes="stored")) == 5

    near = resample_continuation(
        path, progress=(0.0, 0.5 + 1e-12, 1.0), preserve_knots=False
    )
    assert near.node_roles[1] == "resampled"
    assert exported_count(near) == (3, 3)

    monkeypatch.undo()  # a single full-span step with the unrestricted solver
    plain = plan_kinematic_continuation(
        replace(problem, max_iterations=200), schedule, n_images=2
    ).path
    assert plain is not None and "internal" not in plain.node_roles
    dense = resample_continuation(plain, n_images=3, preserve_knots=False)
    assert dense.n_frames == 3
    assert exported_count(dense) == (3, 3)


def test_adaptive_default_budget_is_the_solve_node_constant():
    assert KINEMATICS_CONTINUATION_MAX_SUBDIVISIONS == 8
    problem, schedule = position_problem()
    path = plan_kinematic_continuation(
        problem, schedule, n_images=2, adaptive=True
    ).path
    assert path is not None
    assert path.provenance["subdivision_budget"] == 8
    assert path.provenance["subdivisions_used"] == 0
    assert path.provenance["continuous_certificate"] is False
    assert "internal" not in path.node_roles


def test_exhausted_subdivision_budget_is_not_a_continuous_certificate(monkeypatch):
    problem, schedule = position_problem(max_iterations=CORRECTOR_BUDGET)
    refused = refuse_wide_corrections(monkeypatch, schedule)
    coarse = plan_kinematic_continuation(problem, schedule, n_images=2)
    assert coarse.path is None
    assert refused

    result = plan_kinematic_continuation(
        problem, schedule, n_images=2, adaptive=True, max_subdivisions=0
    )
    assert result.path is None
    assert result.accepted is False
    assert "budget" in result.message
    assert "budget 0" in result.message
    assert "not a proof of infeasibility" in result.message
    assert "no continuous clearance certificate" in result.message


@pytest.mark.parametrize("adaptive", [False, True])
def test_a_rejected_prediction_is_retried_from_the_previous_sample(
    monkeypatch, adaptive
):
    """A sample whose tangent prediction fails is solved once more from the last one.

    From the third sample on the corrector starts at a tangent prediction. The
    solver is told to refuse exactly those starts (an honest, unaccepted result
    with no active degrees of freedom), so the only way to converge is the
    documented retry from the previous accepted sample. This pins that
    behaviour without relying on how many iterations a hard problem needs.
    """
    problem, schedule = position_problem(max_iterations=CORRECTOR_BUDGET)
    real = ik_solver.solve_kinematic_ik
    accepted_states = []
    refused_starts, retried_starts = [], []

    def refuse_predictions(sub):
        previous = accepted_states[-1] if accepted_states else None
        is_prediction = len(accepted_states) >= 2 and not np.array_equal(
            sub.initial_state.values, previous.values
        )
        if is_prediction:
            refused_starts.append(sub.initial_state)
            return real(replace(sub, active_dofs=()))
        if len(accepted_states) >= 2:
            retried_starts.append(sub.initial_state)
        result = real(sub)
        if result.accepted:
            accepted_states.append(result.state)
        return result

    monkeypatch.setattr(ik_solver, "solve_kinematic_ik", refuse_predictions)
    result = plan_kinematic_continuation(
        problem, schedule, n_images=5, adaptive=adaptive
    )

    assert result.accepted and result.path is not None
    path = result.path
    # Every prediction after the second sample was refused and then retried
    # from the sample accepted just before it.
    assert len(refused_starts) == path.n_frames - 2
    assert len(retried_starts) == len(refused_starts)
    for start, retry in zip(refused_starts, retried_starts):
        assert not np.array_equal(start.values, retry.values)
    # The retried samples still meet the declared task tolerance.
    for state, progress in zip(path.states, path.lambdas):
        assert np.allclose(
            path.model.forward(state)[0], schedule.value(float(progress)), atol=1e-8
        )
    assert validate_kinematic_path(path).accepted


@pytest.mark.parametrize("waypoint", [0.0, 1.5, True])
def test_invalid_waypoint_raises(waypoint):
    problem, schedule = position_problem()
    with pytest.raises(KinematicError):
        plan_kinematic_continuation(
            problem, schedule, progress=(0.0, 1.0), waypoints=(waypoint,)
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"adaptive": 1},
        {"adaptive": 0},
        {"max_subdivisions": True},
        {"max_subdivisions": False},
        {"max_subdivisions": -1},
        {"max_subdivisions": 1.5},
    ],
)
def test_adaptive_budget_rejects_bools_and_non_integers(kwargs):
    problem, schedule = position_problem()
    with pytest.raises(KinematicError):
        plan_kinematic_continuation(problem, schedule, n_images=2, **kwargs)


def test_node_roles_reject_a_length_mismatch_and_an_unknown_role():
    problem, schedule = position_problem()
    path = plan_kinematic_continuation(problem, schedule, n_images=3).path
    assert path is not None
    with pytest.raises(KinematicError, match="node_roles"):
        replace(path, node_roles=("output",))
    with pytest.raises(KinematicError, match="node_roles"):
        replace(path, node_roles=("output", "sideways", "output"))
    defaulted = replace(path, node_roles=None)
    assert defaulted.node_roles == ("output",) * path.n_frames


def test_resample_keeps_knot_roles_and_the_sampled_certificate():
    problem, schedule = position_problem()
    path = plan_kinematic_continuation(
        problem, schedule, progress=(0.0, 1.0), waypoints=(0.5,)
    ).path
    assert path is not None
    resampled = resample_continuation(
        path, progress=(0.0, 0.25, 1.0), preserve_knots=True
    )
    assert resampled.node_roles == ("output", "resampled", "waypoint", "output")
    np.testing.assert_allclose(resampled.lambdas, [0.0, 0.25, 0.5, 1.0])
    assert resampled.provenance["certificate"] == "sampled"
    assert resampled.provenance["continuous_certificate"] is False
    for state, progress in zip(resampled.states, resampled.lambdas):
        assert np.allclose(
            resampled.model.forward(state)[0],
            schedule.value(float(progress)),
            atol=1e-8,
        )
