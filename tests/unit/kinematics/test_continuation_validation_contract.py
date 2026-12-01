"""Continuation acceptance must not discard constraints or target metadata."""

from copy import copy
from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.kinematics import FixedAtomsConstraint, KinematicModel, tangent_slices
from molcrys_kit.kinematics.continuation import plan_kinematic_continuation
from molcrys_kit.kinematics.observables import AtomPosition
from molcrys_kit.kinematics.schedules import ObservableSchedule
from molcrys_kit.kinematics.solver import IKProblem
from molcrys_kit.kinematics.tasks import ObservableTarget
from molcrys_kit.operations.kinematic_path import path_from_states


@lru_cache(maxsize=1)
def planned_path():
    model = KinematicModel.from_structure(Atoms("C", positions=[[1.0, 0.0, 0.0]]))
    observable = AtomPosition(model.atom_ids[0])
    root = tangent_slices(model)[f"root:{model.layout.roots[0].body_id}"]
    problem = IKProblem(
        model,
        model.reference_state(),
        tasks=(ObservableTarget(observable, [1, 0, 0], tolerance=1e-8),),
        active_dofs=tuple(range(root.start + 3, root.start + 6)),
    )
    schedule = ObservableSchedule(observable, [1, 0, 0], [0, 1, 0], method="arc")
    result = plan_kinematic_continuation(problem, schedule, n_images=3)
    assert result.accepted
    return result.path


def moving_path():
    path = planned_path()
    model = copy(path.model)
    return replace(path, model=model, problem=replace(path.problem, model=model))


@pytest.mark.parametrize("source", ["model", "problem", "path", "caller"])
def test_validation_checks_every_constraint_source(source):
    path = moving_path()
    anchor = FixedAtomsConstraint(atom_ids=(path.model.atom_ids[0],), tolerance=1e-7)
    extra = ()
    if source == "model":
        path.model.invariants = (anchor,)
    elif source == "problem":
        path = replace(path, problem=replace(path.problem, constraints=(anchor,)))
    elif source == "path":
        path = replace(path, constraints=(anchor,))
    else:
        extra = (anchor,)
    report = validate_kinematic_path(path, constraints=extra)
    assert not report.accepted
    assert report.status == "invalid"
    assert not report.check("constraint_satisfaction").passed
    assert report.check("scheduled_targets").passed


def test_same_constraint_is_deduplicated_across_sources():
    path = moving_path()
    anchor = FixedAtomsConstraint(atom_ids=(path.model.atom_ids[0],), tolerance=1e-7)
    path.model.invariants = (anchor,)
    path = replace(
        path,
        constraints=(anchor,),
        problem=replace(path.problem, constraints=(anchor,)),
    )
    report = validate_kinematic_path(path, constraints=(anchor,))
    assert not report.accepted
    assert "1 constraint(s)" in report.check("constraint_satisfaction").detail


@pytest.mark.parametrize("field", ["schedule", "problem", "task_index"])
def test_missing_continuation_metadata_is_incomplete(field):
    path = replace(moving_path(), **{field: None})
    report = validate_kinematic_path(path)
    assert not report.accepted
    assert report.status == "incomplete"
    assert not report.check("scheduled_targets").passed
    assert report.check("scheduled_targets").kind == "hard"
    assert "continuation_metadata" in report.provenance["omitted_hard_checks"]


@pytest.mark.parametrize("field", ["schedule", "problem", "task_index"])
def test_invalid_continuation_metadata_is_incomplete(field):
    path = moving_path()
    invalid = {"schedule": object(), "problem": object(), "task_index": -1}[field]
    report = validate_kinematic_path(replace(path, **{field: invalid}))
    assert not report.accepted
    assert report.status == "incomplete"
    assert not report.check("scheduled_targets").passed


def test_missing_schedule_does_not_erase_the_problems_constraints():
    path = moving_path()
    anchor = FixedAtomsConstraint(atom_ids=(path.model.atom_ids[0],), tolerance=1e-7)
    problem = replace(path.problem, constraints=(anchor,))
    report = validate_kinematic_path(replace(path, problem=problem, schedule=None))
    assert not report.accepted and report.status == "incomplete"
    assert not report.check("constraint_satisfaction").passed


@pytest.mark.parametrize("marker", ["source", "provenance"])
def test_duck_typed_continuation_cannot_discard_all_schedule_metadata(marker):
    path = moving_path()
    generic = SimpleNamespace(
        model=path.model,
        states=path.states,
        lambdas=path.lambdas,
        source="constrained_sampled" if marker == "source" else "projected",
        provenance={"method": "predictor_corrector"} if marker == "provenance" else {},
    )
    report = validate_kinematic_path(generic)
    assert not report.accepted and report.status == "incomplete"
    assert not report.check("scheduled_targets").passed


@pytest.mark.parametrize("value", [None, "invalid", (None,)])
def test_damaged_problem_constraint_metadata_is_incomplete(value):
    path = moving_path()
    problem = SimpleNamespace(
        model=path.model, tasks=path.problem.tasks, constraints=value
    )
    report = validate_kinematic_path(replace(path, problem=problem))
    assert not report.accepted and report.status == "incomplete"
    assert "constraints" in report.check("scheduled_targets").detail


@pytest.mark.parametrize("bad_first", [True, False])
def test_invalid_problem_constraint_does_not_hide_valid_hard_constraint(bad_first):
    path = moving_path()
    anchor = FixedAtomsConstraint(atom_ids=(path.model.atom_ids[0],), tolerance=1e-7)
    entries = (None, anchor) if bad_first else (anchor, None)
    path = replace(path, problem=replace(path.problem, constraints=entries))
    report = validate_kinematic_path(path)
    assert not report.accepted and report.status == "incomplete"
    bad_index = 0 if bad_first else 1
    assert f"entry {bad_index} is invalid" in report.check("scheduled_targets").detail
    check = report.check("constraint_satisfaction")
    assert check.kind == "hard" and not check.passed
    assert "1 constraint(s)" in check.detail
    duplicate = validate_kinematic_path(path, constraints=(anchor,))
    assert "1 constraint(s)" in duplicate.check("constraint_satisfaction").detail


def test_constraint_with_raising_attributes_does_not_hide_later_entries():
    class BrokenConstraint:
        @property
        def residual(self):
            raise RuntimeError("damaged constraint")

    path = moving_path()
    anchor = FixedAtomsConstraint(atom_ids=(path.model.atom_ids[0],), tolerance=1e-7)
    path = replace(
        path, problem=replace(path.problem, constraints=(BrokenConstraint(), anchor))
    )
    report = validate_kinematic_path(path)
    assert not report.accepted and report.status == "incomplete"
    assert not report.check("constraint_satisfaction").passed
    assert "entry 0 is invalid" in report.check("scheduled_targets").detail


def test_unevaluable_constraint_does_not_hide_other_constraint_failures():
    path = moving_path()
    atom = path.model.atom_ids[0]
    broken = FixedAtomsConstraint(atom_ids=(atom,), tolerance=1e-7, name="broken")
    anchor = FixedAtomsConstraint(atom_ids=(atom,), tolerance=1e-7, name="anchor")

    def fail(*args):
        raise RuntimeError("unavailable residual")

    object.__setattr__(broken, "residual", fail)
    path = replace(path, problem=replace(path.problem, constraints=(broken, anchor)))
    report = validate_kinematic_path(path)
    assert not report.accepted and report.status == "incomplete"
    assert (
        "continuation_constraint_evaluation" in report.provenance["omitted_hard_checks"]
    )
    assert report.provenance["continuation_constraint_evaluation_errors"] == ["broken"]
    check = report.check("constraint_satisfaction")
    assert not check.passed
    assert "unavailable residual" in check.detail
    assert "anchor" in check.detail


@pytest.mark.parametrize("bad_value", [[], [np.nan, 0.0, 0.0], [0.0, 0.0]])
def test_bad_schedule_targets_cannot_be_accepted(bad_value):
    path = moving_path()
    schedule = SimpleNamespace(
        observable=path.schedule.observable, value=lambda _: bad_value
    )
    report = validate_kinematic_path(replace(path, schedule=schedule))
    assert not report.accepted
    assert report.status == "incomplete"
    assert not report.check("scheduled_targets").passed


def test_standard_planner_and_plain_path_keep_their_applicable_checks():
    path = moving_path()
    report = validate_kinematic_path(path)
    assert report.accepted and report.check("scheduled_targets").passed
    plain = path_from_states(path.model, (path.states[0], path.states[0]))
    plain_report = validate_kinematic_path(plain)
    assert plain_report.accepted
    assert plain_report.check("scheduled_targets").kind == "diagnostic"


def test_plain_duck_path_may_carry_a_sampling_schedule_without_continuation():
    path = moving_path()
    plain = SimpleNamespace(
        model=path.model,
        states=(path.states[0], path.states[0]),
        lambdas=np.array([0.0, 1.0]),
        schedule=np.array([0.0, 1.0]),
        source="direct",
    )
    report = validate_kinematic_path(plain)
    assert report.accepted and report.status == "valid"
    assert report.check("scheduled_targets").kind == "diagnostic"
    assert report.provenance["endpoint_scope"] == "unspecified"
