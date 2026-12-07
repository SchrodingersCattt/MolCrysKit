"""Shared contact rules are independent of any frozen neighbour list."""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.kinematics import CellPolicy, ContactPolicy, KinematicModel
from molcrys_kit.kinematics.errors import KinematicError
from molcrys_kit.kinematics.continuation import (
    plan_kinematic_continuation,
    resample_continuation,
)
from molcrys_kit.kinematics.observables import AtomPosition
from molcrys_kit.kinematics.optimize import (
    TrajectoryObjective,
    _authoritative_screen,
    contact_energy,
)
from molcrys_kit.kinematics.schedules import ObservableSchedule
from molcrys_kit.kinematics.solver import IKProblem
from molcrys_kit.kinematics.tasks import ObservableTarget
from molcrys_kit.operations.kinematic_path import (
    optimize_kinematic_path,
    path_from_states,
    resample_kinematic_path,
)
from molcrys_kit.structures.crystal import MolecularCrystal


def pair_model(gap=1.5, lattice=None, pbc=(True, True, True)):
    cell = np.diag([20.0] * 3) if lattice is None else np.asarray(lattice, dtype=float)
    crystal = MolecularCrystal(
        cell,
        [Atoms("C", positions=[[0, 0, 0]]), Atoms("C", positions=[[gap, 0, 0]])],
        pbc=pbc,
    )
    return KinematicModel.from_structure(crystal)


def evaluations(model, policy):
    state = model.reference_state()
    objective = TrajectoryObjective(contact_policy=policy)
    energy, _ = contact_energy(model, state, objective)
    authoritative = _authoritative_screen(
        model, objective, [(0, state, model.forward(state))]
    )
    report = validate_kinematic_path(
        path_from_states(model, (state, state)), contact_screen=policy
    )
    return energy, authoritative, report


def test_periodic_threshold_applies_to_a_non_nearest_image_independently():
    model = pair_model(gap=1.5, lattice=np.diag([4., 8., 8.]), pbc=(True, False, False))
    a, b = model.atom_ids
    rules = ContactPolicy(default_min_separation_A=1., image_pair_thresholds={(b, a, (-1, 0, 0)): 2.8})
    score, audit, independent = evaluations(model, rules)
    assert score > 0
    assert audit["violating_images"] == ((a, b, (1, 0, 0)),)
    assert independent.check("periodic_contact").worst_value == pytest.approx(2.5)
    assert not independent.check("periodic_contact").passed


@pytest.mark.parametrize("pbc", [(True, True, True), (True, False, True)])
def test_batched_periodic_pairs_match_per_pair_shell_on_skew_cell(monkeypatch, pbc):
    import molcrys_kit.geometry.neighbors as neighbors
    import molcrys_kit.kinematics._contact_objective as contacts

    lattice = [[4.2, 0, 0], [1.4, 3.2, 0], [.9, -.5, 3.6]]
    model = pair_model(gap=9.9, lattice=lattice, pbc=pbc)
    rules = ContactPolicy().bind(model)
    xyz = model.forward(model.reference_state())
    kwargs = dict(radius=4.1, declared=())
    batched = contacts._screen_pairs(model, rules, np.asarray(lattice), xyz, cache={}, **kwargs)
    monkeypatch.setattr(neighbors, "KINEMATICS_CONTACT_PAIR_BATCH_SIZE", 2)
    chunked = contacts._screen_pairs(model, rules, np.asarray(lattice), xyz, cache={}, **kwargs)
    assert chunked == batched
    monkeypatch.setattr(neighbors, "_batch_images", lambda *args: None)
    reference = contacts._screen_pairs(model, rules, np.asarray(lattice), xyz, cache={}, **kwargs)
    assert batched and batched == reference


def test_pair_specific_short_contact_is_shared_by_objective_and_validator():
    model = pair_model(gap=1.3)
    first, second = model.atom_ids
    default_energy, default_independent, default = evaluations(model, ContactPolicy())
    assert default_energy > 0 and default_independent["violation_count"] > 0
    assert not default.check("periodic_contact").passed
    policy = ContactPolicy(pair_thresholds={(second, first): 1.2})
    energy, independent, report = evaluations(model, policy)
    assert energy == 0 and independent["violation_count"] == 0
    assert report.check("periodic_contact").passed
    assert report.check("severe_overlap").passed and report.accepted
    assert (
        independent["contact_policy"] == report.provenance["contact_screen"]["policy"]
    )
    json.dumps(policy.to_dict())


def test_optimized_paths_propagate_rules_and_explicit_validator_override():
    model = pair_model(gap=1.3)
    state = model.reference_state()
    policy = ContactPolicy(pair_thresholds={tuple(model.atom_ids): 1.2})
    path = path_from_states(model, (state, state, state), contact_policy=policy)
    result = optimize_kinematic_path(path)
    assert result.solver.objective.contact_policy is policy
    assert result.path.contact_policy is policy
    automatic = validate_kinematic_path(result.path)
    assert (
        automatic.accepted
        and automatic.provenance["contact_screen"]["policy_origin"] == "path"
    )
    resampled = resample_kinematic_path(result.path, n_images=5)
    assert (
        resampled.contact_policy is policy
        and validate_kinematic_path(resampled).accepted
    )
    strict = validate_kinematic_path(result.path, contact_screen=ContactPolicy())
    assert not strict.accepted and not strict.check("periodic_contact").passed
    assert strict.provenance["contact_screen"]["policy_origin"] == "caller"


def test_explicit_objective_overrides_a_path_policy_and_result_records_it():
    model = pair_model(gap=1.3)
    state = model.reference_state()
    relaxed = ContactPolicy(pair_thresholds={tuple(model.atom_ids): 1.2})
    strict = ContactPolicy()
    path = path_from_states(model, (state, state, state), contact_policy=relaxed)
    result = optimize_kinematic_path(
        path, objective=TrajectoryObjective(contact_policy=strict)
    )
    assert result.path.contact_policy is strict
    assert not validate_kinematic_path(result.path).check("periodic_contact").passed


@pytest.mark.parametrize("override", [False, True])
def test_continuation_and_resampling_keep_the_contact_policy(override):
    model = pair_model(gap=1.3)
    state = model.reference_state()
    policy = ContactPolicy(pair_thresholds={tuple(model.atom_ids): 1.2})
    observable = AtomPosition(model.atom_ids[0])
    target = model.forward(state)[0]
    problem = IKProblem(
        model,
        state,
        tasks=(ObservableTarget(observable, target),),
        active_dofs=(),
        contact_policy=ContactPolicy() if override else policy,
    )
    schedule = ObservableSchedule(observable, target, target)
    result = plan_kinematic_continuation(
        problem, schedule, n_images=2, contact_policy=policy if override else None
    )
    assert result.accepted and result.path.contact_policy is policy
    assert validate_kinematic_path(result.path).accepted
    resampled = resample_continuation(result.path, n_images=3)
    assert (
        resampled.contact_policy is policy
        and validate_kinematic_path(resampled).accepted
    )


def test_pair_specific_larger_threshold_is_also_enforced():
    model = pair_model(gap=2.2)
    policy = ContactPolicy(pair_thresholds={tuple(model.atom_ids): 2.4})
    energy, independent, report = evaluations(model, policy)
    assert energy == pytest.approx(0.2**2, abs=1e-12)
    assert independent["violation_count"] == 1
    assert independent["violation_thresholds_A"] == (2.4,)
    check = report.check("periodic_contact")
    assert not check.passed and check.tolerance == 2.4


def test_bond_graph_exclusion_only_removes_zero_image():
    crystal = MolecularCrystal(
        np.diag([2.8, 20, 20]),
        [Atoms("C2", positions=[[0, 0, 0], [1.4, 0, 0]])],
        pbc=(True, False, False),
    )
    model = KinematicModel.from_structure(crystal)
    first, second = model.atom_ids
    energy, independent, report = evaluations(model, ContactPolicy())
    assert energy == pytest.approx(0.2**2, abs=1e-12)
    assert independent["violating_images"] == ((first, second, (1, 0, 0)),)
    assert not report.check("periodic_contact").passed
    policy = ContactPolicy(excluded_atom_image_pairs=((first, second, (1, 0, 0)),))
    energy, independent, report = evaluations(model, policy)
    assert energy == 0 and independent["violation_count"] == 0 and report.accepted


def test_independent_screen_uses_each_states_deformed_lattice():
    crystal = MolecularCrystal(
        np.diag([2.0, 20, 20]),
        [Atoms("C", positions=[[0.3, 0, 0]])],
        pbc=(True, False, False),
    )
    model = KinematicModel.from_structure(crystal, cell=CellPolicy(max_strain=0.5))
    initial = model.reference_state()
    values = initial.as_array()
    values[model.layout.slice_for("cell").start] = np.log(0.7)
    compressed = model.state_from_array(values)
    policy = ContactPolicy()
    objective = TrajectoryObjective(contact_policy=policy)
    energy, _ = contact_energy(model, compressed, objective)
    assert energy == pytest.approx(0.2**2, abs=1e-12)
    report = validate_kinematic_path(
        path_from_states(model, (initial, compressed)), contact_screen=policy
    )
    assert not report.check("periodic_contact").passed
    assert report.check("periodic_contact").sample_index == 1


def test_excluding_one_image_does_not_exclude_another_skew_partial_pbc():
    model = pair_model(
        lattice=[[3, 0, 0], [1.2, 2, 0], [0, 0, 20]], pbc=(True, True, False)
    )
    first, second = model.atom_ids
    one = ContactPolicy(excluded_atom_image_pairs=((first, second, (0, 0, 0)),))
    energy, independent, report = evaluations(model, one)
    assert energy == pytest.approx(0.1**2, abs=1e-12)
    assert independent["violating_images"] == ((first, second, (1, 0, 0)),)
    assert not report.check("periodic_contact").passed
    both = ContactPolicy(
        excluded_atom_image_pairs=(
            (first, second, (0, 0, 0)),
            (second, first, (-1, 0, 0)),
        )
    )
    energy, independent, report = evaluations(model, both)
    assert energy == 0 and independent["violation_count"] == 0
    assert report.check("periodic_contact").passed and report.accepted


def test_declared_search_offsets_do_not_restrict_independent_screen():
    model = pair_model(
        gap=1.9,
        lattice=[[3, 0, 0], [1.2, 2, 0], [0, 0, 20]],
        pbc=(True, True, False),
    )
    state = model.reference_state()
    policy = ContactPolicy()
    objective = TrajectoryObjective(contact_policy=policy, image_offsets=((0, 0, 0),))
    independent = _authoritative_screen(
        model, objective, [(0, state, model.forward(state))]
    )
    assert (model.atom_ids[0], model.atom_ids[1], (1, 0, 0)) in independent[
        "violating_images"
    ]
    report = validate_kinematic_path(
        path_from_states(model, (state, state)), contact_screen=policy
    )
    assert not report.check("periodic_contact").passed


def test_pair_image_canonicalization_does_not_depend_on_model_atom_order():
    model = SimpleNamespace(
        view=SimpleNamespace(index_of={"z": 0, "a": 1}), pbc=(True, False, False)
    )
    policy = ContactPolicy(
        pair_thresholds={("a", "z"): 1.2},
        excluded_atom_image_pairs=(("z", "a", (1, 0, 0)),),
    )
    bound = policy.bind(model)
    assert bound.threshold(0, 1) == 1.2
    assert bound.excludes(0, 1, (1, 0, 0))
    assert not bound.excludes(0, 1, (-1, 0, 0))


def test_periodic_self_images_are_canonical_and_independently_checked():
    model = pair_model(
        gap=5.0, lattice=np.diag([1.4, 20.0, 20.0]), pbc=(True, False, False)
    )
    first, second = model.atom_ids
    policy = ContactPolicy(excluded_atom_image_pairs=((first, first, (-1, 0, 0)),))
    bound = policy.bind(model)
    assert bound.excludes(0, 0, (1, 0, 0)) and bound.excludes(0, 0, (-1, 0, 0))
    energy, independent, report = evaluations(model, policy)
    assert energy > 0
    assert (second, second, (1, 0, 0)) in independent["violating_images"]
    assert not report.check("periodic_contact").passed


@pytest.mark.parametrize("mode", ["pair", "image", "threshold"])
def test_ordinary_exemptions_never_hide_a_severe_overlap(mode):
    model = pair_model(gap=0.5)
    first, second = model.atom_ids
    options = {
        "pair": {"excluded_atom_pairs": ((first, second),)},
        "image": {"excluded_atom_image_pairs": ((first, second, (0, 0, 0)),)},
        "threshold": {"pair_thresholds": {(first, second): 0.0}},
    }
    energy, independent, report = evaluations(model, ContactPolicy(**options[mode]))
    # Ordinary periodic_contact can still pass under an exemption or zero
    # threshold, but the hard-clash floor remains active for solver screening
    # whenever an image is ordinarily exempted, and the independent severe
    # check still rejects the frame.
    if mode == "threshold":
        assert energy == 0 and independent["violation_count"] == 0
    else:
        assert energy > 0 and independent["violation_count"] > 0
    assert report.check("periodic_contact").passed
    assert not report.check("severe_overlap").passed and not report.accepted


@pytest.mark.parametrize("value", [np.nan, np.inf, -1.0, True])
def test_invalid_thresholds_are_rejected(value):
    with pytest.raises(KinematicError):
        ContactPolicy(default_min_separation_A=value)
    with pytest.raises(KinematicError):
        ContactPolicy(pair_thresholds={("a", "b"): value})


def test_validation_rejects_unknown_atoms_invalid_shifts_and_conflicts():
    model = pair_model(pbc=(True, False, False))
    first, second = model.atom_ids
    with pytest.raises(KinematicError, match="unknown"):
        ContactPolicy(pair_thresholds={(first, "missing"): 1.0}).bind(model)
    with pytest.raises(KinematicError, match="non-periodic"):
        ContactPolicy(excluded_atom_image_pairs=((first, second, (0, 1, 0)),)).bind(
            model
        )
    with pytest.raises(KinematicError, match="integer"):
        ContactPolicy(excluded_atom_image_pairs=((first, second, (0.5, 0, 0)),))
    with pytest.raises(KinematicError, match="conflicting"):
        ContactPolicy(pair_thresholds={(first, second): 1.0, (second, first): 1.1})
    with pytest.raises(KinematicError, match="cannot also"):
        ContactPolicy(
            pair_thresholds={(first, second): 1.0},
            excluded_atom_pairs=((second, first),),
        )
    with pytest.raises(KinematicError, match="zero-image"):
        ContactPolicy(excluded_atom_image_pairs=((first, first, (0, 0, 0)),))
    with pytest.raises(KinematicError, match="conflicting"):
        TrajectoryObjective(
            contact_min_separation_A=2.0,
            contact_policy=ContactPolicy(default_min_separation_A=1.0),
        )
    with pytest.raises(KinematicError, match="conflicting"):
        TrajectoryObjective(
            contact_min_separation_A=1.6,
            contact_policy=ContactPolicy(default_min_separation_A=1.0),
        )
    policy = ContactPolicy(default_min_separation_A=1.0, graph_distance_exclusion=None)
    objective = TrajectoryObjective(contact_policy=policy)
    assert replace(objective, w_contact=2.0).contact_policy is policy
