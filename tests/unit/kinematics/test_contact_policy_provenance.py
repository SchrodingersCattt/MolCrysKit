"""Exported contact rules and validation provenance are independent snapshots."""

import json
from io import StringIO

import numpy as np
from ase import Atoms
from ase.io import read, write

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.io.extxyz import read_extxyz, write_extxyz
from molcrys_kit.kinematics import ContactPolicy, KinematicModel, fit_state
from molcrys_kit.kinematics.continuation import plan_kinematic_continuation
from molcrys_kit.kinematics.observables import AtomPosition
from molcrys_kit.kinematics.schedules import ObservableSchedule
from molcrys_kit.kinematics.solver import IKProblem
from molcrys_kit.kinematics.tasks import ObservableTarget
from molcrys_kit.operations import ArcLengthSampling
from molcrys_kit.operations.kinematic_bridge import (
    crystal_frames_from_path,
    path_to_ase_images,
)
from molcrys_kit.operations.kinematic_path import path_from_states
from molcrys_kit.structures.crystal import MolecularCrystal


def _model():
    crystal = MolecularCrystal(
        np.diag([20.0] * 3),
        [Atoms("C", positions=[[0, 0, 0]]), Atoms("C", positions=[[1.3, 0, 0]])],
        pbc=(True, True, True),
    )
    return KinematicModel.from_structure(crystal)


def _policy(model):
    first, second = model.atom_ids
    return ContactPolicy(
        pair_thresholds={(first, second): 1.2},
        graph_distance_exclusion=2,
        excluded_atom_image_pairs=((first, first, (1, 0, 0)),),
    )


def _restore_policy(data):
    return ContactPolicy(
        default_min_separation_A=data["default_min_separation_A"],
        graph_distance_exclusion=data["graph_distance_exclusion"],
        pair_thresholds={
            tuple(item["atom_ids"]): item["min_separation_A"]
            for item in data["pair_thresholds"]
        },
        excluded_atom_pairs=tuple(tuple(item) for item in data["excluded_atom_pairs"]),
        excluded_atom_image_pairs=tuple(
            (*item["atom_ids"], tuple(item["shift"]))
            for item in data["excluded_atom_image_pairs"]
        ),
    )


def test_declared_policy_survives_extxyz_and_requires_explicit_reapplication():
    model = _model()
    state = model.reference_state()
    policy = _policy(model)
    path = path_from_states(model, (state, state), contact_policy=policy)
    assert validate_kinematic_path(path).accepted
    frames = path_to_ase_images(path)
    assert all(
        frame.info["kinematic_contact_policy"] == policy.to_dict() for frame in frames
    )
    assert all(
        frame.info["kinematic_contact_policy_origin"] == "path" for frame in frames
    )
    stream = StringIO()
    write(stream, frames, format="extxyz")
    stream.seek(0)
    restored = read(stream, index=":", format="extxyz")
    assert all(
        frame.info["kinematic_contact_policy"] == policy.to_dict() for frame in restored
    )
    assert all(
        frame.info["kinematic_contact_policy_origin"] == "path" for frame in restored
    )

    # This is a coordinate-only fit: the short contact itself is not used to
    # infer or claim any molecular connectivity from the exported geometry.
    fits = [
        fit_state(model, (model.atom_ids, frame.positions), strict=True)
        for frame in restored
    ]
    assert all(fit.accepted for fit in fits)
    fitted_states = tuple(fit.state for fit in fits)
    # Reading frames does not recreate the path's rules implicitly.
    without_policy = path_from_states(model, fitted_states)
    assert not validate_kinematic_path(without_policy).accepted
    explicit = _restore_policy(restored[0].info["kinematic_contact_policy"])
    rebuilt = path_from_states(model, fitted_states, contact_policy=explicit)
    assert validate_kinematic_path(rebuilt).accepted
    assert explicit.to_dict() == policy.to_dict()


def test_arc_sampled_extxyz_stores_one_policy_and_keeps_geometry():
    model = _model()
    state = model.reference_state()
    policy = _policy(model)
    path = path_from_states(model, (state, state), contact_policy=policy)
    sampling = ArcLengthSampling(5)
    template = path.to_ase_images()[0]
    compact = path.to_ase_images(template=template, sampling=sampling)
    standalone = path.to_ase_images(
        template=template, sampling=sampling, contact_policy_storage="frame"
    )
    stream = StringIO()
    write(stream, compact, format="extxyz")
    stream.seek(0)
    restored = read(stream, index=":", format="extxyz")
    key = "kinematic_contact_policy"
    assert len(restored) == len(standalone) == 5
    assert all(key not in frame.info for frame in restored[:-1])
    assert all(frame.info["kinematic_contact_policy_scope"] == "trajectory" for frame in restored)
    assert restored[-1].info[key] == template.info[key] == policy.to_dict()
    stream.seek(0)
    assert read(stream, format="extxyz").info[key] == policy.to_dict()
    # ASE's extxyz writer prints positions with "%16.8f" (1e-8 A quantum); the
    # text round trip may move a coordinate by half that quantum plus binary
    # round-off of the magnitude. The same bound covers the Lattice header.
    for actual, reference in zip(restored, standalone, strict=True):
        assert reference.info[key] == policy.to_dict()
        assert np.array_equal(actual.arrays["mck_atom_id"], reference.arrays["mck_atom_id"])
        scale = max(1.0, float(np.abs(reference.positions).max()), float(np.abs(reference.cell).max()))
        text_atol = 0.5e-8 + 4 * np.finfo(float).eps * scale
        np.testing.assert_allclose(actual.positions, reference.positions, rtol=0.0, atol=text_atol)
        np.testing.assert_allclose(actual.cell, reference.cell, rtol=0.0, atol=text_atol)
        assert np.array_equal(actual.pbc, reference.pbc)


def test_crystal_batch_writer_compacts_only_a_shared_path_policy(tmp_path):
    model = _model()
    state = model.reference_state()
    policy = _policy(model)
    path = path_from_states(model, (state, state), contact_policy=policy)
    frames = path.to_crystal_frames()
    output = str(tmp_path / "path.extxyz")
    key = "kinematic_contact_policy"

    write_extxyz(frames, output)
    restored = read_extxyz(output, index=":")
    assert key not in restored[0].metadata
    assert read_extxyz(output).metadata[key] == policy.to_dict()
    assert all(frame.metadata[key] == policy.to_dict() for frame in frames)

    write_extxyz(frames, output, contact_policy_storage="frame")
    restored = read_extxyz(output, index=":")
    assert all(frame.metadata[key] == policy.to_dict() for frame in restored)

    other = ContactPolicy(default_min_separation_A=1.).to_dict()
    frames[-1].metadata[key] = other
    write_extxyz(frames, output)
    restored = read_extxyz(output, index=":")
    assert [frame.metadata[key] for frame in restored] == [policy.to_dict(), other]


def test_report_records_the_effective_caller_override_without_rewriting_frames():
    model = _model()
    state = model.reference_state()
    declared = _policy(model)
    path = path_from_states(model, (state, state), contact_policy=declared)
    automatic = validate_kinematic_path(path)
    automatic_data = automatic.to_dict()["contact_screen"]
    assert automatic.accepted and automatic_data["policy_origin"] == "path"
    assert automatic_data["policy"] == declared.to_dict()
    strict = ContactPolicy()
    overridden = validate_kinematic_path(path, contact_screen=strict)
    data = overridden.to_dict()["contact_screen"]
    assert not overridden.accepted and not overridden.check("periodic_contact").passed
    assert data["policy_origin"] == "caller" and data["policy"] == strict.to_dict()
    assert (
        path_to_ase_images(path)[0].info["kinematic_contact_policy"]
        == declared.to_dict()
    )
    assert (
        json.loads(json.dumps(overridden.to_dict(), allow_nan=False))["contact_screen"]
        == data
    )
    legacy_override = validate_kinematic_path(
        path, contact_screen={"min_separation_A": 1.1}
    )
    screen = legacy_override.to_dict()["contact_screen"]
    assert legacy_override.accepted and screen["policy_origin"] == "caller"
    assert screen["policy"]["default_min_separation_A"] == 1.1
    assert screen["policy"]["graph_distance_exclusion"] == 3


def test_extxyz_preserves_all_image_exclusions_and_disabled_graph_rule():
    model = _model()
    state = model.reference_state()
    policy = ContactPolicy(
        graph_distance_exclusion=None,
        excluded_atom_pairs=(tuple(model.atom_ids),),
    )
    path = path_from_states(model, (state, state), contact_policy=policy)
    assert validate_kinematic_path(path).accepted
    stream = StringIO()
    write(stream, path_to_ase_images(path), format="extxyz")
    stream.seek(0)
    restored = read(stream, index=":", format="extxyz")
    assert all(
        frame.info["kinematic_contact_policy"] == policy.to_dict() for frame in restored
    )
    rebuilt = _restore_policy(restored[0].info["kinematic_contact_policy"])
    assert rebuilt.to_dict() == policy.to_dict()


def test_frame_and_report_metadata_are_isolated_from_each_other_and_the_policy():
    model = _model()
    state = model.reference_state()
    policy = _policy(model)
    expected = policy.to_dict()
    path = path_from_states(model, (state, state), contact_policy=policy)
    frames = path_to_ase_images(path)
    report = validate_kinematic_path(path)
    data = report.to_dict()
    frames[0].info["kinematic_contact_policy"]["pair_thresholds"][0][
        "min_separation_A"
    ] = 9.0
    data["contact_screen"]["policy"]["pair_thresholds"][0]["min_separation_A"] = 8.0
    data["contact_screen"]["policy_origin"] = "changed"
    assert frames[1].info["kinematic_contact_policy"] == expected
    assert policy.to_dict() == expected
    assert report.provenance["contact_screen"]["policy"] == expected
    assert report.provenance["contact_screen"]["policy_origin"] == "path"


def test_default_policy_does_not_inherit_stale_template_metadata():
    model = _model()
    state = model.reference_state()
    path = path_from_states(model, (state, state))
    template = model.structure.to_ase()
    template.info["kinematic_contact_policy"] = _policy(model).to_dict()
    template.info["kinematic_contact_policy_origin"] = "path"
    frame = path_to_ase_images(path, template=template)[0]
    assert "kinematic_contact_policy" not in frame.info
    assert "kinematic_contact_policy_origin" not in frame.info
    model.structure.metadata["kinematic_contact_policy"] = _policy(model).to_dict()
    model.structure.metadata["kinematic_contact_policy_origin"] = "path"
    crystal = crystal_frames_from_path(path)[0]
    assert "kinematic_contact_policy" not in crystal.metadata
    assert "kinematic_contact_policy_origin" not in crystal.metadata
    assert "kinematic_contact_policy" in model.structure.metadata
    screen = validate_kinematic_path(path).to_dict()["contact_screen"]
    assert (
        screen["policy_origin"] == "default"
        and screen["policy"] == ContactPolicy().to_dict()
    )
    assert "kinematic_contact_policy" in template.info  # caller's template is untouched
    explicit_default = ContactPolicy()
    declared = path_from_states(model, (state, state), contact_policy=explicit_default)
    image = path_to_ase_images(declared)[0]
    assert image.info["kinematic_contact_policy"] == explicit_default.to_dict()
    assert (
        validate_kinematic_path(declared).to_dict()["contact_screen"]["policy_origin"]
        == "path"
    )


def test_crystal_and_continuation_frames_include_declared_policy():
    model = _model()
    state = model.reference_state()
    policy = _policy(model)
    observable = AtomPosition(model.atom_ids[0])
    target = model.forward(state)[0]
    problem = IKProblem(
        model, state, tasks=(ObservableTarget(observable, target),), active_dofs=()
    )
    schedule = ObservableSchedule(observable, target, target)
    path = plan_kinematic_continuation(
        problem, schedule, n_images=2, contact_policy=policy
    ).path
    assert path is not None
    frames = crystal_frames_from_path(path)
    assert all(
        frame.metadata["kinematic_contact_policy"] == policy.to_dict()
        for frame in frames
    )
    assert all(
        frame.metadata["kinematic_contact_policy_origin"] == "path" for frame in frames
    )
    assert (
        validate_kinematic_path(path).to_dict()["contact_screen"]["policy_origin"]
        == "path"
    )
