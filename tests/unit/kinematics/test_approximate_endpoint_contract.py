"""Approximate endpoint metadata is evidence, not an acceptance shortcut."""

from copy import copy
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.kinematics import KinematicModel
from molcrys_kit.kinematics.decomposition import DecompositionPolicy
from molcrys_kit.kinematics.inverse import fit_state
from molcrys_kit.operations.kinematic_path import (
    interpolate_kinematic,
    path_from_states,
)
from molcrys_kit.structures.crystal import MolecularCrystal


@lru_cache(maxsize=1)
def genuine_approximate_path():
    positions = np.array([[2.0, 2.0, 2.0], [3.4, 2.0, 2.0], [4.8, 2.0, 2.0]])
    initial = MolecularCrystal(np.diag([15.0] * 3), [Atoms("C3", positions=positions)])
    target = positions.copy()
    target[2, 1] += 0.2
    final = MolecularCrystal(np.diag([15.0] * 3), [Atoms("C3", positions=target)])
    model = KinematicModel.from_structure_pair(
        initial,
        final,
        flexibility="approximate",
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )
    start, stop = fit_state(model, initial), fit_state(model, final)
    assert start.accepted and stop.accepted and stop.approximate
    return interpolate_kinematic(model, start.state, stop.state, n_images=3)


def copied_path():
    path = genuine_approximate_path()
    return SimpleNamespace(
        model=copy(path.model),
        states=path.states,
        lambdas=path.lambdas,
        approximate=True,
        actual_endpoints={
            key: value.copy() for key, value in path.actual_endpoints.items()
        },
        endpoint_residuals=dict(path.endpoint_residuals),
        source="direct",
        provenance={},
    )


def test_genuine_pair_metadata_is_checked_and_accepted():
    report = validate_kinematic_path(genuine_approximate_path())
    assert report.accepted and report.status == "approximate"
    assert report.check("approximate_endpoints").kind == "hard"
    assert report.check("approximate_endpoints").passed
    assert report.provenance["approximate_endpoint_residual_verification"] == {
        "initial": "verified",
        "final": "verified",
    }
    assert report.to_dict()["approximate_endpoint_residual_verification"] == {
        "initial": "verified",
        "final": "verified",
    }


@pytest.mark.parametrize("endpoint", ["initial", "final"])
def test_missing_reconstructed_endpoint_is_incomplete(endpoint):
    path = copied_path()
    path.actual_endpoints.pop(endpoint)
    report = validate_kinematic_path(path)
    assert not report.accepted and report.status == "incomplete"
    assert not report.check("approximate_endpoints").passed


@pytest.mark.parametrize("bad_value", [None, [[0, 0, 0]], [[np.nan] * 3] * 3])
def test_malformed_or_nonfinite_reconstructed_endpoint_is_incomplete(bad_value):
    path = copied_path()
    path.actual_endpoints["final"] = bad_value
    report = validate_kinematic_path(path)
    assert not report.accepted and report.status == "incomplete"
    assert not report.check("approximate_endpoints").passed


def test_forged_reconstructed_endpoint_is_invalid():
    path = copied_path()
    path.actual_endpoints["final"][0, 0] += 0.1
    report = validate_kinematic_path(path)
    assert not report.accepted and report.status == "invalid"
    assert not report.check("approximate_endpoints").passed


@pytest.mark.parametrize("invalid_tolerance", [np.nan, np.inf])
def test_invalid_tolerance_cannot_accept_forged_approximate_metadata(invalid_tolerance):
    from molcrys_kit.kinematics.errors import KinematicError
    from molcrys_kit.kinematics.tolerances import KinematicTolerances

    path = copied_path()
    path.actual_endpoints["final"][0, 0] += 5.0
    path.endpoint_residuals["final"] += 5.0
    corrupt = KinematicTolerances()
    object.__setattr__(corrupt, "position_A", invalid_tolerance)
    with pytest.raises(KinematicError, match="position_A"):
        validate_kinematic_path(path, tolerances=corrupt)


@pytest.mark.parametrize("bad_value", [None, np.nan, np.inf, -0.01, [0.0, 0.0]])
def test_invalid_declared_residual_is_incomplete(bad_value):
    path = copied_path()
    path.endpoint_residuals["final"] = bad_value
    report = validate_kinematic_path(path)
    assert not report.accepted and report.status == "incomplete"
    assert not report.check("approximate_endpoints").passed


def test_missing_residual_is_incomplete():
    path = copied_path()
    path.endpoint_residuals.pop("initial")
    report = validate_kinematic_path(path)
    assert not report.accepted and report.status == "incomplete"
    assert not report.check("approximate_endpoints").passed


def test_residual_must_match_recomputed_target_distance():
    path = copied_path()
    path.endpoint_residuals["final"] += 0.1
    report = validate_kinematic_path(path)
    assert not report.accepted and report.status == "invalid"
    assert not report.check("approximate_endpoints").passed


def test_residual_recomputation_respects_periodic_target_images():
    path = copied_path()
    path.model.pair_targets = dict(path.model.pair_targets)
    path.model.pair_targets["final"] = (
        path.model.pair_targets["final"] + path.model.view.lattice[0]
    )
    report = validate_kinematic_path(path)
    assert report.accepted and report.status == "approximate"
    assert (
        report.provenance["approximate_endpoint_residual_verification"]["final"]
        == "verified"
    )


def test_partial_progress_does_not_claim_an_original_endpoint_residual():
    path = copied_path()
    path.lambdas = np.array([0.1, 0.5, 1.0])
    report = validate_kinematic_path(path)
    assert not report.accepted and report.status == "incomplete"
    assert (
        report.provenance["approximate_endpoint_residual_verification"]["initial"]
        == "declared_only"
    )


@pytest.mark.parametrize(
    "target", [None, "bad target", [[np.nan] * 3] * 3, [[0, 0, 0]]]
)
def test_invalid_original_target_cannot_validate_a_declared_residual(target):
    path = copied_path()
    path.model.pair_targets = dict(path.model.pair_targets)
    path.model.pair_targets["final"] = target
    report = validate_kinematic_path(path)
    assert not report.accepted and report.status == "incomplete"
    assert not report.check("approximate_endpoints").passed


def test_nonmapping_original_targets_are_reported_incomplete():
    path = copied_path()
    path.model.pair_targets = np.zeros((2, 3))
    report = validate_kinematic_path(path)
    assert not report.accepted and report.status == "incomplete"
    assert not report.check("endpoints").passed


@pytest.mark.parametrize("missing", ["initial", "final", "both"])
def test_missing_targets_leave_residuals_declared_only_and_incomplete(missing):
    path = copied_path()
    path.model.pair_targets = dict(path.model.pair_targets)
    for key in ("initial", "final"):
        if key == missing or missing == "both":
            path.model.pair_targets.pop(key)
    report = validate_kinematic_path(path)
    assert not report.accepted and report.status == "incomplete"
    assert report.provenance["endpoint_scope"] != "complete_structure"
    verification = report.provenance["approximate_endpoint_residual_verification"]
    assert verification["initial" if missing == "both" else missing] == "declared_only"


def test_explicitly_skipped_approximate_metadata_check_is_incomplete():
    path = genuine_approximate_path()
    complete = validate_kinematic_path(path)
    checks = [
        check.name for check in complete.checks if check.name != "approximate_endpoints"
    ]
    report = validate_kinematic_path(path, checks=checks)
    assert not report.accepted and report.status == "incomplete"
    assert "approximate_endpoints" in report.provenance["omitted_hard_checks"]
    assert report.provenance["approximate_endpoint_residual_verification"] == {
        "initial": "not_checked",
        "final": "not_checked",
    }


def test_nonapproximate_path_does_not_require_approximation_metadata():
    model = KinematicModel.from_structure(Atoms("C", positions=[[0.0, 0.0, 0.0]]))
    state = model.reference_state()
    report = validate_kinematic_path(path_from_states(model, (state, state)))
    assert report.accepted and report.status == "valid"
    assert all(check.name != "approximate_endpoints" for check in report.checks)
