"""Legacy workflow targets keep soft defaults and refuse unsupported mixes."""

import numpy as np
import pytest

from molcrys_kit.kinematics.errors import UnsupportedStructureError
from molcrys_kit.kinematics.observables import GeometrySnapshot
from molcrys_kit.operations import DistanceCoordinate, PathRestraint
from molcrys_kit.operations.kinematic_compat import (
    legacy_workflow_targets,
    path_restraint_target,
)


def _snapshot():
    points = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    return GeometrySnapshot(("a", "b", "c"), points)


def _assert_same_target(actual, expected):
    assert actual.mode == expected.mode
    assert actual.weight == expected.weight
    assert actual.name == expected.name
    np.testing.assert_array_equal(actual.target, expected.target)
    assert actual.observable.coordinate is expected.observable.coordinate
    assert actual.observable.reference is expected.observable.reference
    assert actual.observable.unit == expected.observable.unit


def test_soft_restraints_match_path_restraint_targets_in_order():
    snapshot = _snapshot()
    first = PathRestraint(
        DistanceCoordinate(0, 1),
        targets=[3.0, 2.0, 1.0],
        weights=[0.5, 4.0, 0.25],
        name="z-bond",
    )
    second = PathRestraint(
        DistanceCoordinate(0, 2),
        targets=[2.5, 1.5, 0.5],
        weights=[1.0, 2.0, 3.0],
        name="a-bond",
    )
    got = legacy_workflow_targets(
        [first, second],
        snapshot,
        image_index=1,
        n_images=3,
        unit="A",
    )
    expected = (
        path_restraint_target(first, snapshot, image_index=1, n_images=3, unit="A"),
        path_restraint_target(second, snapshot, image_index=1, n_images=3, unit="A"),
    )
    assert isinstance(got, tuple)
    assert [target.name for target in got] == ["z-bond", "a-bond"]
    assert [target.weight for target in got] == [8.0, 4.0]
    for actual, scheduled in zip(got, expected):
        _assert_same_target(actual, scheduled)
        assert actual.mode == "soft"


def test_defaults_match_soft_legacy_path_restraint_target():
    snapshot = _snapshot()
    restraint = PathRestraint(
        DistanceCoordinate(0, 1), targets=2.0, weights=1.5, name="bond"
    )
    default = legacy_workflow_targets(
        [restraint], snapshot, image_index=0, n_images=1
    )
    explicit = legacy_workflow_targets(
        [restraint],
        snapshot,
        image_index=0,
        n_images=1,
        mode="soft",
        ring_method="legacy",
    )
    expected = path_restraint_target(restraint, snapshot, image_index=0, n_images=1)
    assert len(default) == 1
    _assert_same_target(default[0], expected)
    _assert_same_target(explicit[0], expected)
    assert default[0].mode == "soft"
    assert default[0].weight == 3.0
    assert default[0].observable.unit == "dimensionless"


def test_hard_mode_uses_unit_weight_and_coordinate_residual():
    snapshot = _snapshot()
    restraint = PathRestraint(
        DistanceCoordinate(0, 1),
        targets=[3.0, 2.0],
        weights=[4.0, 7.0],
        name="bond",
    )
    target = legacy_workflow_targets(
        [restraint],
        snapshot,
        image_index=1,
        n_images=2,
        mode="hard",
        unit="A",
    )[0]
    soft = path_restraint_target(
        restraint, snapshot, image_index=1, n_images=2, unit="A"
    )
    assert target.mode == "hard"
    assert target.weight == 1.0
    assert target.name == restraint.name == "bond"
    assert soft.weight == 14.0
    assert target.observable.coordinate is restraint.coordinate
    np.testing.assert_array_equal(target.target, soft.target)
    value = target.observable.value(snapshot)
    coordinate_value, _ = restraint.coordinate.value_and_gradient(
        snapshot.positions, np.zeros((3, 3)), np.asarray(snapshot.pbc)
    )
    np.testing.assert_allclose(value, [coordinate_value])
    np.testing.assert_allclose(target.target, [2.0])
    residual = target.observable.residual(value, target.target)
    np.testing.assert_allclose(residual, value - target.target)
    np.testing.assert_allclose(residual, [coordinate_value - 2.0])


def test_variable_cell_is_refused():
    snapshot = _snapshot()
    restraint = PathRestraint(DistanceCoordinate(0, 1), targets=2.0, weights=1.0)
    with pytest.raises(UnsupportedStructureError, match="variable_cell"):
        legacy_workflow_targets(
            [restraint], snapshot, image_index=0, n_images=1, variable_cell=True
        )


def test_contact_screen_is_refused():
    snapshot = _snapshot()
    restraint = PathRestraint(DistanceCoordinate(0, 1), targets=2.0, weights=1.0)
    with pytest.raises(UnsupportedStructureError, match="contact"):
        legacy_workflow_targets(
            [restraint], snapshot, image_index=0, n_images=1, contact=True
        )


def test_constrained_periodic_mix_is_refused():
    snapshot = _snapshot()
    restraint = PathRestraint(DistanceCoordinate(0, 1), targets=2.0, weights=1.0)
    with pytest.raises(UnsupportedStructureError, match="constrained"):
        legacy_workflow_targets(
            [restraint],
            snapshot,
            image_index=0,
            n_images=1,
            ring_method="constrained",
            periodic=True,
        )


def test_constrained_isolated_request_returns_soft_targets():
    snapshot = _snapshot()
    restraint = PathRestraint(
        DistanceCoordinate(0, 1), targets=[3.0, 2.0, 1.0], weights=1.25, name="bond"
    )
    got = legacy_workflow_targets(
        [restraint],
        snapshot,
        image_index=1,
        n_images=3,
        ring_method="constrained",
        periodic=False,
        variable_cell=False,
        contact=False,
    )
    expected = path_restraint_target(
        restraint, snapshot, image_index=1, n_images=3
    )
    assert len(got) == 1
    _assert_same_target(got[0], expected)
    assert got[0].mode == "soft"
    assert got[0].weight == 2.5


def test_unknown_ring_method_is_rejected():
    snapshot = _snapshot()
    restraint = PathRestraint(DistanceCoordinate(0, 1), targets=2.0, weights=1.0)
    with pytest.raises(ValueError, match="ring_method"):
        legacy_workflow_targets(
            [restraint], snapshot, image_index=0, n_images=1, ring_method="free"
        )


def test_empty_restraints_are_rejected():
    snapshot = _snapshot()
    with pytest.raises(ValueError, match="restraints"):
        legacy_workflow_targets([], snapshot, image_index=0, n_images=1)


@pytest.mark.parametrize("n_images", [True, False])
def test_boolean_n_images_is_rejected(n_images):
    snapshot = _snapshot()
    restraint = PathRestraint(DistanceCoordinate(0, 1), targets=2.0, weights=1.0)
    with pytest.raises(ValueError, match="n_images"):
        legacy_workflow_targets(
            [restraint], snapshot, image_index=0, n_images=n_images
        )
