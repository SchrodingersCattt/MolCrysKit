"""Fixed-cell legacy coordinates retain their values, derivatives and weights."""

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import KinematicModel
from molcrys_kit.kinematics.errors import UnsupportedStructureError
from molcrys_kit.kinematics.observables import (
    GeometryObservable,
    GeometrySnapshot,
    GeometryTangent,
)
from molcrys_kit.kinematics.solver import IKProblem, solve_kinematic_ik
from molcrys_kit.operations import (
    AngleCoordinate,
    DistanceCoordinate,
    LinearCombinationCoordinate,
    PathCoordinateObservable,
    PathRestraint,
    SignedPlaneDistanceCoordinate,
    SignedVolumeCoordinate,
    path_restraint_target,
)
from molcrys_kit.operations.path_constraints import (
    _prepare_restraints,
    _restraint_objective,
)


@pytest.mark.parametrize(
    "coordinate",
    [
        DistanceCoordinate(0, 1, (-1, 0, 0)),
        AngleCoordinate(0, 1, 2, ((-1, 0, 0), (0, 0, 0))),
        SignedVolumeCoordinate(0, 1, 2, 3, ((-1, 0, 0), (0, 0, 0), (0, 0, 0))),
        SignedPlaneDistanceCoordinate(0, 1, 2, 3, ((-1, 0, 0), (0, 0, 0), (0, 0, 0))),
        LinearCombinationCoordinate(
            (
                (2.0, DistanceCoordinate(0, 1, (-1, 0, 0))),
                (-0.5, DistanceCoordinate(2, 3, (0, 0, 0))),
            )
        ),
    ],
)
def test_legacy_coordinate_observable_preserves_value_and_adjoint(coordinate):
    cell = np.array([[10.0, 0, 0], [1.0, 8.0, 0], [0, 0, 9.0]])
    points = np.array(
        [[0.2, 1.0, 0.3], [9.7, 1.1, 0.2], [0.8, 2.0, 0.9], [1.4, 1.3, 2.0]]
    )
    snapshot = GeometrySnapshot(("a", "b", "c", "d"), points, cell, (True, True, False))
    observable = PathCoordinateObservable(coordinate, snapshot, "custom")
    assert isinstance(observable, GeometryObservable)
    value, gradient = coordinate.value_and_gradient(points, cell, snapshot.pbc)
    np.testing.assert_allclose(observable.value(snapshot), [value])
    direction = np.random.default_rng(51).normal(size=points.shape)
    tangent = GeometryTangent(direction, np.zeros((3, 3)))
    derivative = observable.jvp(snapshot, tangent)
    cotangent = observable.vjp(snapshot, [2.5])
    assert derivative[0] == pytest.approx(np.sum(gradient * direction))
    assert np.sum(cotangent.positions * direction) == pytest.approx(2.5 * derivative[0])
    step = 1e-6
    plus = GeometrySnapshot(
        snapshot.atom_ids, points + step * direction, cell, snapshot.pbc
    )
    minus = GeometrySnapshot(
        snapshot.atom_ids, points - step * direction, cell, snapshot.pbc
    )
    np.testing.assert_allclose(
        (observable.value(plus) - observable.value(minus)) / (2 * step),
        derivative,
        atol=1e-6,
    )
    with pytest.raises(UnsupportedStructureError, match="fixed lattice tangent"):
        observable.jvp(snapshot, GeometryTangent(direction, np.eye(3)))
    changed = GeometrySnapshot(
        snapshot.atom_ids, points, cell + np.eye(3) * 1e-5, snapshot.pbc
    )
    with pytest.raises(UnsupportedStructureError, match="fixed lattice"):
        observable.value(changed)


def test_per_image_restraint_preserves_legacy_objective_and_gradient():
    points = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    snapshot = GeometrySnapshot(("a", "b"), points)
    restraint = PathRestraint(
        DistanceCoordinate(0, 1), targets=[3.0, 2.0, 1.0], weights=[0.0, 4.0, 0.0]
    )
    target = path_restraint_target(
        restraint, snapshot, image_index=1, n_images=3, unit="A"
    )
    residual = target.observable.residual(
        target.observable.value(snapshot), target.target
    )
    cost = 0.5 * target.weight * np.dot(residual, residual)
    gradient = target.observable.vjp(snapshot, target.weight * residual).positions
    legacy_cost, legacy_gradient = _restraint_objective(
        _prepare_restraints([restraint], 3),
        1,
        points,
        np.zeros((3, 3)),
        np.zeros(3, bool),
    )
    assert cost == pytest.approx(legacy_cost)
    # The y and z components are analytically zero, where a relative tolerance
    # is empty; the absolute floor is round-off relative to the gradient size.
    assert np.max(np.abs(legacy_gradient)) > 0
    np.testing.assert_allclose(
        gradient,
        legacy_gradient,
        rtol=1e-12,
        atol=1e-12 * np.max(np.abs(legacy_gradient)),
    )
    assert (
        path_restraint_target(restraint, snapshot, image_index=0, n_images=3).weight
        == 0
    )


def test_legacy_restraint_is_usable_by_the_shared_ik_solver():
    model = KinematicModel.from_structure(
        Atoms("He2", positions=[[0, 0, 0], [3, 0, 0]])
    )
    state = model.reference_state()
    snapshot = GeometrySnapshot.from_state(model, state)
    restraint = PathRestraint(DistanceCoordinate(0, 1), targets=2.0, weights=1.0)
    target = path_restraint_target(
        restraint, snapshot, image_index=0, n_images=1, unit="A"
    )
    result = solve_kinematic_ik(IKProblem(model, state, objectives=(target,)))
    assert result.accepted, result.message
    final = GeometrySnapshot.from_state(model, result.state)
    assert target.observable.value(final)[0] == pytest.approx(2.0, abs=1e-5)
