"""Custom observables see the same public geometry types at every entry point."""

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import KinematicModel, tangent_slices
from molcrys_kit.kinematics.decomposition import CellPolicy
from molcrys_kit.kinematics.observable_constraints import ObservableConstraint
from molcrys_kit.kinematics.observables import GeometrySnapshot, GeometryTangent
from molcrys_kit.kinematics.solver import IKProblem, solve_kinematic_ik
from molcrys_kit.kinematics.tasks import ObservableTarget
from molcrys_kit.structures.crystal import MolecularCrystal


class StrictPositionObservable:
    """Use the public snapshot and cell-tangent contract rather than duck typing."""

    units = ("A",)

    def __init__(self, cell_kind):
        self.cell_kind = cell_kind
        self.value_calls = 0
        self.jvp_calls = 0
        self.cell_derivatives = []

    def value(self, geometry):
        assert isinstance(geometry, GeometrySnapshot)
        assert not geometry.positions.flags.writeable
        if self.cell_kind == "none":
            assert geometry.lattice is None
        else:
            assert geometry.lattice.shape == (3, 3)
            assert not geometry.lattice.flags.writeable
        self.value_calls += 1
        return np.array([geometry.positions[0, 0]])

    def residual(self, value, target):
        return np.asarray(value) - np.asarray(target)

    def jvp(self, geometry, tangent):
        assert isinstance(geometry, GeometrySnapshot)
        assert isinstance(tangent, GeometryTangent)
        assert not tangent.positions.flags.writeable
        if self.cell_kind == "none":
            assert tangent.lattice is None
        else:
            assert tangent.lattice.shape == (3, 3)
            assert not tangent.lattice.flags.writeable
            if self.cell_kind == "fixed":
                np.testing.assert_array_equal(tangent.lattice, np.zeros((3, 3)))
            self.cell_derivatives.append(tangent.lattice.copy())
        self.jvp_calls += 1
        return np.array([tangent.positions[0, 0]])


@pytest.mark.parametrize("cell_kind", ["none", "fixed", "variable"])
def test_custom_observable_uses_public_types_in_ik_and_constraints(cell_kind):
    if cell_kind == "none":
        model = KinematicModel.from_structure(Atoms("C", positions=[[0.1, 0, 0]]))
    else:
        crystal = MolecularCrystal(
            np.diag([10.0, 11.0, 12.0]),
            [Atoms("C", positions=[[0.1, 0, 0]])],
            pbc=(True, False, False),
        )
        policy = CellPolicy(max_strain=0.1) if cell_kind == "variable" else None
        model = KinematicModel.from_structure(crystal, cell=policy)
    state = model.reference_state()
    observable = StrictPositionObservable(cell_kind)
    initial = observable.value(GeometrySnapshot.from_state(model, state))
    root = tangent_slices(model)[f"root:{model.layout.roots[0].body_id}"]
    task = ObservableTarget(observable, initial + 0.2, tolerance=1e-7)
    result = solve_kinematic_ik(
        IKProblem(model, state, tasks=(task,), active_dofs=(root.start + 3,))
    )
    assert result.accepted, result.message
    assert observable.value_calls > 1
    assert observable.jvp_calls > 0
    np.testing.assert_allclose(
        model.forward(result.state)[0, 0], initial[0] + 0.2, atol=1e-7
    )

    constraint = ObservableConstraint(
        observable, target=initial, tolerance=1e-7, units=("A",)
    )
    np.testing.assert_allclose(constraint.residual(model, state), [0.0], atol=1e-12)
    assert constraint.jacobian(model, state).shape[0] == 1
    if cell_kind == "variable":
        assert any(np.any(item != 0) for item in observable.cell_derivatives)
