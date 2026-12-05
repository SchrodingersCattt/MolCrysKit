import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics.model import KinematicModel
from molcrys_kit.kinematics.decomposition import FlexibilityPolicy, structure_view
from molcrys_kit.kinematics.errors import EndpointRepresentationError


def _frame(points):
    first = points[1] - points[0]
    first /= np.linalg.norm(first)
    normal = np.cross(first, points[-1] - points[0])
    normal /= np.linalg.norm(normal)
    return np.column_stack((first, np.cross(normal, first), normal))


def _chair_pair():
    angles = np.arange(6) * (np.pi / 3)
    ring = np.column_stack((1.4 * np.cos(angles), 1.4 * np.sin(angles), .23 * (-1) ** np.arange(6)))
    flipped = ring * [1., 1., -1.]
    branch = np.array([[1.5, 0., 0.], [2.58, 0., 0.]])
    branch_target = (branch @ _frame(ring)) @ _frame(flipped).T
    branch_target += [0.03, 0., 0.]
    return (Atoms("C7H", positions=np.vstack((ring, ring[0] + branch))),
            Atoms("C7H", positions=np.vstack((flipped, flipped[0] + branch_target))))


def test_ring_pair_uses_a_backbone_chart_and_bounded_attached_residuals():
    start, stop = _chair_pair()
    model = KinematicModel.from_structure_pair(
        start, stop, flexibility=FlexibilityPolicy(mode="bounded_exact", max_local_displacement_A=.1,
                                                  ring_atoms=tuple(range(6)))
    )
    first, last = model.paired_endpoint_states
    np.testing.assert_allclose(model.forward(first), start.positions, atol=1e-10)
    np.testing.assert_allclose(model.forward(last), stop.positions, atol=1e-10)
    assert max(model.provenance["paired_branch_displacements_A"].values()) == pytest.approx(.03)
    assert model.provenance["ring_chart"] == "cartesian"
    assert len(model.invariants) > len(start)
    assert not first.values.flags.writeable and not last.values.flags.writeable
    from_view = model.fit(structure_view(stop))
    assert from_view.accepted
    np.testing.assert_array_equal(from_view.state.values, last.values)


def test_ring_pair_refuses_an_excessive_local_branch_displacement():
    start, stop = _chair_pair()
    with pytest.raises(EndpointRepresentationError, match="attached body.*local displacement"):
        KinematicModel.from_structure_pair(
            start, stop, flexibility=FlexibilityPolicy(mode="bounded_exact", max_local_displacement_A=.01,
                                                      ring_atoms=tuple(range(6)))
        )
