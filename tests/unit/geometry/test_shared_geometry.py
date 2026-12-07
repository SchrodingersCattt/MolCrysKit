import numpy as np
import pytest

from molcrys_kit.geometry.contacts import ContactRules, contact_penalty, iter_contact_violations
from molcrys_kit.geometry.neighbors import NeighborIndex, iter_neighbor_images
from molcrys_kit.geometry.regions import ImplicitShape, RegionConstraint


@pytest.mark.parametrize("pbc", [(False, False, False), (True, False, True), (True, True, True)])
def test_ase_and_numpy_agree_on_unwrapped_skew_neighbors(pbc):
    rng = np.random.default_rng(23)
    cell = np.array([[4., 0., 0.], [3.8, 2.4, 0.], [0.2, 0.5, 4.8]])
    points = rng.uniform(-2.1, 3.2, (140, 3)) @ cell
    a = list(iter_neighbor_images(points, cell, pbc, 1.2))
    b = list(iter_neighbor_images(points, cell, pbc, 1.2, backend="ase"))
    assert [row[:3] for row in a] == [row[:3] for row in b]
    np.testing.assert_allclose([row.distance for row in a], [row.distance for row in b])
    assert all(all(flag or not shift for flag, shift in zip(pbc, row.shift)) for row in a)


def test_zero_image_exclusions_do_not_mask_skew_self_images():
    cell = np.array([[2., 0., 0.], [5.99, .2, 0.], [0., 0., 8.]])
    rules = ContactRules(default_A=.31, exclude_same_instance_zero=True)
    pairs = list(iter_contact_violations(
        [[0., 0., 0.], [.1, 0., 0.]], cell, (True, True, False),
        atom_ids=("a", "b"), atom_types=("C", "C"), owners=("m", "m"), rules=rules,
    ))
    assert any(a == b and shift == (-3, 1, 0) for a, b, shift, _, _ in pairs)
    assert all(any(pair.shift) for pair in pairs)
    index = NeighborIndex(cell, (True, True, False), .31)
    index.insert([0., 0., 0.])
    assert not index.can_insert(np.array([0., .25, 0.]))


def test_contact_and_region_cartesian_derivatives_match_finite_difference():
    points = np.array([[1.2, 0., 0.], [.9, .2, 0.]])
    region = RegionConstraint(ImplicitShape.sphere(1.))
    rules = ContactRules(default_A=.9)
    cell = np.eye(3) * 6

    def evaluate(values):
        residual, derivative = region.evaluate(values, differentiate=True)
        contacts = iter_contact_violations(
            values, cell, (False, False, False), rules=rules,
            atom_ids=("a", "b"), atom_types=("C", "C"), owners=("a", "b"),
        )
        loss, _, gradient, _ = contact_penalty(values, cell, contacts)
        return loss + residual @ residual, gradient + 2 * residual[:, None] * derivative

    direction = np.array([[.2, -.3, .1], [-.8, .2, .3]])
    _, gradient = evaluate(points)
    step = 1e-6
    difference = (evaluate(points + step * direction)[0] - evaluate(points - step * direction)[0]) / (2 * step)
    assert np.sum(gradient * direction) == pytest.approx(difference)
    wrapped = RegionConstraint(ImplicitShape.sphere(1.), image="wrapped")
    residual, _ = wrapped.evaluate([[6.2, 0, 0]], cell=cell, pbc=(True, False, False))
    assert residual[0] == pytest.approx(-.8)
