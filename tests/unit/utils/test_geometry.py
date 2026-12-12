"""
Unit tests for molcrys_kit.utils.geometry.
"""

import numpy as np
import pytest

from molcrys_kit.utils.geometry import (
    frac_to_cart,
    cart_to_frac,
    normalize_vector,
    distance_between_points,
    angle_between_vectors,
    dihedral_angle,
    minimum_image_distance,
    minimum_image_vector,
    volume_of_cell,
    calculate_center_of_mass,
    rotate_vector,
    get_rotation_matrix,
    get_missing_vectors,
    reduce_surface_lattice,
    calculate_dihedral_and_adjustment,
    kabsch_align,
    quaternion_slerp,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_quaternion,
    rotation_log_vector,
    rotation_to_axis_angle,
    se3_exp,
    se3_log,
)


class TestFracCart:
    """Fractional/cartesian coordinate conversion."""

    def test_frac_to_cart_center(self, cubic_lattice_5):
        cart = frac_to_cart(np.array([0.5, 0.5, 0.5]), cubic_lattice_5)
        np.testing.assert_allclose(cart, [2.5, 2.5, 2.5])

    def test_cart_to_frac_center(self, cubic_lattice_5):
        frac = cart_to_frac(np.array([2.5, 2.5, 2.5]), cubic_lattice_5)
        np.testing.assert_allclose(frac, [0.5, 0.5, 0.5])

    def test_roundtrip(self, cubic_lattice_5):
        frac = np.array([0.1, 0.2, 0.3])
        cart = frac_to_cart(frac, cubic_lattice_5)
        back = cart_to_frac(cart, cubic_lattice_5)
        np.testing.assert_allclose(back, frac)

    def test_rectangular_lattice(self):
        lattice = np.diag([10.0, 20.0, 30.0])
        frac = np.array([0.1, 0.2, 0.3])
        cart = frac_to_cart(frac, lattice)
        np.testing.assert_allclose(cart, [1.0, 4.0, 9.0])


class TestNormalizeVector:
    """Vector normalization."""

    def test_unit_axis(self):
        n = normalize_vector(np.array([3.0, 0.0, 0.0]))
        np.testing.assert_allclose(n, [1.0, 0.0, 0.0])

    def test_zero_vector(self):
        n = normalize_vector(np.array([0.0, 0.0, 0.0]))
        np.testing.assert_allclose(n, [0.0, 0.0, 0.0])

    def test_diagonal_unit_magnitude(self):
        n = normalize_vector(np.array([1.0, 1.0, 1.0]))
        assert abs(np.linalg.norm(n) - 1.0) < 1e-10


class TestDistanceAngle:
    """Distance and angle helpers."""

    def test_distance_axial(self):
        d = distance_between_points(np.array([0, 0, 0]), np.array([3, 0, 0]))
        assert abs(d - 3.0) < 1e-10

    def test_distance_diagonal(self):
        d = distance_between_points(np.array([0, 0, 0]), np.array([1.0, 1.0, 1.0]))
        assert abs(d - np.sqrt(3.0)) < 1e-10

    def test_angle_parallel(self):
        a = angle_between_vectors(np.array([1.0, 0, 0]), np.array([1.0, 0, 0]))
        assert abs(a) < 1e-10

    def test_angle_perpendicular(self):
        a = angle_between_vectors(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
        assert abs(a - np.pi / 2) < 1e-10

    def test_angle_antiparallel(self):
        a = angle_between_vectors(np.array([1.0, 0, 0]), np.array([-1.0, 0, 0]))
        assert abs(a - np.pi) < 1e-10

    def test_dihedral_finite(self):
        p1 = np.array([0.0, 0.0, 0.0])
        p2 = np.array([1.0, 0.0, 0.0])
        p3 = np.array([1.0, 1.0, 0.0])
        p4 = np.array([1.0, 1.0, 1.0])
        d = dihedral_angle(p1, p2, p3, p4)
        assert np.isfinite(d)

    def test_dihedral_trans(self):
        p1 = np.array([1.0, 1.0, 0.0])
        p2 = np.array([0.0, 0.0, 0.0])
        p3 = np.array([1.0, 0.0, 0.0])
        p4 = np.array([1.0, 1.0, 0.0])
        d = dihedral_angle(p1, p2, p3, p4)
        assert np.isfinite(d)
        assert abs(d) <= np.pi + 1e-10


class TestMinimumImage:
    """Minimum image distance."""

    def test_close_points(self, cubic_lattice_10):
        f1, f2 = np.array([0.1, 0.1, 0.1]), np.array([0.2, 0.2, 0.2])
        d = minimum_image_distance(f1, f2, cubic_lattice_10)
        direct = np.linalg.norm(frac_to_cart(f1 - f2, cubic_lattice_10))
        assert abs(d - direct) < 1e-10

    def test_wrap_opposite_edges(self, cubic_lattice_10):
        f1 = np.array([0.1, 0.1, 0.1])
        f2 = np.array([0.9, 0.9, 0.9])
        d = minimum_image_distance(f1, f2, cubic_lattice_10)
        expected = np.linalg.norm(np.array([0.2, 0.2, 0.2]) * 10.0)
        assert abs(d - expected) < 1e-10


class TestMinimumImageVector:
    """Minimum image vector function."""

    def test_single_vector(self, cubic_lattice_10):
        delta = np.array([0.8, 0.0, 0.0])
        v = minimum_image_vector(delta, cubic_lattice_10)
        assert abs(v[0] - (-2.0)) < 1e-10

    def test_batch_vectors(self, cubic_lattice_10):
        deltas = np.array([[0.8, 0.0, 0.0], [0.0, 0.0, 0.0]])
        vecs = minimum_image_vector(deltas, cubic_lattice_10)
        assert vecs.shape == (2, 3)
        assert abs(vecs[0, 0] - (-2.0)) < 1e-10
        np.testing.assert_allclose(vecs[1], [0, 0, 0], atol=1e-10)


class TestVolumeCenterOfMass:
    """Volume and center-of-mass."""

    def test_volume_cubic(self, cubic_lattice_5):
        v = volume_of_cell(cubic_lattice_5)
        assert abs(v - 125.0) < 1e-10

    def test_volume_rectangular(self):
        v = volume_of_cell(np.diag([3.0, 4.0, 5.0]))
        assert abs(v - 60.0) < 1e-10

    def test_com_equal_masses(self):
        coords = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        com = calculate_center_of_mass(coords, ["H", "H"])
        np.testing.assert_allclose(com, [1.0, 0.0, 0.0])

    def test_com_different_masses(self):
        coords = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        com = calculate_center_of_mass(coords, ["C", "H"])
        np.testing.assert_allclose(com, [2.0 / 13.0, 0.0, 0.0], atol=0.01)

    def test_com_empty(self):
        com = calculate_center_of_mass(np.array([]), [])
        np.testing.assert_allclose(com, [0, 0, 0])


class TestRotateVector:
    """Vector rotation."""

    def test_rotate_z_90(self):
        v = np.array([1.0, 0.0, 0.0])
        r = rotate_vector(v, np.array([0, 0, 1]), 90.0)
        np.testing.assert_allclose(r, [0.0, 1.0, 0.0], atol=1e-10)

    def test_rotate_zero_unchanged(self):
        v = np.array([1.0, 0.0, 0.0])
        r = rotate_vector(v, np.array([0, 1, 0]), 0.0)
        np.testing.assert_allclose(r, v, atol=1e-10)

    def test_rotate_360_returns_original(self):
        v = np.array([1.0, 2.0, 3.0])
        r = rotate_vector(v, np.array([0, 0, 1]), 360.0)
        np.testing.assert_allclose(r, v, atol=1e-10)


class TestRotationMatrix:
    """get_rotation_matrix utility."""

    def test_identity(self):
        R = get_rotation_matrix(np.array([0, 0, 1.0]), 0.0)
        np.testing.assert_allclose(R, np.eye(3), atol=1e-10)

    def test_90_deg_z(self):
        R = get_rotation_matrix(np.array([0, 0, 1.0]), np.pi / 2)
        v = R @ np.array([1.0, 0, 0])
        np.testing.assert_allclose(v, [0, 1, 0], atol=1e-10)

    def test_preserves_magnitude(self):
        R = get_rotation_matrix(np.array([1.0, 1.0, 1.0]), np.pi / 3)
        v = np.array([3.0, 4.0, 5.0])
        rotated = R @ v
        assert abs(np.linalg.norm(rotated) - np.linalg.norm(v)) < 1e-10

    def test_orthogonal(self):
        R = get_rotation_matrix(np.array([1.0, 0, 0]), np.pi / 4)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-10)

    def test_zero_axis_is_a_finite_noop(self):
        """A degenerate axis has an explicit identity/no-op behavior."""
        R = get_rotation_matrix(np.zeros(3), 0.2)
        np.testing.assert_array_equal(R, np.eye(3))
        assert np.all(np.isfinite(R))
        rotated = rotate_vector(np.array([1.0, 2.0, 3.0]), np.zeros(3), 30.0)
        np.testing.assert_allclose(rotated, [1.0, 2.0, 3.0])
        assert np.all(np.isfinite(rotated))

    def test_nonfinite_axis_is_rejected(self):
        with pytest.raises(ValueError, match="finite"):
            get_rotation_matrix(np.array([np.nan, 0.0, 0.0]), 0.2)


class TestRigidBodyGeometry:
    """Rigid-body math helpers for replica interpolation."""

    def test_kabsch_align_known_rotation(self):
        mobile = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]
        )
        mobile -= mobile.mean(axis=0)
        expected = get_rotation_matrix(np.array([0.0, 0.0, 1.0]), np.pi / 3)
        target = mobile @ expected.T
        rotation, rmsd = kabsch_align(mobile, target)
        np.testing.assert_allclose(rotation, expected, atol=1e-10)
        assert rmsd < 1e-10

    def test_rotation_axis_angle_roundtrip(self):
        expected = get_rotation_matrix(np.array([1.0, 2.0, 3.0]), 0.7)
        axis, angle = rotation_to_axis_angle(expected)
        reconstructed = get_rotation_matrix(axis, angle)
        np.testing.assert_allclose(reconstructed, expected, atol=1e-10)

    def test_se3_log_exp_roundtrip(self):
        rotation = get_rotation_matrix(np.array([0.2, 0.7, 0.4]), 0.8)
        translation = np.array([1.2, -0.4, 2.1])
        xi = se3_log(rotation, translation)
        out_rotation, out_translation = se3_exp(xi)
        np.testing.assert_allclose(out_rotation, rotation, atol=1e-10)
        np.testing.assert_allclose(out_translation, translation, atol=1e-10)

    def test_se3_pure_translation_roundtrip(self):
        translation = np.array([1.0, 2.0, 3.0])
        xi = se3_log(np.eye(3), translation)
        out_rotation, out_translation = se3_exp(xi)
        np.testing.assert_allclose(out_rotation, np.eye(3), atol=1e-10)
        np.testing.assert_allclose(out_translation, translation, atol=1e-10)

    def test_quaternion_slerp_endpoints(self):
        start = np.eye(3)
        end = get_rotation_matrix(np.array([0.0, 0.0, 1.0]), np.pi / 2)
        q0 = rotation_matrix_to_quaternion(start)
        q1 = rotation_matrix_to_quaternion(end)
        np.testing.assert_allclose(
            quaternion_to_rotation_matrix(quaternion_slerp(q0, q1, 0.0)),
            start,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            quaternion_to_rotation_matrix(quaternion_slerp(q0, q1, 1.0)),
            end,
            atol=1e-10,
        )


class TestGetMissingVectors:
    """Missing coordination vectors."""

    def test_linear_no_neighbors(self):
        center = np.array([0.0, 0.0, 0.0])
        vecs = get_missing_vectors(center, [], "linear", 1.0)
        assert len(vecs) == 2

    def test_linear_one_neighbor(self):
        center = np.array([0.0, 0.0, 0.0])
        vecs = get_missing_vectors(center, [np.array([1, 0, 0])], "linear", 1.0)
        assert len(vecs) == 1

    def test_linear_saturated(self):
        center = np.zeros(3)
        vecs = get_missing_vectors(
            center,
            [np.array([1, 0, 0]), np.array([-1, 0, 0])],
            "linear",
            1.0,
        )
        assert len(vecs) == 0

    def test_tetrahedral_one_neighbor(self):
        center = np.array([0.0, 0.0, 0.0])
        vecs = get_missing_vectors(center, [np.array([1, 0, 0])], "tetrahedral", 1.0)
        assert len(vecs) == 3

    def test_tetrahedral_no_neighbors(self):
        vecs = get_missing_vectors(np.zeros(3), [], "tetrahedral", 1.0)
        assert len(vecs) == 4

    def test_tetrahedral_two_neighbors(self):
        center = np.zeros(3)
        neighbors = [np.array([1, 0, 0]), np.array([0, 1, 0])]
        vecs = get_missing_vectors(center, neighbors, "tetrahedral", 1.0)
        assert len(vecs) == 2

    def test_tetrahedral_three_neighbors(self):
        s = 1 / np.sqrt(3)
        center = np.zeros(3)
        neighbors = [
            np.array([s, s, s]),
            np.array([s, -s, -s]),
            np.array([-s, s, -s]),
        ]
        vecs = get_missing_vectors(center, neighbors, "tetrahedral", 1.0)
        assert len(vecs) == 1

    def test_trigonal_planar_two_neighbors(self):
        center = np.array([0.0, 0.0, 0.0])
        neighbors = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0])]
        vecs = get_missing_vectors(center, neighbors, "trigonal_planar", 1.0)
        assert len(vecs) == 1

    def test_trigonal_planar_no_neighbors(self):
        vecs = get_missing_vectors(np.zeros(3), [], "trigonal_planar", 1.0)
        assert len(vecs) == 3

    def test_trigonal_planar_one_neighbor(self):
        vecs = get_missing_vectors(
            np.zeros(3), [np.array([1, 0, 0])], "trigonal_planar", 1.0
        )
        assert len(vecs) == 2

    def test_bent_one_neighbor(self):
        center = np.array([0.0, 0.0, 0.0])
        vecs = get_missing_vectors(center, [np.array([1, 0, 0])], "bent", 1.0)
        assert len(vecs) == 1

    def test_bent_no_neighbors(self):
        vecs = get_missing_vectors(np.zeros(3), [], "bent", 1.0)
        assert len(vecs) == 2

    def test_trigonal_pyramidal_no_neighbors(self):
        vecs = get_missing_vectors(np.zeros(3), [], "trigonal_pyramidal", 1.0)
        assert len(vecs) == 3

    def test_trigonal_pyramidal_one_neighbor(self):
        vecs = get_missing_vectors(
            np.zeros(3), [np.array([1, 0, 0])], "trigonal_pyramidal", 1.0
        )
        assert len(vecs) == 2

    def test_trigonal_pyramidal_two_neighbors(self):
        vecs = get_missing_vectors(
            np.zeros(3),
            [np.array([1, 0, 0]), np.array([0, 1, 0])],
            "trigonal_pyramidal",
            1.0,
        )
        assert len(vecs) == 1

    def test_planar_bisector_two_neighbors(self):
        center = np.zeros(3)
        n1 = np.array([1.0, 0.0, 0.0])
        n2 = np.array([0.0, 1.0, 0.0])
        vecs = get_missing_vectors(center, [n1, n2], "planar_bisector", 1.0)
        assert len(vecs) == 1
        assert abs(np.linalg.norm(vecs[0]) - 1.0) < 1e-6

    def test_octahedral_no_neighbors(self):
        vecs = get_missing_vectors(np.zeros(3), [], "octahedral", 1.0)
        assert len(vecs) == 6

    def test_octahedral_one_neighbor(self):
        vecs = get_missing_vectors(
            np.zeros(3), [np.array([1, 0, 0])], "octahedral", 1.0
        )
        assert len(vecs) == 5

    def test_trigonal_bipyramidal_no_neighbors(self):
        vecs = get_missing_vectors(np.zeros(3), [], "trigonal_bipyramidal", 1.0)
        assert len(vecs) == 5

    def test_unknown_geometry(self):
        vecs = get_missing_vectors(np.zeros(3), [], "nonexistent", 1.0)
        assert len(vecs) == 0


class TestReduceSurfaceLattice:
    """Gauss reduction for surface lattice."""

    def test_already_reduced(self):
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([0.0, 1.0, 0.0])
        lattice = np.eye(3) * 10.0
        r1, r2 = reduce_surface_lattice(v1, v2, lattice)
        np.testing.assert_allclose(np.linalg.norm(r1), 1.0, atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(r2), 1.0, atol=1e-10)

    def test_reduces_non_orthogonal(self):
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([3.0, 1.0, 0.0])
        lattice = np.eye(3)
        r1, r2 = reduce_surface_lattice(v1, v2, lattice)
        assert np.linalg.norm(r1) <= np.linalg.norm(v2)
        assert np.linalg.norm(r2) <= np.linalg.norm(v2) + 1e-10


class TestDihedralAndAdjustment:
    """calculate_dihedral_and_adjustment."""

    def test_no_neighbors_returns_zero(self):
        result = calculate_dihedral_and_adjustment(
            np.array([0, 0, 0]), np.array([1, 0, 0]), [], []
        )
        assert result == 0.0

    def test_finite_result(self):
        result = calculate_dihedral_and_adjustment(
            np.array([0, 0, 0]),
            np.array([1.5, 0, 0]),
            [np.array([0, 1, 0])],
            [np.array([1.5, 1, 0])],
        )
        assert np.isfinite(result)


class TestRotationToAxisAngleResolution:
    """The angle of a rotation near 0 and near pi is resolved to round-off.

    ``arccos((trace - 1) / 2)`` cannot resolve an angle below sqrt(eps) = 1.5e-8
    rad, because cos(theta) differs from 1 by theta**2 / 2. ``atan2`` of the
    antisymmetric part does. Tolerances are in radians and follow from the
    round-off of the matrix entries: an entry carries an absolute error of a few
    ulp of 1, so the sine part of a rotation by theta is known to a few eps, not
    to a relative few eps.
    """

    EPS = float(np.finfo(float).eps)
    #: rad. A few ulp of 1: the absolute error of the antisymmetric part.
    ANGLE_ATOL = 8.0 * EPS
    AXIS = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)

    @pytest.mark.parametrize("theta", [1e-9, 1e-8, 3e-8, 1e-7, 1e-6, 1e-3])
    def test_small_angles_are_recovered_not_snapped_or_quantised(self, theta):
        rotation = get_rotation_matrix(self.AXIS, theta)
        axis, angle = rotation_to_axis_angle(rotation)
        assert angle == pytest.approx(theta, abs=self.ANGLE_ATOL)
        # The axis is known to the same absolute error divided by the angle.
        assert np.linalg.norm(axis - self.AXIS) <= 16.0 * self.EPS / theta
        reconstructed = get_rotation_matrix(axis, angle)
        np.testing.assert_allclose(reconstructed, rotation, rtol=0, atol=self.ANGLE_ATOL)

    def test_identity_round_off_is_the_identity(self):
        rng = np.random.default_rng(20260101)
        for _ in range(200):
            noise = rng.normal(size=(3, 3)) * self.EPS
            axis, angle = rotation_to_axis_angle(np.eye(3) + noise)
            assert angle == 0.0
            np.testing.assert_array_equal(axis, [1.0, 0.0, 0.0])

    def test_a_rotation_times_its_inverse_is_the_identity(self):
        for theta in (0.3, 1.1, 2.9):
            rotation = get_rotation_matrix(self.AXIS, theta)
            identity = rotation @ get_rotation_matrix(self.AXIS, -theta)
            _, angle = rotation_to_axis_angle(identity)
            assert angle == 0.0

    @pytest.mark.parametrize("theta", [0.7, 2.0])
    def test_a_1e13_perturbation_moves_the_angle_by_about_as_much(self, theta):
        rotation = get_rotation_matrix(self.AXIS, theta)
        _, reference = rotation_to_axis_angle(rotation)
        rng = np.random.default_rng(7)
        for _ in range(20):
            noise = rng.normal(size=(3, 3)) * 1e-13
            _, angle = rotation_to_axis_angle(rotation + noise)
            assert abs(angle - reference) <= 1e-12

    @pytest.mark.parametrize("gap", [1e-3, 1e-5, 1e-7, 1e-8, 1e-9])
    def test_angles_close_to_pi_keep_their_angle_axis_and_sense(self, gap):
        theta = np.pi - gap
        rotation = get_rotation_matrix(self.AXIS, theta)
        axis, angle = rotation_to_axis_angle(rotation)
        assert angle == pytest.approx(theta, abs=self.ANGLE_ATOL)
        # Short of pi the sense of the turn is resolved: the axis is the one the
        # matrix was built from, not its negative (a turn the other way round).
        np.testing.assert_allclose(axis, self.AXIS, rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            get_rotation_matrix(axis, angle), rotation, rtol=0, atol=1e-9
        )

    def test_at_pi_the_axis_is_a_direction_whatever_its_sign(self):
        rotation = get_rotation_matrix(self.AXIS, np.pi)
        axis, angle = rotation_to_axis_angle(rotation)
        assert angle == pytest.approx(np.pi, abs=self.ANGLE_ATOL)
        assert abs(float(axis @ self.AXIS)) == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(
            get_rotation_matrix(axis, angle), rotation, rtol=0, atol=1e-12
        )

    @pytest.mark.parametrize(
        "rotation",
        [np.diag([1.0, -1.0, -1.0]), np.diag([-1.0, 1.0, -1.0]), np.diag([-1.0, -1.0, 1.0])],
    )
    def test_exact_half_turns(self, rotation):
        axis, angle = rotation_to_axis_angle(rotation)
        assert angle == pytest.approx(np.pi, abs=self.ANGLE_ATOL)
        np.testing.assert_allclose(rotation @ axis, axis, atol=self.ANGLE_ATOL)
        assert np.linalg.norm(axis) == pytest.approx(1.0, abs=self.ANGLE_ATOL)

    def test_the_log_vector_is_continuous_through_the_old_resolution_floor(self):
        """omega = axis * angle varies smoothly across 1.5e-8 rad.

        With arccos the log vector jumped from 0 to 1.5e-8 and back as theta
        crossed the quantisation steps; here it equals theta * axis throughout.
        """
        for theta in np.geomspace(1e-9, 1e-6, 25):
            rotation = get_rotation_matrix(self.AXIS, theta)
            omega = rotation_log_vector(rotation)
            np.testing.assert_allclose(
                omega, theta * self.AXIS, rtol=0, atol=self.ANGLE_ATOL
            )
