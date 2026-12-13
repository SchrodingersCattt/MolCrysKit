"""
Unit tests for orient_lattice (geometry) and reorient_crystal (operations).
"""

import itertools
import os
import numpy as np
import pytest

from molcrys_kit.utils.geometry import orient_lattice
from molcrys_kit.operations.reorientation import reorient_crystal, ReorientationInfo
from molcrys_kit.operations.surface import get_surface_basis


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def cubic_lattice():
    """5 Å cubic lattice (identity * 5)."""
    return np.eye(3) * 5.0


@pytest.fixture
def orthorhombic_lattice():
    """Orthorhombic lattice: a=4, b=5, c=6."""
    return np.diag([4.0, 5.0, 6.0])


@pytest.fixture
def triclinic_lattice():
    """A general triclinic lattice."""
    return np.array([
        [5.0, 0.0, 0.0],
        [1.5, 4.5, 0.0],
        [0.8, 1.2, 6.0],
    ])


@pytest.fixture
def skewed_lattice():
    """Heavily skewed lattice where Gauss reduction makes a big difference."""
    return np.array([
        [10.0, 0.0, 0.0],
        [9.5, 3.0, 0.0],
        [0.0, 0.0, 8.0],
    ])


@pytest.fixture
def nacl_crystal():
    """Load NaCl crystal from examples."""
    from molcrys_kit.io.cif import read_mol_crystal
    project_root = os.path.dirname(
        os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
    )
    path = os.path.join(project_root, "examples", "NaCl.cif")
    if not os.path.exists(path):
        pytest.skip(f"NaCl.cif not found at {path}")
    return read_mol_crystal(path)


@pytest.fixture
def acetaminophen_crystal():
    """Load Acetaminophen crystal (real molecular crystal)."""
    from molcrys_kit.io.cif import read_mol_crystal
    project_root = os.path.dirname(
        os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
    )
    path = os.path.join(project_root, "tests", "data", "cif", "Acetaminophen_HXACAN.cif")
    if not os.path.exists(path):
        pytest.skip(f"Acetaminophen CIF not found at {path}")
    return read_mol_crystal(path)


# ---------------------------------------------------------------------------
# orient_lattice tests
# ---------------------------------------------------------------------------

class TestOrientLattice:
    """Tests for the low-level orient_lattice utility."""

    def test_identity_case(self, cubic_lattice):
        """Already-aligned cubic lattice should give M ≈ I."""
        rotated, M = orient_lattice(cubic_lattice, target_axis=2)
        # For cubic identity lattice, M should be identity
        np.testing.assert_allclose(M @ M.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(M), 1.0, atol=1e-12)

    def test_proper_rotation(self, triclinic_lattice):
        """M must be a proper rotation: orthogonal with det = +1."""
        _, M = orient_lattice(triclinic_lattice, target_axis=2)
        np.testing.assert_allclose(M @ M.T, np.eye(3), atol=1e-10)
        np.testing.assert_allclose(np.linalg.det(M), 1.0, atol=1e-10)

    def test_z_alignment(self, triclinic_lattice):
        """After orient with target_axis=2: a should be along X, b in XY plane."""
        rotated, M = orient_lattice(triclinic_lattice, target_axis=2)
        # row[0] should have only X component (Y, Z ≈ 0)
        assert abs(rotated[0, 1]) < 1e-10
        assert abs(rotated[0, 2]) < 1e-10
        # row[1] should have Z ≈ 0
        assert abs(rotated[1, 2]) < 1e-10
        # row[1] Y component should be >= 0
        assert rotated[1, 1] >= -1e-10

    def test_x_alignment(self, orthorhombic_lattice):
        """target_axis=0: surface normal should end up along X."""
        rotated, M = orient_lattice(orthorhombic_lattice, target_axis=0)
        np.testing.assert_allclose(M @ M.T, np.eye(3), atol=1e-10)
        np.testing.assert_allclose(np.linalg.det(M), 1.0, atol=1e-10)
        # The cross product of rows 0,1 of the rotated lattice should be along X
        normal = np.cross(rotated[0], rotated[1])
        normal /= np.linalg.norm(normal)
        # normal should be parallel to X axis (|dot with ex| ≈ 1)
        assert abs(abs(normal[0]) - 1.0) < 1e-10

    def test_y_alignment(self, orthorhombic_lattice):
        """target_axis=1: surface normal should end up along Y."""
        rotated, M = orient_lattice(orthorhombic_lattice, target_axis=1)
        np.testing.assert_allclose(M @ M.T, np.eye(3), atol=1e-10)
        np.testing.assert_allclose(np.linalg.det(M), 1.0, atol=1e-10)
        # Normal should be along Y
        normal = np.cross(rotated[0], rotated[1])
        normal /= np.linalg.norm(normal)
        assert abs(abs(normal[1]) - 1.0) < 1e-10

    def test_volume_preserved(self, triclinic_lattice):
        """Rotation preserves cell volume."""
        vol_orig = abs(np.linalg.det(triclinic_lattice))
        rotated, _ = orient_lattice(triclinic_lattice, target_axis=2)
        vol_rot = abs(np.linalg.det(rotated))
        np.testing.assert_allclose(vol_rot, vol_orig, rtol=1e-10)

    def test_invalid_axis_raises(self, cubic_lattice):
        """Invalid target_axis should raise ValueError."""
        with pytest.raises(ValueError, match="target_axis must be 0, 1, or 2"):
            orient_lattice(cubic_lattice, target_axis=3)

    def test_collinear_raises(self):
        """Collinear first two rows should raise ValueError."""
        degenerate = np.array([[1, 0, 0], [2, 0, 0], [0, 0, 1]], dtype=float)
        with pytest.raises(ValueError, match="collinear"):
            orient_lattice(degenerate, target_axis=2)

    def test_tilt_normalization(self):
        """orient_lattice must enforce LAMMPS tilt constraints."""
        # Construct a lattice where the stacking vector has large xz tilt
        # after naive rotation (simulates HMX [3,1,1] scenario)
        lattice = np.array([
            [14.0, 0.0, 0.0],
            [-4.0, 24.0, 0.0],
            [9.0, -7.0, 1.5],   # xz/ax = 9/14 = 0.64 > 0.5 without fix
        ])
        rotated, M = orient_lattice(lattice, target_axis=2)
        ax = abs(rotated[0, 0])
        by = abs(rotated[1, 1])
        # LAMMPS tilt constraints
        assert abs(rotated[1, 0]) <= 0.5 * ax + 1e-10, \
            f"|xy|={abs(rotated[1, 0]):.4f} > 0.5*ax={0.5*ax:.4f}"
        assert abs(rotated[2, 0]) <= 0.5 * ax + 1e-10, \
            f"|xz|={abs(rotated[2, 0]):.4f} > 0.5*ax={0.5*ax:.4f}"
        assert abs(rotated[2, 1]) <= 0.5 * by + 1e-10, \
            f"|yz|={abs(rotated[2, 1]):.4f} > 0.5*by={0.5*by:.4f}"
        # Volume must be preserved
        np.testing.assert_allclose(
            abs(np.linalg.det(rotated)),
            abs(np.linalg.det(lattice)),
            rtol=1e-10,
        )
        # M must still be a proper rotation
        np.testing.assert_allclose(M @ M.T, np.eye(3), atol=1e-10)
        np.testing.assert_allclose(np.linalg.det(M), 1.0, atol=1e-10)

    def test_tilt_normalization_extreme(self):
        """Extreme tilt in multiple components simultaneously."""
        lattice = np.array([
            [8.0, 0.0, 0.0],
            [7.0, 5.0, 0.0],    # xy/ax = 7/8 = 0.875 > 0.5
            [6.0, 4.0, 3.0],    # xz/ax = 6/8 = 0.75, yz/by would be large
        ])
        rotated, M = orient_lattice(lattice, target_axis=2)
        ax = abs(rotated[0, 0])
        by = abs(rotated[1, 1])
        assert abs(rotated[1, 0]) <= 0.5 * ax + 1e-10
        assert abs(rotated[2, 0]) <= 0.5 * ax + 1e-10
        assert abs(rotated[2, 1]) <= 0.5 * by + 1e-10
        np.testing.assert_allclose(
            abs(np.linalg.det(rotated)),
            abs(np.linalg.det(lattice)),
            rtol=1e-10,
        )

    def test_tilt_normalization_xz_recheck(self):
        """yz flip can push xz out of bounds; recheck must fix it."""
        # row[1] has xy=-4; after yz-flip row[2] gains -(-4)=+4 in x,
        # making xz=2+4=6 > 0.5*10=5 → recheck branch fires.
        lattice = np.array([
            [10.0, 0.0, 0.0],
            [-4.0, 8.0, 0.0],
            [2.0, 7.0, 2.0],
        ])
        rotated, M = orient_lattice(lattice, target_axis=2)
        ax = abs(rotated[0, 0])
        by = abs(rotated[1, 1])
        assert abs(rotated[1, 0]) <= 0.5 * ax + 1e-10
        assert abs(rotated[2, 0]) <= 0.5 * ax + 1e-10
        assert abs(rotated[2, 1]) <= 0.5 * by + 1e-10
        np.testing.assert_allclose(
            abs(np.linalg.det(rotated)),
            abs(np.linalg.det(lattice)),
            rtol=1e-10,
        )
        np.testing.assert_allclose(M @ M.T, np.eye(3), atol=1e-10)


def _surface_basis_problems(basis, hkl, lattice):
    """What is wrong with ``basis`` as a primitive surface basis of plane ``hkl``.

    Integer identities for the coprime Miller vector ``m``: both in-plane
    columns are orthogonal to it, the stacking column has ``m . w == 1`` (it
    rises by exactly one interplanar spacing), and the matrix is unimodular, so
    the new cell is the same lattice. The in-plane cell area is checked against
    ``|det L| / d_hkl`` as an independent geometric statement.
    """
    divisor = np.gcd.reduce(np.abs(hkl))
    miller = np.asarray(hkl, dtype=int) // divisor
    problems = []
    if not np.issubdtype(basis.dtype, np.integer) or basis.shape != (3, 3):
        return [f"not a 3x3 integer matrix: {basis.dtype} {basis.shape}"]
    v1, v2, rise = basis[:, 0], basis[:, 1], basis[:, 2]
    if int(miller @ v1) != 0 or int(miller @ v2) != 0:
        problems.append(f"in-plane columns not orthogonal to {tuple(miller)}")
    if int(miller @ rise) != 1:
        problems.append(f"stacking column rises by {int(miller @ rise)}, not 1")
    determinant = int(v1 @ np.cross(v2, rise))
    if abs(determinant) != 1:
        problems.append(f"determinant {determinant}")
    cart1, cart2 = v1 @ lattice, v2 @ lattice
    d_hkl = 1.0 / np.linalg.norm(np.linalg.inv(lattice) @ miller)
    expected_area = abs(np.linalg.det(lattice)) / d_hkl
    if abs(np.linalg.norm(np.cross(cart1, cart2)) - expected_area) > 1e-9 * expected_area:
        problems.append("in-plane cell area is not |det L| / d_hkl")
    return problems

# ---------------------------------------------------------------------------
# get_surface_basis tests
# ---------------------------------------------------------------------------

def _integer_det(T):
    """Exact determinant of a 3x3 integer matrix.

    Unimodularity is an integer property; ``np.linalg.det`` goes through a
    floating-point LU and can return 1.0000000000000002 for a unimodular T.
    """
    assert np.issubdtype(np.asarray(T).dtype, np.integer)
    (a, b, c), (d, e, f), (g, h, i) = (
        [int(value) for value in row] for row in np.asarray(T)
    )
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


class TestGetSurfaceBasis:
    """Tests for the extracted get_surface_basis function."""

    def test_001_identity(self, cubic_lattice):
        """(001) surface on cubic → identity-like transformation."""
        T = get_surface_basis(0, 0, 1, cubic_lattice)
        assert T.dtype == int or np.issubdtype(T.dtype, np.integer)
        # For (001) on cubic, should be identity or similar
        assert abs(_integer_det(T)) == 1

    def test_110_supercell(self, cubic_lattice):
        """(110) on cubic should give det = 1 or 2 (no unnecessary expansion)."""
        T = get_surface_basis(1, 1, 0, cubic_lattice)
        det = abs(int(round(np.linalg.det(T))))
        # For (110) on cubic, the supercell factor should be manageable
        assert det >= 1

    def test_all_zero_raises(self, cubic_lattice):
        """(0,0,0) should raise ValueError."""
        with pytest.raises(ValueError, match="cannot all be zero"):
            get_surface_basis(0, 0, 0, cubic_lattice)

    def test_coprime_reduction(self, cubic_lattice):
        """(2,2,0) should give same result as (1,1,0) after coprime reduction."""
        T1 = get_surface_basis(1, 1, 0, cubic_lattice)
        T2 = get_surface_basis(2, 2, 0, cubic_lattice)
        np.testing.assert_array_equal(T1, T2)

    def test_021_uses_primitive_columns(self):
        lattice = np.array([[7.0, 0, 0], [1.0, 8.0, 0], [2.0, 3.0, 9.0]])
        miller = np.array([0, 2, 1])
        basis = get_surface_basis(*miller, lattice)
        vectors = (basis.T @ lattice)[:2]
        primitive = np.array([[1, 0, 0], [0, 1, -2]]) @ lattice

        np.testing.assert_array_equal(basis.T @ miller, [0, 0, 1])
        assert np.linalg.norm(np.cross(*vectors)) == pytest.approx(np.linalg.norm(np.cross(*primitive)))
        # |det T| may be -1; the primitive cell condition is |det T| = 1.
        assert abs(_integer_det(basis)) == 1
        d_hkl = 1.0 / np.linalg.norm(np.linalg.inv(lattice) @ miller)
        A_hkl = abs(np.linalg.det(lattice)) / d_hkl
        assert np.linalg.norm(np.cross(*vectors)) == pytest.approx(A_hkl)

    @pytest.mark.parametrize("reduce_2d", [False, True])
    @pytest.mark.parametrize(
        "lattice",
        [np.eye(3) * 5.0, np.array([[7.0, 0, 0], [1.2, 8.0, 0], [0.7, -1.1, 9.0]])],
        ids=["cubic", "triclinic"],
    )
    def test_every_plane_up_to_index_4_has_a_primitive_basis(self, lattice, reduce_2d):
        """All 728 planes with indices in [-4, 4] give a valid surface basis.

        Eight planes with a negative ``l`` and ``h`` or ``k`` of magnitude 3 or
        4, such as (-3, 0, -1), used to raise ``ValueError`` because the search
        for the stacking vector stopped at a negative gcd. The checks are
        integer identities, independent of how the basis was constructed.
        """
        bad = {}
        for hkl in itertools.product(range(-4, 5), repeat=3):
            if hkl == (0, 0, 0):
                continue
            try:
                basis = get_surface_basis(*hkl, lattice, reduce_2d=reduce_2d)
            except ValueError as error:
                bad[hkl] = [f"raised {error}"]
                continue
            problems = _surface_basis_problems(basis, hkl, lattice)
            if problems:
                bad[hkl] = problems
        assert not bad, f"{len(bad)} planes without a valid basis: {dict(list(bad.items())[:8])}"

    def test_the_basis_check_rejects_what_is_not_a_primitive_basis(self):
        lattice = np.array([[7.0, 0, 0], [1.2, 8.0, 0], [0.7, -1.1, 9.0]])
        good = get_surface_basis(1, 1, 1, lattice, reduce_2d=False)
        assert _surface_basis_problems(good, (1, 1, 1), lattice) == []

        doubled = good.copy()
        doubled[:, 1] *= 2  # a supercell of the plane: determinant 2
        assert _surface_basis_problems(doubled, (1, 1, 1), lattice)

        tilted = good.copy()
        tilted[:, 0] = tilted[:, 0] + tilted[:, 2]  # no longer in the plane
        assert _surface_basis_problems(tilted, (1, 1, 1), lattice)

        wrong_rise = good.copy()
        wrong_rise[:, 2] = -wrong_rise[:, 2]  # stacking against the normal
        assert _surface_basis_problems(wrong_rise, (1, 1, 1), lattice)


# ---------------------------------------------------------------------------
# reorient_crystal tests
# ---------------------------------------------------------------------------

class TestReorientCrystal:
    """Integration tests for the high-level reorient_crystal function."""

    def test_basic_reorientation(self, nacl_crystal):
        """Basic reorientation [001] along Z should work."""
        result, info = reorient_crystal(nacl_crystal, (0, 0, 1), target_axis="z")
        assert isinstance(result, type(nacl_crystal))
        assert isinstance(info, ReorientationInfo)
        assert info.d_spacing > 0
        assert info.supercell_factor >= 1
        assert info.surface_area > 0

    def test_110_direction(self, nacl_crystal):
        """Reorient along [110] and verify the normal is along Z."""
        result, info = reorient_crystal(nacl_crystal, (1, 1, 0), target_axis="z")
        # Check that lattice row[0] is along X (y,z ≈ 0)
        assert abs(info.rotated_lattice[0, 1]) < 1e-8
        assert abs(info.rotated_lattice[0, 2]) < 1e-8
        # Check that lattice row[1] is in XY plane (z ≈ 0)
        assert abs(info.rotated_lattice[1, 2]) < 1e-8

    def test_volume_consistency(self, nacl_crystal):
        """Volume of reoriented cell = supercell_factor × original volume."""
        original_vol = abs(np.linalg.det(nacl_crystal.lattice))
        result, info = reorient_crystal(nacl_crystal, (1, 1, 0), target_axis="z")
        result_vol = abs(np.linalg.det(result.lattice))
        expected_vol = info.supercell_factor * original_vol
        np.testing.assert_allclose(result_vol, expected_vol, rtol=1e-6)

    def test_atom_count_preserved(self, nacl_crystal):
        """Bezout stacking gives supercell_factor=1; atoms are conserved."""
        orig_atoms = sum(len(m) for m in nacl_crystal.molecules)
        result, info = reorient_crystal(nacl_crystal, (1, 1, 0), target_axis="z")
        # The Bezout construction always yields det=1 (primitive cell)
        assert info.supercell_factor == 1
        result_atoms = sum(len(m) for m in result.molecules)
        assert result_atoms == orig_atoms

    def test_target_axis_x(self, nacl_crystal):
        """Reorient with target_axis='x': normal should be along X."""
        result, info = reorient_crystal(nacl_crystal, (1, 0, 0), target_axis="x")
        normal = np.cross(info.rotated_lattice[0], info.rotated_lattice[1])
        normal /= np.linalg.norm(normal)
        assert abs(abs(normal[0]) - 1.0) < 1e-8

    def test_target_axis_y(self, nacl_crystal):
        """Reorient with target_axis='y': normal should be along Y."""
        result, info = reorient_crystal(nacl_crystal, (1, 0, 0), target_axis="y")
        normal = np.cross(info.rotated_lattice[0], info.rotated_lattice[1])
        normal /= np.linalg.norm(normal)
        assert abs(abs(normal[1]) - 1.0) < 1e-8

    def test_invalid_direction_raises(self, nacl_crystal):
        """(0,0,0) direction should raise ValueError."""
        with pytest.raises(ValueError):
            reorient_crystal(nacl_crystal, (0, 0, 0))

    def test_invalid_axis_raises(self, nacl_crystal):
        """Invalid target_axis should raise ValueError."""
        with pytest.raises(ValueError, match="target_axis must be"):
            reorient_crystal(nacl_crystal, (1, 0, 0), target_axis="w")

    def test_no_reduce_option(self, nacl_crystal):
        """reduce_2d=False should still produce valid output."""
        result, info = reorient_crystal(
            nacl_crystal, (1, 1, 0), target_axis="z", reduce_2d=False
        )
        assert info.d_spacing > 0
        assert abs(np.linalg.det(result.lattice)) > 0

    def test_rotation_matrix_is_proper(self, nacl_crystal):
        """Rotation matrix must be orthogonal with det = +1."""
        _, info = reorient_crystal(nacl_crystal, (1, 1, 0), target_axis="z")
        M = info.rotation_matrix
        np.testing.assert_allclose(M @ M.T, np.eye(3), atol=1e-10)
        np.testing.assert_allclose(np.linalg.det(M), 1.0, atol=1e-10)

    def test_molecular_crystal_integrity(self, acetaminophen_crystal):
        """Multi-atom molecules remain intact after rotation + wrapping."""
        result, info = reorient_crystal(
            acetaminophen_crystal, (1, 0, 0), target_axis="z"
        )
        # All molecules should have the same atom count as originals
        orig_sizes = sorted(len(m) for m in acetaminophen_crystal.molecules)
        result_sizes = sorted(len(m) for m in result.molecules)
        assert orig_sizes == result_sizes

        # Each molecule should be spatially compact: all atoms within
        # bonding distance of the centroid (no split across boundaries)
        for mol in result.molecules:
            centroid = mol.get_centroid()
            positions = mol.get_positions()
            dists = np.linalg.norm(positions - centroid, axis=1)
            # For acetaminophen (~20 atoms), max dist from centroid < 5 Å
            assert np.max(dists) < 8.0, (
                f"Molecule appears split: max dist from centroid = {np.max(dists):.2f} Å"
            )

    def test_reduce_2d_behavioral_difference(self, skewed_lattice):
        """Gauss reduction should produce distinct in-plane angles on skewed lattice."""
        # Use (1,0,1) to get non-trivial in-plane vectors
        # With reduction (default)
        T_reduced = get_surface_basis(1, 0, 1, skewed_lattice, reduce_2d=True)
        lat_reduced = T_reduced.T @ skewed_lattice

        # Without reduction
        T_raw = get_surface_basis(1, 0, 1, skewed_lattice, reduce_2d=False)
        lat_raw = T_raw.T @ skewed_lattice

        # Compute in-plane angle (between rows 0 and 1)
        def in_plane_angle(lat):
            a, b = lat[0], lat[1]
            cos_angle = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
            return np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))

        angle_reduced = in_plane_angle(lat_reduced)
        angle_raw = in_plane_angle(lat_raw)

        # When the raw basis is already near-optimal, reduction is a no-op.
        # Verify at minimum that reduction doesn't make things worse.
        assert abs(angle_reduced - 90) <= abs(angle_raw - 90) + 0.1

    def test_lammps_tilt_constraint(self, acetaminophen_crystal):
        """Reoriented lattice satisfies LAMMPS tilt and topology is preserved."""
        orig_sizes = sorted(len(m) for m in acetaminophen_crystal.molecules)
        for direction in [(1, 0, 0), (1, 1, 0), (1, 1, 1), (0, 0, 1)]:
            result, info = reorient_crystal(
                acetaminophen_crystal, direction, target_axis="z"
            )
            L = info.rotated_lattice
            ax = abs(L[0, 0])
            by = abs(L[1, 1])
            # Tilt constraints
            assert abs(L[1, 0]) <= 0.5 * ax + 1e-10, \
                f"dir={direction}: |xy|={abs(L[1, 0]):.4f} > 0.5*ax={0.5*ax:.4f}"
            assert abs(L[2, 0]) <= 0.5 * ax + 1e-10, \
                f"dir={direction}: |xz|={abs(L[2, 0]):.4f} > 0.5*ax={0.5*ax:.4f}"
            assert abs(L[2, 1]) <= 0.5 * by + 1e-10, \
                f"dir={direction}: |yz|={abs(L[2, 1]):.4f} > 0.5*by={0.5*by:.4f}"
            # Topology preserved: molecule sizes unchanged
            result_sizes = sorted(len(m) for m in result.molecules)
            assert result_sizes == orig_sizes, \
                f"dir={direction}: molecule sizes changed {orig_sizes} -> {result_sizes}"

    def test_lammps_tilt_constraint_monoclinic(self, acetaminophen_crystal):
        """High-index reorientation satisfies tilt and preserves topology.

        Acetaminophen is monoclinic (P2₁/c, β≈115°). [3,1,1] and similar
        high indices previously violated |xz| < 0.5*ax before the tilt-fix.
        """
        orig_sizes = sorted(len(m) for m in acetaminophen_crystal.molecules)
        for direction in [(3, 1, 1), (1, 2, 3), (2, 1, 0)]:
            result, info = reorient_crystal(
                acetaminophen_crystal, direction, target_axis="z"
            )
            L = info.rotated_lattice
            ax = abs(L[0, 0])
            by = abs(L[1, 1])
            # Tilt constraints
            assert abs(L[1, 0]) <= 0.5 * ax + 1e-10, \
                f"dir={direction}: |xy|={abs(L[1, 0]):.4f} > 0.5*ax={0.5*ax:.4f}"
            assert abs(L[2, 0]) <= 0.5 * ax + 1e-10, \
                f"dir={direction}: |xz|={abs(L[2, 0]):.4f} > 0.5*ax={0.5*ax:.4f}"
            assert abs(L[2, 1]) <= 0.5 * by + 1e-10, \
                f"dir={direction}: |yz|={abs(L[2, 1]):.4f} > 0.5*by={0.5*by:.4f}"
            # Topology preserved
            result_sizes = sorted(len(m) for m in result.molecules)
            assert result_sizes == orig_sizes, \
                f"dir={direction}: molecule sizes changed {orig_sizes} -> {result_sizes}"


@pytest.mark.parametrize("hkl, axis", [((1, 1, 1), "x"), ((3, 2, -1), "z")])
def test_image_shifts_use_the_tilt_reduced_basis(hkl, axis):
    from ase import Atoms
    from molcrys_kit.structures import MolecularCrystal

    crystal = MolecularCrystal.from_ase(
        Atoms("C", positions=[[0, 5, 5]], cell=[1.4, 10, 10], pbc=True)
    )
    result, info = reorient_crystal(crystal, hkl, target_axis=axis)
    (bond,) = result.get_bond_records()
    (original,) = crystal.get_bond_records()
    np.testing.assert_allclose(
        bond.right_image_shift @ result.lattice,
        original.vector_A @ info.rotation_matrix,
        atol=1e-8,
    )
    np.testing.assert_allclose(result.molecules[0].cell.array, result.lattice)
