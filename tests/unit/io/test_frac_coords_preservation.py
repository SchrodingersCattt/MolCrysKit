"""Tests for CIF fractional coordinate preservation through extxyz round-trip.

Verifies that frac_x/frac_y/frac_z stored by read_mol_crystal survive the
extxyz write-read cycle and that DisorderInfo.from_crystal() uses the stored
values instead of recomputing from Cartesian positions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from molcrys_kit.io.cif import read_mol_crystal, scan_cif_disorder, DisorderInfo
from molcrys_kit.io.extxyz import read_extxyz, write_extxyz
from molcrys_kit.constants.config import (
    KEY_FRAC_X, KEY_FRAC_Y, KEY_FRAC_Z, KEY_LABEL,
)

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "cif"
DAP4 = DATA_DIR / "DAP-4.cif"  # disordered (special-position)
CAFFEINE = DATA_DIR / "anhydrousCaffeine_CGD_2007_7_1406.cif"  # assembly disorder
PETN = DATA_DIR / "PETN_PERYTN10.cif"  # ordered

# Writer contract.  write_extxyz delegates to ase.io.write(format="extxyz"),
# which prints every float per-atom column (positions in angstrom and the
# frac_x/y/z columns alike) with "%16.8f" (ase.io.extxyz.output_column_format).
# A printed value therefore differs from the stored float by at most half a
# unit in the 8th decimal.  The Lattice header is written with full repr
# precision and reads back exactly.
EXTXYZ_DECIMALS = 8
EXTXYZ_HALF_QUANTUM = 0.5 * 10.0 ** -EXTXYZ_DECIMALS
# Binary <-> decimal conversion of a printed value of order 1 (frac) adds at
# most a few ulp(1) ~ 2.2e-16; 1e-15 covers that and nothing more.
FRAC_ROUNDOFF = 1e-15
# from_crystal() maps Cartesian -> fractional through inv(lattice); 1e-12 is
# the floating-point budget of that product for cells of tens of angstrom.
CART_TO_FRAC_ROUNDOFF = 1e-12

# P1 water in a monoclinic cell whose fractional coordinates (1/3, 1/7, 2/9,
# ...) need 12 decimals, so the 8-decimal extxyz quantum is actually exercised.
FINE_FRAC_CIF = """data_fine_fractions
_symmetry_space_group_name_H-M 'P 1'
_cell_length_a 7.0
_cell_length_b 8.0
_cell_length_c 9.0
_cell_angle_alpha 90
_cell_angle_beta 100
_cell_angle_gamma 90
loop_
_symmetry_equiv_pos_as_xyz
x,y,z
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
O1 O 0.333333333333 0.142857142857 0.222222222222 1.0
H1 H 0.470476190476 0.142857142857 0.222222222222 1.0
H2 H 0.333333333333 0.262857142857 0.222222222222 1.0
"""


def _fine_frac_cif(tmp_path: Path) -> Path:
    path = tmp_path / "fine_fractions.cif"
    path.write_text(FINE_FRAC_CIF, encoding="utf-8")
    return path


def _frac_tolerance_from_cartesian_quantum(lattice) -> np.ndarray:
    """Per-axis bound on |delta frac| caused by 8-decimal Cartesian printing.

    Row-vector convention frac = cart @ inv(L): a Cartesian error with every
    component at most h changes frac_j by at most h * sum_i |inv(L)[i, j]|.
    """
    inverse = np.linalg.inv(np.asarray(lattice, dtype=float))
    return EXTXYZ_HALF_QUANTUM * np.abs(inverse).sum(axis=0) + CART_TO_FRAC_ROUNDOFF


def _assert_frac_columns_round_trip(path: Path, tmp_path: Path) -> np.ndarray:
    out = tmp_path / f"{path.stem}.extxyz"
    crystal = read_mol_crystal(str(path))
    atoms_orig = crystal.to_ase()

    write_extxyz(crystal, str(out))
    loaded = read_extxyz(str(out))
    atoms_load = loaded.to_ase()

    np.testing.assert_array_equal(
        atoms_load.arrays[KEY_LABEL], atoms_orig.arrays[KEY_LABEL],
        err_msg="per-atom label alignment changed after round-trip",
    )
    original = []
    for key in (KEY_FRAC_X, KEY_FRAC_Y, KEY_FRAC_Z):
        assert key in atoms_load.arrays, f"Missing {key} after round-trip"
        before = np.asarray(atoms_orig.arrays[key], dtype=float)
        after = np.asarray(atoms_load.arrays[key], dtype=float)
        error = np.abs(after - before)
        bound = EXTXYZ_HALF_QUANTUM + FRAC_ROUNDOFF
        assert error.max() <= bound, (
            f"{key} moved by {error.max():.3e} after round-trip; the "
            f"{EXTXYZ_DECIMALS}-decimal writer allows at most {bound:.3e}"
        )
        original.append(before)
    return np.column_stack(original)


# -- Stored values -------------------------------------------------------


class TestFracCoordsStored:
    """read_mol_crystal stores frac_x/y/z per-atom arrays."""

    def test_disordered_has_frac_coords(self):
        crystal = read_mol_crystal(str(DAP4))
        atoms = crystal.to_ase()
        for key in (KEY_FRAC_X, KEY_FRAC_Y, KEY_FRAC_Z):
            assert key in atoms.arrays, f"Missing {key}"

    def test_ordered_has_frac_coords(self):
        crystal = read_mol_crystal(str(PETN))
        atoms = crystal.to_ase()
        for key in (KEY_FRAC_X, KEY_FRAC_Y, KEY_FRAC_Z):
            assert key in atoms.arrays, f"Missing {key} for ordered CIF"

    def test_frac_coords_bitwise_equal_to_cif_scan(self):
        """Stored frac coords must be bitwise identical to scan_cif_disorder."""
        cif_info = scan_cif_disorder(str(DAP4))
        crystal = read_mol_crystal(str(DAP4))
        atoms = crystal.to_ase()
        n = len(atoms)
        stored = np.column_stack([
            atoms.arrays[KEY_FRAC_X],
            atoms.arrays[KEY_FRAC_Y],
            atoms.arrays[KEY_FRAC_Z],
        ])
        np.testing.assert_array_equal(
            stored, cif_info.frac_coords[:n],
            err_msg="Stored frac coords differ from CIF scan (should be bitwise equal)",
        )

    def test_label_aligned_frac_coords(self):
        """For each atom i, stored frac[i] must correspond to label[i].

        This verifies that atom ordering between scan_cif_disorder() and
        pymatgen Structure expansion is aligned -- the critical assumption
        underlying the [:len(symbols)] slice in read_mol_crystal().
        """
        cif_info = scan_cif_disorder(str(DAP4))
        crystal = read_mol_crystal(str(DAP4))
        atoms = crystal.to_ase()
        n = len(atoms)

        stored_labels = atoms.arrays.get(KEY_LABEL)
        assert stored_labels is not None, "labels not stored"

        stored_frac = np.column_stack([
            atoms.arrays[KEY_FRAC_X],
            atoms.arrays[KEY_FRAC_Y],
            atoms.arrays[KEY_FRAC_Z],
        ])

        for i in range(n):
            assert stored_labels[i] == cif_info.labels[i], (
                f"Atom {i}: label mismatch -- crystal='{stored_labels[i]}', "
                f"CIF='{cif_info.labels[i]}'"
            )
            np.testing.assert_array_equal(
                stored_frac[i], cif_info.frac_coords[i],
                err_msg=f"Atom {i} ({stored_labels[i]}): frac_coords mismatch",
            )


# -- Round-trip -----------------------------------------------------------


class TestFracCoordsRoundTrip:
    """frac_x/y/z survive extxyz write-read cycle."""

    def test_roundtrip_preserves_frac_coords(self, tmp_path):
        # extxyz prints frac columns with 8 decimals: half a unit in the last
        # printed decimal is the contract, not bit identity.
        _assert_frac_columns_round_trip(DAP4, tmp_path)

    def test_ordered_roundtrip(self, tmp_path):
        _assert_frac_columns_round_trip(PETN, tmp_path)

    def test_roundtrip_frac_coords_finer_than_writer_quantum(self, tmp_path):
        """Fractions needing 12 decimals stay within the 8-decimal quantum."""
        original = _assert_frac_columns_round_trip(_fine_frac_cif(tmp_path), tmp_path)
        # Precondition: this fixture really carries digits beyond the quantum,
        # so the bound above was exercised rather than satisfied trivially.
        beyond_quantum = np.abs(original - np.round(original, EXTXYZ_DECIMALS))
        assert beyond_quantum.max() > 100 * FRAC_ROUNDOFF


# -- DisorderInfo.from_crystal() -----------------------------------------


class TestDisorderInfoUsesStoredFracCoords:
    """DisorderInfo.from_crystal() recomputes frac coords from Cartesian.

    Since from_crystal() deliberately ignores stored frac_x/y/z arrays
    (they become stale after lattice-transforming operations like slab
    cutting), we verify that recomputed coordinates are close to, but
    not necessarily bitwise-equal to, the CIF-parsed values.
    """

    def test_from_crystal_frac_coords_close_to_cif(self):
        """from_crystal frac_coords must be close to CIF scan values (mod 1)."""
        cif_info = scan_cif_disorder(str(DAP4))
        crystal = read_mol_crystal(str(DAP4))
        crystal_info = DisorderInfo.from_crystal(crystal)

        n = len(crystal_info.frac_coords)
        # Compare modulo 1 since CIF stores [0,1) but recomputed coords
        # may be outside that range (e.g. -0.04 vs 0.96 are equivalent).
        diff = crystal_info.frac_coords - cif_info.frac_coords[:n]
        diff -= np.round(diff)
        np.testing.assert_allclose(
            diff,
            0.0,
            atol=1e-10,
            err_msg="from_crystal frac_coords differ too much from CIF values",
        )

    @pytest.mark.parametrize("source", ["DAP-4", "caffeine", "fine_fractions"])
    def test_from_crystal_after_roundtrip_close(self, tmp_path, source):
        """Frac coords survive extxyz round-trip within the writer quantum.

        from_crystal() recomputes fractional coordinates from Cartesian
        positions, which extxyz prints with 8 decimals (angstrom).  The
        allowed per-axis error is that quantum mapped through inv(lattice).
        """
        path = {
            "DAP-4": DAP4,
            "caffeine": CAFFEINE,
            "fine_fractions": _fine_frac_cif(tmp_path),
        }[source]
        out = tmp_path / "out.extxyz"
        cif_info = scan_cif_disorder(str(path))
        crystal = read_mol_crystal(str(path))
        write_extxyz(crystal, str(out))
        loaded = read_extxyz(str(out))
        # The Lattice header is written with repr precision.
        np.testing.assert_array_equal(np.asarray(loaded.lattice), np.asarray(crystal.lattice))

        info = DisorderInfo.from_crystal(loaded)
        n = len(info.frac_coords)
        # Compare modulo 1: recomputed coordinates need not lie in [0, 1).
        diff = info.frac_coords - cif_info.frac_coords[:n]
        diff -= np.round(diff)
        bound = _frac_tolerance_from_cartesian_quantum(crystal.lattice)
        worst = np.abs(diff).max(axis=0)
        assert np.all(worst <= bound), (
            f"frac_coords moved by {worst} after extxyz round-trip; "
            f"8-decimal Cartesian printing allows {bound}"
        )

    def test_caffeine_from_crystal_frac_coords(self):
        """Assembly-disordered CIF (caffeine) also gives close frac coords."""
        cif_info = scan_cif_disorder(str(CAFFEINE))
        crystal = read_mol_crystal(str(CAFFEINE))
        crystal_info = DisorderInfo.from_crystal(crystal)

        n = len(crystal_info.frac_coords)
        diff = crystal_info.frac_coords - cif_info.frac_coords[:n]
        diff -= np.round(diff)
        np.testing.assert_allclose(
            diff,
            0.0,
            atol=1e-10,
            err_msg="caffeine frac_coords mismatch",
        )
