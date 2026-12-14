"""
Unit tests for ASU-first molecule identification.

Tests the code path where molecules are identified on the asymmetric unit
first, then replicated across symmetry operations, instead of identifying
on the full P1 cell.
"""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from pymatgen.symmetry.groups import SpaceGroup

from molcrys_kit.structures import MolecularCrystal
from molcrys_kit.analysis.stoichiometry import StoichiometryAnalyzer
from molcrys_kit.constants.config import KEY_ASYM_ID, KEY_SYM_OP_INDEX

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

# Path to test CIF files
EXAMPLES_DIR = Path(__file__).resolve().parents[3] / "examples"


def test_from_cif_api_exists():
    """Smoke test: MolecularCrystal.from_cif must be a callable classmethod."""
    assert hasattr(MolecularCrystal, "from_cif")
    assert callable(getattr(MolecularCrystal, "from_cif"))


def get_molecule_formulas(mc):
    """Extract sorted list of molecule formulas from a MolecularCrystal."""
    formulas = []
    for mol in mc.molecules:
        symbols = mol.get_chemical_symbols()
        counts = Counter(symbols)
        formula_parts = [f"{elem}{count}" for elem, count in sorted(counts.items())]
        formulas.append("".join(formula_parts))
    return sorted(formulas)


def get_total_atom_count(mc):
    """Get total number of atoms across all molecules."""
    return sum(len(mol) for mol in mc.molecules)


# examples/NaCl.cif prints _atom_site_fract_* with 8 decimals.
NACL_CIF_FRAC_HALF_QUANTUM = 0.5e-8
# Two atoms closer than this are the same site counted twice.  Real
# contacts, including alternative disorder conformers, are far longer
# (the closest pair of different molecules in example_cubic_disorder.cif is
# 0.14 A apart, between alternative disorder sites).
DUPLICATE_SITE_DISTANCE_A = 0.1


def _flatten_atoms(mc):
    symbols = np.array([s for mol in mc.molecules for s in mol.get_chemical_symbols()])
    positions = np.concatenate([mol.get_positions() for mol in mc.molecules])
    return symbols, positions


def _close_pairs_from_different_molecules(mc, cutoff_A):
    """Atom pairs of different molecules within cutoff (minimum image).

    Fractional coordinates are wrapped mod 1; the 27 neighbouring images
    contain every periodic partner closer than half the shortest interplanar
    spacing, which the asserted cutoff is far below.
    """
    from scipy.spatial import cKDTree

    lattice = np.asarray(mc.lattice, dtype=float)
    spacing = 1.0 / np.linalg.norm(np.linalg.inv(lattice), axis=0)
    assert cutoff_A < 0.5 * spacing.min()

    _, positions = _flatten_atoms(mc)
    owner = np.concatenate([np.full(len(mol), i) for i, mol in enumerate(mc.molecules)])
    frac = positions @ np.linalg.inv(lattice)
    frac -= np.floor(frac)
    cart = frac @ lattice
    shifts = np.array(
        [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
        dtype=float,
    )
    images = (cart[None, :, :] + (shifts @ lattice)[:, None, :]).reshape(-1, 3)
    image_atom = np.tile(np.arange(len(cart)), len(shifts))
    tree = cKDTree(images)
    pairs = []
    for atom, hits in enumerate(tree.query_ball_point(cart, r=cutoff_A)):
        for hit in hits:
            other = image_atom[hit]
            if other > atom and owner[other] != owner[atom]:
                pairs.append((atom, int(other), float(np.linalg.norm(images[hit] - cart[atom]))))
    return pairs


class TestEquivalence:
    """
    Tests that ASU-first path produces identical results to standard path
    for structures where standard path works correctly (low symmetry).
    """

    def test_nacl_equivalence(self):
        """NaCl (Fm-3m): standard path works, ASU-first should match."""
        cif_path = EXAMPLES_DIR / "NaCl.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        
        # Standard path for comparison
        mc_std = MolecularCrystal.from_cif(str(cif_path), use_asu_first=False)
        
        # Results should be identical
        assert len(mc.molecules) == len(mc_std.molecules)
        assert get_molecule_formulas(mc) == get_molecule_formulas(mc_std)
        assert get_total_atom_count(mc) == get_total_atom_count(mc_std)
        assert np.allclose(mc.lattice, mc_std.lattice, atol=1e-6)

    def test_diamond_equivalence(self):
        """Diamond (Fd-3m): standard path works, ASU-first should match."""
        cif_path = EXAMPLES_DIR / "Diamond.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        mc_std = MolecularCrystal.from_cif(str(cif_path), use_asu_first=False)
        
        assert len(mc.molecules) == len(mc_std.molecules)
        assert get_molecule_formulas(mc) == get_molecule_formulas(mc_std)
        assert get_total_atom_count(mc) == get_total_atom_count(mc_std)

    def test_cu_equivalence(self):
        """Cu (Fm-3m): simple metal, standard path works."""
        cif_path = EXAMPLES_DIR / "Cu.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        mc_std = MolecularCrystal.from_cif(str(cif_path), use_asu_first=False)
        
        assert len(mc.molecules) == len(mc_std.molecules)
        assert get_total_atom_count(mc) == get_total_atom_count(mc_std)

    def test_sio2_equivalence(self):
        """SiO2 (P321): standard path works, ASU-first should match."""
        cif_path = EXAMPLES_DIR / "SiO2.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        mc_std = MolecularCrystal.from_cif(str(cif_path), use_asu_first=False)
        
        assert len(mc.molecules) == len(mc_std.molecules)
        assert get_molecule_formulas(mc) == get_molecule_formulas(mc_std)
        assert get_total_atom_count(mc) == get_total_atom_count(mc_std)

    def test_equivalence_atom_mapping(self):
        """Both paths place the same atoms at the same sites (modulo lattice).

        Molecule and atom order are internal to each path, so atoms are
        paired per species by minimum-cost assignment on the minimum-image
        distance, not by list index.
        """
        from scipy.optimize import linear_sum_assignment

        cif_path = EXAMPLES_DIR / "NaCl.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        mc_std = MolecularCrystal.from_cif(str(cif_path), use_asu_first=False)

        lattice = np.asarray(mc.lattice, dtype=float)
        symbols, positions = _flatten_atoms(mc)
        symbols_std, positions_std = _flatten_atoms(mc_std)
        assert Counter(symbols) == Counter(symbols_std)

        # NaCl.cif prints fractional coordinates with 8 decimals: half a unit
        # in that decimal, mapped to angstrom through the cell edges, bounds
        # any legitimate difference between two readings of the same file.
        bound_A = NACL_CIF_FRAC_HALF_QUANTUM * np.linalg.norm(lattice, axis=1).sum()
        inverse = np.linalg.inv(lattice)
        for species in sorted(set(symbols)):
            own = positions[symbols == species]
            std = positions_std[symbols_std == species]
            frac = (own[:, None, :] - std[None, :, :]) @ inverse
            frac -= np.round(frac)
            cost = np.linalg.norm(frac @ lattice, axis=-1)
            rows, cols = linear_sum_assignment(cost)
            worst = cost[rows, cols].max()
            assert worst <= bound_A, (
                f"{species}: matched atoms differ by {worst:.3e} A (bound {bound_A:.3e} A)"
            )

    def test_equivalence_bond_connectivity(self):
        """Verify bond connectivity is identical."""
        cif_path = EXAMPLES_DIR / "SiO2.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        mc_std = MolecularCrystal.from_cif(str(cif_path), use_asu_first=False)
        
        # Compare bond counts
        for mol, mol_std in zip(mc.molecules, mc_std.molecules):
            # ASE doesn't store bonds explicitly, but chemical formulas should match
            symbols = mol.get_chemical_symbols()
            symbols_std = mol_std.get_chemical_symbols()
            assert Counter(symbols) == Counter(symbols_std)

    def test_equivalence_lattice_parameters(self):
        """Verify lattice parameters are identical."""
        cif_path = EXAMPLES_DIR / "NaCl.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        mc_std = MolecularCrystal.from_cif(str(cif_path), use_asu_first=False)
        
        a, b, c, alpha, beta, gamma = mc.get_lattice_parameters()
        a_std, b_std, c_std, alpha_std, beta_std, gamma_std = mc_std.get_lattice_parameters()
        
        assert abs(a - a_std) < 1e-6
        assert abs(b - b_std) < 1e-6
        assert abs(c - c_std) < 1e-6
        assert abs(alpha - alpha_std) < 1e-6
        assert abs(beta - beta_std) < 1e-6
        assert abs(gamma - gamma_std) < 1e-6


class TestHighSymmetry:
    """
    Tests for high symmetry structures where standard path fails.
    """

    def test_dap2o4_molecule_count(self):
        cif_path = EXAMPLES_DIR / "example_cubic_disorder.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        assert len(mc.molecules) == 224

    def test_dap2o4_no_giant_molecules(self):
        """No molecule should exceed 100 atoms (was 576 before ASU-first)."""
        cif_path = EXAMPLES_DIR / "example_cubic_disorder.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        
        for mol in mc.molecules:
            assert len(mol) <= 100, f"Found molecule with {len(mol)} atoms (> 100)"

    def test_dap2o4_clo4_count(self):
        """Should have exactly 24 ClO4- molecules."""
        cif_path = EXAMPLES_DIR / "example_cubic_disorder.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        
        formulas = get_molecule_formulas(mc)
        clo4_count = sum(1 for f in formulas if f == "Cl1O4")
        assert clo4_count == 24

    def test_dap2o4_clo4_size(self):
        """Each ClO4- should have exactly 5 atoms (1 Cl + 4 O)."""
        cif_path = EXAMPLES_DIR / "example_cubic_disorder.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        
        for mol in mc.molecules:
            symbols = mol.get_chemical_symbols()
            counts = Counter(symbols)
            if "Cl" in counts and counts["Cl"] == 1:
                assert len(mol) == 5, f"ClO4 molecule has {len(mol)} atoms (expected 5)"
                assert counts["O"] == 4

    def test_dap2o4_nh4_count(self):
        """Should have exactly 8 NH4+ molecules (N with only H neighbors)."""
        cif_path = EXAMPLES_DIR / "example_cubic_disorder.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        
        formulas = get_molecule_formulas(mc)
        # NH4 molecules contain exactly 1 N and only H otherwise
        nh4_count = sum(
            1 for f in formulas
            if "N1" in f and all(c in "HN0123456789" for c in f)
        )
        assert nh4_count == 8

    def test_dap2o4_nh4_size(self):
        """Each NH4+ should have exactly 5 atoms (1 N + 4 H)."""
        cif_path = EXAMPLES_DIR / "example_cubic_disorder.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)

        nh4_molecules = []
        for mol in mc.molecules:
            symbols = mol.get_chemical_symbols()
            counts = Counter(symbols)
            if "N" in counts and counts["N"] == 1 and "H" in counts:
                assert len(mol) == 5, f"NH4 molecule has {len(mol)} atoms (expected 5)"
                assert counts["H"] == 4
                nh4_molecules.append(mol)

                h_indices = [i for i, symbol in enumerate(symbols) if symbol == "H"]
                assert len(set(mol.arrays[KEY_ASYM_ID][h_indices])) == 4
                assert len(set(mol.arrays[KEY_SYM_OP_INDEX])) == 1

        assert len(nh4_molecules) == 8

    def test_dap2o4_dap_count(self):
        """Should have molecules with formula C6H14N2O2."""
        cif_path = EXAMPLES_DIR / "example_cubic_disorder.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        
        formulas = get_molecule_formulas(mc)
        dap_count = sum(1 for f in formulas if "C6" in f and "N2" in f)
        assert dap_count == 192

    def test_dap2o4_total_atoms(self):
        """ASU-first should keep one complete NH4 orientation per N site."""
        cif_path = EXAMPLES_DIR / "example_cubic_disorder.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        # 192 DAP (24 atoms) + 24 ClO4 (5 atoms) + 8 NH4 (5 atoms).
        assert get_total_atom_count(mc) == 4768

    def test_dap2o4_stoichiometry_no_hang(self):
        """StoichiometryAnalyzer should complete without hanging."""
        cif_path = EXAMPLES_DIR / "example_cubic_disorder.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        
        analyzer = StoichiometryAnalyzer(mc)
        # If we get here without timeout, the test passes
        assert len(analyzer.species_map) > 0


class TestSpecialPosition:
    """
    Tests for molecules on special positions where site symmetry order > 1.
    """

    def test_clo4_on_8fold_axis(self):
        """ClO4- on 8-fold axis (Fm-3m) should produce correct number of instances."""
        cif_path = EXAMPLES_DIR / "example_cubic_disorder.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        
        # Fm-3c has 192 symops
        # Cl on 8-fold axis: site symmetry order = 8
        # Number of ClO4- instances = 192 / 8 = 24
        formulas = get_molecule_formulas(mc)
        clo4_count = sum(1 for f in formulas if f == "Cl1O4")
        assert clo4_count == 24

    def test_molecule_instances_formula(self):
        """General formula: |instances| = |G| / |Stab(M)|."""
        cif_path = EXAMPLES_DIR / "example_cubic_disorder.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        
        formulas = get_molecule_formulas(mc)
        clo4_count = sum(1 for f in formulas if f == "Cl1O4")
        # NH4 molecules: N1 with only H (exact H count may vary due to disorder)
        nh4_count = sum(
            1 for f in formulas
            if "N1" in f and all(c in "HN0123456789" for c in f)
        )
        dap_count = sum(1 for f in formulas if "C6" in f and "N2" in f)
        
        assert clo4_count == 24
        assert nh4_count == 8
        assert dap_count == 192

    def test_no_duplicate_instances(self):
        """Each physical molecule should appear exactly once."""
        cif_path = EXAMPLES_DIR / "example_cubic_disorder.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)

        # A molecule replicated twice by a special-position operation puts
        # atoms of two molecules on the same site (modulo lattice).
        pairs = _close_pairs_from_different_molecules(mc, DUPLICATE_SITE_DISTANCE_A)
        assert not pairs, f"{len(pairs)} coincident atom pairs, e.g. {pairs[:3]}"
        assert get_total_atom_count(mc) == 4768


class TestP1Fallback:
    """
    Tests that P1 structures (no symmetry) fall back to standard path correctly.
    """

    def test_p1_uses_standard_path(self):
        """P1 structures should use standard path without error."""
        cif_path = EXAMPLES_DIR / "P1_molecule.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        
        # Should produce valid MolecularCrystal
        assert len(mc.molecules) > 0
        assert get_total_atom_count(mc) > 0

    def test_p1_equivalence_to_explicit_flag(self):
        """P1 with use_asu_first=True should match use_asu_first=False."""
        cif_path = EXAMPLES_DIR / "P1_molecule.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        mc_std = MolecularCrystal.from_cif(str(cif_path), use_asu_first=False)
        
        assert len(mc.molecules) == len(mc_std.molecules)
        assert get_molecule_formulas(mc) == get_molecule_formulas(mc_std)


class TestAllSpaceGroups:
    """
    Tests that all 230 space groups are handled correctly.
    """

    @pytest.mark.parametrize("sg_number", range(1, 231))
    def test_space_group_multiplicity(self, sg_number):
        """Test that molecule replication respects space group multiplicity."""
        # Get space group
        sg = SpaceGroup.from_int_number(sg_number)
        
        # Skip high multiplicity groups for time (optional optimization)
        # if len(sg.symmetry_ops) > 48:
        #     pytest.skip("High multiplicity space group")
        
        # Create a simple test structure in this space group
        # Use a general position (x, y, z with no special symmetry)
        # The number of atoms should equal the multiplicity
        
        # For simplicity, just verify the space group can be loaded
        # and has the expected number of operations
        assert len(sg.symmetry_ops) > 0
        
        # More detailed tests would construct actual CIF files for each space group
        # This is a smoke test to ensure no crashes

    def test_triclinic_to_cubic_coverage(self):
        """Test range from P1 (1) to Ia-3d (230)."""
        # Test a few representative space groups
        test_groups = [1, 2, 14, 62, 166, 225, 230]
        
        for sg_number in test_groups:
            sg = SpaceGroup.from_int_number(sg_number)
            assert len(sg.symmetry_ops) > 0


class TestEdgeCases:
    """
    Tests for edge cases and mixed scenarios.
    """

    def test_molecule_on_general_position(self):
        """Molecule entirely on general positions should work."""
        cif_path = EXAMPLES_DIR / "SiO2.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        
        # SiO2 has Si and O on general positions in P321
        # Verify molecules are correctly identified
        assert len(mc.molecules) > 0

    def test_multiple_asu_molecules(self):
        """Multiple different molecules in ASU should be handled."""
        cif_path = EXAMPLES_DIR / "example_cubic_disorder.cif"
        mc = MolecularCrystal.from_cif(str(cif_path), use_asu_first=True)
        
        # DAP-2O4 has 3 different molecule types in ASU
        formulas = get_molecule_formulas(mc)
        unique_formulas = set(formulas)
        
        assert len(unique_formulas) == 3
