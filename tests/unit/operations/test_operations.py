"""
Unit tests for molcrys_kit.operations (defects, hydrogen_completion, rotation,
perturbation, desolvation, builders).
"""

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.operations.defects import VacancyGenerator
from molcrys_kit.operations.hydrogen_completion import (
    HydrogenCompleter,
    add_hydrogens,
)
from molcrys_kit.operations.rotation import (
    rotate_molecule_at_center,
    rotate_molecule_at_com,
)
from molcrys_kit.operations.perturbation import (
    apply_gaussian_displacement_molecule,
    apply_gaussian_displacement_crystal,
    apply_directional_displacement,
    apply_random_rotation,
)
from molcrys_kit.operations.desolvation import Desolvator, remove_solvents, resolve_desolvation_targets
from molcrys_kit.operations.builders import (
    assemble_replica_supercell,
    create_supercell,
)
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.structures.molecule import CrystalMolecule
from molcrys_kit.analysis.chemical_env import ChemicalEnvironment
from molcrys_kit.analysis.disorder import DisorderProvenance


# =====================================================================
# Defects
# =====================================================================


class TestVacancyGenerator:
    """VacancyGenerator and generate_vacancy."""

    def test_target_spec(self, simple_crystal):
        gen = VacancyGenerator(simple_crystal)
        new_crystal = gen.generate_vacancy(target_spec={"CO_1": 1, "N2_1": 2})
        assert len(new_crystal.molecules) == 3
        orig_atoms = sum(len(m) for m in simple_crystal.molecules)
        new_atoms = sum(len(m) for m in new_crystal.molecules)
        assert orig_atoms - new_atoms == 6

    def test_with_seed_index(self, simple_crystal):
        gen = VacancyGenerator(simple_crystal)
        indices = gen.find_removable_cluster_indices({"CO_1": 1}, 0)
        assert 0 in indices
        assert len(indices) == 1

    def test_find_removable_cluster_indices(self, simple_crystal):
        gen = VacancyGenerator(simple_crystal)
        indices = gen.find_removable_cluster_indices({"CO_1": 1, "N2_1": 1})
        assert len(indices) == 2
        for idx in indices:
            assert 0 <= idx < len(simple_crystal.molecules)

    def test_no_target_spec_uses_simplest_unit(self, simple_crystal):
        gen = VacancyGenerator(simple_crystal)
        new_crystal = gen.generate_vacancy()
        assert len(new_crystal.molecules) == len(simple_crystal.molecules) - 3

    def test_invalid_target_spec_raises(self, simple_crystal):
        gen = VacancyGenerator(simple_crystal)
        with pytest.raises(ValueError):
            gen.generate_vacancy(target_spec={"CO_1": 10})

    def test_unknown_species_id_raises_with_available_species(self, simple_crystal):
        gen = VacancyGenerator(simple_crystal)
        with pytest.raises(ValueError, match=r"Species 'BAD_1' not found in crystal") as exc_info:
            gen.generate_vacancy(target_spec={"BAD_1": 1})
        assert "Available species:" in str(exc_info.value)

    def test_invalid_seed_index_raises(self, simple_crystal):
        gen = VacancyGenerator(simple_crystal)
        with pytest.raises(ValueError):
            gen.generate_vacancy(target_spec={"N2_1": 1}, seed_index=0)

    def test_return_removed_cluster(self, simple_crystal):
        gen = VacancyGenerator(simple_crystal)
        new_crystal, removed = gen.generate_vacancy(
            target_spec={"CO_1": 1, "N2_1": 2},
            return_removed_cluster=True,
        )
        assert len(new_crystal.molecules) == 3
        assert len(removed.molecules) == 3
        assert len(new_crystal.molecules) + len(removed.molecules) == len(
            simple_crystal.molecules
        )
        formulas = [m.get_chemical_formula() for m in removed.molecules]
        assert formulas.count("CO") == 1
        assert formulas.count("N2") == 2
        np.testing.assert_array_equal(removed.lattice, simple_crystal.lattice)

    def test_atom_count_conserved(self, simple_crystal):
        gen = VacancyGenerator(simple_crystal)
        new_crystal, removed = gen.generate_vacancy(
            target_spec={"CO_1": 1, "N2_1": 1},
            return_removed_cluster=True,
        )
        orig = sum(len(m) for m in simple_crystal.molecules)
        new_sum = sum(len(m) for m in new_crystal.molecules)
        rem_sum = sum(len(m) for m in removed.molecules)
        assert orig == new_sum + rem_sum
        assert rem_sum == 4

    def test_random_seed_reproducible(self, simple_crystal):
        """Same random_seed must always select the same seed molecule."""
        gen = VacancyGenerator(simple_crystal)
        idx_a = gen.find_removable_cluster_indices({"CO_1": 1}, random_seed=0)
        idx_b = gen.find_removable_cluster_indices({"CO_1": 1}, random_seed=0)
        assert idx_a == idx_b

    def test_random_seed_different_seeds_may_differ(self, simple_crystal):
        """Different seeds should be able to produce different selections
        when more than one candidate exists."""
        gen = VacancyGenerator(simple_crystal)
        results = {
            tuple(gen.find_removable_cluster_indices({"CO_1": 1}, random_seed=s))
            for s in range(20)
        }
        # simple_crystal has 2 CO molecules; at least 2 distinct selections possible
        assert len(results) >= 2  # simple_crystal has 2 CO molecules


# =====================================================================
# Hydrogen completion
# =====================================================================


class TestHydrogenCompleter:
    """HydrogenCompleter and add_hydrogens."""

    def test_initialization(self, crystal_single_water):
        hc = HydrogenCompleter(crystal_single_water)
        assert hc.crystal is crystal_single_water
        assert hc.default_rules["C"]["target_coordination"] == 4
        assert hc.default_rules["N"]["target_coordination"] == 3
        assert hc.default_rules["O"]["target_coordination"] == 2
        assert hc.default_bond_lengths["O-H"] == 0.96

    def test_add_hydrogens_to_ch3(self, cubic_lattice_10):
        ch3 = Atoms(
            symbols=["C", "H", "H", "H"],
            positions=[[0, 0, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0]],
        )
        # Simulate CIF-loaded structure with occupancy metadata
        ch3.set_array("occupancy", np.array([1.0, 1.0, 1.0, 1.0]))
        crystal = MolecularCrystal(cubic_lattice_10, [CrystalMolecule(ch3)])
        new_crystal = add_hydrogens(crystal)
        mol = new_crystal.molecules[0]
        symbols = mol.get_chemical_symbols()
        assert symbols[0] == "C"
        assert len(symbols) >= 4
        # Regression: added H atoms must have occupancy 1.0, not 0.0
        assert "occupancy" in mol.arrays
        assert np.all(mol.arrays["occupancy"] == 1.0), (
            f"H atoms have occupancy != 1.0: {mol.arrays['occupancy']}"
        )

    def test_custom_rules(self, cubic_lattice_10):
        nh2 = Atoms(
            symbols=["N", "H", "H"],
            positions=[[0, 0, 0], [0, 0, 1], [1, 0, 0]],
        )
        crystal = MolecularCrystal(cubic_lattice_10, [CrystalMolecule(nh2)])
        hc = HydrogenCompleter(crystal)
        custom = [{"symbol": "N", "target_coordination": 3, "geometry": "trigonal_pyramidal"}]
        new_crystal = hc.add_hydrogens(rules=custom)
        symbols = new_crystal.molecules[0].get_chemical_symbols()
        assert symbols[0] == "N"
        assert len(symbols) >= 3

    def test_find_matching_rule(self, ch2_atoms, cubic_lattice_10):
        crystal = MolecularCrystal(cubic_lattice_10, [CrystalMolecule(ch2_atoms)])
        hc = HydrogenCompleter(crystal)
        chem_env = ChemicalEnvironment(crystal.molecules[0])
        rule = hc._find_matching_rule(
            chem_env, 0, "C",
            [{"symbol": "C", "neighbors": ["O"], "target_coordination": 4}],
            {},
        )
        assert rule is None
        rule = hc._find_matching_rule(
            chem_env, 0, "C",
            [{"symbol": "C", "neighbors": ["H"], "target_coordination": 4, "geometry": "tetrahedral"}],
            {"C": {"target_coordination": 3, "geometry": "trigonal_planar"}},
        )
        assert rule is not None
        assert rule["target_coordination"] == 4

    def test_custom_bond_lengths(self, cubic_lattice_10):
        oh = Atoms(symbols=["O", "H"], positions=[[0, 0, 0], [0, 0, 1]])
        crystal = MolecularCrystal(cubic_lattice_10, [CrystalMolecule(oh)])
        hc = HydrogenCompleter(crystal)
        new_crystal = hc.add_hydrogens(bond_lengths={"O-H": 1.1})
        assert len(new_crystal.molecules) == 1

    def test_formula_constraint_skips_unmatched_inorganic_fragment(self, cubic_lattice_10):
        organic = Atoms(symbols=["C"], positions=[[0, 0, 0]])
        inorganic = Atoms(symbols=["S"], positions=[[5, 0, 0]])
        crystal = MolecularCrystal(
            cubic_lattice_10,
            [CrystalMolecule(organic), CrystalMolecule(inorganic)],
            formula_moiety="C H4",
        )

        with pytest.warns(RuntimeWarning, match="No .*fragment matches|Skipping H addition"):
            completed = add_hydrogens(crystal, use_formula_moiety=True)

        assert completed.molecules[0].get_chemical_formula() == "CH4"
        assert completed.molecules[1].get_chemical_formula() == "S"

    def test_formula_constraint_completes_organic_fragment_without_hydrogenating_framework(
        self, cubic_lattice_10
    ):
        """A sanitized organic/inorganic pair mirrors a split molecular salt.

        The formula constraint must complete the organic CNO fragment to
        C2H7NO while leaving the matched-external inorganic framework H-free.
        No CSD identifiers, coordinates, or source chemistry are used.
        """
        organic = Atoms(
            symbols=["C", "C", "N", "O"],
            positions=[[0, 0, 0], [1.5, 0, 0], [3.0, 0, 0], [0, 1.4, 0]],
        )
        framework = Atoms(
            symbols=["Cd", "S", "C", "N"],
            positions=[[5, 0, 0], [6.5, 0, 0], [8.0, 0, 0], [9.2, 0, 0]],
        )
        crystal = MolecularCrystal(
            cubic_lattice_10,
            [CrystalMolecule(organic), CrystalMolecule(framework)],
            formula_moiety="C2 H7 N1 O1",
        )

        with pytest.warns(RuntimeWarning, match="No .*fragment matches|Skipping H addition"):
            completed = add_hydrogens(crystal, use_formula_moiety=True)

        formulas = sorted(molecule.get_chemical_formula() for molecule in completed.molecules)
        assert formulas == ["C2H7NO", "CCdNS"]

    def test_placement_vector_shortfall_raises(self, cubic_lattice_10, monkeypatch):
        carbon = Atoms(symbols=["C"], positions=[[0, 0, 0]])
        crystal = MolecularCrystal(
            cubic_lattice_10,
            [CrystalMolecule(carbon)],
            formula_moiety="C H4",
        )
        monkeypatch.setattr(
            "molcrys_kit.operations.hydrogen_completion.get_missing_vectors",
            lambda *args, **kwargs: [np.array([1.0, 0.0, 0.0])],
        )

        with pytest.raises(ValueError, match="fewer vectors than requested"):
            add_hydrogens(crystal, use_formula_moiety=True)

    def test_unconstrained_vector_shortfall_warns_and_clips(
        self, cubic_lattice_10, monkeypatch
    ):
        carbon = Atoms(symbols=["C"], positions=[[0, 0, 0]])
        crystal = MolecularCrystal(cubic_lattice_10, [CrystalMolecule(carbon)])
        monkeypatch.setattr(
            "molcrys_kit.operations.hydrogen_completion.get_missing_vectors",
            lambda *args, **kwargs: [np.array([1.0, 0.0, 0.0])],
        )

        with pytest.warns(RuntimeWarning, match="placing only the available"):
            completed = add_hydrogens(crystal, use_formula_moiety=False)

        assert completed.molecules[0].get_chemical_formula() == "CH"


# =====================================================================
# Rotation
# =====================================================================


class TestRotation:
    """rotate_molecule_at_center and rotate_molecule_at_com."""

    @pytest.fixture
    def water_mol(self, water_atoms):
        return CrystalMolecule(water_atoms)

    def test_rotate_at_center_keeps_centroid(self, water_mol):
        orig_centroid = water_mol.get_centroid().copy()
        rotate_molecule_at_center(water_mol, np.array([0, 0, 1.0]), 90.0)
        np.testing.assert_allclose(water_mol.get_centroid(), orig_centroid, atol=1e-10)

    def test_rotate_at_com_keeps_com(self, water_mol):
        orig_com = water_mol.get_center_of_mass().copy()
        rotate_molecule_at_com(water_mol, np.array([0, 0, 1.0]), 90.0)
        np.testing.assert_allclose(water_mol.get_center_of_mass(), orig_com, atol=1e-10)

    def test_rotate_180_changes_positions(self, water_atoms):
        mol = CrystalMolecule(water_atoms)
        orig = mol.get_positions().copy()
        rotate_molecule_at_center(mol, np.array([0, 0, 1]), 180.0)
        assert not np.allclose(mol.get_positions()[1], orig[1])

    def test_rotate_different_axis(self, water_atoms):
        mol = CrystalMolecule(water_atoms)
        orig = mol.get_positions().copy()
        rotate_molecule_at_com(mol, np.array([1, 0, 0]), 90.0)
        assert not np.allclose(mol.get_positions(), orig)


# =====================================================================
# Perturbation
# =====================================================================


class TestPerturbation:
    """Gaussian/directional displacement and random rotation."""

    def test_gaussian_displacement_molecule(self, water_atoms):
        mol = CrystalMolecule(water_atoms)
        orig = mol.get_positions().copy()
        np.random.seed(42)
        apply_gaussian_displacement_molecule(mol, sigma=0.01)
        assert not np.allclose(mol.get_positions(), orig)
        np.testing.assert_allclose(mol.get_positions(), orig, atol=0.2)

    def test_gaussian_displacement_crystal(self, crystal_single_water):
        orig_pos = crystal_single_water.molecules[0].get_positions().copy()
        np.random.seed(42)
        apply_gaussian_displacement_crystal(crystal_single_water, sigma=0.01)
        assert not np.allclose(crystal_single_water.molecules[0].get_positions(), orig_pos)

    def test_directional_displacement(self, water_atoms):
        mol = CrystalMolecule(water_atoms)
        orig = mol.get_positions().copy()
        apply_directional_displacement(mol, np.array([1.0, 0, 0]), 0.5)
        new_pos = mol.get_positions()
        np.testing.assert_allclose(new_pos[:, 0], orig[:, 0] + 0.5, atol=1e-10)
        np.testing.assert_allclose(new_pos[:, 1], orig[:, 1], atol=1e-10)

    def test_random_rotation_preserves_centroid(self, water_atoms):
        mol = CrystalMolecule(water_atoms)
        orig_centroid = mol.get_centroid().copy()
        np.random.seed(42)
        apply_random_rotation(mol, max_angle=10.0)
        np.testing.assert_allclose(mol.get_centroid(), orig_centroid, atol=1e-10)


# =====================================================================
# Desolvation
# =====================================================================


class TestDesolvation:
    """Desolvator and remove_solvents."""

    @pytest.fixture
    def crystal_with_water(self, cubic_lattice_10):
        water = CrystalMolecule(
            Atoms("OHH", positions=[[0, 0, 0], [0.96, 0, 0], [0, 0.96, 0]])
        )
        co = CrystalMolecule(
            Atoms("CO", positions=[[5, 5, 5], [6.2, 5, 5]])
        )
        return MolecularCrystal(cubic_lattice_10, [co, water])

    def test_remove_by_name(self, crystal_with_water):
        result = Desolvator.remove_solvents(crystal_with_water, ["Water"])
        assert len(result.molecules) < len(crystal_with_water.molecules)

    def test_remove_by_formula(self, crystal_with_water):
        result = remove_solvents(crystal_with_water, ["H2O"])
        assert len(result.molecules) < len(crystal_with_water.molecules)

    def _cco_coc_crystal(self, cubic_lattice_10, *, reverse=False):
        ethanol = CrystalMolecule(Atoms("CCO", positions=[[0, 0, 0], [1.5, 0, 0], [2.9, 0, 0]]))
        ether = CrystalMolecule(Atoms("COC", positions=[[4, 5, 5], [5.4, 5, 5], [6.8, 5, 5]]))
        molecules = [ether, ethanol] if reverse else [ethanol, ether]
        return MolecularCrystal(cubic_lattice_10, molecules), ethanol, ether

    def test_remove_by_species_id_preserves_other_species_with_same_formula(self, cubic_lattice_10):
        crystal, ethanol, ether = self._cco_coc_crystal(cubic_lattice_10)

        result = remove_solvents(crystal, ["C2O_2"])

        assert len(result.molecules) == 1
        np.testing.assert_allclose(result.molecules[0].get_positions(), ethanol.get_positions())

    def test_inventory_and_desolvator_share_species_ids(self, cubic_lattice_10):
        from molcrys_kit.analysis.stoichiometry import StoichiometryAnalyzer
        from molcrys_kit.cli.io_cmd import _species_ids

        crystal, ethanol, ether = self._cco_coc_crystal(cubic_lattice_10)
        inventory_ids = _species_ids(crystal)
        analyzer_ids = StoichiometryAnalyzer(crystal).molecule_species_ids()

        assert inventory_ids == analyzer_ids
        assert inventory_ids == ["C2O_1", "C2O_2"]
        assert inventory_ids[0] != inventory_ids[1]

        result = remove_solvents(crystal, [inventory_ids[0]])
        assert len(result.molecules) == 1
        # The remaining isomer is the one inventory did not call C2O_1.
        # IDs on the result are recomputed and may be relabeled.
        np.testing.assert_allclose(result.molecules[0].get_positions(), ether.get_positions())

    def test_species_ids_are_local_to_traversal_order(self, cubic_lattice_10):
        from molcrys_kit.cli.io_cmd import _species_ids

        forward, ethanol, ether = self._cco_coc_crystal(cubic_lattice_10)
        reversed_crystal, _, _ = self._cco_coc_crystal(cubic_lattice_10, reverse=True)

        assert _species_ids(forward) == ["C2O_1", "C2O_2"]
        assert _species_ids(reversed_crystal) == ["C2O_1", "C2O_2"]

        result = remove_solvents(reversed_crystal, ["C2O_1"])
        assert len(result.molecules) == 1
        np.testing.assert_allclose(result.molecules[0].get_positions(), ethanol.get_positions())

    def test_unmatched_target_rejected_before_deletion(self, crystal_with_water):
        with pytest.raises(ValueError, match="Unmatched target selector"):
            remove_solvents(crystal_with_water, ["H2O_1", "C2H6O_999"])
        assert len(crystal_with_water.molecules) == 2
        formulas = [mol.get_chemical_formula() for mol in crystal_with_water.molecules]
        assert "H2O" in formulas

    def test_allow_unmatched_removes_only_matched_selectors(self, crystal_with_water):
        plan = resolve_desolvation_targets(crystal_with_water, ["H2O_1", "C2H6O_999"])
        assert plan.matched_targets == ("H2O_1",)
        assert plan.unmatched_targets == ("C2H6O_999",)

        result = remove_solvents(
            crystal_with_water,
            ["H2O_1", "C2H6O_999"],
            allow_unmatched=True,
            plan=plan,
        )
        assert [mol.get_chemical_formula() for mol in result.molecules] == ["CO"]

    def _water_and_c4_crystal(self, cubic_lattice_10, *, reverse=False):
        water = CrystalMolecule(
            Atoms("OHH", positions=[[0, 0, 0], [0.96, 0, 0], [0, 0.96, 0]])
        )
        host = CrystalMolecule(
            Atoms("CCCC", positions=[[5, 0, 0], [6.5, 0, 0], [8.0, 0, 0], [9.5, 0, 0]])
        )
        molecules = [host, water] if reverse else [water, host]
        return MolecularCrystal(cubic_lattice_10, molecules), water, host

    def test_reused_plan_rejected_for_swapped_molecule_order(self, cubic_lattice_10):
        crystal_a, _, _ = self._water_and_c4_crystal(cubic_lattice_10)
        crystal_b, _, _ = self._water_and_c4_crystal(cubic_lattice_10, reverse=True)

        plan = resolve_desolvation_targets(crystal_a, ["H2O_1"])
        plan_b = resolve_desolvation_targets(crystal_b, ["H2O_1"])
        assert plan.targets == ("H2O_1",)
        assert plan.molecule_indices == (0,)
        assert plan.structure_fingerprint != plan_b.structure_fingerprint

        original_formulas = [mol.get_chemical_formula() for mol in crystal_b.molecules]
        assert original_formulas == ["C4", "H2O"]
        with pytest.raises(ValueError, match="does not belong to this crystal"):
            remove_solvents(crystal_b, ["H2O_1"], plan=plan)
        assert [mol.get_chemical_formula() for mol in crystal_b.molecules] == original_formulas

        result = remove_solvents(crystal_b, ["H2O_1"])
        assert [mol.get_chemical_formula() for mol in result.molecules] == ["C4"]

    def test_reused_plan_rejected_for_swapped_c2o_isomers(self, cubic_lattice_10):
        crystal_a, ethanol, ether = self._cco_coc_crystal(cubic_lattice_10)
        crystal_b, _, _ = self._cco_coc_crystal(cubic_lattice_10, reverse=True)

        plan = resolve_desolvation_targets(crystal_a, ["C2O_1"])
        plan_b = resolve_desolvation_targets(crystal_b, ["C2O_1"])
        assert plan.molecule_indices == (0,)
        assert plan.structure_fingerprint != plan_b.structure_fingerprint

        original_positions = [mol.get_positions().copy() for mol in crystal_b.molecules]
        with pytest.raises(ValueError, match="does not belong to this crystal"):
            remove_solvents(crystal_b, ["C2O_1"], plan=plan)
        assert len(crystal_b.molecules) == 2
        np.testing.assert_allclose(crystal_b.molecules[0].get_positions(), original_positions[0])
        np.testing.assert_allclose(crystal_b.molecules[1].get_positions(), original_positions[1])
        np.testing.assert_allclose(crystal_b.molecules[0].get_positions(), ether.get_positions())
        np.testing.assert_allclose(crystal_b.molecules[1].get_positions(), ethanol.get_positions())

    def test_reused_plan_rejected_after_inplace_c2o_swap(self, cubic_lattice_10):
        crystal, ethanol, ether = self._cco_coc_crystal(cubic_lattice_10)
        plan = resolve_desolvation_targets(crystal, ["C2O_1"])
        assert plan.molecule_indices == (0,)

        crystal.molecules[:] = list(reversed(crystal.molecules))
        original_positions = [mol.get_positions().copy() for mol in crystal.molecules]
        np.testing.assert_allclose(crystal.molecules[0].get_positions(), ether.get_positions())
        np.testing.assert_allclose(crystal.molecules[1].get_positions(), ethanol.get_positions())

        with pytest.raises(ValueError, match="does not belong to this crystal"):
            remove_solvents(crystal, ["C2O_1"], plan=plan)
        assert len(crystal.molecules) == 2
        np.testing.assert_allclose(crystal.molecules[0].get_positions(), original_positions[0])
        np.testing.assert_allclose(crystal.molecules[1].get_positions(), original_positions[1])

    def test_same_crystal_precomputed_plan_desolvates(self, cubic_lattice_10):
        crystal, _, _ = self._water_and_c4_crystal(cubic_lattice_10)
        plan = resolve_desolvation_targets(crystal, ["H2O_1"])

        result = remove_solvents(crystal, ["H2O_1"], plan=plan)
        assert [mol.get_chemical_formula() for mol in result.molecules] == ["C4"]
        assert [mol.get_chemical_formula() for mol in crystal.molecules] == ["H2O", "C4"]

        copied = MolecularCrystal(crystal.lattice, list(crystal.molecules), pbc=crystal.pbc)
        copied_result = remove_solvents(copied, ["H2O_1"], plan=plan)
        assert [mol.get_chemical_formula() for mol in copied_result.molecules] == ["C4"]

    @staticmethod
    def _norm(vector):
        vector = np.asarray(vector, dtype=float)
        return vector / np.linalg.norm(vector)

    @classmethod
    def _perp_basis(cls, axis):
        axis = cls._norm(axis)
        helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x_axis = cls._norm(np.cross(helper, axis))
        y_axis = np.cross(axis, x_axis)
        return axis, x_axis, y_axis

    @classmethod
    def _methyl_hydrogens(cls, carbon, neighbor, bond=1.09):
        tet = np.deg2rad(109.47)
        axis, x_axis, y_axis = cls._perp_basis(np.asarray(neighbor) - np.asarray(carbon))
        axial = bond * np.cos(tet)
        radial = bond * np.sin(tet)
        return [
            np.asarray(carbon) + axial * axis + radial * (
                np.cos(angle) * x_axis + np.sin(angle) * y_axis
            )
            for angle in (0.0, np.deg2rad(120.0), np.deg2rad(240.0))
        ]

    @classmethod
    def _methylene_hydrogens(cls, carbon, neighbor_a, neighbor_b, bond=1.09):
        tet = np.deg2rad(109.47)
        v1 = cls._norm(np.asarray(neighbor_a) - carbon)
        v2 = cls._norm(np.asarray(neighbor_b) - carbon)
        away = -cls._norm(v1 + v2)
        plane = cls._norm(np.cross(v1, v2))
        half = tet / 2.0
        return [
            np.asarray(carbon) + bond * (np.cos(half) * away + sign * np.sin(half) * plane)
            for sign in (1.0, -1.0)
        ]

    @classmethod
    def _methine_hydrogen(cls, carbon, neighbor_a, neighbor_b, neighbor_c, bond=1.09):
        away = -(
            cls._norm(np.asarray(neighbor_a) - carbon)
            + cls._norm(np.asarray(neighbor_b) - carbon)
            + cls._norm(np.asarray(neighbor_c) - carbon)
        )
        return np.asarray(carbon) + bond * cls._norm(away)

    @classmethod
    def _hydroxyl_hydrogen(cls, oxygen, carbon, bond=0.96):
        tet = np.deg2rad(109.47)
        axis, x_axis, _ = cls._perp_basis(np.asarray(carbon) - np.asarray(oxygen))
        return np.asarray(oxygen) + bond * np.cos(tet) * axis + bond * np.sin(tet) * x_axis

    @classmethod
    def _ethanol_molecule(cls, origin=(0.0, 0.0, 0.0)):
        c0 = np.array([0.0, 0.0, 0.0])
        c1 = np.array([1.54, 0.0, 0.0])
        tet = np.deg2rad(109.47)
        oxygen = c1 + np.array([1.43 * np.cos(np.pi - tet), 1.43 * np.sin(np.pi - tet), 0.0])
        positions = [
            c0,
            c1,
            oxygen,
            cls._hydroxyl_hydrogen(oxygen, c1),
            *cls._methyl_hydrogens(c0, c1),
            *cls._methylene_hydrogens(c1, c0, oxygen),
        ]
        return CrystalMolecule(Atoms("CCOHHHHHH", positions=np.asarray(positions) + origin))

    @classmethod
    def _dimethyl_ether_molecule(cls, origin=(0.0, 0.0, 0.0)):
        oxygen = np.array([0.0, 0.0, 0.0])
        c0 = np.array([-1.43, 0.0, 0.0])
        tet = np.deg2rad(109.47)
        c1 = np.array([1.43 * np.cos(np.pi - tet), 1.43 * np.sin(np.pi - tet), 0.0])
        positions = [
            c0,
            oxygen,
            c1,
            *cls._methyl_hydrogens(c0, oxygen),
            *cls._methyl_hydrogens(c1, oxygen),
        ]
        return CrystalMolecule(Atoms("COCHHHHHH", positions=np.asarray(positions) + origin))

    @classmethod
    def _chain_next(cls, previous, current, bond):
        tet = np.deg2rad(109.47)
        incoming = cls._norm(np.asarray(previous) - current)
        rotation = np.array(
            [
                [np.cos(tet), -np.sin(tet), 0.0],
                [np.sin(tet), np.cos(tet), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        return np.asarray(current) + bond * (rotation @ incoming)

    @classmethod
    def _n_propanol_molecule(cls, origin=(0.0, 0.0, 0.0)):
        c0 = np.array([0.0, 0.0, 0.0])
        c1 = np.array([1.54, 0.0, 0.0])
        c2 = cls._chain_next(c0, c1, 1.54)
        oxygen = cls._chain_next(c1, c2, 1.43)
        positions = [
            c0,
            c1,
            c2,
            oxygen,
            cls._hydroxyl_hydrogen(oxygen, c2),
            *cls._methyl_hydrogens(c0, c1),
            *cls._methylene_hydrogens(c1, c0, c2),
            *cls._methylene_hydrogens(c2, c1, oxygen),
        ]
        return CrystalMolecule(Atoms("CCCOHHHHHHHH", positions=np.asarray(positions) + origin))

    @classmethod
    def _isopropanol_molecule(cls, origin=(0.0, 0.0, 0.0)):
        tet = np.deg2rad(109.47)
        c0 = np.array([0.0, 0.0, 0.0])
        c1 = np.array([1.54, 0.0, 0.0])
        axis, x_axis, y_axis = cls._perp_basis(c1 - c0)
        axial = np.cos(tet)
        radial = np.sin(tet)
        c2_dir = cls._norm(axial * axis + radial * x_axis)
        oxygen_dir = cls._norm(
            axial * axis
            + radial * (np.cos(np.deg2rad(120.0)) * x_axis + np.sin(np.deg2rad(120.0)) * y_axis)
        )
        c2 = c0 + 1.54 * c2_dir
        oxygen = c0 + 1.43 * oxygen_dir
        positions = [
            c0,
            c1,
            c2,
            oxygen,
            cls._hydroxyl_hydrogen(oxygen, c0),
            cls._methine_hydrogen(c0, c1, c2, oxygen),
            *cls._methyl_hydrogens(c1, c0),
            *cls._methyl_hydrogens(c2, c0),
        ]
        return CrystalMolecule(Atoms("CCCOHHHHHHHH", positions=np.asarray(positions) + origin))

    def _hydrogen_complete_isomer_crystal(self, cubic_lattice_10, first, second, *, reverse=False):
        molecules = [second, first] if reverse else [first, second]
        return MolecularCrystal(cubic_lattice_10, molecules)

    def _assert_hcomplete_swap_rejected(self, cubic_lattice_10, first, second, species_id):
        from molcrys_kit.analysis.stoichiometry import StoichiometryAnalyzer
        from molcrys_kit.utils.graph import graph_invariant

        assert first.get_chemical_formula() == second.get_chemical_formula()
        assert graph_invariant(first.graph) == graph_invariant(second.graph)
        assert first.graph.number_of_nodes() == second.graph.number_of_nodes()
        assert first.graph.number_of_edges() == second.graph.number_of_edges()

        crystal_a = self._hydrogen_complete_isomer_crystal(cubic_lattice_10, first, second)
        crystal_b = self._hydrogen_complete_isomer_crystal(
            cubic_lattice_10, first, second, reverse=True
        )
        formula = first.get_chemical_formula()
        assert StoichiometryAnalyzer(crystal_a).molecule_species_ids() == [
            f"{formula}_1",
            f"{formula}_2",
        ]

        plan = resolve_desolvation_targets(crystal_a, [species_id])
        plan_b = resolve_desolvation_targets(crystal_b, [species_id])
        assert plan.molecule_indices == (0,)
        # The graph-invariant prefilter alone cannot tell these isomers apart.
        assert plan.structure_fingerprint == plan_b.structure_fingerprint

        original_positions = [mol.get_positions().copy() for mol in crystal_b.molecules]
        with pytest.raises(ValueError, match="does not belong to this crystal"):
            remove_solvents(crystal_b, [species_id], plan=plan)
        assert len(crystal_b.molecules) == 2
        np.testing.assert_allclose(crystal_b.molecules[0].get_positions(), original_positions[0])
        np.testing.assert_allclose(crystal_b.molecules[1].get_positions(), original_positions[1])
        np.testing.assert_allclose(crystal_b.molecules[0].get_positions(), second.get_positions())
        np.testing.assert_allclose(crystal_b.molecules[1].get_positions(), first.get_positions())

    def test_reused_plan_rejected_for_swapped_ethanol_dimethyl_ether(self, cubic_lattice_10):
        ethanol = self._ethanol_molecule()
        ether = self._dimethyl_ether_molecule(origin=(5.0, 5.0, 0.0))
        self._assert_hcomplete_swap_rejected(cubic_lattice_10, ethanol, ether, "C2H6O_1")

    def test_reused_plan_rejected_for_swapped_n_propanol_isopropanol(self, cubic_lattice_10):
        n_propanol = self._n_propanol_molecule()
        isopropanol = self._isopropanol_molecule(origin=(5.0, 5.0, 0.0))
        self._assert_hcomplete_swap_rejected(
            cubic_lattice_10, n_propanol, isopropanol, "C3H8O_1"
        )

    def test_reused_plan_rejected_for_mismatched_targets(self, cubic_lattice_10):
        crystal, _, _ = self._water_and_c4_crystal(cubic_lattice_10)
        plan = resolve_desolvation_targets(crystal, ["H2O_1"])
        original_formulas = [mol.get_chemical_formula() for mol in crystal.molecules]
        with pytest.raises(ValueError, match="targets do not match"):
            remove_solvents(crystal, ["Water"], plan=plan)
        assert [mol.get_chemical_formula() for mol in crystal.molecules] == original_formulas
        assert original_formulas == ["H2O", "C4"]

    def test_empty_result_raises(self, cubic_lattice_10):
        water = CrystalMolecule(
            Atoms("OHH", positions=[[0, 0, 0], [0.96, 0, 0], [0, 0.96, 0]])
        )
        crystal = MolecularCrystal(cubic_lattice_10, [water])
        with pytest.raises(ValueError, match="empty"):
            remove_solvents(crystal, ["Water"])

    def test_no_match_unchanged(self, crystal_with_water):
        with pytest.raises(ValueError, match="Unmatched target selector"):
            remove_solvents(crystal_with_water, ["Benzene"])
        result = remove_solvents(
            crystal_with_water, ["Benzene"], allow_unmatched=True
        )
        assert len(result.molecules) == len(crystal_with_water.molecules)


# =====================================================================
# Builders
# =====================================================================


class TestBuilders:
    """create_supercell."""

    def test_create_supercell(self, cubic_lattice_10, co_molecule):
        crystal = MolecularCrystal(cubic_lattice_10, [CrystalMolecule(co_molecule)])
        supercell = create_supercell(crystal, (2, 1, 1))
        assert isinstance(supercell, MolecularCrystal)
        total_atoms = sum(len(m) for m in supercell.molecules)
        assert total_atoms == 4

    def test_create_supercell_allows_incomplete_periodic_topology(
        self, cubic_lattice_10, co_molecule
    ):
        molecule = CrystalMolecule(co_molecule)
        molecule.info["unwrap_completed"] = False
        crystal = MolecularCrystal(cubic_lattice_10, [molecule])
        supercell = create_supercell(crystal, (2, 1, 1))
        assert len(supercell.molecules) == 2

    def test_repeated_supercell_preserves_build_history(
        self, cubic_lattice_10, co_molecule
    ):
        crystal = MolecularCrystal(cubic_lattice_10, [CrystalMolecule(co_molecule)])
        first = create_supercell(crystal, (2, 1, 1))
        second = create_supercell(first, (1, 3, 1))

        assert first.metadata["supercell_history"] == [first.metadata["supercell"]]
        assert [
            item["scaling_factors"] for item in second.metadata["supercell_history"]
        ] == [[2, 1, 1], [1, 3, 1]]
        assert second.metadata["supercell_history"][0]["source_atom_count"] == 2
        assert second.metadata["supercell_history"][1]["source_atom_count"] == 4


class TestReplicaSupercell:
    """assemble_replica_supercell."""

    @staticmethod
    def _replicas(lattice):
        replicas = []
        for index in range(4):
            molecule = Atoms(
                "CO",
                positions=[
                    [float(index), 0.0, 0.0],
                    [float(index) + 1.2, 0.0, 0.0],
                ],
            )
            replicas.append(
                MolecularCrystal(
                    lattice,
                    [molecule],
                    disorder_provenance=DisorderProvenance(
                        kept_indices=[index],
                        dropped_indices=[],
                        method="enumerate",
                        coupled=False,
                    ),
                    extra_arrays={
                        "source_rank": np.asarray([index * 10, index * 10 + 1])
                    },
                )
            )
        return replicas

    def test_assembles_2x2x1_mapping_and_provenance(self, cubic_lattice_10):
        replicas = self._replicas(cubic_lattice_10)

        result = assemble_replica_supercell(
            replicas,
            scaling_factors=(2, 2, 1),
            replica_indices=[0, 1, 2, 3],
        )

        np.testing.assert_allclose(result.lattice, np.diag([20.0, 20.0, 10.0]))
        np.testing.assert_allclose(
            [molecule.positions[0] for molecule in result.molecules],
            [
                [0.0, 0.0, 0.0],
                [1.0, 10.0, 0.0],
                [12.0, 0.0, 0.0],
                [13.0, 10.0, 0.0],
            ],
        )
        assert [
            (cell["translation"], cell["replica_index"])
            for cell in result.metadata["replica_supercell"]["cells"]
        ] == [
            ([0, 0, 0], 0),
            ([0, 1, 0], 1),
            ([1, 0, 0], 2),
            ([1, 1, 0], 3),
        ]
        assert result.metadata["replica_supercell"]["cells"][1]["disorder_provenance"][
            "kept_indices"
        ] == [1]
        np.testing.assert_array_equal(
            result.extra_arrays["source_rank"],
            [0, 1, 10, 11, 20, 21, 30, 31],
        )
        assert result.disorder_provenance["kind"] == "replica_supercell"
        np.testing.assert_allclose(replicas[1].molecules[0].positions[0], [1, 0, 0])

    def test_repeated_indices_and_k_fastest_order(self, cubic_lattice_10):
        replicas = self._replicas(cubic_lattice_10)

        result = assemble_replica_supercell(replicas, (1, 2, 2), [0, 1, 0, 1])

        cells = result.metadata["replica_supercell"]["cells"]
        assert [cell["translation"] for cell in cells] == [
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
            [0, 1, 1],
        ]
        assert [cell["replica_index"] for cell in cells] == [0, 1, 0, 1]

    def test_boundary_spanning_molecule_uses_contiguous_image_shifts(
        self, cubic_lattice_10
    ):
        molecule = Atoms(
            "CO",
            positions=[[9.6, 0.0, 0.0], [10.8, 0.0, 0.0]],
        )
        molecule.set_array(
            "image_shift",
            np.asarray([[0, 0, 0], [1, 0, 0]], dtype=int),
        )
        replica = MolecularCrystal(cubic_lattice_10, [molecule])

        result = assemble_replica_supercell([replica], (2, 1, 1), [0, 0])

        assert {site.image_shift for site in result.get_site_records()} == {(0, 0, 0)}
        assert {bond.right_image_shift for bond in result.get_bond_records()} == {
            (0, 0, 0)
        }
        np.testing.assert_allclose(
            [bond.vector_A for bond in result.get_bond_records()],
            [[1.2, 0.0, 0.0], [1.2, 0.0, 0.0]],
        )

    def test_rejects_invalid_mapping_length_and_index(self, cubic_lattice_10):
        replicas = self._replicas(cubic_lattice_10)

        with pytest.raises(ValueError, match="has length 1; expected 2"):
            assemble_replica_supercell(replicas, (2, 1, 1), [0])
        with pytest.raises(ValueError, match="index 4.*out of range"):
            assemble_replica_supercell(replicas, (1, 1, 1), [4])

    def test_rejects_incompatible_replicas(self, cubic_lattice_10):
        replicas = self._replicas(cubic_lattice_10)
        incompatible_lattice = self._replicas(np.diag([11.0, 10.0, 10.0]))[0]

        with pytest.raises(ValueError, match="lattice incompatible"):
            assemble_replica_supercell(
                [replicas[0], incompatible_lattice], (2, 1, 1), [0, 1]
            )

        incompatible_schema = MolecularCrystal(
            cubic_lattice_10,
            [Atoms("NO", positions=[[0, 0, 0], [1.2, 0, 0]])],
            extra_arrays={"source_rank": np.asarray([0, 1])},
        )
        with pytest.raises(ValueError, match="atom/molecule schema incompatible"):
            assemble_replica_supercell(
                [replicas[0], incompatible_schema], (2, 1, 1), [0, 1]
            )
