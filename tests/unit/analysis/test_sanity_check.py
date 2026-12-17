"""Unit tests for the sanity_check analysis module."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.sanity_check import (
    CheckResult,
    SanityReport,
    check_bond_distances,
    check_hard_clash,
    check_hydrogen_presence,
    check_formula_consistency,
    check_intermolecular_clash,
    check_isolated_atoms,
    check_nonbonded_contacts,
    check_topology_preservation,
    sanity_check,
)
from molcrys_kit.structures.crystal import MolecularCrystal


# ─── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def simple_crystal():
    """A simple two-molecule crystal (two CH4 molecules far apart)."""
    # Build two methane molecules in a cubic cell
    cell = np.diag([10.0, 10.0, 10.0])
    # Molecule 1 centered at (2, 2, 2)
    positions_1 = np.array([
        [2.0, 2.0, 2.0],  # C
        [3.09, 2.0, 2.0],  # H
        [1.64, 3.03, 2.0],  # H
        [1.64, 1.33, 2.89],  # H
        [1.64, 1.33, 1.11],  # H
    ])
    # Molecule 2 centered at (7, 7, 7)
    positions_2 = positions_1 + 5.0
    positions = np.vstack([positions_1, positions_2])
    symbols = ["C", "H", "H", "H", "H"] * 2
    atoms = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=True)
    atoms.arrays["molecule_index"] = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    return MolecularCrystal.from_ase_atoms(atoms)


@pytest.fixture
def clashing_crystal():
    """Crystal with two atoms unrealistically close (hard clash)."""
    cell = np.diag([10.0, 10.0, 10.0])
    # Two carbon atoms only 0.5 Å apart (covalent radius for C ≈ 0.77)
    positions = np.array([
        [5.0, 5.0, 5.0],
        [5.3, 5.0, 5.0],  # 0.3 Å apart — severe clash
        [2.0, 2.0, 2.0],
        [3.09, 2.0, 2.0],
    ])
    symbols = ["C", "C", "C", "H"]
    atoms = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=True)
    atoms.arrays["molecule_index"] = np.array([0, 0, 1, 1])
    return MolecularCrystal.from_ase_atoms(atoms)


@pytest.fixture
def no_hydrogen_crystal():
    """Crystal without any hydrogen atoms."""
    cell = np.diag([10.0, 10.0, 10.0])
    positions = np.array([
        [2.0, 2.0, 2.0],
        [3.5, 2.0, 2.0],
        [7.0, 7.0, 7.0],
        [8.5, 7.0, 7.0],
    ])
    symbols = ["C", "O", "C", "O"]
    atoms = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=True)
    atoms.arrays["molecule_index"] = np.array([0, 0, 1, 1])
    return MolecularCrystal.from_ase_atoms(atoms)


@pytest.fixture
def isolated_oxygen_crystal():
    """Crystal with an isolated oxygen atom (single-atom molecule)."""
    cell = np.diag([10.0, 10.0, 10.0])
    positions = np.array([
        [2.0, 2.0, 2.0],  # C
        [3.09, 2.0, 2.0],  # H
        [1.64, 3.03, 2.0],  # H
        [1.64, 1.33, 2.89],  # H
        [1.64, 1.33, 1.11],  # H
        [8.0, 8.0, 8.0],  # Isolated O
    ])
    symbols = ["C", "H", "H", "H", "H", "O"]
    atoms = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=True)
    atoms.arrays["molecule_index"] = np.array([0, 0, 0, 0, 0, 1])
    return MolecularCrystal.from_ase_atoms(atoms)


# ─── Check Result / Report Tests ─────────────────────────────────────────────


class TestCheckResult:
    def test_repr(self):
        r = CheckResult(name="test", passed=True, message="ok")
        assert "PASS" in repr(r)

        r2 = CheckResult(name="test", passed=False, message="bad")
        assert "FAIL" in repr(r2)

    def test_skipped_status_is_machine_readable(self):
        result = CheckResult(
            name="hydrogen_presence",
            passed=True,
            message="Skipped: fragment.",
            status="skipped",
        )
        assert result.status == "skipped"
        assert result.passed is True
        assert "SKIP" in repr(result)


class TestSanityReport:
    def test_empty_report_passes(self):
        report = SanityReport()
        assert report.passed is True
        assert len(report) == 0

    def test_all_pass(self):
        report = SanityReport(results=[
            CheckResult("a", True, "ok"),
            CheckResult("b", True, "fine"),
        ])
        assert report.passed is True
        assert report.failed() == []

    def test_one_failure(self):
        report = SanityReport(results=[
            CheckResult("a", True, "ok"),
            CheckResult("b", False, "bad"),
        ])
        assert report.passed is False
        assert len(report.failed()) == 1
        assert report.failed()[0].name == "b"

    def test_getitem_by_name(self):
        report = SanityReport(results=[
            CheckResult("a", True, "ok"),
            CheckResult("b", False, "bad"),
        ])
        assert report["a"].passed is True
        with pytest.raises(KeyError):
            report["nonexistent"]

    def test_to_dict(self):
        report = SanityReport(results=[CheckResult("a", True, "ok", {"x": 1})])
        d = report.to_dict()
        assert d["passed"] is True
        assert d["results"][0]["name"] == "a"
        assert d["results"][0]["details"] == {"x": 1}

    def test_summary(self):
        report = SanityReport(results=[
            CheckResult("a", True, "ok"),
            CheckResult("b", False, "problem"),
        ])
        s = report.summary()
        assert "1/2 passed" in s
        assert "✓" in s
        assert "✗" in s

    def test_skipped_checks_do_not_fail_report(self):
        report = SanityReport([
            CheckResult("a", True, "ok"),
            CheckResult("b", True, "Skipped", status="skipped"),
        ])
        assert report.passed is True
        assert report.failed() == []
        assert [r.name for r in report.skipped()] == ["b"]
        assert "1/1 passed, 1 skipped" in report.summary()


# ─── Individual Check Tests ───────────────────────────────────────────────────


class TestCheckHardClash:
    def test_no_clash(self, simple_crystal):
        result = check_hard_clash(simple_crystal)
        assert result.passed is True
        assert result.details["clash_count"] == 0

    def test_detects_clash(self, clashing_crystal):
        result = check_hard_clash(clashing_crystal)
        assert result.passed is False
        assert result.details["clash_count"] > 0
        # Check pairs are returned
        assert len(result.details["pairs"]) > 0

    def test_scale_override(self, simple_crystal):
        # With a very high scale, even normal bonds should clash
        result = check_hard_clash(simple_crystal, scale=2.0)
        assert result.passed is False

    def test_scale_in_details(self, simple_crystal):
        result = check_hard_clash(simple_crystal, scale=0.4)
        assert result.details["scale_used"] == 0.4


def _water_atoms(origin, forward, oh=0.96, angle_deg=104.5):
    """Oxygen plus two hydrogens. ``forward`` is the first O–H direction."""
    forward = np.asarray(forward, dtype=float)
    forward = forward / np.linalg.norm(forward)
    auxiliary = (
        np.array([0.0, 0.0, 1.0])
        if abs(forward[2]) < 0.9
        else np.array([0.0, 1.0, 0.0])
    )
    side = np.cross(forward, auxiliary)
    side = side / np.linalg.norm(side)
    bend = np.deg2rad(angle_deg)
    second = np.cos(bend) * forward + np.sin(bend) * side
    origin = np.asarray(origin, dtype=float)
    return origin, origin + oh * forward, origin + oh * second


def _waters_crystal(positions):
    symbols = ["O", "H", "H", "O", "H", "H"]
    atoms = Atoms(
        symbols=symbols,
        positions=np.asarray(positions, dtype=float) + 10.0,
        cell=[20.0, 20.0, 20.0],
        pbc=True,
    )
    return MolecularCrystal.from_ase_atoms(atoms)


def _waters_hh(distance):
    """Two waters with one hydrogen of each pointing at the other."""
    oxygen_a, hydrogen_a, hydrogen_a_other = _water_atoms(np.zeros(3), [1, 0, 0])
    oxygen_b, hydrogen_b, hydrogen_b_other = _water_atoms(
        hydrogen_a + np.array([distance + 0.96, 0.0, 0.0]), [-1, 0, 0]
    )
    return _waters_crystal(
        [oxygen_a, hydrogen_a, hydrogen_a_other, oxygen_b, hydrogen_b, hydrogen_b_other]
    )


def _waters_oo(distance):
    """Two waters with the hydrogens pointing away from the O···O contact."""
    first = _water_atoms(np.zeros(3), [-1, 0, 0])
    second = _water_atoms(np.array([distance, 0.0, 0.0]), [1, 0, 0])
    return _waters_crystal([*first, *second])


def _linear_hydrogen_bond(oxygen_oxygen):
    """O–H···O on a line, with the acceptor hydrogens pointing away."""
    donor = _water_atoms(np.zeros(3), [1, 0, 0])
    acceptor = _water_atoms(np.array([oxygen_oxygen, 0.0, 0.0]), [1, 0, 0])
    return _waters_crystal([*donor, *acceptor])


class TestCheckNonbondedContacts:
    @pytest.mark.parametrize("distance", [0.95, 1.10])
    def test_intermolecular_hydrogen_contact_fails(self, distance):
        result = check_nonbonded_contacts(_waters_hh(distance))
        assert result.status == "failed"
        hydrogen_pairs = [
            row for row in result.details["contacts"] if row["symbols"] == ["H", "H"]
        ]
        assert hydrogen_pairs
        assert hydrogen_pairs[0]["distance_A"] == pytest.approx(distance)
        assert hydrogen_pairs[0]["floor_rule"] == "light_vdw"
        assert (
            hydrogen_pairs[0]["component_ids"][0]
            != hydrogen_pairs[0]["component_ids"][1]
        )
        assert hydrogen_pairs[0]["image_shift"] == [0, 0, 0]
        assert all(hydrogen_pairs[0]["labels"])

    @pytest.mark.parametrize("distance", [1.60, 2.07])
    def test_intermolecular_oxygen_contact_fails(self, distance):
        result = check_nonbonded_contacts(_waters_oo(distance))
        assert result.status == "failed"
        oxygen_pairs = [
            row for row in result.details["contacts"] if row["symbols"] == ["O", "O"]
        ]
        assert oxygen_pairs
        assert oxygen_pairs[0]["distance_A"] == pytest.approx(distance)
        assert oxygen_pairs[0]["floor_rule"] == "heavy_vdw"
        assert len(oxygen_pairs[0]["component_ids"]) == 2
        if distance > 1.65:
            # 1.60 Å is still perceived as a bond, so the two waters share a
            # component. The contact is reported anyway. 2.07 Å stays two molecules.
            assert (
                oxygen_pairs[0]["component_ids"][0]
                != oxygen_pairs[0]["component_ids"][1]
            )

    @pytest.mark.parametrize("distance", [2.40, 2.75])
    def test_linear_hydrogen_bond_passes(self, distance):
        result = check_nonbonded_contacts(_linear_hydrogen_bond(distance))
        assert result.status == "passed"
        assert result.details["contacts"] == []

    def test_short_hydrogen_bond_uses_the_relaxed_floor(self):
        # Raise the light scale so the 1.44 Å H···O contact is under the van
        # der Waals floor, and confirm the hydrogen-bond rule lets it pass.
        crystal = _linear_hydrogen_bond(2.40)
        relaxed = check_nonbonded_contacts(crystal, light_vdw_scale=0.62)
        assert relaxed.status == "passed", relaxed.message
        strict = check_nonbonded_contacts(
            crystal, light_vdw_scale=0.62, hbond_min_h_acceptor_A=3.0
        )
        assert strict.status == "failed"
        assert any(
            row["floor_rule"] == "light_vdw" for row in strict.details["contacts"]
        )

    def test_short_donor_acceptor_uses_the_relaxed_floor(self):
        crystal = _linear_hydrogen_bond(2.40)
        relaxed = check_nonbonded_contacts(crystal, heavy_vdw_scale=0.90)
        assert relaxed.status == "passed"
        strict = check_nonbonded_contacts(
            crystal, heavy_vdw_scale=0.90, hbond_min_donor_acceptor_A=3.0
        )
        assert strict.status == "failed"
        assert any(row["symbols"] == ["O", "O"] for row in strict.details["contacts"])

    def test_short_perceived_hydrogen_contact_is_not_hidden_by_the_bond(self):
        result = check_nonbonded_contacts(_waters_hh(0.83))
        assert result.status == "failed"
        hydrogen_pairs = [
            row for row in result.details["contacts"] if row["symbols"] == ["H", "H"]
        ]
        assert hydrogen_pairs
        assert hydrogen_pairs[0]["distance_A"] == pytest.approx(0.83)

    def test_isolated_hydrogen_and_a_bridging_hydride_pass(self):
        hydrogen = Atoms(
            "H2",
            positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
            cell=[12.0, 12.0, 12.0],
            pbc=True,
        )
        assert check_nonbonded_contacts(MolecularCrystal.from_ase_atoms(hydrogen)).passed
        bridge = Atoms(
            "OHO",
            positions=[[0.0, 5.0, 5.0], [0.96, 5.0, 5.0], [1.92, 5.0, 5.0]],
            cell=[12.0, 12.0, 12.0],
            pbc=True,
        )
        assert check_nonbonded_contacts(MolecularCrystal.from_ase_atoms(bridge)).passed

    def test_explicit_terminal_bond_stays_a_path(self):
        # Opt-in only. Construction drops the flag, so this does not claim
        # that a CIF or ASE round trip preserves explicit bonds.
        crystal = _waters_hh(0.83)
        for molecule in crystal.molecules:
            molecule.graph.graph["_molcrys_geometry_inferred"] = False
        assert check_nonbonded_contacts(crystal).passed

    def test_hydrogen_repeat_matches_between_one_site_and_two_sites(self):
        primitive = Atoms("H", positions=[[0.0, 5.0, 5.0]], cell=[0.74, 10.0, 10.0], pbc=True)
        doubled = Atoms(
            "HH",
            positions=[[0.0, 5.0, 5.0], [0.74, 5.0, 5.0]],
            cell=[1.48, 10.0, 10.0],
            pbc=True,
        )
        primitive_result = check_nonbonded_contacts(MolecularCrystal.from_ase_atoms(primitive))
        doubled_result = check_nonbonded_contacts(MolecularCrystal.from_ase_atoms(doubled))
        assert primitive_result.status == "failed"
        assert doubled_result.status == "failed"
        assert primitive_result.details["contacts"][0]["symbols"] == ["H", "H"]
        assert primitive_result.details["contacts"][0]["distance_A"] == pytest.approx(0.74)
        assert any(
            row["symbols"] == ["H", "H"] and row["distance_A"] == pytest.approx(0.74)
            for row in doubled_result.details["contacts"]
        )

    def test_periodic_self_image_matches_its_supercell(self):
        single = Atoms("O", positions=[[1.0, 1.0, 1.0]], cell=[2.0, 8.0, 8.0], pbc=True)
        single_result = check_nonbonded_contacts(MolecularCrystal.from_ase_atoms(single))
        assert single_result.status == "failed"
        assert single_result.details["contacts"][0]["pair"][0] == single_result.details["contacts"][0]["pair"][1]
        assert single_result.details["contacts"][0]["distance_A"] == pytest.approx(2.0)
        assert any(component != 0 for component in single_result.details["contacts"][0]["image_shift"])

        replica = Atoms(
            "O2",
            positions=[[1.0, 1.0, 1.0], [3.0, 1.0, 1.0]],
            cell=[4.0, 8.0, 8.0],
            pbc=True,
        )
        replica_result = check_nonbonded_contacts(MolecularCrystal.from_ase_atoms(replica))
        assert replica_result.status == "failed"
        assert any(
            row["distance_A"] == pytest.approx(2.0) and row["symbols"] == ["O", "O"]
            for row in replica_result.details["contacts"]
        )

        bonded = Atoms("C", positions=[[1.0, 1.0, 1.0]], cell=[1.54, 8.0, 8.0], pbc=True)
        assert check_nonbonded_contacts(MolecularCrystal.from_ase_atoms(bonded)).passed

    def test_nonperiodic_singleton_passes(self):
        atoms = Atoms("O", positions=[[0.0, 0.0, 0.0]], cell=[2.0, 2.0, 2.0], pbc=False)
        assert check_nonbonded_contacts(MolecularCrystal.from_ase_atoms(atoms)).passed

    def test_triclinic_and_partial_periodicity(self):
        triclinic = Atoms(
            "O2",
            positions=[[2.0, 2.0, 2.0], [4.0, 2.0, 2.0]],
            cell=[[12.0, 0.0, 0.0], [1.5, 10.0, 0.0], [0.4, 0.8, 11.0]],
            pbc=True,
        )
        triclinic_result = check_nonbonded_contacts(MolecularCrystal.from_ase_atoms(triclinic))
        assert triclinic_result.status == "failed"
        assert triclinic_result.details["contacts"][0]["distance_A"] == pytest.approx(2.0)

        partial = Atoms(
            "O2",
            positions=[[0.2, 5.0, 5.0], [8.2, 5.0, 5.0]],
            cell=[10.0, 10.0, 10.0],
            pbc=[True, False, False],
        )
        partial_result = check_nonbonded_contacts(MolecularCrystal.from_ase_atoms(partial))
        assert partial_result.status == "failed"
        shift = partial_result.details["contacts"][0]["image_shift"]
        assert abs(shift[0]) == 1
        assert shift[1:] == [0, 0]
        assert partial_result.details["contacts"][0]["distance_A"] == pytest.approx(2.0)

    def test_two_hop_exemption_is_specific_to_the_bonded_image(self):
        # O–C–O with the second C–O bond in the neighbouring cell. That image
        # of the O···O pair is a bond angle. The other image, at the same
        # distance, is not on that path.
        crystal = MolecularCrystal.from_ase_atoms(
            Atoms(
                "OCO",
                positions=[
                    [1.16, 0.95, 5.0],
                    [0.0, 0.0, 5.0],
                    [1.16, 2.85, 5.0],
                ],
                cell=[10.0, 3.8, 10.0],
                pbc=True,
            )
        )
        result = check_nonbonded_contacts(crystal)
        assert result.status == "failed"
        oxygen_pairs = [row for row in result.details["contacts"] if row["symbols"] == ["O", "O"]]
        assert len(oxygen_pairs) == 1
        # The image joined by O–C–O is the bond angle and is exempt. The
        # other image of the same pair, at the same distance, is reported.
        assert oxygen_pairs[0]["image_shift"] == [0, 1, 0]
        assert oxygen_pairs[0]["distance_A"] == pytest.approx(1.9, abs=0.05)

    def test_invalid_floor_is_rejected_and_missing_radii_are_skipped(self):
        crystal = _waters_oo(2.07)
        with pytest.raises(ValueError, match="heavy_vdw_scale"):
            check_nonbonded_contacts(crystal, heavy_vdw_scale=float("nan"))
        with pytest.raises(ValueError, match="light_vdw_scale"):
            check_nonbonded_contacts(crystal, light_vdw_scale=-0.1)
        unknown = Atoms("X2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], cell=[8, 8, 8], pbc=True)
        missing = check_nonbonded_contacts(MolecularCrystal.from_ase_atoms(unknown))
        assert missing.status == "skipped"
        assert missing.details["reason"] in {"no_vdw_radii", "missing_vdw_radius"}
        assert missing.details["missing_vdw_symbols"] == ["X"]
        distant = Atoms(
            "OX",
            positions=[[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]],
            cell=[20.0, 20.0, 20.0],
            pbc=True,
        )
        covered = check_nonbonded_contacts(MolecularCrystal.from_ase_atoms(distant))
        assert covered.details["missing_vdw_symbols"] == ["X"]

    def test_aggregate_accepts_a_floor_override(self):
        report = sanity_check(_waters_oo(2.07), nonbonded_heavy_vdw_scale=0.2)
        assert report["nonbonded_contacts"].passed

    @pytest.mark.parametrize(
        "name",
        [
            "298K-MPEP.cif",
            "Acetaminophen_HXACAN.cif",
            "BRCRIM10.cif",
            "Cu.cif",
            "DACMOR.cif",
            "Diamond.cif",
            "ISATIN.cif",
            "MAP.cif",
            "MAP_H.cif",
            "NaCl.cif",
            "OCHTET12.cif",
            "P1_molecule.cif",
            "PETN_PERYTN10.cif",
            "PUBMUU03.cif",
            "ZIF4-opted.cif",
        ],
    )
    def test_ordered_examples_have_no_false_positive(self, name):
        from pathlib import Path

        from molcrys_kit.io.cif import read_mol_crystal

        path = Path(__file__).resolve().parents[3] / "examples" / name
        crystal = read_mol_crystal(str(path), attach_chemistry=False)
        result = check_nonbonded_contacts(crystal)
        assert result.status == "passed", result.message


class TestCheckFormulaConsistencyStatus:
    def test_missing_reference_is_skipped(self, simple_crystal):
        result = check_formula_consistency(simple_crystal)
        assert result.status == "skipped"
        assert result.passed is True
        assert result.details["mismatch_reason"] == "no_reference"

    def test_unparsable_reference_is_skipped(self, simple_crystal):
        result = check_formula_consistency(simple_crystal, reference_formula="@@@")
        assert result.status == "skipped"
        assert result.details["mismatch_reason"] == "parse_error"

    def test_no_molecules_is_skipped(self):
        atoms = Atoms(
            symbols=[], positions=np.zeros((0, 3)), cell=[10.0, 10.0, 10.0], pbc=True
        )
        crystal = MolecularCrystal.from_ase_atoms(atoms)
        result = check_formula_consistency(crystal)
        assert result.status == "skipped"
        assert result.details["mismatch_reason"] == "no_molecules"


class TestCheckIntermolecularClash:
    def test_no_clash(self, simple_crystal):
        result = check_intermolecular_clash(simple_crystal)
        assert result.passed is True
        assert result.details["clash_count"] == 0

    def test_max_clashes_override(self, clashing_crystal):
        # Allow up to 10 clashes
        result = check_intermolecular_clash(clashing_crystal, max_clashes=100)
        assert result.passed is True  # Even if clashes exist, within tolerance


class TestCheckIsolatedAtoms:
    def test_no_isolated(self, simple_crystal):
        result = check_isolated_atoms(simple_crystal)
        assert result.passed is True
        assert result.details["isolated_indices"] == []

    def test_detects_isolated_oxygen(self, isolated_oxygen_crystal):
        result = check_isolated_atoms(isolated_oxygen_crystal)
        assert result.passed is False
        assert "O" in result.details["isolated_elements"]

    def test_custom_elements(self, isolated_oxygen_crystal):
        # With O removed from suspect set, should pass
        result = check_isolated_atoms(isolated_oxygen_crystal, elements={"N", "S"})
        assert result.passed is True


class TestCheckHydrogenPresence:
    def test_has_hydrogen(self, simple_crystal):
        result = check_hydrogen_presence(simple_crystal)
        assert result.passed is True

    def test_no_hydrogen(self, no_hydrogen_crystal):
        result = check_hydrogen_presence(no_hydrogen_crystal)
        assert result.passed is False


class TestSanityProfiles:
    def test_fragment_profile_skips_completeness_heuristics(self, no_hydrogen_crystal):
        report = sanity_check(no_hydrogen_crystal, profile="fragment")
        assert report.passed is True
        assert {r.name for r in report.skipped()} == {
            "hydrogen_presence",
            "formula_consistency",
        }
        assert report["hydrogen_presence"].details["reason"]

    def test_structure_scope_metadata_selects_fragment_profile(self, no_hydrogen_crystal):
        no_hydrogen_crystal.metadata["structure_scope"] = "fragment"
        report = sanity_check(no_hydrogen_crystal)
        assert report.passed is True
        assert report["hydrogen_presence"].status == "skipped"

    def test_skip_checks_keeps_result_entry(self, simple_crystal):
        report = sanity_check(simple_crystal, skip_checks=["hydrogen_presence"])
        assert report["hydrogen_presence"].status == "skipped"
        assert report.passed is True


class TestCheckBondDistances:
    def test_periodic_hydrogens_with_and_without_a_bond(self):
        atoms = Atoms("CHHO", positions=[[8, 0, 0], [9.09, 0, 0],
                                         [0.15, 0, 0], [1.11, 0, 0]], cell=[10]*3, pbc=True)
        atoms.set_array("molecule_index", np.zeros(4, dtype=int))
        details = check_bond_distances(atoms).details
        pairs = details["intramolecular_nonbonded_contacts"]
        assert [(p["pair"], p["distance_A"]) for p in pairs] == [((1, 2), pytest.approx(1.06))]
        assert details["hydrogen_degree_violations"] == []
        h2 = Atoms("H2", positions=[[9.69, 0, 0], [0.43, 0, 0]], cell=[10]*3, pbc=True)
        h2.set_array("molecule_index", np.zeros(2, dtype=int))
        assert check_bond_distances(h2).passed

    def test_normal_crystal(self, simple_crystal):
        result = check_bond_distances(simple_crystal)
        assert result.passed is True
        assert result.details["n_bonds_checked"] > 0

    def test_strict_factor(self, simple_crystal):
        # Very strict factor should catch even slightly non-ideal bonds
        result = check_bond_distances(simple_crystal, min_factor=0.99, max_factor=1.01)
        # C-H bonds are ~1.09 Å, covalent radii sum C+H ~ 0.77+0.31 = 1.08
        # So factor ≈ 1.01 — borderline, could go either way
        # Just verify the function runs without error
        assert isinstance(result, CheckResult)


class TestCheckTopologyPreservation:
    def test_same_structure(self, simple_crystal):
        result = check_topology_preservation(simple_crystal, simple_crystal)
        assert result.passed is True

    def test_different_molecule_count(self, simple_crystal, isolated_oxygen_crystal):
        result = check_topology_preservation(simple_crystal, isolated_oxygen_crystal)
        assert result.passed is False


# ─── Aggregated sanity_check Tests ────────────────────────────────────────────


class TestSanityCheck:
    def test_default_all_checks(self, simple_crystal):
        report = sanity_check(simple_crystal)
        assert len(report) == 7  # All single-crystal checks
        assert report.passed is True

    def test_select_checks(self, simple_crystal):
        report = sanity_check(simple_crystal, checks=["hard_clash", "hydrogen_presence"])
        assert len(report) == 2
        assert report["hard_clash"].passed is True
        assert report["hydrogen_presence"].passed is True

    def test_unknown_check(self, simple_crystal):
        report = sanity_check(simple_crystal, checks=["nonexistent_check"])
        assert len(report) == 1
        assert report[0].passed is False
        assert "Unknown" in report[0].message

    def test_parameter_passthrough(self, simple_crystal):
        report = sanity_check(simple_crystal, hard_clash_scale=0.3)
        assert report["hard_clash"].details["scale_used"] == 0.3

    def test_failing_crystal(self, clashing_crystal):
        report = sanity_check(clashing_crystal)
        assert report.passed is False
        assert report["hard_clash"].passed is False


# ─── Topology Change Detection (same mol count, different connectivity) ───────


class TestTopologyConnectivityChange:
    """Test that topology_preservation detects changed connectivity
    (not just different molecule count)."""

    def test_detects_broken_bond(self):
        """Same 2 molecules before/after, but one H moved far away → bond breaks."""
        cell = np.diag([15.0, 15.0, 15.0])
        # Before: normal CH4 + CH4
        pos_before = np.array([
            [2.0, 2.0, 2.0],  # C
            [3.09, 2.0, 2.0],  # H bonded
            [1.64, 3.03, 2.0],  # H
            [1.64, 1.33, 2.89],  # H
            [1.64, 1.33, 1.11],  # H
            [9.0, 9.0, 9.0],  # C
            [10.09, 9.0, 9.0],  # H
            [8.64, 10.03, 9.0],  # H
            [8.64, 8.33, 9.89],  # H
            [8.64, 8.33, 8.11],  # H
        ])
        symbols = ["C", "H", "H", "H", "H"] * 2

        atoms_before = Atoms(symbols=symbols, positions=pos_before, cell=cell, pbc=True)
        atoms_before.arrays["molecule_index"] = np.array([0] * 5 + [1] * 5)

        # After: move one H far from its C → bond should break in topology
        pos_after = pos_before.copy()
        pos_after[1] = [6.0, 6.0, 6.0]  # H moved 5+ Å away from C — no longer bonded

        atoms_after = Atoms(symbols=symbols, positions=pos_after, cell=cell, pbc=True)
        atoms_after.arrays["molecule_index"] = np.array([0] * 5 + [1] * 5)

        mc_before = MolecularCrystal.from_ase_atoms(atoms_before)
        mc_after = MolecularCrystal.from_ase_atoms(atoms_after)

        result = check_topology_preservation(mc_before, mc_after)
        # Topology should detect the change (CH4 → CH3 + H or different graph)
        assert result.passed is False
        assert result.details["n_molecules_before"] != result.details["n_molecules_after"] or \
               len(result.details["mismatched_invariants"]) > 0


# ─── Integration Smoke Test with Real CIF ────────────────────────────────────


class TestRealStructureSmoke:
    """Smoke test on real CIF fixtures — sanity_check should not crash."""

    _CIF_DIR = "tests/data/cif"

    @pytest.fixture(params=["BRCRIM10.cif", "NOKGIH01.cif", "TILPEN.cif"])
    def cif_crystal(self, request):
        """Load a real CIF fixture."""
        from pathlib import Path
        from molcrys_kit.io.cif import read_mol_crystal

        cif_path = Path(__file__).resolve().parents[2] / "data" / "cif" / request.param
        if not cif_path.exists():
            pytest.skip(f"{request.param} not found")
        return read_mol_crystal(str(cif_path))

    def test_sanity_check_runs(self, cif_crystal):
        """sanity_check should complete without error on valid CIFs."""
        report = sanity_check(cif_crystal)
        # We don't assert pass/fail — just that it doesn't crash and returns valid report
        assert isinstance(report, SanityReport)
        assert len(report) == 7
        for r in report:
            assert isinstance(r, CheckResult)
            assert isinstance(r.passed, bool)
            assert isinstance(r.message, str)

    def test_individual_checks_run(self, cif_crystal):
        """Each individual check should run without error."""
        result = check_hard_clash(cif_crystal)
        assert isinstance(result, CheckResult)
        result = check_intermolecular_clash(cif_crystal)
        assert isinstance(result, CheckResult)
        result = check_isolated_atoms(cif_crystal)
        assert isinstance(result, CheckResult)
        result = check_hydrogen_presence(cif_crystal)
        assert isinstance(result, CheckResult)
        result = check_bond_distances(cif_crystal)
        assert isinstance(result, CheckResult)


def _centred_hydrogen(heavy, half_bond, angle_deg=180.0):
    """One hydrogen at ``half_bond`` from two ``heavy`` atoms, alone in a box."""
    half = np.radians(angle_deg) / 2.0
    arm = half_bond * np.array([np.sin(half), np.cos(half), 0.0])
    mirrored = arm * [-1.0, 1.0, 1.0]
    atoms = Atoms(
        [heavy, "H", heavy],
        positions=np.array([mirrored, np.zeros(3), arm]) + 6.0,
        cell=[12.0, 12.0, 12.0],
        pbc=True,
    )
    return MolecularCrystal.from_ase_atoms(atoms)


@pytest.mark.parametrize(
    "heavy, half_bond", [("O", 1.20), ("F", 1.13)], ids=["H5O2-core", "bifluoride"]
)
def test_a_centred_hydrogen_bond_is_not_a_nonbonded_contact(heavy, half_bond):
    result = check_nonbonded_contacts(_centred_hydrogen(heavy, half_bond))
    assert result.status == "passed", result.details["contacts"]


@pytest.mark.parametrize(
    "heavy, half_bond, angle",
    [("O", 1.20, 130.0), ("C", 1.30, 180.0)],
    ids=["heavy-atoms-too-close", "not-hydrogen-bond-elements"],
)
def test_other_hydrogens_between_two_atoms_are_still_screened(heavy, half_bond, angle):
    result = check_nonbonded_contacts(_centred_hydrogen(heavy, half_bond, angle))
    assert result.status == "failed"
