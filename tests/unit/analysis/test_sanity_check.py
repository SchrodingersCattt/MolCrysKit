"""Unit tests for the sanity_check analysis module."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.sanity_check import (
    CheckResult,
    CovalentDegreePolicy,
    SanityReport,
    check_bond_distances,
    check_covalent_degree,
    check_hard_clash,
    check_hydrogen_presence,
    check_formula_consistency,
    check_intermolecular_clash,
    check_intramolecular_overlap,
    check_isolated_atoms,
    check_nonbonded_contacts,
    check_topology_preservation,
    expected_covalent_degree_bounds,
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

    @pytest.mark.parametrize("wrap", [False, True])
    def test_contact_between_two_molecules_is_not_same_component(self, wrap):
        crystal = _waters_hh(1.10)
        if wrap:
            atoms = crystal.to_ase()
            atoms.positions += [9.0, 0.0, 0.0]
            atoms.wrap()
            crystal = MolecularCrystal.from_ase_atoms(atoms)
        rows = check_nonbonded_contacts(crystal).details["contacts"]
        assert rows
        assert [row["same_component"] for row in rows] == [False] * len(rows)
        assert all(row["component_periodic"] == [False, False] for row in rows)

    def test_contact_inside_one_molecule_is_same_component(self):
        # Butane-like C4 folded so that the ends meet, stored across a cell face.
        atoms = Atoms(
            "C4",
            positions=[[0, 0, 0], [0, 1.5, 0], [1.5, 1.5, 0.0], [2.0, 0.1, 0]],
            cell=[12.0] * 3,
            pbc=True,
        )
        for offset in (4.0, 11.0):
            moved = atoms.copy()
            moved.positions += offset
            moved.wrap()
            rows = check_nonbonded_contacts(MolecularCrystal.from_ase_atoms(moved)).details[
                "contacts"
            ]
            assert [row["pair"] for row in rows] == [[0, 3]]
            assert rows[0]["same_component"] is True
            assert rows[0]["component_periodic"] == [False, False]

    def test_finite_molecule_and_its_image_are_different_components(self):
        # Equal component ids: only the image tells the two molecules apart.
        atoms = Atoms(
            "C2", positions=[[1, 4, 4], [2.4, 4, 4]], cell=[3.5, 9.0, 9.0], pbc=True
        )
        rows = check_nonbonded_contacts(MolecularCrystal.from_ase_atoms(atoms)).details[
            "contacts"
        ]
        assert rows
        for row in rows:
            assert row["component_ids"] == [0, 0]
            assert row["same_component"] is False
            assert row["component_periodic"] == [False, False]

    def test_chain_contact_along_and_across_the_chain(self):
        # A two-atom zigzag repeat along a. Its next-but-one neighbours are on
        # bond paths, and the parallel chain is 2.0 A away along b.
        atoms = Atoms(
            "C2",
            positions=[[0.5, 0.5, 4.0], [1.75, 0.5, 4.8]],
            cell=[2.5, 2.0, 12.0],
            pbc=True,
        )
        rows = check_nonbonded_contacts(MolecularCrystal.from_ase_atoms(atoms)).details[
            "contacts"
        ]
        across = [row for row in rows if row["image_shift"][1] != 0]
        assert across and across == rows
        assert all(row["same_component"] is False for row in rows)
        assert all(row["component_periodic"] == [True, True] for row in rows)

        # With the heavy scale raised, third neighbours along the chain appear.
        rows = check_nonbonded_contacts(
            MolecularCrystal.from_ase_atoms(atoms), heavy_vdw_scale=1.2
        ).details["contacts"]
        along = [row for row in rows if row["image_shift"][1:] == [0, 0]]
        assert along
        assert all(row["same_component"] is True for row in along)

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
    def test_normal_crystal(self, simple_crystal):
        result = check_bond_distances(simple_crystal)
        assert result.passed is True
        assert result.details["n_bonds_checked"] > 0
        assert "intramolecular_nonbonded_contacts" not in result.details
        assert "hydrogen_degree_violations" not in result.details

    def test_strict_factor(self, simple_crystal):
        # Very strict factor should catch even slightly non-ideal bonds
        result = check_bond_distances(simple_crystal, min_factor=0.99, max_factor=1.01)
        # C-H bonds are ~1.09 Å, covalent radii sum C+H ~ 0.77+0.31 = 1.08
        # So factor ≈ 1.01 — borderline, could go either way
        # Just verify the function runs without error
        assert isinstance(result, CheckResult)


class TestIntramolecularOverlapAndDegree:
    def test_periodic_hydrogens_shared_contact_and_isolated_h2(self):
        atoms = Atoms(
            "CHHO",
            positions=[[8, 0, 0], [9.09, 0, 0], [0.15, 0, 0], [1.11, 0, 0]],
            cell=[10] * 3,
            pbc=True,
        )
        atoms.set_array("molecule_index", np.zeros(4, dtype=int))
        overlap = check_intramolecular_overlap(atoms)
        pairs = overlap.details["contacts"]
        assert [(p["pair"], p["distance_A"]) for p in pairs] == [
            ((1, 2), pytest.approx(1.06))
        ]
        assert check_covalent_degree(atoms).details["violations"] == []

        h2 = Atoms("H2", positions=[[9.69, 0, 0], [0.43, 0, 0]], cell=[10] * 3, pbc=True)
        h2.set_array("molecule_index", np.zeros(2, dtype=int))
        assert check_intramolecular_overlap(h2).passed
        assert check_covalent_degree(h2).passed
        assert check_bond_distances(h2).passed

    def test_non_hydrogen_shared_contact_overlap(self):
        """Crowded F···F contact that is not an isolated diatomic still flags."""
        atoms = Atoms(
            "CFF",
            positions=[[0.0, 0.0, 0.0], [1.35, 0.0, 0.0], [1.35, 0.90, 0.0]],
            cell=[10.0, 10.0, 10.0],
            pbc=True,
        )
        atoms.set_array("molecule_index", np.zeros(3, dtype=int))
        overlap = check_intramolecular_overlap(atoms)
        assert overlap.passed is False
        assert any(set(c["pair"]) == {1, 2} for c in overlap.details["contacts"])
        assert all(c["symbols"] == ("F", "F") for c in overlap.details["contacts"])

    def test_non_hydrogen_degree_violation_and_oxonium_passes(self):
        """Pentavalent carbon fails; oxonium oxygen (degree 3) stays within policy."""
        assert expected_covalent_degree_bounds("C") == ("max", None, 4)
        assert expected_covalent_degree_bounds("O") == ("max", None, 4)

        # Approximate CH5: carbon with five hydrogens at bonding distance.
        c_pos = np.array([5.0, 5.0, 5.0])
        h_dirs = np.array(
            [
                [1.0, 1.0, 1.0],
                [1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
            ],
            dtype=float,
        )
        h_dirs /= np.linalg.norm(h_dirs, axis=1)[:, None]
        positions = np.vstack([c_pos, c_pos + 1.09 * h_dirs])
        atoms = Atoms(
            "CHHHHH",
            positions=positions,
            cell=[12.0, 12.0, 12.0],
            pbc=True,
        )
        atoms.set_array("molecule_index", np.zeros(6, dtype=int))
        degree = check_covalent_degree(atoms)
        assert degree.passed is False
        carbon = [v for v in degree.details["violations"] if v["symbol"] == "C"]
        assert len(carbon) == 1
        assert carbon[0]["degree"] == 5
        assert carbon[0]["expected"] == {"mode": "max", "value": 4}

        from molcrys_kit.io.cif import read_mol_crystal

        oxonium = read_mol_crystal("tests/data/cif/synthetic_crowded_oxonium.cif")
        ox = check_covalent_degree(oxonium)
        assert ox.passed is True
        assert all(v["symbol"] != "O" for v in ox.details["violations"])

    def test_octahedral_hexafluoride_pnictogens_pass_and_higher_degree_fails(self):
        """PF6- and AsF6- (degree 6) pass; a seventh P ligand fails."""
        assert expected_covalent_degree_bounds("P") == ("max", None, 6)
        assert expected_covalent_degree_bounds("As") == ("max", None, 6)
        assert expected_covalent_degree_bounds("Sb") == ("max", None, 6)

        def octahedral_xf6(center: str, bond: float):
            origin = np.array([5.0, 5.0, 5.0])
            offsets = bond * np.array(
                [
                    [1.0, 0.0, 0.0],
                    [-1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, -1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0, -1.0],
                ]
            )
            atoms = Atoms(
                f"{center}FFFFFF",
                positions=np.vstack([origin, origin + offsets]),
                cell=[12.0, 12.0, 12.0],
                pbc=True,
            )
            atoms.set_array("molecule_index", np.zeros(7, dtype=int))
            return atoms

        pf6 = octahedral_xf6("P", 1.58)
        pf6_result = check_covalent_degree(pf6)
        assert pf6_result.passed is True
        assert all(v["symbol"] != "P" for v in pf6_result.details["violations"])

        asf6 = octahedral_xf6("As", 1.72)
        assert check_covalent_degree(asf6).passed is True

        # Seventh ligand along a body diagonal, still within the P–F bond cutoff
        # but clear of F–F bonding distances.
        extra = np.array([5.0, 5.0, 5.0]) + 1.80 * np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
        pf7 = Atoms(
            "PFFFFFFF",
            positions=np.vstack([pf6.positions, extra]),
            cell=[12.0, 12.0, 12.0],
            pbc=True,
        )
        pf7.set_array("molecule_index", np.zeros(8, dtype=int))
        pf7_result = check_covalent_degree(pf7)
        assert pf7_result.passed is False
        phosphorus = [v for v in pf7_result.details["violations"] if v["symbol"] == "P"]
        assert len(phosphorus) == 1
        assert phosphorus[0]["degree"] == 7
        assert phosphorus[0]["expected"] == {"mode": "max", "value": 6}


def _chain(symbols, fractional, a, repeats=1):
    """A periodic chain along x, written as one repeat unit and grown to a supercell."""
    cell = np.diag([a, 10.0, 10.0])
    atoms = Atoms(
        symbols,
        positions=np.asarray(fractional, dtype=float) @ cell,
        cell=cell,
        pbc=True,
    )
    crystal = MolecularCrystal.from_ase(atoms)
    return crystal.get_supercell(repeats, 1, 1) if repeats > 1 else crystal


def _degrees(crystal, symbol):
    """Covalent degree of every atom of one element, via a policy that reports all."""
    policy = CovalentDegreePolicy(
        exact_degree={},
        max_degree={symbol: 0},
        terminal_elements=frozenset(),
    )
    violations = check_covalent_degree(crystal, policy=policy).details["violations"]
    return sorted(v["degree"] for v in violations if v["symbol"] == symbol)


class TestPeriodicContactCounting:
    """Degree and overlap count contacts: an atom pair plus its lattice offset."""

    @pytest.mark.parametrize("repeats", [1, 2, 3])
    def test_parallel_contacts_count_in_primitive_cell_and_supercell(self, repeats):
        """Each H of an H chain has two neighbours, however large the cell is.

        In the repeat unit both neighbours of an atom are the same other atom,
        reached through two different images.
        """
        chain = _chain("HH", [[0.0, 0.5, 0.5], [0.5, 0.5, 0.5]], a=1.48, repeats=repeats)
        result = check_covalent_degree(chain)
        assert not result.passed
        assert len(result.details["violations"]) == 2 * repeats
        assert {v["degree"] for v in result.details["violations"]} == {2}

    @pytest.mark.parametrize("repeats", [1, 2, 3])
    def test_contact_to_the_atoms_own_image_counts_toward_both_images(self, repeats):
        """A carbon bonded to its own image and to one hydrogen has degree three."""
        chain = _chain("CH", [[0.0, 0.5, 0.5], [0.0, 0.609, 0.5]], a=1.54, repeats=repeats)
        assert _degrees(chain, "C") == [3] * repeats

    def test_coordination_contacts_do_not_count_as_covalent(self):
        atoms = Atoms(
            "OHHZnZn",
            positions=[
                [5.0, 5.0, 5.0],
                [5.96, 5.0, 5.0],
                [4.76, 5.93, 5.0],
                [5.0, 5.0, 7.1],
                [5.0, 5.0, 2.9],
            ],
            cell=[10.0, 10.0, 10.0],
            pbc=True,
        )
        crystal = MolecularCrystal.from_ase(atoms)
        roles = {record.role for record in crystal.get_bond_records()}
        assert roles == {"covalent", "coordination"}
        assert _degrees(crystal, "O") == [2]

    def test_exemption_follows_the_contact_not_the_atom_pair(self):
        """A bonded H2 squeezed into a short cell overlaps its own neighbour image."""
        atoms = Atoms(
            "HH",
            positions=[[0.0, 5.0, 5.0], [0.74, 5.0, 5.0]],
            cell=[10.0, 10.0, 10.0],
            pbc=True,
        )
        crystal = MolecularCrystal.from_ase(atoms)
        assert check_intramolecular_overlap(crystal).passed

        squeezed = crystal.transform_cell(
            np.diag([1.25, 10.0, 10.0]), position_mode="rigid_fractional_com"
        )
        contacts = check_intramolecular_overlap(squeezed).details["contacts"]

        assert [(c["pair"], c["image_shift"]) for c in contacts] == [((0, 1), (-1, 0, 0))]
        assert contacts[0]["distance_A"] == pytest.approx(0.51)

    def test_one_atom_repeat_counts_a_bond_to_its_own_image(self):
        """A single atom in the cell can still have a periodic covalent degree."""
        carbon = _chain("C", [[0.0, 0.5, 0.5]], a=1.54)
        assert _degrees(carbon, "C") == [2]
        assert check_covalent_degree(carbon).passed

        isolated = _chain("H", [[0.0, 0.5, 0.5]], a=10.0)
        assert check_covalent_degree(isolated).passed
        assert check_covalent_degree(isolated).details["violations"] == []

        polymer = _chain("H", [[0.0, 0.5, 0.5]], a=0.74)
        hydrogen = check_covalent_degree(polymer)
        assert not hydrogen.passed
        assert hydrogen.details["violations"][0]["degree"] == 2
        assert hydrogen.details["violations"][0]["expected"] == {"mode": "exact", "value": 1}

    def test_a_larger_vdw_scale_searches_beyond_the_default_cutoff(self):
        """Pairs inside the requested window must enter the neighbour list."""
        # C–C at 1.25 Å is bonded; the 2.50 Å contact is not. It sits outside
        # the default overlap cutoff and the default neighbour radius, and
        # inside a scale of 1.
        atoms = Atoms(
            "CCC",
            positions=[[8.0, 10.0, 10.0], [9.25, 10.0, 10.0], [10.50, 10.0, 10.0]],
            cell=[20.0, 20.0, 20.0],
            pbc=True,
        )
        crystal = MolecularCrystal.from_ase(atoms)
        assert check_intramolecular_overlap(crystal).passed
        widened = check_intramolecular_overlap(crystal, vdw_scale=1.0)
        assert not widened.passed
        assert widened.details["vdw_scale_used"] == 1.0
        assert any(
            set(contact["pair"]) == {0, 2} and contact["distance_A"] == pytest.approx(2.5)
            for contact in widened.details["contacts"]
        )

        alone = _chain("C", [[0.0, 0.5, 0.5]], a=2.50)
        assert check_intramolecular_overlap(alone).passed
        self_image = check_intramolecular_overlap(alone, vdw_scale=1.0)
        assert not self_image.passed
        assert self_image.details["contacts"][0]["pair"] == (0, 0)
        assert self_image.details["contacts"][0]["distance_A"] == pytest.approx(2.5)

    @pytest.mark.parametrize("repeats", [1, 2, 3])
    def test_bonded_chain_has_no_overlap_in_any_cell(self, repeats):
        chain = _chain("CC", [[0.0, 0.5, 0.5], [0.5, 0.58, 0.5]], a=2.55, repeats=repeats)
        assert check_intramolecular_overlap(chain).passed
        assert check_covalent_degree(chain).passed

    def test_vdw_scale_must_be_finite_and_nonnegative(self):
        crystal = _chain("C", [[0.0, 0.5, 0.5]], a=2.50)
        for bad in (float("nan"), float("inf"), float("-inf"), -0.1, True):
            with pytest.raises(ValueError, match="vdw_scale"):
                check_intramolecular_overlap(crystal, vdw_scale=bad)
        assert check_intramolecular_overlap(crystal, vdw_scale=0.0).passed
        widened = check_intramolecular_overlap(crystal, vdw_scale=1.0)
        assert not widened.passed

    def test_skew_cell_and_open_axis_keep_the_image_resolved_degree(self):
        """A short image counts on a skew cell, and an open axis does not."""
        skew = np.array([[1.54, 0.2, 0.1], [0.3, 10.0, 0.0], [0.1, 0.4, 12.0]])
        atoms = Atoms("C", positions=[[0.0, 5.0, 6.0]], cell=skew, pbc=True)
        assert _degrees(MolecularCrystal.from_ase(atoms), "C") == [2]

        open_along_the_bond = Atoms(
            "C", positions=[[0.0, 5.0, 6.0]], cell=skew, pbc=(False, True, True)
        )
        isolated = check_covalent_degree(MolecularCrystal.from_ase(open_along_the_bond))
        assert isolated.passed
        assert isolated.details["violations"] == []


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
        assert len(report) == 9  # All single-crystal checks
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
        assert len(report) == 9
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
        result = check_intramolecular_overlap(cif_crystal)
        assert isinstance(result, CheckResult)
        result = check_covalent_degree(cif_crystal)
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


# Unit vectors towards the corners of a tetrahedron and the faces of a cube.
_TETRAHEDRON = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
_OCTAHEDRON = np.vstack([np.eye(3), -np.eye(3)])


def _cluster(symbols, positions, box=16.0):
    positions = np.asarray(positions, dtype=float)
    positions = positions - positions.mean(axis=0) + box / 2
    atoms = Atoms(symbols, positions=positions, cell=[box] * 3, pbc=True)
    return MolecularCrystal.from_ase_atoms(atoms)


def _oxoanion(element, bond, directions):
    return _cluster(
        [element] + ["O"] * len(directions),
        np.vstack([np.zeros(3), bond * directions]),
    )


def _diantimony_undecafluoride():
    antimony = np.array([[0.0, 0.0, 0.0], [4.04, 0.0, 0.0]])
    fluorine = [np.array([2.02, 0.0, 0.0])]
    for centre, outward in zip(antimony, (-1.0, 1.0)):
        for direction in ([0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [outward, 0, 0]):
            fluorine.append(centre + 1.86 * np.asarray(direction))
    return _cluster(["Sb"] * 2 + ["F"] * 11, np.vstack([antimony, fluorine]))


def _closo_dodecaborate():
    """Icosahedral B12H12: every boron has five boron and one hydrogen neighbour."""
    golden = (1 + 5**0.5) / 2
    corners = []
    for first in (-1, 1):
        for second in (-golden, golden):
            corners += [(0, first, second), (first, second, 0), (second, 0, first)]
    directions = np.array(corners) / np.linalg.norm(corners[0])
    return _cluster(
        ["B"] * 12 + ["H"] * 12, np.vstack([1.70 * directions, 2.89 * directions])
    )


@pytest.mark.parametrize(
    "build, symbol, degree",
    [
        (lambda: _oxoanion("Cl", 1.44, _TETRAHEDRON), "Cl", 4),
        (lambda: _oxoanion("Br", 1.61, _TETRAHEDRON), "Br", 4),
        (lambda: _oxoanion("I", 1.89, _OCTAHEDRON), "I", 6),
        (_diantimony_undecafluoride, "F", 2),
        (_closo_dodecaborate, "B", 6),
    ],
    ids=["perchlorate", "perbromate", "orthoperiodate", "Sb2F11", "B12H12"],
)
def test_common_hypervalent_and_bridging_species_pass_covalent_degree(
    build, symbol, degree
):
    crystal = build()
    result = check_covalent_degree(crystal)
    assert result.passed, result.details["violations"]
    # The species really has that degree: a tighter override reports it.
    strict = CovalentDegreePolicy(
        exact_degree={}, max_degree={symbol: degree - 1}, terminal_elements=frozenset()
    )
    violations = check_covalent_degree(crystal, policy=strict).details["violations"]
    assert {item["degree"] for item in violations} == {degree}
    report = sanity_check(crystal, checks=["covalent_degree"])
    assert report.passed


def test_an_overcoordinated_halogen_still_fails():
    positions = np.vstack([np.zeros(3), 1.75 * _OCTAHEDRON])
    result = check_covalent_degree(_cluster(["Cl"] + ["O"] * 6, positions))
    assert not result.passed
    assert [item["symbol"] for item in result.details["violations"]] == ["Cl"]
