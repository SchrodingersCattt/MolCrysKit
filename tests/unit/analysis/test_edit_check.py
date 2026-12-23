"""check_edit: sound edits pass and each kind of damage is named."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from molcrys_kit.analysis.edit_check import check_edit
from molcrys_kit.cli import main
from molcrys_kit.io import read_mol_crystal, write_cif
from molcrys_kit.structures import CrystalMolecule, MolecularCrystal

CIF = Path(__file__).resolve().parents[2] / "data" / "cif"
BULK = CIF / "Acetaminophen_HXACAN.cif"


def read(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return read_mol_crystal(str(path), attach_chemistry=False)


def failed(report):
    return {check["name"] for check in report.checks if check["status"] == "failed"}


def run(*args):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CliRunner().invoke(main, ["--quiet", *map(str, args)])


@pytest.fixture(scope="module")
def bulk():
    return read(BULK)


def with_molecules(crystal, molecules):
    return MolecularCrystal(crystal.lattice, molecules, crystal.pbc)


def test_slab_command_checks_plane_thickness_and_vacuum(tmp_path):
    out = tmp_path / "slab.cif"
    made = run("operate", "slab", BULK, "-o", out, "--miller", 1, 1, 0, "--min-thickness", 12, "--vacuum", 15, "--check")
    assert made.exit_code == 0, made.output
    source, slab = read(BULK), read(out)
    # Independent of the generator: the wrong plane and larger minima must fail.
    assert failed(check_edit(source, slab, "slab", miller=(0, 0, 1))) == {"plane"}
    assert failed(check_edit(source, slab, "slab", vacuum=20.0)) == {"vacuum"}
    assert failed(check_edit(source, slab, "slab", min_thickness=100.0)) == {"thickness"}


def test_plane_accepts_another_basis_and_an_in_plane_supercell(tmp_path, bulk):
    out = tmp_path / "slab.cif"
    assert run("operate", "slab", BULK, "-o", out, "--miller", 1, 0, 0, "--layers", 2).exit_code == 0
    slab = read(out)
    lattice = np.array(slab.lattice)
    for matrix in ([[1, 1], [0, 1]], [[2, 0], [0, 1]], [[0, 1], [-1, 0]]):
        other = lattice.copy()
        other[:2] = np.array(matrix) @ lattice[:2]
        changed = MolecularCrystal(other, slab.molecules, slab.pbc)
        assert "plane" not in failed(check_edit(bulk, changed, "slab", miller=(1, 0, 0)))
    stretched = lattice.copy()
    stretched[0] *= 1.05
    changed = MolecularCrystal(stretched, slab.molecules, slab.pbc)
    assert "plane" in failed(check_edit(bulk, changed, "slab", miller=(1, 0, 0)))


def test_cut_molecule_is_reported_in_a_slab(tmp_path, bulk):
    molecule = bulk.molecules[0].copy()
    del molecule[[0]]
    symbols, positions = molecule.get_chemical_symbols(), molecule.get_positions()
    cut = with_molecules(bulk, [*bulk.molecules[1:], CrystalMolecule(symbols=symbols, positions=positions)])
    assert "whole_components_kept" in failed(check_edit(bulk, cut, "slab"))


def test_removing_whole_molecules_passes_and_partial_removal_or_shift_fails(tmp_path, bulk):
    kept = tmp_path / "kept.cif"
    write_cif(with_molecules(bulk, bulk.molecules[1:]), str(kept))
    report = check_edit(bulk, read(kept), "desolvate")
    assert report.passed, report.summary()
    assert sum(report.measured["removed"].values()) == 1
    assert "something_removed" in failed(check_edit(bulk, bulk, "desolvate"))

    moved = bulk.molecules[1].copy()
    moved.translate([0.05, 0.0, 0.0])
    shifted = with_molecules(bulk, [moved, *bulk.molecules[2:]])
    assert "atoms_from_input" in failed(check_edit(bulk, shifted, "desolvate"))


def test_doubled_atoms_are_reported(bulk):
    doubled = with_molecules(bulk, [*bulk.molecules, bulk.molecules[0].copy()])
    checks = {c["name"]: c for c in check_edit(bulk, doubled, "desolvate").checks}
    assert checks["atoms_from_input"]["status"] == "failed"
    assert f"{len(bulk.molecules[0])} written twice" in checks["atoms_from_input"]["message"]


def test_hydrogen_edit_keeps_the_input_and_counts_additions(tmp_path, bulk):
    bare = []
    for molecule in bulk.molecules:
        heavy = np.array(molecule.get_chemical_symbols()) != "H"
        bare.append(CrystalMolecule(symbols=np.array(molecule.get_chemical_symbols())[heavy].tolist(),
                                    positions=molecule.get_positions()[heavy]))
    source = tmp_path / "bare.cif"
    write_cif(with_molecules(bulk, bare), str(source))
    out = tmp_path / "h.cif"
    result = run("operate", "add-h", source, "-o", out, "--no-formula-moiety")
    assert result.exit_code == 0, result.output
    report = check_edit(read(source), read(out), "add-h")
    assert not failed(report) & {"input_atoms_kept", "no_heavy_atom_added", "components_not_joined"}
    assert report.measured["hydrogens_added"] > 0
    # A result that lost the input's own atoms is not an addition.
    assert "input_atoms_kept" in failed(check_edit(bulk, read(source), "add-h"))


def test_disorder_edit_requires_full_occupancy(tmp_path):
    source = CIF / "cod_1538173_ice_ih.cif"
    out = tmp_path / "ordered.cif"
    result = run("operate", "disorder", source, "-o", out, "--check")
    assert result.exit_code == 0, result.output
    unresolved = check_edit(read(source), read(source), "disorder")
    assert "full_occupancy" in failed(unresolved)


def test_analyze_edit_exits_one_and_prints_json(tmp_path):
    import json

    result = run("analyze", "edit", BULK, BULK, "--edit", "desolvate", "--json")
    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload[0]["schema"] == "mck.edit_check/v1"
    assert payload[0]["passed"] is False
    assert run("analyze", "edit", BULK, BULK, "--edit", "add-h", "--vacuum", 3).exit_code == 2


def test_unknown_edit_is_rejected(bulk):
    with pytest.raises(ValueError, match="Unknown edit"):
        check_edit(bulk, bulk, "polish")


def test_quick_reference_is_one_page():
    result = run("skills", "show", "operate-molecular-crystal", "--file", "references/quick-reference.md")
    assert result.exit_code == 0
    assert "--check" in result.output
    assert len(result.output.split()) < 600
