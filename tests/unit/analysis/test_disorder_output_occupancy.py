"""Occupancies written on an ordered replica.

Every structure here is made up; the occupancies in it say what is expected:
sites of one place that add up to one leave a full site, and a site with
nothing in the file to complete it stays partial and is explained.
"""

from __future__ import annotations

import json
import warnings

import pytest
from click.testing import CliRunner

from molcrys_kit.analysis.disorder import (
    generate_ordered_replicas_from_disordered_sites as generate,
)
from molcrys_kit.cli import main

HEAD = """data_x
_cell_length_a 12
_cell_length_b 12
_cell_length_c 12
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_space_group_symop_operation_xyz
{symmetry}
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_disorder_assembly
_atom_site_disorder_group
"""


def cif(tmp_path, rows, symmetry=("x,y,z",)):
    path = tmp_path / "x.cif"
    head = HEAD.format(symmetry="\n".join(f"'{s}'" for s in symmetry))
    lines = []
    for label, symbol, x, y, z, occupancy, part in rows:
        place = " ".join(f"{v / 12:.6f}" for v in (x, y, z))
        lines.append(f"{label} {symbol} {place} {occupancy} . {part or '.'}")
    path.write_text(head + "\n".join(lines) + "\n")
    return path


def resolve(path, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return generate(str(path), **options)


def written(crystal):
    return {r.label: r.occupancy for r in crystal.get_site_records()}


def methanol(major, minor, parts=(0, 0)):
    """C-O of methanol with the O at two places 1.4 A from C, 1.0 A apart."""
    return [
        ("C1", "C", 5.0, 5.0, 5.0, 1, 0),
        ("O1", "O", 6.31, 5.5, 5.0, major, parts[0]),
        ("O2", "O", 6.31, 4.5, 5.0, minor, parts[1]),
    ]


@pytest.mark.parametrize("method", ["optimal", "random", "enumerate"])
@pytest.mark.parametrize("parts", [(0, 0), (1, 2)])
def test_a_chosen_alternative_is_full(tmp_path, method, parts):
    path = cif(tmp_path, methanol(0.65, 0.35, parts))
    for crystal in resolve(path, method=method, generate_count=2):
        assert set(written(crystal).values()) == {1.0}
        assert len(written(crystal)) == 2
        assert crystal.disorder_provenance.partial_sites == ()


def test_a_place_that_may_be_empty_stays_partial_and_says_so(tmp_path):
    """0.5 + 0.2: three cells in ten have neither."""
    [crystal] = resolve(cif(tmp_path, methanol(0.5, 0.2)))
    assert written(crystal) == {"C1": 1.0, "O1": 0.5}
    [entry] = crystal.disorder_provenance.partial_sites
    assert (entry["label"], entry["element"], entry["occupancy"]) == ("O1", "O", 0.5)
    assert "0.70" in entry["reason"]
    assert json.loads(json.dumps(crystal.disorder_provenance.to_dict()))["partial_sites"]


def test_three_alternatives_add_up(tmp_path):
    rows = [
        ("N1", "N", 6.0, 6.0, 6.0, 0.5, 0),
        ("N2", "N", 6.4, 6.0, 6.0, 0.3, 0),
        ("N3", "N", 6.2, 6.3, 6.0, 0.2, 0),
    ]
    [crystal] = resolve(cif(tmp_path, rows))
    assert written(crystal) == {"N1": 1.0}


def test_neighbours_that_do_not_exclude_each_other_are_not_added(tmp_path):
    """O2 and O3 overlap O1 from two sides and can be there together, so
    0.4 + 0.3 + 0.3 does not fill the place of O1: 0.7 at most does."""
    rows = [
        ("O1", "O", 6.0, 6.0, 6.0, 0.4, 0),
        ("O2", "O", 4.4, 6.0, 6.0, 0.3, 0),
        ("O3", "O", 7.6, 6.0, 6.0, 0.3, 0),
        ("Cl1", "Cl", 1.0, 1.0, 1.0, 1, 0),
    ]
    [crystal] = resolve(cif(tmp_path, rows))
    assert all(x < 1.0 for label, x in written(crystal).items() if label != "Cl1")


def test_the_rest_of_a_chosen_group_is_full_too(tmp_path):
    """Ethyl in two positions: the far C has no neighbour of the other PART
    close enough to exclude it, but it is refined with the near one."""
    rows = [
        ("N1", "N", 5.0, 5.0, 5.0, 1, 0),
        ("C1", "C", 6.2, 5.8, 5.0, 0.6, 1),
        ("C2", "C", 6.2, 7.3, 5.0, 0.6, 1),
        ("C3", "C", 6.2, 4.2, 5.0, 0.4, 2),
        ("C4", "C", 6.2, 2.7, 5.0, 0.4, 2),
    ]
    [crystal] = resolve(cif(tmp_path, rows))
    assert written(crystal) == {"N1": 1.0, "C1": 1.0, "C2": 1.0}


def test_symmetry_images_of_which_half_are_kept_are_full(tmp_path):
    """Two images 0.8 A apart across the inversion centre, 0.5 each."""
    rows = [("O1", "O", 0.4, 0.0, 0.0, 0.5, 0), ("Cl1", "Cl", 6.0, 3.0, 3.0, 1, 0)]
    [crystal] = resolve(cif(tmp_path, rows, ("x,y,z", "-x,-y,-z")))
    oxygens = [r.occupancy for r in crystal.get_site_records() if r.symbol == "O"]
    assert oxygens == [1.0]


def test_a_metal_vacancy_is_not_filled_with_its_ligand(tmp_path):
    """Cr 0.7 carries C 0.7, which O 0.3 replaces.  The place of C is always
    filled; that of Cr is empty in three cells of ten, C or not."""
    rows = [
        ("Cr1", "Cr", 6.0, 6.0, 6.0, 0.7, 0),
        ("C1", "C", 8.0, 6.0, 6.0, 0.7, 0),
        ("O1", "O", 8.4, 6.0, 6.0, 0.3, 0),
        ("Fe1", "Fe", 1.0, 1.0, 1.0, 1, 0),
    ]
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        [crystal] = generate(str(cif(tmp_path, rows)))
    assert written(crystal) == {"Cr1": 0.7, "C1": 1.0, "Fe1": 1.0}
    [entry] = crystal.disorder_provenance.partial_sites
    assert entry["label"] == "Cr1" and "0.7" in entry["reason"]
    # A site kept at 0.7 is no atom too many.
    assert not any("Cr 1 per cell" in str(w.message) for w in said)


def test_what_stays_of_thinned_vacancies_is_full(tmp_path):
    """Three lone Ar of 0.5 each: 1.5 atoms, so one is left out.  Writing the
    other two at 0.5 would leave one atom."""
    rows = [
        (f"Ar{n}", "Ar", 2.0 + 4 * n, 2.0, 2.0, 0.5, 0) for n in range(3)
    ] + [("Cl1", "Cl", 6.0, 8.0, 8.0, 1, 0)]
    [crystal] = resolve(cif(tmp_path, rows))
    argon = [r.occupancy for r in crystal.get_site_records() if r.symbol == "Ar"]
    assert len(argon) < 3
    assert set(argon) == {1.0}


def check(path, out, *options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CliRunner().invoke(
            main,
            ["--quiet", "operate", "disorder", str(path), "-o", str(out), "--check", *options],
        )


def test_check_lists_what_it_checked(tmp_path):
    result = check(cif(tmp_path, methanol(0.65, 0.35)), tmp_path / "out.cif")
    assert result.exit_code == 0, result.output
    assert "checks" in result.output and "FAIL" not in result.output
    for name in (
        "full_occupancy",
        "same_cell",
        "atoms_from_input",
        "ordered_atoms_kept",
        "sanity:hard_clash",
        "sanity:nonbonded_contacts",
        "sanity:covalent_degree",
    ):
        assert f"{name}: " in result.output
    assert "will not change this result" not in result.output


def test_failed_check_names_atom_reason_and_that_a_rerun_is_no_help(tmp_path):
    path = cif(tmp_path, methanol(0.5, 0.2))
    result = check(path, tmp_path / "out.cif")
    assert result.exit_code == 1
    assert "O1 at (0.526, 0.458, 0.417), occupancy 0.5: " in result.output
    assert "add up to only 0.70" in result.output
    assert "running the same command again will not change this result" in result.output

    drawn = check(path, tmp_path / "out.cif", "--method", "random")
    assert "without --seed another structure is drawn" in drawn.output
    fixed = check(path, tmp_path / "out.cif", "--method", "random", "--seed", "3")
    assert "running the same command again will not change this result" in fixed.output
