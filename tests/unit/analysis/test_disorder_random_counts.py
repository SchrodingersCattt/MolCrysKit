"""Every ``random`` draw is held to the counts the occupancies state."""

from __future__ import annotations

import warnings
from collections import Counter

import numpy as np
import pytest

from molcrys_kit.analysis.disorder import generate_ordered_replicas_from_disordered_sites
from molcrys_kit.io.cif import read_mol_crystal, scan_cif_disorder

# Two independent sites, each half N and half F: one N and one F per cell.
_TWO_SITES = """data_two
_cell_length_a 10
_cell_length_b 10
_cell_length_c 10
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_disorder_assembly
_atom_site_disorder_group
N1 N 0.1 0.1 0.1 0.5 A 1
F1 F 0.1 0.1 0.1 0.5 A 2
N2 N 0.6 0.6 0.6 0.5 B 1
F2 F 0.6 0.6 0.6 0.5 B 2
"""


def _draw(path, count, seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        replicas = generate_ordered_replicas_from_disordered_sites(
            str(path),
            method="random",
            generate_count=count,
            random_seed=seed,
            symmetry_audit=False,
            independent_assemblies=True,
        )
    return [tuple(sorted(r.disorder_provenance.kept_indices)) for r in replicas]


def test_two_independent_solid_solution_sites_are_drawn_independently(tmp_path):
    """Two half N, half F positions that nothing ties: four states, not two.

    Substitution rules: a count is conserved only where the occupancies of one
    bonded entity add to whole numbers; a whole number over the cell is chance.
    """
    path = tmp_path / "two.cif"
    path.write_text(_TWO_SITES)
    single = Counter(_draw(path, 1, seed)[0] for seed in range(400))
    assert set(single) == {(0, 2), (0, 3), (1, 2), (1, 3)}
    # Binomial standard deviation 0.022 about 0.25.
    assert all(abs(n / 400 - 0.25) < 0.08 for n in single.values())
    four = _draw(path, 4, 3)
    assert sorted(four) == [(0, 2), (0, 3), (1, 2), (1, 3)]
    assert _draw(path, 1, 3) == four[:1]


# Half an N (PART 1) and half a CH (PART 2) at both ends of a molecule about an
# inversion centre: one C9H5N per molecule, so two molecules have four states.
_ENDS = """data_ends
_cell_length_a 10.5850
_cell_length_b 8.5580
_cell_length_c 3.9106
_cell_angle_alpha 90
_cell_angle_beta 90.46
_cell_angle_gamma 90
_cell_formula_units_Z 2
loop_
_symmetry_equiv_pos_as_xyz
'x,y,z'
'-x,y,-z'
'1/2+x,1/2+y,z'
'1/2-x,1/2+y,-z'
'-x,-y,-z'
'x,-y,z'
'1/2-x,1/2-y,-z'
'1/2+x,1/2-y,z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_disorder_group
C1 C 0.7466 0 1.2753 1 .
C2 C 0.5597 -0.1396 1.0683 1 .
C3 C 0.6221 0 1.1382 1 .
H1 H 0.6090 -0.2330 1.1270 1 .
N1 N 0.8460 0 1.3826 0.5 {a}
C4 C 0.8460 0 1.3826 0.5 {b}
H2 H 0.9390 0 1.4320 0.5 {b}
"""


@pytest.mark.parametrize("parts", ((1, 2), (-1, -2)))
@pytest.mark.parametrize("method", ("random", "enumerate"))
def test_each_end_of_each_molecule_chooses(tmp_path, parts, method):
    path = tmp_path / "ends.cif"
    path.write_text(_ENDS.format(a=parts[0], b=parts[1]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        replicas = generate_ordered_replicas_from_disordered_sites(
            str(path), method=method, generate_count=8, random_seed=1
        )
    geometries = set()
    for crystal in replicas:
        assert [m.get_chemical_formula() for m in crystal.molecules] == ["C9H5N"] * 2
        atoms = crystal.to_ase()
        positions = atoms.get_scaled_positions().round(2) % 1.0
        geometries.add(
            frozenset(zip(atoms.get_chemical_symbols(), map(tuple, positions)))
        )
    assert len(geometries) == len(replicas) == 4


@pytest.mark.parametrize("method", ("random", "enumerate"))
def test_dummy_site_is_not_an_atom(tmp_path, method):
    path = tmp_path / "dummy.cif"
    path.write_text(
        "data_d\n_cell_length_a 10\n_cell_length_b 10\n_cell_length_c 10\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
        "loop_\n_atom_site_label\n_atom_site_fract_x\n_atom_site_fract_y\n"
        "_atom_site_fract_z\n_atom_site_calc_flag\n_atom_site_type_symbol\n"
        "C1 0.1 0.1 0.1 d C\nCNT 0.5 0.5 0.5 dum .\n"
    )
    assert list(scan_cif_disorder(str(path)).symbols) == ["C"]
    assert read_mol_crystal(str(path)).get_total_nodes() == 1


def _split_perchlorate():
    """A ClO4 of half occupancy at two positions 2.4 A apart, no moiety.

    One O of each position is 1.89 A from the other Cl.
    """
    centre = np.array([6.2, 5.0, 5.0])
    first = np.array([-0.631, 0.776, 0.0])
    across = np.array([0.776, 0.631, 0.0])
    side = np.array([0.0, 0.0, 1.0])
    rows = ["Cl1 Cl 0.62 0.5 0.5 0.5"]
    for n in range(4):
        angle = 2 * np.pi * n / 3
        arm = first
        if n:
            arm = -first / 3 + np.sqrt(8) / 3 * (
                np.cos(angle) * across + np.sin(angle) * side
            )
        x, y, z = (centre + 1.39 * arm) / 10
        rows.append(f"O{n + 1} O {x:.4f} {y:.4f} {z:.4f} 0.5")
    return """data_split
_cell_length_a 10
_cell_length_b 10
_cell_length_c 10
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_symmetry_equiv_pos_as_xyz
'x,y,z'
'-x,-y,-z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
""" + "\n".join(rows)


@pytest.mark.parametrize("method", ["random", "enumerate"])
def test_each_ligand_follows_its_centre(tmp_path, method):
    path = tmp_path / "split.cif"
    path.write_text(_split_perchlorate())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        replicas = generate_ordered_replicas_from_disordered_sites(
            str(path),
            method=method,
            generate_count=4,
            random_seed=1,
            symmetry_audit=False,
        )
    assert len(replicas) == 2
    for replica in replicas:
        assert [m.get_chemical_formula() for m in replica.molecules] == ["ClO4"]


def test_minor_part_with_a_site_split_by_a_mirror_is_reached():
    """COD 2226089: PART 2 lists F2' on both sides of the mirror."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        replicas = generate_ordered_replicas_from_disordered_sites(
            "tests/data/cif/cod_2226089_disorder.cif",
            method="random",
            generate_count=8,
            random_seed=1,
            symmetry_audit=False,
        )
    groups = scan_cif_disorder(
        "tests/data/cif/cod_2226089_disorder.cif"
    ).disorder_groups
    minor = 0
    for replica in replicas:
        kept = replica.disorder_provenance.kept_indices
        minor += sum(groups[i] == 2 for i in kept)
        assert Counter(m.get_chemical_formula() for m in replica.molecules)["BF4"] == 4
    assert minor
