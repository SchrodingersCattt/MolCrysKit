"""Small P1 inputs for counts the replica must hold, and for warning causes."""

import warnings

from molcrys_kit.analysis.disorder import (
    ReplicaCompositionWarning,
    ReplicaInputWarning,
    generate_ordered_replicas_from_disordered_sites,
)
from molcrys_kit.analysis.formula_moiety import parse_moiety_string

_HEAD = """data_t
_cell_length_a 20
_cell_length_b 20
_cell_length_c 20
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_cell_formula_units_Z {z}
{formula}
_symmetry_space_group_name_H-M 'P 1'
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


def _run(tmp_path, atoms, *, z=1, moiety=None, total=None):
    """``atoms``: (label, element, x, y, z in angstrom, occupancy[, assembly, group])."""
    lines = []
    if moiety:
        lines.append(f"_chemical_formula_moiety '{moiety}'")
    if total:
        lines.append(f"_chemical_formula_sum '{total}'")
    text = _HEAD.format(z=z, formula="\n".join(lines))
    for label, element, x, y, w, occupancy, *part in atoms:
        assembly, group = part or (".", ".")
        text += (
            f"{label} {element} {x/20:.5f} {y/20:.5f} {w/20:.5f} "
            f"{occupancy} {assembly} {group}\n"
        )
    path = tmp_path / "t.cif"
    path.write_text(text)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        crystal = generate_ordered_replicas_from_disordered_sites(str(path))[0]
    symbols = [s for m in crystal.molecules for s in m.get_chemical_symbols()]
    findings = crystal.disorder_provenance.composition_findings
    # Each kind of finding warns with its own class.
    ours = {f["cause"] == "resolver" for f in findings}
    for category, resolver in (
        (ReplicaCompositionWarning, True),
        (ReplicaInputWarning, False),
    ):
        assert (resolver in ours) == any(w.category is category for w in caught)
    return crystal, symbols, findings


def _ammonia(n, x, occupancies):
    """N with three H around it; the H take the given occupancies."""
    offsets = [(0.94, 0.0, -0.38), (-0.47, 0.81, -0.38), (-0.47, -0.81, -0.38)]
    atoms = [(f"N{n}", "N", x, 5.0, 5.0, 1.0)]
    for k, ((dx, dy, dz), occupancy) in enumerate(zip(offsets, occupancies)):
        atoms.append((f"H{n}{k}", "H", x + dx, 5 + dy, 5 + dz, occupancy))
    return atoms


def test_multiplier_without_parentheses():
    fragments = parse_moiety_string("C2 H8 N2, 2B F4")
    assert fragments[1].multiplier == 2
    assert fragments[1].composition == {"B": 1, "F": 4}


def test_half_h_on_each_of_two_molecules_is_one_h_per_cell(tmp_path):
    atoms = _ammonia(1, 4.0, [1, 1, 0.5]) + _ammonia(2, 12.0, [1, 1, 0.5])
    _crystal, symbols, findings = _run(tmp_path, atoms)
    assert symbols.count("H") == 5
    assert not findings


def test_water_without_listed_h_keeps_its_oxygen(tmp_path):
    # The H elsewhere in the cell used to make this O an "incomplete water".
    atoms = _ammonia(1, 4.0, [1, 1, 1]) + [("O1", "O", 12.0, 5.0, 5.0, 0.99)]
    _crystal, symbols, _findings = _run(tmp_path, atoms)
    assert symbols.count("O") == 1


def test_full_ligands_of_a_rejected_half_metal_stay(tmp_path):
    # Pd half occupied on an inversion centre of P21/n, its Cl fully occupied.
    head = _HEAD.format(z=2, formula="").replace(
        "_symmetry_space_group_name_H-M 'P 1'",
        "loop_\n_symmetry_equiv_pos_as_xyz\n'x,y,z'\n'1/2-x,1/2+y,1/2-z'\n"
        "'-x,-y,-z'\n'1/2+x,1/2-y,1/2+z'",
    )
    path = tmp_path / "t.cif"
    path.write_text(head + "Pd1 Pd 0 0 0 0.5 . .\nCl1 Cl 0.115 0 0 1.0 . .\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        crystal = generate_ordered_replicas_from_disordered_sites(str(path))[0]
    symbols = [s for m in crystal.molecules for s in m.get_chemical_symbols()]
    assert symbols.count("Cl") == 4


def test_two_closed_assemblies_do_not_exclude_each_other(tmp_path):
    atoms = [
        ("C1", "C", 5.0, 5.0, 5.0, 1.0),
        ("F1", "F", 6.3, 5.0, 5.0, 0.7, "A", 1),
        ("F2", "F", 5.65, 6.13, 5.0, 0.3, "A", 2),
        ("C2", "C", 9.4, 5.0, 5.0, 1.0),
        ("O1", "O", 8.1, 5.0, 5.0, 0.55, "B", 3),
        ("O2", "O", 8.75, 6.13, 5.0, 0.45, "B", 4),
    ]
    _crystal, symbols, _findings = _run(tmp_path, atoms)
    assert symbols.count("F") == 1 and symbols.count("O") == 1


def test_metal_sites_closer_than_any_bond_are_alternatives(tmp_path):
    atoms = [
        ("Fe1", "Fe", 5.0, 5.0, 5.0, 0.5),
        ("Fe2", "Fe", 5.54, 5.0, 5.0, 0.25),
        ("Cl1", "Cl", 5.0, 7.2, 5.0, 1.0),
    ]
    _crystal, symbols, _findings = _run(tmp_path, atoms)
    assert symbols.count("Fe") == 1


def test_ions_written_as_one_unit_are_not_reported(tmp_path):
    atoms = _ammonia(1, 4.0, [1, 1, 1]) + [
        ("Cl1", "Cl", 12.0, 5.0, 5.0, 0.6),
        ("Cl2", "Cl", 12.0, 5.3, 5.0, 0.4),
    ]
    _crystal, _symbols, findings = _run(tmp_path, atoms, moiety="Cl H3 N")
    assert not findings


def test_h_missing_from_the_cif_is_reported_against_the_formula_sum(tmp_path):
    atoms = _ammonia(1, 4.0, [1, 1]) + [
        ("Cl1", "Cl", 12.0, 5.0, 5.0, 0.6),
        ("Cl2", "Cl", 12.0, 5.3, 5.0, 0.4),
    ]
    _crystal, _symbols, findings = _run(tmp_path, atoms, total="Cl H3 N")
    assert [(f["element"], f["cause"]) for f in findings] == [
        ("H", "input_disagreement")
    ]


def test_phenethylammonium_blames_the_cif():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        crystal = generate_ordered_replicas_from_disordered_sites(
            "tests/data/cif/phenethylammonium_sp_p21m.cif"
        )[0]
    findings = crystal.disorder_provenance.composition_findings
    assert [(f["element"], f["cause"]) for f in findings] == [
        ("C", "incomplete_input")
    ]


def test_one_proton_listed_at_both_ends_of_a_bond_is_kept_once(tmp_path):
    # N...N of 2.64 A, a half H 0.89 A from each end, 0.86 A apart.
    atoms = [
        ("N1", "N", 5.0, 5.0, 5.0, 1.0),
        ("N2", "N", 7.64, 5.0, 5.0, 1.0),
        ("H1", "H", 5.89, 5.0, 5.0, 0.5),
        ("H2", "H", 6.75, 5.0, 5.0, 0.5),
    ]
    _crystal, symbols, _findings = _run(tmp_path, atoms)
    assert symbols.count("H") == 1
