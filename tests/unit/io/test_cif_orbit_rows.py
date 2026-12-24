"""Rows that symmetry puts on one site, each with a share of its occupancy."""

import pytest

from molcrys_kit.io.cif import scan_cif_disorder

CIF = """data_x
_cell_length_a 10
_cell_length_b 10
_cell_length_c 10
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P -1'
loop_
_symmetry_equiv_pos_as_xyz
x,y,z
-x,-y,-z
_chemical_formula_sum '{formula}'
_cell_formula_units_Z 2
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
O1 O 0.1 0.2 0.3 0.5
O2 O 0.9 0.8 0.7 0.5
"""


@pytest.mark.parametrize("formula, content", [("O", 2.0), ("O0.5", 1.0)])
def test_shares_are_added_only_where_the_formula_asks(formula, content):
    info = scan_cif_disorder(cif_text=CIF.format(formula=formula))
    assert len(info.symbols) == 2
    assert sum(info.occupancies) == pytest.approx(content)


@pytest.mark.parametrize("order, content", [("1", 0.5), ("2", 0.25)])
def test_images_merged_beyond_the_declared_order_keep_their_content(order, content):
    text = CIF.split("O1 O")[0].replace(
        "_atom_site_occupancy", "_atom_site_occupancy\n_atom_site_site_symmetry_order"
    )
    # On the inversion centre as printed: both images merge.
    info = scan_cif_disorder(cif_text=text.format(formula="O") + f"O1 O 0 0 0 0.25 {order}\n")
    assert info.occupancies == pytest.approx([content])
