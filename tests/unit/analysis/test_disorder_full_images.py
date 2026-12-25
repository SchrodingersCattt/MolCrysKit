"""Symmetry images of one PART that are both fully occupied."""

import warnings

from molcrys_kit.analysis.disorder.graph import DisorderGraphBuilder
from molcrys_kit.analysis.disorder.process import (
    generate_ordered_replicas_from_disordered_sites as generate,
)
from molcrys_kit.analysis.disorder.diagnostics import ReplicaCompositionWarning

_LOOP = """loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_disorder_group
"""

# The Cp ring of COD 7042892, C1 and H1 on the mirror of Pnma.
_RING = (
    """data_ring
_cell_length_a 11.9844
_cell_length_b 15.3276
_cell_length_c 10.8448
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_symmetry_equiv_pos_as_xyz
x,y,z
x+1/2,-y+1/2,-z+1/2
-x,y+1/2,-z
-x+1/2,-y,z+1/2
-x,-y,-z
-x+1/2,y+1/2,z+1/2
x,-y+1/2,z
x+1/2,y,-z+1/2
"""
    + _LOOP
    + """C1 C 0.2658 0.75 0.0709 1 1
H1 H 0.2065 0.75 0.0060 1 1
C2 C 0.3173 0.67762 0.1281 1 1
H2 H 0.3006 0.61498 0.1100 1 1
C3 C 0.4003 0.7075 0.2069 1 1
H3 H 0.4521 0.6698 0.2555 1 1
"""
)

# A bent three-atom molecule lying over an inversion centre.
_OVERLAP = (
    """data_overlap
_cell_length_a 10
_cell_length_b 10
_cell_length_c 10
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_symmetry_equiv_pos_as_xyz
x,y,z
-x,-y,-z
"""
    + _LOOP
    + """C1 C 0.040 0.000 0.000 1 1
C2 C 0.090 0.130 0.000 1 1
O1 O 0.210 0.100 0.000 1 1
"""
)


def _replica(tmp_path, text):
    path = tmp_path / "in.cif"
    path.write_text(text)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        crystal = generate(filepath=str(path), method="optimal")[0]
    lost = [
        w
        for w in caught
        if issubclass(w.category, ReplicaCompositionWarning)
        and "fully occupied" in str(w.message)
    ]
    return crystal.to_ase().get_chemical_symbols(), lost


def test_ring_across_a_mirror_is_whole(tmp_path):
    symbols, lost = _replica(tmp_path, _RING)
    assert (symbols.count("C"), symbols.count("H")) == (20, 20)
    assert not lost


def test_overlapping_images_give_one_molecule(tmp_path):
    symbols, lost = _replica(tmp_path, _OVERLAP)
    assert sorted(symbols) == ["C", "C", "O"]
    assert not lost


def test_lost_full_sites_are_warned_about(tmp_path, monkeypatch):
    monkeypatch.setattr(
        DisorderGraphBuilder, "_full_images_apart", lambda *_args: False
    )
    symbols, lost = _replica(tmp_path, _RING)
    assert symbols.count("C") < 20
    assert lost
