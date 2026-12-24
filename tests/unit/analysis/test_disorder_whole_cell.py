"""Every row of the CIF keeps the floor or ceiling of its occupancy x images."""

import collections
import glob
import os
import re
import warnings

import pytest

from molcrys_kit.analysis.disorder import (
    generate_ordered_replicas_from_disordered_sites as generate,
)
from molcrys_kit.analysis.disorder.whole_cell import rows_off
from molcrys_kit.io.cif import scan_cif_disorder

# The integer program that keeps the rows needs SciPy.
pytest.importorskip("scipy")

CIF_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "cif")

# Files whose ``optimal`` replica still has a row off by a whole image: the
# program's solution is refused because it does worse in another check, or
# there is none.
KNOWN_ROWS_OFF = {
    "2011656.cif": "one orientation is taken for all images of its rows",
    "MAF-4.cif": "guest water rows stay short; not handled",
    "NOKGIH01.cif": "rows whole only with ligands that leave centres wrong",
    "PAP-4.cif": "no solution of the program; only H rows",
    "PAP-H4.cif": "one orientation is taken for all images of its rows",
    "TILPEN.cif": "rows whole only with a resolver fault",
    "ZIF-4.cif": "one orientation is taken for all images of its rows",
    "anhydrousCaffeine_CGD_2007_7_1406.cif": "one orientation is taken for all images of its rows",
    "cod_2006788_disorder.cif": "one orientation is taken for all images of its rows",
    "cod_2205045_disorder.cif": "rows whole only with a distorted group",
    "cod_2205272_disorder.cif": "one orientation is taken for all images of its rows",
    "cod_2226089_disorder.cif": "rows whole only with a distorted group",
    "cod_4327772_disorder.cif": "one F row holds 3 of 1.98; no shared position",
    "cod_4328024_disorder.cif": "the cleanup passes undo part of the solution",
    "cod_8100368_disorder.cif": "rows whole only with a distorted group",
    "decision_model_four_copies.cif": "one orientation is taken for all images of its rows",
    "decision_model_two_orbits.cif": "one orientation is taken for all images of its rows",
    "orientation_pyridine_labelled.cif": "one orientation is taken for all images of its rows",
    "overlap_ag_n.cif": "H rows of overlapping rotors",
    "phenethylammonium_sp_p21m.cif": "the cleanup passes undo the solution",
}


@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("method", ["optimal", "random", "enumerate"])
def test_two_mixed_sites_hold_one_sodium_each(method, coupled):
    """Na 0.21 and 0.36 on 4 images each: 0.84 and 1.44, two Na per cell."""
    path = os.path.join(CIF_DIR, "multisite_na_nh4.cif")
    info = scan_cif_disorder(path)
    options = {} if method == "optimal" else {"generate_count": 4, "random_seed": 1}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        replicas = generate(
            path,
            method=method,
            coupled=coupled,
            return_kept_indices=True,
            **options,
        )
    for number, (_crystal, kept) in enumerate(replicas):
        held = collections.Counter(info.labels[i].split("_")[0] for i in kept)
        counts = [held[label] for label in ("Na1", "Na2", "N3", "N4")]
        assert rows_off(info, kept) == 0, counts
        assert held["Na1"] + held["Na2"] == 2, counts
        # ``optimal``, and the first of ``enumerate``, is the closest rounding;
        # other replicas may draw Na2 twice, as its fraction asks.
        if method == "optimal" or (method == "enumerate" and number == 0):
            assert counts == [1, 1, 3, 3]


@pytest.mark.parametrize(
    "path",
    sorted(glob.glob(os.path.join(CIF_DIR, "*.cif"))),
    ids=os.path.basename,
)
def test_rows_keep_their_occupancy(path):
    name = os.path.basename(path)
    if name in KNOWN_ROWS_OFF:
        pytest.xfail(KNOWN_ROWS_OFF[name])
    try:
        info = scan_cif_disorder(path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _crystal, kept = generate(path, return_kept_indices=True)[0]
    except ValueError as error:
        pytest.skip(f"not ordered: {error}")
    assert rows_off(info, kept) == 0


_HALF_MOLECULE = """data_half
_chemical_formula_moiety '0.25(C10), Na'
_cell_formula_units_Z 2
_cell_length_a 10
_cell_length_b 10
_cell_length_c 10
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P -1'
loop_
_symmetry_equiv_pos_as_xyz
'x, y, z'
'-x, -y, -z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_disorder_group
Na1 Na 0.10 0.10 0.10 1 .
C1 C 0.757 0.500 0.500 0.25 -1
C2 C 0.714 0.633 0.500 0.25 -1
C3 C 0.600 0.716 0.500 0.25 -1
C4 C 0.460 0.716 0.500 0.25 -1
C5 C 0.346 0.633 0.500 0.25 -1
C6 C 0.303 0.500 0.500 0.25 -1
C7 C 0.346 0.367 0.500 0.25 -1
C8 C 0.460 0.284 0.500 0.25 -1
C9 C 0.600 0.284 0.500 0.25 -1
C10 C 0.714 0.367 0.500 0.25 -1
loop_
_geom_bond_atom_site_label_1
_geom_bond_atom_site_label_2
_geom_bond_distance
C1 C2 1.40
C2 C3 1.40
C3 C4 1.40
C4 C5 1.40
C5 C6 1.40
C6 C7 1.40
C7 C8 1.40
C8 C9 1.40
C9 C10 1.40
C10 C1 1.40
"""


@pytest.mark.parametrize("method", ["optimal", "random", "enumerate"])
def test_a_molecule_is_kept_whole_or_left_out(method, tmp_path):
    """Ten C at 0.25 on two images: the formula counts half a molecule."""
    path = tmp_path / "half.cif"
    path.write_text(_HALF_MOLECULE)
    options = {} if method == "optimal" else {"generate_count": 4, "random_seed": 1}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        replicas = generate(str(path), method=method, **options)
    for crystal in replicas:
        carbons = [
            m.get_chemical_formula()
            for m in crystal.molecules
            if "C" in m.get_chemical_symbols()
        ]
        assert carbons in ([], ["C10"])


def test_lower_case_element_symbols_are_read(tmp_path):
    source = os.path.join(CIF_DIR, "multisite_na_nh4.cif")
    with open(source) as handle:
        text = handle.read()
    for symbol in ("Cl", "Na"):
        text = re.sub(rf"^({symbol}\\d\\S*) {symbol} ", lambda m: m.group(0).lower(), text, flags=re.M)
    path = tmp_path / "lower.cif"
    path.write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (upper,), (lower,) = generate(source), generate(str(path))
    assert sorted(m.get_chemical_formula() for m in lower.molecules) == sorted(
        m.get_chemical_formula() for m in upper.molecules
    )
