"""Every row of the CIF keeps the floor or ceiling of its occupancy x images."""

import collections
import glob
import os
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
