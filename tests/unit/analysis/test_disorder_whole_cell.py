"""Every row of the CIF keeps the floor or ceiling of its occupancy x images."""

import collections
import glob
import os
import re
import warnings
from types import SimpleNamespace

import pytest

from molcrys_kit.analysis.disorder import (
    UnresolvedDisorderWarning,
    generate_ordered_replicas_from_disordered_sites as generate,
)
from molcrys_kit.analysis.disorder import whole_cell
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
    "synthetic_flipped_bridge.cif": "one orientation is taken for all images of its rows",
    "phenethylammonium_sp_p21m.cif": "the cleanup passes undo the solution",
}


@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("method", ["optimal", "random", "enumerate"])
def test_two_mixed_sites_of_a_solid_solution(method, coupled):
    """Na 0.21 and 0.36 on 4 images each, the rest NH4.

    A solid solution (substitution rules): no cell has a count to keep, so
    ``random`` draws each image on its own, ``optimal`` takes the integer
    nearest each occupancy, ``enumerate`` keeps that composition, and every
    position holds one occupant.
    """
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
        assert counts[0] + counts[2] == 4 and counts[1] + counts[3] == 4, counts
        if method != "random":
            assert counts[0] + counts[1] == 2, counts
        if method != "random" and number == 0:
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


# A file whose step-by-step structure has a fault, so the program is used.  The
# Na/NH4 solid solution no longer is one: the substitution rules build it.
_NEEDS_PROGRAM = os.path.join(CIF_DIR, "ZIF-4.cif")


def _replica_and_warnings(path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        crystal = generate(path)[0]
    said = [str(w.message) for w in caught if issubclass(w.category, UnresolvedDisorderWarning)]
    return crystal.disorder_provenance.notes, said


def test_no_limit_is_a_time(monkeypatch):
    """A result must not depend on how fast the machine is."""
    import scipy.optimize

    solve, seen = scipy.optimize.milp, []

    def spy(*args, **kwargs):
        seen.append(dict(kwargs["options"]))  # SciPy empties the one it gets
        return solve(*args, **kwargs)

    monkeypatch.setattr(scipy.optimize, "milp", spy)
    _replica_and_warnings(_NEEDS_PROGRAM)
    assert seen
    assert all("time_limit" not in o and o["node_limit"] > 0 for o in seen)


def test_an_old_solver_is_warned_about_and_recorded(monkeypatch):
    """Only where the program would have been used."""
    monkeypatch.setattr("scipy.__version__", "1.9.3")
    assert whole_cell._solver_backend() is None
    notes, said = _replica_and_warnings(_NEEDS_PROGRAM)
    assert any("SciPy 1.10" in note for note in notes)
    assert any("SciPy 1.10" in text for text in said)
    notes, said = _replica_and_warnings(os.path.join(CIF_DIR, "DAP-4.cif"))
    assert not any("SciPy" in text for text in [*notes, *said])


def test_a_reached_limit_is_recorded(monkeypatch):
    monkeypatch.setattr(whole_cell, "_MAX_CONSTRAINTS", 1)
    notes, _said = _replica_and_warnings(_NEEDS_PROGRAM)
    assert any("whole-cell program not used" in note for note in notes)


def test_graph_shortfall_equals_an_exhaustive_search():
    """Whatever the conflicts, against every selection they allow."""
    import itertools
    import random

    import networkx as nx

    pytest.importorskip("scipy")
    rng = random.Random(5)
    seen = set()
    for _ in range(30):
        rows, images = 4, 3
        sites = rows * images
        graph = nx.Graph()
        graph.add_nodes_from(range(sites))
        # Whole alternatives excluding each other, and a few loose conflicts.
        for _ in range(rng.randint(1, 3)):
            nodes = rng.sample(range(sites), 6)
            graph.add_edges_from(itertools.product(nodes[:3], nodes[3:]))
        for _ in range(rng.randint(0, 6)):
            graph.add_edge(*rng.sample(range(sites), 2))
        occupancy = [rng.choice([0.34, 0.5, 0.67]) for _ in range(rows)]
        info = SimpleNamespace(
            occupancies=[occupancy[a // images] for a in range(sites)],
            labels=[f"C{a // images}_{a}" for a in range(sites)],
            asym_id=[a // images for a in range(sites)],
        )
        floors = [int(images * x + 1e-6) for x in occupancy]
        fewest = min(
            sum(
                max(0, floor - sum(a in kept for a in range(r * images, (r + 1) * images)))
                for r, floor in enumerate(floors)
            )
            for bits in range(1 << sites)
            for kept in [{a for a in range(sites) if bits >> a & 1}]
            if not any(u in kept and v in kept for u, v in graph.edges())
        )
        found = whole_cell.graph_shortfall(SimpleNamespace(info=info, graph=graph))
        assert sum(floor - kept for _label, kept, floor in found) == fewest
        seen.add(fewest)
    assert len(seen) > 1
