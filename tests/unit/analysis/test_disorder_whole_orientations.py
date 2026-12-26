"""Molecules on sites of high symmetry come out as one whole orientation.

Every file is made up: a molecule of known formula is put on a point of high
site symmetry, and each atom gets the occupancy
(atoms of its kind in the molecule) / (images the symmetry makes of it).  So
the formula of every molecule, the bond lengths and the number of molecules
per cell are known beforehand.
"""

import collections
import itertools
import warnings

import numpy as np
import pytest

from molcrys_kit.analysis.disorder import (
    generate_ordered_replicas_from_disordered_sites as generate,
)
from molcrys_kit.analysis.disorder.whole_orientations import find_places
from molcrys_kit.io.cif import scan_cif_disorder

AXES = "xyz"


def cubic(even_only=False):
    """Operations of m-3m, or of m-3 with ``even_only``."""
    found = []
    for order in itertools.permutations(range(3)):
        even = order in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
        if even_only and not even:
            continue
        for signs in itertools.product((1, -1), repeat=3):
            matrix = np.zeros((3, 3), int)
            for row, (axis, sign) in enumerate(zip(order, signs)):
                matrix[row, axis] = sign
            found.append(matrix)
    return found


def text(matrix):
    return ",".join(
        "".join(("+" if v > 0 else "-") + AXES[k] for k, v in enumerate(row) if v)
        for row in matrix
    )


def write(path, operations, cell, atoms, moiety=None, z=1):
    """``atoms``: (label, element, position in A, occupancy, PART)."""
    lines = ["data_x"]
    if moiety:
        lines += [f"_chemical_formula_moiety '{moiety}'", f"_cell_formula_units_Z {z}"]
    lines += [f"_cell_length_{a} {cell}" for a in "abc"]
    lines += [f"_cell_angle_{a} 90" for a in ("alpha", "beta", "gamma")]
    lines += ["loop_", "_space_group_symop_operation_xyz"]
    lines += [f"'{text(m)}'" for m in operations]
    lines += [
        "loop_", "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x",
        "_atom_site_fract_y", "_atom_site_fract_z", "_atom_site_occupancy",
        "_atom_site_disorder_group",
    ]
    for label, element, place, occupancy, part in atoms:
        x, y, z_ = np.array(place, float) / cell
        lines.append(f"{label} {element} {x:.5f} {y:.5f} {z_:.5f} {occupancy:.5f} {part}")
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def square_pyramid(tmp_path, centre_full):
    """VOCl4-like on m-3m, its mirror plane on that of the crystal.

    O and M lie in the plane; two Cl above it are listed and stand for four.
    """
    turn = np.radians(25)
    axis = np.array([np.cos(turn), np.sin(turn), 0])
    side = np.array([-np.sin(turn), np.cos(turn), 0])
    up = np.array([0, 0, 1.0])
    middle = np.zeros(3) if centre_full else 0.13 * axis
    share = 1 / 24  # one of the 24 images of a point on a mirror plane
    atoms = [
        ("V1", "V", middle, 1, ".") if centre_full else ("V1", "V", middle, share, 1),
        ("Cl1", "Cl", middle - 0.3 * axis + 1.626 * (side + up), 2 / 48, 1),
        ("Cl2", "Cl", middle - 0.3 * axis + 1.626 * (up - side), 2 / 48, 1),
        ("O1", "O", middle + 1.6 * axis, share, 1),
    ]
    return write(tmp_path / "x.cif", cubic(), 11.0, atoms)


def tetrahedron(tmp_path, part):
    """BF4-like on m-3: one F row on a mirror plane, twelve images for four F."""
    length = 1.38
    place = (0, length * np.sin(np.radians(31.7)), length * np.cos(np.radians(31.7)))
    atoms = [("B1", "B", (0, 0, 0), 1, "."), ("F1", "F", place, 1 / 3, part)]
    return write(tmp_path / "x.cif", cubic(even_only=True), 8.0, atoms)


def cation(tmp_path, numbering):
    """C(NMe2)3-like on m-3 without H: N on a mirror plane, C in general position."""
    c = np.array([0, 0, 0.0])
    n = np.array([0, 0.942, 0.947])
    me = np.array([1.178, 1.642, 1.392])
    parts = {"none": (".", "."), "some": (".", -1), "all": (1, 1)}[numbering]
    atoms = [
        ("C1", "C", c, 1, "."),
        ("N1", "N", n, 0.25, parts[0]),
        ("C2", "C", me, 0.25, parts[1]),
    ]
    return write(tmp_path / "x.cif", cubic(even_only=True), 10.0, atoms)


def solvent(tmp_path):
    """A bent four-atom molecule across an inversion centre, half each way."""
    chain = [(-1.7, 0.45, 0.2), (-0.45, -0.3, 0.1), (0.75, 0.6, 0.1), (1.9, -0.2, 0.25)]
    symbols = ["C", "C", "O", "C"]
    atoms = [
        (f"{s}{k}", s, p, 0.5, ".") for k, (s, p) in enumerate(zip(symbols, chain))
    ]
    return write(tmp_path / "x.cif", [np.eye(3, dtype=int), -np.eye(3, dtype=int)], 9.0, atoms)


CASES = {
    "pyramid, full centre": (lambda p: square_pyramid(p, True), {"Cl4OV": 1}),
    "pyramid, split centre": (lambda p: square_pyramid(p, False), {"Cl4OV": 1}),
    "tetrahedron": (lambda p: tetrahedron(p, "."), {"BF4": 1}),
    "tetrahedron, numbered": (lambda p: tetrahedron(p, 1), {"BF4": 1}),
    "cation": (lambda p: cation(p, "none"), {"C7N3": 1}),
    "cation, some numbered": (lambda p: cation(p, "some"), {"C7N3": 1}),
    "cation, all numbered": (lambda p: cation(p, "all"), {"C7N3": 1}),
    "solvent": (solvent, {"C3O": 1}),
}


def resolved(path, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return generate(path, return_kept_indices=True, **options)


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("method", ["optimal", "random", "enumerate"])
def test_one_whole_molecule(tmp_path, name, method, coupled):
    make, expected = CASES[name]
    path = make(tmp_path)
    options = dict(method=method, generate_count=3, random_seed=11, coupled=coupled)
    replicas = resolved(path, **options)
    assert replicas
    for crystal, _kept in replicas:
        formulas = collections.Counter(m.get_chemical_formula() for m in crystal.molecules)
        assert dict(formulas) == expected
        assert set(crystal.to_ase().arrays["occupancy"]) == {1.0}
    kept = [k for _c, k in replicas]
    assert len({tuple(k) for k in kept}) == len(kept)
    assert kept == [k for _c, k in resolved(path, **options)]


def test_pyramid_has_the_listed_shape(tmp_path):
    [(crystal, _kept)] = resolved(square_pyramid(tmp_path, True))
    atoms = crystal.to_ase()
    symbols = atoms.get_chemical_symbols()
    distance = atoms.get_all_distances(mic=True)
    cl = [i for i, s in enumerate(symbols) if s == "Cl"]
    v, o = symbols.index("V"), symbols.index("O")
    assert distance[v, o] == pytest.approx(1.6, abs=0.01)
    assert all(distance[v, i] == pytest.approx(2.32, abs=0.02) for i in cl)
    # Cis neighbours are 2 x 1.626 A apart.
    assert min(distance[i, j] for i in cl for j in cl if i != j) == pytest.approx(3.25, abs=0.02)


def test_neighbours_are_turned_apart(tmp_path):
    """Two C-Cl rods per cell on 4/mmm-like sites 4.6 A apart, Cl towards each
    other in some choices: 2.0 A between them, which no crystal has."""
    operations = [
        np.diag(s) for s in itertools.product((1, -1), repeat=3)
    ]
    atoms = [
        ("C1", "C", (0.55, 0.0, 0.0), 0.5, 1),
        ("Cl1", "Cl", (-1.2, 0.0, 0.0), 0.5, 1),
    ]
    path = write(tmp_path / "x.cif", operations, 4.6, atoms)
    for method in ("optimal", "random"):
        for crystal, _kept in resolved(path, method=method, generate_count=1):
            assert [m.get_chemical_formula() for m in crystal.molecules] == ["CCl"]


def test_every_orientation_is_listed_once(tmp_path):
    info = scan_cif_disorder(tetrahedron(tmp_path, "."))
    [place] = find_places(info, info.lattice_matrix)
    assert len(set(place.orientations)) == len(place.orientations)
    assert sum(place.weights) == pytest.approx(1.0)
    # Together they give each F site the occupancy of the file.
    share = collections.Counter()
    for orientation, weight in zip(place.orientations, place.weights):
        for site in orientation:
            share[site] += weight
    assert all(x == pytest.approx(1 / 3, abs=1e-4) for x in share.values())


def test_incomplete_molecule_is_reported(tmp_path):
    """Three of twelve F images' worth of occupancy cannot make a BF4."""
    atoms = [("B1", "B", (0, 0, 0), 1, "."), ("F1", "F", (0, 0.725, 1.174), 0.2, ".")]
    path = write(tmp_path / "x.cif", cubic(even_only=True), 8.0, atoms, "B F4", 1)
    with pytest.warns(UserWarning) as said:
        generate(path)
    assert any("F" in str(w.message) and "expected" in str(w.message) or
               "formula" in str(w.message) for w in said)
