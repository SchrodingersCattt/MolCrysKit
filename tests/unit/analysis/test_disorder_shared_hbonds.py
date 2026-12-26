"""At most one H on each hydrogen bond, with full H and acceptors about.

The structures are made up: O at hydrogen-bond distances on straight lines, H
at 0.85 A.  What is right follows from two statements of each file: an O has as
many H as its H sites add up to, and one bond holds one H.
"""

import warnings

import numpy as np
import pytest

from molcrys_kit.analysis.disorder import (
    UnresolvedDisorderWarning,
    generate_ordered_replicas_from_disordered_sites as generate,
)
from molcrys_kit.analysis.disorder.replica_checks import shared_hydrogen_bonds

CELL = 14.0
OH = 0.85


def write(path, atoms, bonds, numbering=None, shift=0.0):
    """``atoms``: name -> (element, position); ``bonds``: (donor, acceptor, occ)."""
    lines = ["data_x"]
    lines += [f"_cell_length_{a} {CELL}" for a in "abc"]
    lines += [f"_cell_angle_{a} 90" for a in ("alpha", "beta", "gamma")]
    lines += [
        "loop_", "_space_group_symop_operation_xyz", "'x,y,z'", "loop_",
        "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x",
        "_atom_site_fract_y", "_atom_site_fract_z", "_atom_site_occupancy",
        "_atom_site_disorder_group",
    ]
    rows = [(n, e, np.array(p, float), 1, ".") for n, (e, p) in atoms.items()]
    for k, (donor, acceptor, occupancy) in enumerate(bonds):
        a, b = np.array(atoms[donor][1], float), np.array(atoms[acceptor][1], float)
        place = a + OH * (b - a) / np.linalg.norm(b - a)
        part = "." if numbering is None else numbering(k)
        rows.append((f"H{k}", "H", place, occupancy, part))
    for name, element, place, occupancy, part in rows:
        x, y, z = ((place + shift) / CELL) % 1.0
        lines.append(f"{name} {element} {x:.6f} {y:.6f} {z:.6f} {occupancy} {part}")
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def resolved(path, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return generate(path, **options)


def held(crystal, donors):
    """H on each donor, and the bonds that hold two."""
    atoms = crystal.to_ase()
    symbols, labels = atoms.get_chemical_symbols(), list(atoms.arrays["label"])
    distance = atoms.get_all_distances(mic=True)
    counts = [
        sum(symbols[j] == "H" and distance[labels.index(d), j] < 1.0 for j in range(len(atoms)))
        for d in donors
    ]
    pairs = shared_hydrogen_bonds(
        atoms.get_positions(), symbols, atoms.cell.array, (True, True, True)
    )
    return counts, pairs


SQUARE = {
    "O1": ("O", (2.0, 2.0, 2.0)),
    "O2": ("O", (4.75, 2.0, 2.0)),
    "O3": ("O", (4.75, 4.75, 2.0)),
    "O4": ("O", (2.0, 4.75, 2.0)),
}
RING = ["O1", "O2", "O3", "O4"]
HALVES = [
    (a, b, 0.5)
    for n in range(4)
    for a, b in [(RING[n], RING[(n + 1) % 4]), (RING[(n + 1) % 4], RING[n])]
]
NUMBERINGS = {
    "none": None,
    "all": lambda k: 1 + k % 2,
    "same": lambda k: 1,
    "some": lambda k: 1 if k in (0, 5) else ".",
    "mixed": lambda k: [1, 2, ".", ".", 2, 1, -1, 3][k],
}


@pytest.mark.parametrize("method", ["optimal", "random", "enumerate"])
@pytest.mark.parametrize("name", NUMBERINGS)
@pytest.mark.parametrize("shift", [0.0, -3.3], ids=["inside", "across_the_cell"])
def test_any_numbering(tmp_path, name, method, shift):
    path = write(tmp_path / "x.cif", SQUARE, HALVES, NUMBERINGS[name], shift)
    for coupled in (False, True):
        replicas = resolved(
            path, method=method, generate_count=2, random_seed=3, coupled=coupled
        )
        for crystal in replicas:
            assert held(crystal, RING) == ([1, 1, 1, 1], [])


def test_a_full_h_holds_its_bond(tmp_path):
    """O1-H is full and points at O2; the H of O2 has to point at O3, and so on."""
    bonds = [("O1", "O2", 1), *[b for b in HALVES if b[0] != "O1"]]
    path = write(tmp_path / "x.cif", SQUARE, bonds)
    [crystal] = resolved(path)
    assert held(crystal, RING) == ([1, 1, 1, 1], [])


def test_a_file_with_two_h_on_a_bond_warns_and_goes_on(tmp_path):
    """Both places of the H of O2 (0.6 + 0.4) are on the bond that O1-H holds."""
    atoms = {"O1": ("O", (5, 5, 5)), "O2": ("O", (7.8, 5, 5)), "O3": ("O", (7.8, 9.8, 5))}
    bonds = [("O1", "O2", 1), ("O2", "O1", 0.6), ("O2", "O1", 0.4)]
    path = write(tmp_path / "x.cif", atoms, bonds)
    with pytest.warns(UnresolvedDisorderWarning, match="two H on one"):
        [crystal] = generate(path)
    assert crystal.to_ase().get_chemical_symbols().count("O") == 3


def test_acceptors_do_not_switch_the_rules_off(tmp_path):
    """O1 and O2 share a bond; each can also point at a chloride."""
    atoms = {
        "O1": ("O", (5.0, 5.0, 5.0)),
        "O2": ("O", (7.8, 5.0, 5.0)),
        "Cl1": ("Cl", (5.0, 8.1, 5.0)),
        "Cl2": ("Cl", (7.8, 8.1, 5.0)),
    }
    bonds = [("O1", "O2", 0.5), ("O2", "O1", 0.5), ("O1", "Cl1", 0.5), ("O2", "Cl2", 0.5)]
    path = write(tmp_path / "x.cif", atoms, bonds)
    for crystal in resolved(path, method="enumerate", generate_count=0):
        assert held(crystal, ["O1", "O2"]) == ([1, 1], [])


def test_a_long_bond_is_shared_too(tmp_path):
    """O...O 3.15 A with short X-ray O-H: the H are 1.55 A apart."""
    atoms = {"O1": ("O", (5, 5, 5)), "O2": ("O", (8.15, 5, 5)),
             "Cl1": ("Cl", (5, 8.1, 5)), "Cl2": ("Cl", (8.15, 8.1, 5))}
    bonds = [("O1", "O2", 0.5), ("O2", "O1", 0.5), ("O1", "Cl1", 0.5), ("O2", "Cl2", 0.5)]
    global OH
    before, OH = OH, 0.80
    try:
        path = write(tmp_path / "x.cif", atoms, bonds)
    finally:
        OH = before
    for crystal in resolved(path, method="enumerate", generate_count=0):
        counts, _ = held(crystal, ["O1", "O2"])
        assert counts == [1, 1]
        symbols = crystal.to_ase().get_chemical_symbols()
        h = [i for i, s in enumerate(symbols) if s == "H"]
        assert crystal.to_ase().get_distance(*h, mic=True) > 1.6


def test_donor_on_a_symmetry_element(tmp_path):
    """Water O on a twofold axis, bonded to its images along a chain."""
    path = tmp_path / "x.cif"
    path.write_text("""data_x
_cell_length_a 12
_cell_length_b 12
_cell_length_c 5.5
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_space_group_symop_operation_xyz
'x,y,z'
'-x,-y,z'
'x,y,z+1/2'
'-x,-y,z+1/2'
'-x,y,-z'
'x,-y,-z'
'-x,y,-z+1/2'
'x,-y,-z+1/2'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
O1 O 0 0 0 1
H1 H 0 0 0.1545 0.5
""")
    for method in ("optimal", "enumerate"):
        for crystal in resolved(str(path), method=method, generate_count=0):
            atoms = crystal.to_ase()
            assert atoms.get_chemical_symbols().count("H") == 2
            counts, pairs = held(crystal, ["O1"])
            assert counts == [1] and pairs == []


def test_a_bond_left_with_two_h_is_reported(tmp_path):
    """H counts of 0.8 cannot be kept, so the rules do not apply; that is said."""
    bonds = [(a, b, 0.4) for a, b, _x in HALVES]
    path = write(tmp_path / "x.cif", SQUARE, bonds)
    with pytest.warns(UnresolvedDisorderWarning, match="whole number"):
        generate(path)


def test_the_check_finds_two_h_on_one_bond():
    positions = np.array([[0, 0, 0], [2.8, 0, 0], [0.9, 0, 0], [1.9, 0, 0]], float)
    box = np.eye(3) * 12
    assert shared_hydrogen_bonds(positions, ["O", "O", "H", "H"], box, (True,) * 3)
    positions[3] = [2.8, 0.9, 0]
    assert not shared_hydrogen_bonds(positions, ["O", "O", "H", "H"], box, (True,) * 3)
