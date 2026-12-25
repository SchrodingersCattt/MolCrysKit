"""Counts a selection must hold that pairwise exclusions do not enforce."""

from collections import Counter

import numpy as np
import pytest

from molcrys_kit.analysis.disorder import (
    generate_ordered_replicas_from_disordered_sites,
)

CELL = 14.0
CENTRE = np.array([7.0, 7.0, 7.0])
# Vertices of a tetrahedron, unit length.
TETRAHEDRON = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / 3**0.5


def _turn(vectors, degrees):
    """Rotate about the first tetrahedron vertex."""
    axis = TETRAHEDRON[0]
    a = np.radians(degrees)
    return (
        vectors * np.cos(a)
        + np.cross(axis, vectors) * np.sin(a)
        + np.outer(vectors @ axis, axis) * (1 - np.cos(a))
    )


def _write(path, atoms, moiety=None):
    lines = ["data_x"]
    lines += [f"_cell_length_{k} {CELL}" for k in "abc"]
    lines += [f"_cell_angle_{k} 90" for k in ("alpha", "beta", "gamma")]
    if moiety:
        lines += [f"_chemical_formula_moiety '{moiety}'", "_cell_formula_units_Z 1"]
    lines += ["_symmetry_space_group_name_H-M 'P 1'", "loop_"]
    lines += [
        f"_atom_site_{k}"
        for k in ("label", "type_symbol", "fract_x", "fract_y", "fract_z", "occupancy")
    ]
    count: Counter = Counter()
    for symbol, position, occupancy in atoms:
        count[symbol] += 1
        x, y, z = np.asarray(position) / CELL
        lines.append(
            f"{symbol}{count[symbol]} {symbol} {x:.5f} {y:.5f} {z:.5f} {occupancy}"
        )
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _resolve(path):
    crystal = generate_ordered_replicas_from_disordered_sites(path)[0]
    return Counter(crystal.to_ase().get_chemical_symbols())


def test_rotor_refined_site_by_site_keeps_every_ligand(tmp_path):
    """BF4 whose three turning F are refined with unrelated occupancies."""
    atoms = [("B", CENTRE, 1.0), ("F", CENTRE + 1.38 * TETRAHEDRON[0], 1.0)]
    # Each column of one turn is a site of its own; the columns sum to 3.
    turns = ((0, (0.45, 0.6, 0.3)), (40, (0.35, 0.25, 0.5)), (80, (0.2, 0.15, 0.2)))
    for degrees, occupancies in turns:
        for vector, occupancy in zip(_turn(TETRAHEDRON[1:], degrees), occupancies):
            atoms.append(("F", CENTRE + 1.38 * vector, occupancy))
    assert _resolve(_write(tmp_path / "bf4.cif", atoms)) == {"B": 1, "F": 4}


def test_half_a_water_per_formula_unit_counts_its_oxygen(tmp_path):
    """``0.5(H2 O)`` with Z=2 states one O, not none."""
    from molcrys_kit.analysis.disorder.solver import DisorderSolver

    class Info:
        formula_moiety = "C2 H6 O, 0.5(H2 O)"
        z_value = 2

    solver = DisorderSolver.__new__(DisorderSolver)
    solver.info = Info()
    assert solver._parse_expected_element_totals() == {"C": 4, "H": 14, "O": 3}


def test_water_without_listed_hydrogen_is_not_dropped(tmp_path):
    """A half water O over two places, in a CIF that has H only elsewhere."""
    atoms = [("C", (2.0, 2.0, 2.0), 1.0), ("H", (3.0, 2.0, 2.0), 1.0)]
    atoms += [("O", (7.0, 7.0, 7.0), 0.5), ("O", (7.6, 7.0, 7.0), 0.5)]
    assert _resolve(_write(tmp_path / "water.cif", atoms))["O"] == 1


def test_vacant_positions_stay_empty(tmp_path):
    """Four unrelated chloride positions of occupancy one half hold two."""
    atoms = [("Na", (2.0, 2.0, 2.0), 1.0)]
    atoms += [
        ("Cl", position, 0.5)
        for position in ((7, 2, 2), (2, 7, 2), (2, 2, 7), (7, 7, 7))
    ]
    assert _resolve(_write(tmp_path / "vacancy.cif", atoms)) == {"Na": 1, "Cl": 2}


@pytest.mark.parametrize("radius, shift", [(1.6, 0.3), (1.6, 0.6), (1.75, 0.5)])
def test_octahedron_keeps_six_ligands(tmp_path, radius, shift):
    """PF6 with two axial and three equatorial refinements."""
    atoms = [("P", CENTRE, 1.0)]
    for y, occupancy in ((0.0, 0.6), (shift, 0.4)):
        atoms.append(("F", CENTRE + (0, y, radius), occupancy))
        atoms.append(("F", CENTRE - (0, y, radius), occupancy))
    for degrees, occupancy in ((0, 0.4), (30, 0.35), (60, 0.25)):
        a = np.radians(degrees)
        turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0]])
        for vector in np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]):
            atoms.append(("F", CENTRE + 1.6 * np.r_[turn @ vector, 0], occupancy))
    assert _resolve(_write(tmp_path / "pf6.cif", atoms)) == {"P": 1, "F": 6}


def test_ordered_atom_is_not_fused_with_a_competing_partial_one():
    """Losing the partial site must not take the ordered ones with it."""
    import networkx as nx

    from molcrys_kit.analysis.disorder.solver import DisorderSolver

    class Info:
        symbols = ["C", "N", "Pt"]
        occupancies = [1.0, 1.0, 0.5]

    solver = DisorderSolver.__new__(DisorderSolver)
    solver.info, solver.atom_groups = Info(), []
    solver.graph = nx.Graph([(2, 3)])
    solver._add_body([0, 1, 2])
    assert sorted(map(sorted, solver.atom_groups)) == [[0, 1], [2]]


class _Line:
    """The parts of a solver the balance steps read, for atoms on a line."""

    def __init__(self, symbols, occupancies, x):
        import networkx as nx

        self.info = type("Info", (), {})()
        self.info.symbols, self.info.occupancies = symbols, occupancies
        self.graph = nx.Graph()
        self.x = np.asarray(x, dtype=float)

    def _parse_expected_element_totals(self):
        return None

    def _minimum_image_distances(self, atom, others):
        return np.abs(self.x[list(others)] - self.x[atom])

    def _bond_threshold(self, i, j):
        return 1.8

    def _site_contacts(self):
        from molcrys_kit.analysis.disorder.balance import SiteContacts

        return SiteContacts(self)


def test_stray_ligand_of_an_absent_centre_is_removed():
    from molcrys_kit.analysis.disorder.balance import complete_ligands

    # Two half BF positions; one B is chosen, and the F of both.
    solver = _Line(["B", "F", "B", "F"], [0.5] * 4, [0.0, 1.4, 10.0, 11.4])
    assert complete_ligands(solver, [0, 1, 3]) == [0, 1]


def test_greedy_selection_gives_way_to_a_fuller_alternative():
    from molcrys_kit.analysis.disorder.balance import conserve_elements

    solver = _Line(["O", "O", "Cl", "Cl"], [0.5, 0.5, 0.6, 0.4], [0, 10, 20, 30])
    alternatives = [[([0], 0.5), ([1, 2], 1.1)]]
    assert conserve_elements(solver, [0], alternatives) == [1, 2]


def test_substitution_is_not_thinned_as_a_vacancy():
    from molcrys_kit.analysis.disorder.balance import _shares_a_position

    solver = _Line(["Cl", "Br", "Cl"], [0.7, 0.3, 0.5], [0.0, 0.05, 10.0])
    assert _shares_a_position(solver, [0])
    assert not _shares_a_position(solver, [2])


if __name__ == "__main__":
    pytest.main([__file__])


class _Bonds(_Line):
    """Like ``_Line``, with the bonds written out instead of measured."""

    def __init__(self, symbols, occupancies, bonds):
        super().__init__(symbols, occupancies, range(len(symbols)))
        self.bonds = {frozenset(pair) for pair in bonds}
        self.info.formula_sum, self.info.z_value = None, None

    def _minimum_image_distances(self, atom, others):
        return np.array(
            [1.0 if frozenset((atom, j)) in self.bonds else 3.0 for j in others]
        )


def test_a_position_two_elements_fill_between_them_is_not_left_empty():
    from molcrys_kit.analysis.disorder.balance import fill_shared_positions

    solver = _Line(["Co", "N", "O"], [1.0, 0.5, 0.5], [0.0, 1.7, 1.7])
    assert len(fill_shared_positions(solver, [0])) == 2
    assert fill_shared_positions(solver, [0, 2]) == [0, 2]
