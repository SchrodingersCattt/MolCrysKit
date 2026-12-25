"""Atoms that share or nearly share a position, and atoms of every configuration."""

from collections import Counter

import numpy as np
import pytest
from test_disorder_counts_fixes import _run

from molcrys_kit.analysis.disorder.graph import DisorderGraphBuilder
from molcrys_kit.io.cif import scan_cif_disorder


def _counts(tmp_path, atoms):
    return Counter(_run(tmp_path, atoms)[1])


def test_two_halves_closer_than_any_bond_are_one_atom(tmp_path):
    # 0.9 A is within the O-O bond criterion, and shorter than any bond.
    atoms = [
        ("C1", "C", 5.0, 5.0, 5.0, 1.0),
        ("O1", "O", 6.4, 5.0, 5.0, 0.5),
        ("O2", "O", 6.4, 5.9, 5.0, 0.5),
    ]
    assert _counts(tmp_path, atoms) == {"C": 1, "O": 1}


def test_each_solid_solution_position_takes_its_nearest_integer(tmp_path):
    # Four unrelated positions, each Al 0.75 / Fe 0.25 with one image: a solid
    # solution has no cell count, and "optimal" takes the integer nearest the
    # occupancy of each asymmetric position (substitution rules).
    atoms = []
    for n in range(4):
        x = 2.0 + 4 * n
        atoms += [
            (f"Al{n}", "Al", x, 5.0, 5.0, 0.75),
            (f"Fe{n}", "Fe", x, 5.0, 5.0, 0.25),
        ]
    assert _counts(tmp_path, atoms) == {"Al": 4}


def test_a_hydride_on_a_metal_is_kept(tmp_path):
    atoms = [
        ("Ru1", "Ru", 5.0, 5.0, 5.0, 1.0),
        ("H1", "H", 6.6, 5.0, 5.0, 1.0),
        ("O1", "O", 9.0, 9.0, 9.0, 0.5),
        ("O2", "O", 9.0, 9.9, 9.0, 0.5),
    ]
    assert _counts(tmp_path, atoms)["H"] == 1


def test_a_row_of_occupancy_zero_is_not_an_atom(tmp_path):
    atoms = [
        ("C1", "C", 5.0, 5.0, 5.0, 1.0),
        ("C2", "C", 6.5, 5.0, 5.0, 0.0),
    ]
    assert _counts(tmp_path, atoms) == {"C": 1}


@pytest.mark.parametrize(
    "first, second, exclusive",
    [(0.6, 0.4, True), (0.75, 0.75, False), (1.0, 0.5, False), (1.0, 1.0, True)],
)
def test_sites_that_must_share_a_configuration_are_not_exclusive(
    tmp_path, first, second, exclusive
):
    # Exclusive sites add up to one at most.  PARTs written without
    # occupancies (both 1.0) keep their edge.
    atoms = [
        ("C1", "C", 5.0, 5.0, 5.0, first, "A", 1),
        ("C2", "C", 7.0, 5.0, 5.0, second, "A", 2),
    ]
    _run(tmp_path, atoms)
    info = scan_cif_disorder(str(tmp_path / "t.cif"))
    graph = DisorderGraphBuilder(info, np.asarray(info.lattice_matrix)).build()
    assert graph.has_edge(0, 1) is exclusive


def test_a_crowded_centre_does_not_leave_room_for_one_neighbour_only(tmp_path):
    # Six half sites are three atoms: over-coordination cannot make them all
    # alternatives.  Two of them sharing a position still are.
    sites = [(1.5, 0, 0), (-1.5, 0, 0), (0, 1.5, 0), (0, -1.5, 0), (0, 0, 1.5)]
    sites.append((0, 0.6, 1.5))
    atoms = [("C0", "C", 5.0, 5.0, 5.0, 1.0)] + [
        (f"C{n}", "C", 5.0 + x, 5.0 + y, 5.0 + z, 0.5)
        for n, (x, y, z) in enumerate(sites, 1)
    ]
    _run(tmp_path, atoms)
    info = scan_cif_disorder(str(tmp_path / "t.cif"))
    graph = DisorderGraphBuilder(info, np.asarray(info.lattice_matrix)).build()
    assert graph.has_edge(5, 6)
    assert not graph.has_edge(1, 2)
