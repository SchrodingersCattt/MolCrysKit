"""``add_hydrogens`` counts the neighbours across a periodic cell boundary."""

import os

import networkx as nx
import numpy as np
import pytest

from molcrys_kit.analysis.chemical_env import ChemicalEnvironment
from molcrys_kit.io.cif import read_mol_crystal
from molcrys_kit.operations.hydrogen_completion import add_hydrogens

CIF_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "cif")

_HEADER = """data_model
_cell_length_a {a}
_cell_length_b {b}
_cell_length_c 10
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_IT_number 1
loop_
_space_group_symop_operation_xyz
x,y,z
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
"""


def _chain():
    return read_mol_crystal(
        os.path.join(CIF_DIR, "synthetic_periodic_methylene_chain.cif")
    )


def _model(tmp_path, a, b, sites):
    path = tmp_path / "model.cif"
    rows = "".join(
        f"C{number} C {x:.6f} {y:.6f} 0.5\n" for number, (x, y) in enumerate(sites)
    )
    path.write_text(_HEADER.format(a=a, b=b) + rows)
    return read_mol_crystal(str(path))


def _phenylene_sites():
    """A para-linked benzene ring that lies across the a face of the cell."""
    angles = np.pi / 3 * np.arange(6)
    return [
        ((1.4 * np.cos(angle) / 4.3) % 1.0, 0.5 + 1.4 * np.sin(angle) / 10.0)
        for angle in angles
    ]


def _neighbors(crystal):
    """Per carbon, the (element, vector) of every bonded contact."""
    (molecule,) = crystal.molecules
    symbols = molecule.get_chemical_symbols()
    found = {i: [] for i, symbol in enumerate(symbols) if symbol == "C"}
    for record in crystal.get_bond_records():
        left, right = record.left_local_index, record.right_local_index
        vector = np.array(record.vector_A)
        if left in found:
            found[left].append((symbols[right], vector))
        if right in found:
            found[right].append((symbols[left], -vector))
    return found


def _angle(first, second):
    cosine = first @ second / np.linalg.norm(first) / np.linalg.norm(second)
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


@pytest.mark.parametrize(
    "a, b, sites, hydrogens_per_carbon, carbon_neighbors, angle",
    [
        # CH2 chain: one C-C bond crosses the face.
        (2.55, 10, [(0.0, 0.5), (0.5, 0.58)], 2, 2, 109.5),
        # Polyacetylene: conjugated CH.
        (2.46, 10, [(0.0, 0.5), (0.5, 0.567)], 1, 2, 119.0),
        # Square net: every neighbour is an image of the only atom.
        (1.54, 1.54, [(0.0, 0.0)], 0, 4, None),
        # Poly(p-phenylene): the aromatic ring itself crosses the face.
        (4.3, 10, _phenylene_sites(), None, None, 120.0),
    ],
    ids=["methylene-chain", "polyacetylene", "self-images", "ring-across-face"],
)
def test_neighbors_across_the_boundary_count(
    tmp_path, a, b, sites, hydrogens_per_carbon, carbon_neighbors, angle
):
    result = add_hydrogens(_model(tmp_path, a, b, sites))

    neighbors = _neighbors(result)
    for contacts in neighbors.values():
        carbons = [vector for symbol, vector in contacts if symbol == "C"]
        hydrogens = [vector for symbol, vector in contacts if symbol == "H"]
        if carbon_neighbors is not None:
            assert len(carbons) == carbon_neighbors
            assert len(hydrogens) == hydrogens_per_carbon
        for hydrogen in hydrogens:
            for carbon in carbons:
                assert _angle(hydrogen, carbon) == pytest.approx(angle, abs=3.0)
    if carbon_neighbors is None:
        # Two ring carbons link to the next rings; the other four carry one H.
        assert sorted(len(contacts) for contacts in neighbors.values()) == [3] * 6
        assert sum(
            symbol == "H" for contacts in neighbors.values() for symbol, _ in contacts
        ) == 4


def test_the_hydrogen_count_scales_with_the_repeat_length(tmp_path):
    sites = [
        ((x + cell) / 3, y)
        for cell in range(3)
        for x, y in [(0.0, 0.5), (0.5, 0.58)]
    ]

    result = add_hydrogens(_model(tmp_path, 3 * 2.55, 10, sites))

    (molecule,) = result.molecules
    assert molecule.get_chemical_symbols().count("H") == 12


def test_a_second_call_adds_nothing_to_a_periodic_component():
    once = add_hydrogens(_chain())

    twice = add_hydrogens(once)

    assert len(twice.molecules[0]) == len(once.molecules[0])


def test_torsion_optimisation_leaves_a_periodic_component_as_placed():
    plain = add_hydrogens(_chain())

    optimized = add_hydrogens(_chain(), optimize_torsion=True)

    np.testing.assert_allclose(
        optimized.molecules[0].get_positions(),
        plain.molecules[0].get_positions(),
        atol=1e-10,
    )


@pytest.mark.parametrize("size, rings", [(6, 1), (12, 0)])
def test_a_pore_of_a_periodic_component_is_not_a_ring(size, rings):
    graph = nx.cycle_graph(size)
    nx.set_node_attributes(graph, "C", "symbol")
    graph.graph["max_ring_size"] = 8
    angles = 2 * np.pi * np.arange(size) / size
    radius = 1.4 / (2 * np.sin(np.pi / size))
    positions = radius * np.column_stack(
        [np.cos(angles), np.sin(angles), np.zeros(size)]
    )

    environment = ChemicalEnvironment((graph, positions))

    assert len(environment.rings()) == rings
