"""H on a terminal sp2 atom lie in the plane of the atom it is bonded to.

Oracle: analytic. The heavy atoms are planar by construction, so every added H
of the terminal group has zero distance from their plane in any orientation.
"""

import networkx as nx
import numpy as np
import pytest
from ase import Atoms
from scipy.spatial.transform import Rotation

from molcrys_kit.operations.hydrogen_completion import (
    _substituent_plane_normal,
    add_hydrogens,
)
from molcrys_kit.structures.crystal import MolecularCrystal

# Round-off of coordinates of a few Angstrom, with the cell transforms.
PLANE_ATOL_A = 1e-6


def _trigonal(symbols, lengths, rules=None):
    """Atom 0 at the centre and three substituents at 120 degrees in z = 0."""
    angles = np.radians([0.0, 120.0, 240.0])
    shell = [r * np.array([np.cos(a), np.sin(a), 0.0]) for r, a in zip(lengths, angles)]
    return symbols, np.array([np.zeros(3), *shell]), rules


ISOBUTENE = _trigonal(["C", "C", "C", "C"], [1.34, 1.50, 1.50])
# The heuristic H count of a terminal amide N is one; the rule asks for NH2.
NH2_RULE = [{"symbol": "N", "target_coordination": 3, "geometry": "trigonal_planar"}]
ACETAMIDE = _trigonal(["C", "N", "O", "C"], [1.33, 1.24, 1.50], NH2_RULE)
# Vinyl: the inner CH has no H yet, so one substituent fixes the plane.
PROPENE = (ISOBUTENE[0][:3], ISOBUTENE[1][:3], None)


def _terminal_h_offsets(template, rotation):
    symbols, positions, rules = template
    placed = rotation.apply(positions) + 7.5
    crystal = MolecularCrystal(np.eye(3) * 15.0, [Atoms(symbols, positions=placed)])
    (molecule,) = add_hydrogens(crystal, rules=rules).molecules
    after = molecule.get_positions()
    hydrogens = [
        n for n in molecule.graph.neighbors(1) if molecule.get_chemical_symbols()[n] == "H"
    ]
    assert len(hydrogens) == 2
    normal = rotation.apply([0.0, 0.0, 1.0])
    return np.array([(after[h] - after[0]) @ normal for h in hydrogens])


@pytest.mark.parametrize(
    "template", [ISOBUTENE, ACETAMIDE, PROPENE], ids=["isobutene", "acetamide", "propene"]
)
def test_terminal_group_is_coplanar_in_any_orientation(template):
    rotations = Rotation.random(20, random_state=np.random.default_rng(42))
    for rotation in rotations:
        np.testing.assert_allclose(
            _terminal_h_offsets(template, rotation), 0.0, atol=PLANE_ATOL_A
        )


def test_criterion_detects_an_arbitrary_plane(monkeypatch):
    """Negative control: without the neighbor's plane the H leave it."""
    monkeypatch.setattr(
        "molcrys_kit.operations.hydrogen_completion._substituent_plane_normal",
        lambda *args: None,
    )
    offsets = _terminal_h_offsets(ISOBUTENE, Rotation.from_euler("x", 60, degrees=True))
    assert np.abs(offsets).max() > 1e5 * PLANE_ATOL_A


def _star(directions):
    positions = np.array([np.zeros(3), *directions], dtype=float)
    graph = nx.Graph([(0, i) for i in range(1, len(positions))])
    return graph, positions


@pytest.mark.parametrize(
    "directions",
    [
        [[1, 1, 1], [1, -1, -1], [-1, 1, -1]],  # pyramidal
        [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]],  # tetrahedral
        [[1, 0, 0], [-1, 0, 0]],  # collinear
        [[1, 0, 0]],  # no further substituent
    ],
)
def test_no_plane_is_reported_where_none_exists(directions):
    assert _substituent_plane_normal(*_star(directions), 1) is None
