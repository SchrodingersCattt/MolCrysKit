"""Spanning-forest potentials extracted from the cycle-translation walk."""

import numpy as np
import pytest

from molcrys_kit.periodic._connectivity import cycle_translations, spanning_potentials


def _walk_edges():
    # A 4-cycle whose closing edge carries the whole winding, plus a pendant node.
    return [
        ("a", "b", (0, 0, 0)),
        ("b", "c", (1, 0, 0)),
        ("c", "d", (0, 1, 0)),
        ("d", "a", (-1, -1, 1)),
        ("d", "e", (0, 0, -1)),
    ]


@pytest.mark.parametrize("breadth_first", [False, True])
def test_tree_edges_vanish_under_the_potentials(breadth_first):
    nodes = ["a", "b", "c", "d", "e"]
    edges = _walk_edges()
    potentials, tree = spanning_potentials(nodes, edges, breadth_first=breadth_first)
    assert potentials["a"] == (0, 0, 0)
    assert len(tree) == len(nodes) - 1
    for index in tree:
        source, target, shift = edges[index]
        assert tuple(np.subtract(potentials[target], potentials[source])) == shift


def test_each_component_gets_its_own_zero_root():
    nodes = ["a", "b", "x", "y"]
    edges = [("a", "b", (2, 0, 0)), ("y", "x", (0, 3, 0))]
    potentials, tree = spanning_potentials(nodes, edges)
    assert potentials == {"a": (0, 0, 0), "b": (2, 0, 0), "x": (0, 0, 0), "y": (0, -3, 0)}
    assert tree == {0, 1}


def test_cycle_translations_are_the_cotree_residuals_of_the_potentials():
    nodes = ["a", "b", "c", "d", "e"]
    edges = _walk_edges()
    potentials, tree = spanning_potentials(nodes, edges)
    residuals = dict(cycle_translations(nodes, edges))
    assert set(residuals) == set(range(len(edges))) - tree
    for index, translation in residuals.items():
        source, target, shift = edges[index]
        expected = tuple(
            int(p + s - q) for p, s, q in zip(potentials[source], shift, potentials[target])
        )
        assert translation == expected
    # The only independent cycle winds once around the cell, along z.
    (winding,) = residuals.values()
    assert tuple(abs(v) for v in winding) == (0, 0, 1)


def test_a_finite_molecule_has_only_zero_cycle_translations():
    nodes = [0, 1, 2]
    edges = [(0, 1, (0, 0, 0)), (1, 2, (1, 0, 0)), (0, 2, (1, 0, 0))]
    assert [translation for _, translation in cycle_translations(nodes, edges)] == [(0, 0, 0)]
