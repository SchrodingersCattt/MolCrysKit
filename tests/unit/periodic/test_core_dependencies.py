"""Dependency and exact-witness regressions for the shared periodic core."""

import subprocess
import sys

from molcrys_kit.chemistry.models import ChemicalBond
from molcrys_kit.chemistry.topology import analyze_periodic_topology, integer_translation_basis
from molcrys_kit.periodic import analyze_periodic_graph, apply_node_gauge
from molcrys_kit.structures.periodic_geometry import PeriodicEdge, PeriodicGraph


def test_math_import_keeps_domain_modules_out_of_the_dependency_graph():
    subprocess.run([sys.executable, "-c", """
import sys
from molcrys_kit.periodic import PeriodicQuotientGraph, analyze_periodic_graph
analyze_periodic_graph(PeriodicQuotientGraph.from_edges(('a',), ()))
domains = ('chemistry', 'analysis', 'structures', 'kinematics', 'operations',
           'periodic_adapters')
assert not {name for name in sys.modules
            if name.split('.')[:2] in [['molcrys_kit', d] for d in domains]}
"""], check=True)


def test_chain_fast_path_matches_group_witnesses_with_large_exact_shifts():
    from molcrys_kit.periodic import adapt_fragment_graph

    shift = 2**70
    chain = PeriodicGraph(("d", "b", "a", "c"), (
        PeriodicEdge("a", "b", (shift, 0, 0)),
        PeriodicEdge("b", "a", (shift, 0, 0)),
        PeriodicEdge("c", "c", (0, 3, 0)),
        PeriodicEdge("d", "d", (0, 0, 0)),
    ))
    assert chain.winding_cycles() == ((2 * shift, 0, 0), (0, 3, 0), (0, 0, 0))
    graph = adapt_fragment_graph(chain).graph
    basis = tuple(family.subgroup.basis for family in analyze_periodic_graph(graph).cover_families)
    assert basis == tuple(integer_translation_basis((winding,)) for winding in chain.winding_cycles())
    gauged = apply_node_gauge(graph, {"a": (0, 1, 0), "b": (2, 0, 0)})
    assert tuple(family.subgroup.basis for family in analyze_periodic_graph(gauged.graph).cover_families) == basis


def test_chemistry_adapter_does_not_pool_disconnected_ranks():
    bonds = (
        ChemicalBond("a", "a", atom2_image_shift=(2, 0, 0)),
        ChemicalBond("b", "b", atom2_image_shift=(0, 3, 0)),
    )
    topology = analyze_periodic_topology(("a", "b"), bonds)
    assert topology.rank == 1
    assert topology.translation_generators == ((2, 0, 0),)
