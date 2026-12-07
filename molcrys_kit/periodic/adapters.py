"""Compatibility exports for the periodic quotient's domain adapters."""

from ..periodic_adapters import (
    CallerGraphProvenance as CallerGraphProvenance,
    ChemicalGraphProvenance as ChemicalGraphProvenance,
    FragmentEdgeProvenance as FragmentEdgeProvenance,
    FragmentGraphProvenance as FragmentGraphProvenance,
    GraphAttribute as GraphAttribute,
    PeriodicGraphAdaptation as PeriodicGraphAdaptation,
    PeriodicGraphProvenance as PeriodicGraphProvenance,
    PolyhedronGraphProvenance as PolyhedronGraphProvenance,
    QuotientGraphProvenance as QuotientGraphProvenance,
    adapt_caller_graph as adapt_caller_graph,
    adapt_chemical_entity as adapt_chemical_entity,
    adapt_fragment_graph as adapt_fragment_graph,
    adapt_periodic_graph as adapt_periodic_graph,
    adapt_polyhedron_network as adapt_polyhedron_network,
    fragment_graph_from_provenance as fragment_graph_from_provenance,
    to_periodic_quotient_graph as to_periodic_quotient_graph,
)

__all__ = [
    "CallerGraphProvenance",
    "ChemicalGraphProvenance",
    "FragmentEdgeProvenance",
    "FragmentGraphProvenance",
    "GraphAttribute",
    "PeriodicGraphAdaptation",
    "PeriodicGraphProvenance",
    "PolyhedronGraphProvenance",
    "QuotientGraphProvenance",
    "adapt_caller_graph",
    "adapt_chemical_entity",
    "adapt_fragment_graph",
    "adapt_periodic_graph",
    "adapt_polyhedron_network",
    "fragment_graph_from_provenance",
    "to_periodic_quotient_graph",
]
