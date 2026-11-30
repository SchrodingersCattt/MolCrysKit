"""Shared validation of complete endpoint atom mappings."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .errors import KinematicError


def validate_endpoint_mapping(
    source_ids: Sequence[str],
    target_ids: Sequence[str],
    source_symbols: Sequence[str],
    target_symbols: Sequence[str],
    mapping: Mapping[str, str],
    *,
    positional_only: bool = False,
    source_view: Any = None,
    target_view: Any = None,
) -> None:
    """Require a bijection and, for structure targets, matching chemistry.

    Structure graphs are compared after mapping; where no graph is stored the
    structure view derives one with the package's covalent-distance rules. A
    positional-only target has no independent chemical information.
    """
    sources, targets = set(source_ids), set(target_ids)
    if (
        set(mapping) != sources
        or set(mapping.values()) != targets
        or len(mapping) != len(target_ids)
    ):
        raise KinematicError(
            "endpoint atom mapping must be a complete bijection over both structures"
        )
    if positional_only:
        return
    source_elements = dict(zip(source_ids, source_symbols))
    target_elements = dict(zip(target_ids, target_symbols))
    for source, target in mapping.items():
        if source_elements[source] != target_elements[target]:
            raise KinematicError(
                f"element mismatch: model atom {source_elements[source]}{source} "
                f"would map to {target_elements[target]}{target}"
            )
    if source_view is None or target_view is None:
        return

    def endpoint_edges(view: Any) -> set[frozenset[str]]:
        from ..structures.connectivity import classify_bond_role

        edges: set[frozenset[str]] = set()
        for component in view.components:
            graph = view.component_graph(component.index)
            for left, right, data in graph.edges(data=True):
                edge = data or {}
                role = edge.get("role")
                if role is None and edge.get("distance") is not None:
                    role = classify_bond_role(
                        component.symbols[int(left)],
                        component.symbols[int(right)],
                        float(edge["distance"]),
                    )
                if role in (None, "covalent"):
                    edges.add(
                        frozenset(
                            (
                                component.atom_ids[int(left)],
                                component.atom_ids[int(right)],
                            )
                        )
                    )
        return edges

    source_edges = endpoint_edges(source_view)
    target_edges = endpoint_edges(target_view)
    mapped_edges = {frozenset(mapping[atom] for atom in edge) for edge in source_edges}
    if mapped_edges != target_edges:
        raise KinematicError("mapped endpoint covalent topology is incompatible")
