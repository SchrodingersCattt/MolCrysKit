"""Exact quotient connectivity on indexed edge rows.

The row order gives each edge a distinct identity, including parallel edges.
Callers supply validated endpoints and exact shifts. Traversal order controls
which fundamental cycle witnesses are returned, while the subgroup is invariant.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Sequence
from typing import Any, TypeVar

from ._lattice import ImageShift, add, neg, sub

Node = TypeVar("Node")
_ZERO_SHIFT: ImageShift = (0, 0, 0)


def component_rows(
    nodes: Sequence[Node], endpoints: Iterable[tuple[Node, Node]],
) -> tuple[tuple[tuple[Node, ...], list[int]], ...]:
    """Group nodes and edge indices by finite-quotient component in input order."""
    parent = dict(zip(nodes, nodes))

    def find(node: Node) -> Node:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    sources = []
    for source, target in endpoints:
        left, right = find(source), find(target)
        if left != right:
            parent[right] = left
        sources.append(source)
    members: dict[Node, list[Node]] = defaultdict(list)
    indices: dict[Node, list[int]] = defaultdict(list)
    for node in parent:
        members[find(node)].append(node)
    for index, source in enumerate(sources):
        indices[find(source)].append(index)
    return tuple((tuple(group), indices[root]) for root, group in members.items())


def _adjacency(
    nodes: Sequence[Node], edges: Sequence[tuple[Node, Node, ImageShift]],
    *, double_self_edges: bool = False,
) -> dict[Node, list[tuple[Node, ImageShift, int]]]:
    neighbors = {node: [] for node in nodes}
    for index, (source, target, shift) in enumerate(edges):
        neighbors[source].append((target, shift, index))
        if source != target or double_self_edges:
            neighbors[target].append((source, neg(shift), index))
    return neighbors


def spanning_potentials(
    nodes: Sequence[Node],
    edges: Sequence[tuple[Node, Node, ImageShift]],
    *,
    neighbor_key: Callable[[tuple[Node, ImageShift, int]], Any] | None = None,
    breadth_first: bool = False,
) -> tuple[dict[Node, ImageShift], set[int]]:
    """Return spanning-forest node potentials and the tree edge indices.

    The root of each component is the first unvisited node in ``nodes`` and
    has the zero potential. Walking an edge ``(source, target, shift)`` from
    ``source`` to ``target`` adds ``shift``, so a tree edge satisfies
    ``potential[target] - potential[source] == shift``. The potentials are
    the node-image gauge that makes every tree edge's shift vanish.
    """
    neighbors = _adjacency(nodes, edges)
    if neighbor_key is not None:
        for incident in neighbors.values():
            incident.sort(key=neighbor_key)
    potentials: dict[Node, ImageShift] = {}
    tree: set[int] = set()
    for root in nodes:
        if root in potentials:
            continue
        potentials[root] = _ZERO_SHIFT
        pending = deque([root])
        take = pending.popleft if breadth_first else pending.pop
        while pending:
            node = take()
            for other, shift, index in neighbors[node]:
                if other not in potentials:
                    potentials[other] = add(potentials[node], shift)
                    tree.add(index)
                    pending.append(other)
    return potentials, tree


def cycle_translations(
    nodes: Sequence[Node],
    edges: Sequence[tuple[Node, Node, ImageShift]],
    *,
    neighbor_key: Callable[[tuple[Node, ImageShift, int]], Any] | None = None,
    breadth_first: bool = False,
) -> Iterable[tuple[int, ImageShift]]:
    """Yield each cotree edge index and its fundamental-cycle translation."""
    potentials, tree = spanning_potentials(
        nodes, edges, neighbor_key=neighbor_key, breadth_first=breadth_first
    )
    for index, (source, target, shift) in enumerate(edges):
        if index not in tree:
            yield index, sub(add(potentials[source], shift), potentials[target])


def oriented_chain_windings(
    nodes: Sequence[str], edges: Sequence[tuple[str, str, ImageShift]],
) -> tuple[ImageShift, ...]:
    """Return the legacy signed winding for each chain cycle.

    Degree-two components admit a direct walk without a spanning forest.
    Starting at the least node and taking its first neighbor/edge preserves
    orientation in serialized chain records. The generic fallback retains the
    historical breadth-first spanning tree and edge ordering.
    """
    if nodes and len(nodes) == len(edges):
        adjacent = _adjacency(nodes, edges, double_self_edges=True)
        if all(len(incident) == 2 for incident in adjacent.values()):
            seen: set[str] = set()
            winding = []
            for start in sorted(nodes):
                if start in seen:
                    continue
                current = start
                previous = -1
                total = _ZERO_SHIFT
                while True:
                    seen.add(current)
                    first, second = adjacent[current]
                    if previous == -1:
                        step = min(first, second, key=lambda item: (item[0], item[2]))
                    else:
                        step = second if first[2] == previous else first
                    current, shift, previous = step
                    total = add(total, shift)
                    if current == start:
                        break
                winding.append(total)
            return tuple(winding)
    return tuple(
        translation for _, translation in cycle_translations(
            sorted(nodes), edges, neighbor_key=lambda item: (item[0], str(item[2])),
            breadth_first=True,
        )
    )
