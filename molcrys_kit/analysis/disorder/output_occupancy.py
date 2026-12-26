"""Which sites of an ordered replica are written fully occupied.

A refined occupancy below one says in what share of the cells a site is
occupied.  A replica is one cell, so a kept site is simply there, *provided the
file shows that something always is*.  It does in three ways:

* the occupancies of the site and of the alternatives it excludes add up to one;
* a site next to it, left out, has exactly the rest of its occupancy (``x`` and
  ``1 - x`` are the two states of one refined parameter);
* the symmetry images of its row were chosen from, as many as
  ``occupancy x images`` says; or likewise, for a molecule or ion that is
  partly occupied as a whole, the sites of its element without an alternative.

Atoms bonded to such a site and refined with it (one PART, one occupancy) come
with it.

What is left has an occupancy below one and nothing in the file to take its
place in the other cells.  Whether this cell has it cannot be told, so it keeps
its refined occupancy and :func:`resolve` says why.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from ...constants import get_atomic_radius, has_atomic_radius, is_metal_element
from ...constants.config import DISORDER_GROUPING_CONFIG as CONFIG

_FULL = 0.999
# Occupancies refined as one parameter are printed alike.
_SAME_OCCUPANCY_TOL = 0.01
_ROUNDING = 1e-6
# x and 1 - x, each printed to two decimals or more.
_COMPLEMENT_TOL = 0.0051
_BOND_SLACK_A = 0.45
# Beyond this many excluded alternatives their best set is built greedily.
_MAX_EXACT = 24


def _filled(graph, occupancy, site: int, kept: set[int]) -> float:
    """Largest occupancy sum of ``site`` and left-out sites that all exclude
    each other."""
    if not graph.has_node(site):
        return occupancy[site]
    others = [
        j for j in graph.neighbors(site) if j not in kept and occupancy[j] < _FULL
    ]
    enough = 1.0 - CONFIG["CONSERVATION_TOLERANCE"]
    others.sort(key=lambda j: (-occupancy[j], j))
    chosen: list[int] = []
    for j in others:
        if all(graph.has_edge(j, k) for k in chosen):
            chosen.append(j)
    total = occupancy[site] + sum(occupancy[j] for j in chosen)
    if total >= enough or not others or len(others) > _MAX_EXACT:
        return total
    weights = nx.Graph(graph.subgraph(others).edges())
    weights.add_nodes_from(others)
    for j in others:
        weights.nodes[j]["w"] = max(int(round(1000 * occupancy[j])), 1)
    clique, _weight = nx.max_weight_clique(weights, weight="w")
    return occupancy[site] + sum(occupancy[j] for j in clique)


def _rest_beside(info, occupancy, site: int, among, distances) -> int | None:
    """The nearest neighbour, of ``among``, with the rest of this occupancy."""
    parts, assemblies = info.disorder_groups, info.assemblies
    others = [
        j
        for j in among
        if j != site
        and abs(occupancy[j] + occupancy[site] - 1.0) <= _COMPLEMENT_TOL
        # What replaces a ligand is not what replaces its metal.
        and is_metal_element(info.symbols[j]) == is_metal_element(info.symbols[site])
        and not (
            parts[j]
            and parts[j] == parts[site]
            and assemblies[j] == assemblies[site]
        )
    ]
    if not others:
        return None

    def radius(i: int) -> float:
        symbol = info.symbols[i]
        return get_atomic_radius(symbol) if has_atomic_radius(symbol) else 1.5

    reach = np.array([radius(j) for j in others]) + radius(site) + _BOND_SLACK_A
    apart = np.asarray(distances(site, others), dtype=float)
    apart[apart > reach] = np.inf
    nearest = int(np.argmin(apart))
    return others[nearest] if np.isfinite(apart[nearest]) else None


def _rows(info) -> dict[int, list[int]]:
    rows: dict[int, list[int]] = {}
    if info.asym_id and len(info.asym_id) >= len(info.labels):
        for site in range(len(info.labels)):
            rows.setdefault(int(info.asym_id[site]), []).append(site)
    return rows


def resolve(
    info, graph, kept, bonds, distances, *, full=frozenset()
) -> tuple[dict, list[dict]]:
    """``(occupancy to write per kept site, one entry per undecided row)``.

    ``bonds`` are pairs of kept sites bonded in the replica, ``distances(i, js)``
    gives nearest-image distances, and ``full`` are sites known to be there.
    """
    occupancy = [float(x) for x in info.occupancies]
    had = set(kept)
    partial = [i for i in kept if occupancy[i] < _FULL and i not in full]
    decided = {i for i in full if i in had}
    if not partial:
        return {i: 1.0 if i in decided else occupancy[i] for i in kept}, []

    rows, row_of = _rows(info), info.asym_id
    enough = 1.0 - CONFIG["CONSERVATION_TOLERANCE"]
    left_out = [j for j, x in enumerate(occupancy) if j not in had and x < _FULL]
    filled, images = {}, {}
    for site in partial:
        filled[site] = _filled(graph, occupancy, site, had)
        members = rows.get(int(row_of[site]), [site]) if rows else [site]
        there = sum(j in had for j in members)
        wanted = sum(occupancy[j] for j in members)
        images[site] = (there, len(members), wanted)
        chosen_from = there < len(members) and abs(there - wanted) < 1.0 - _ROUNDING
        if (
            filled[site] >= enough
            or chosen_from
            or _rest_beside(info, occupancy, site, left_out, distances) is not None
        ):
            decided.add(site)

    neighbours: dict[int, list[int]] = {}
    for a, b in bonds:
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    waiting = set(partial) - decided

    metal = {i for i in partial if is_metal_element(info.symbols[i])}

    def together(a: int, b: int) -> bool:
        # A metal ion may be missing without its ligands, and the reverse.
        return (
            (a in metal) == (b in metal)
            and abs(occupancy[a] - occupancy[b]) <= _SAME_OCCUPANCY_TOL
            and info.disorder_groups[a] == info.disorder_groups[b]
            and info.assemblies[a] == info.assemblies[b]
        )

    def follow(stack: list[int]) -> None:
        """Atoms refined as one with a decided atom are there with it."""
        while stack and waiting:
            a = stack.pop()
            for b in neighbours.get(a, ()):
                if b in waiting and together(a, b):
                    waiting.discard(b)
                    decided.add(b)
                    stack.append(b)

    follow([i for i in decided if occupancy[i] < _FULL])

    def apart(start: int) -> bool:
        """Whether the whole molecule of a site is partly occupied."""
        seen, todo = {start}, [start]
        while todo:
            i = todo.pop()
            if occupancy[i] >= _FULL:
                return False
            fresh = set(neighbours.get(i, ())) - seen
            seen |= fresh
            todo.extend(fresh)
        return True

    # Solvents and ions that nothing replaces, some of which were left out so
    # that their element adds up: those that stayed are there.
    empty: dict[str, list[int]] = {}
    lone = [i for i in sorted(waiting) if apart(i)]
    symbols = {info.symbols[i] for i in lone}
    for j, x in enumerate(occupancy):
        if j in had or x >= _FULL or info.symbols[j] not in symbols:
            continue
        if not (graph.has_node(j) and any(k in had for k in graph.neighbors(j))):
            empty.setdefault(info.symbols[j], []).append(j)
    for symbol, left in empty.items():
        stayed = [i for i in lone if info.symbols[i] == symbol and i in waiting]
        if not stayed:
            continue
        wanted = sum(occupancy[i] for i in [*stayed, *left])
        if abs(len(stayed) - wanted) < 1.0 - _ROUNDING:
            waiting.difference_update(stayed)
            decided.update(stayed)
            follow(stayed)

    undecided: dict[tuple, dict] = {}
    for site in sorted(waiting):
        there, total, wanted = images[site]
        # Two halves refined alike may as well be parts of one group.
        others = [
            i for i in kept if occupancy[i] < _FULL and not together(site, i)
        ]
        rival = _rest_beside(info, occupancy, site, others, distances)
        if rival is not None:
            reason = (
                f"{info.labels[rival]} beside it holds the rest ({occupancy[rival]:g}) "
                "and was kept too; the two may be alternatives that got mixed"
            )
        elif filled[site] > occupancy[site] + _ROUNDING:
            reason = (
                f"it and the alternatives left out add up to only {filled[site]:.2f}"
            )
        elif there < total:
            reason = (
                f"{there} of its {total} symmetry copies are kept where the "
                f"occupancies give {wanted:.2f}"
            )
        else:
            reason = (
                f"the CIF gives it occupancy {occupancy[site]:g} and lists nothing "
                "beside it that takes its place in the other cells"
            )
        key = (str(info.labels[site]), reason)
        entry = undecided.setdefault(
            key,
            {
                "label": key[0],
                "element": str(info.symbols[site]),
                "occupancy": round(occupancy[site], 4),
                "sites": [],
                "positions": [],
                "reason": reason,
            },
        )
        entry["sites"].append(int(site))
        entry["positions"].append(
            [round(float(x), 5) for x in np.asarray(info.frac_coords[site])]
        )
    return (
        {i: 1.0 if i in decided else occupancy[i] for i in kept},
        list(undecided.values()),
    )


__all__ = ["resolve"]
