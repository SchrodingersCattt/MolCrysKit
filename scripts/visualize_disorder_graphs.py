#!/usr/bin/env python
"""
Show which disordered atoms of a CIF cannot be present together, and why.

The default figure has one row per kind of disordered place: the place with its
ordered neighbours, one colour per alternative, and next to it which
alternatives exclude each other.  ``--all-edges`` draws every atom pair of the
exclusion graph over the whole cell instead.

    python scripts/visualize_disorder_graphs.py structure.cif -o places.png

Alternatives come from ``group_disorder``, exclusions from
``DisorderGraphBuilder`` and the grouping's own contacts.  Needs matplotlib.
"""

from __future__ import annotations

import argparse
import heapq
import logging
import sys
import textwrap
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from molcrys_kit.analysis.disorder.graph import DisorderGraphBuilder
from molcrys_kit.analysis.disorder.grouping import group_disorder
from molcrys_kit.constants import get_atomic_radius, is_metal_element
from molcrys_kit.io.cif import scan_cif_disorder

# The exclusion graph of a larger cell takes several GB; above this the figure
# uses the grouping alone unless --exclusion-graph is given.
GRAPH_ATOM_LIMIT = 3000
NEAR = 1.6  # Å: partial atoms closer than this compete for the same place
MERGE_UNITS = 6  # places that exclude each other are drawn together up to this
MAX_COLOURED = 6  # more alternatives than this: grey most of them
CROWD = 24  # alternatives are greyed until the coloured ones have fewer atoms
MAX_ROWS = 4
# Okabe-Ito, safe for colour-blind readers.
COLOURS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00")
GHOST = "#b8b8b8"
CONTACT = "#8b0000"
REASONS = {
    "logical_alternative": "other PART",
    "explicit": "other PART",
    "symmetry_clash": "symmetry copy",
    "implicit_sp": "same special position",
    "geometric": "too close",
    "overlap": "too close",
    "valence": "too many bonds",
    "valence_geometry": "impossible angle",
    "crowded": "impossible angle",
    "dropped_bond": "other alternative",
    "assembly": "other alternative",
}


def reason_text(kind: str) -> str:
    """Plain words for a conflict type; an unknown one is shown as it is."""
    return REASONS.get(kind, str(kind))


@dataclass
class Unit:
    """The atoms of one alternative at one place."""

    atoms: list[int]
    occupancy: float


@dataclass
class Place:
    units: list[Unit]
    # (unit, unit) -> {"reasons": Counter, "pairs": [(distance, atom, atom)]}
    exclusions: dict = field(default_factory=dict)
    elsewhere: Counter = field(default_factory=Counter)
    copies: int = 1

    @property
    def atoms(self) -> list[int]:
        return [i for unit in self.units for i in unit.atoms]


@dataclass
class Structure:
    name: str
    symbols: list[str]
    labels: list[str]
    frac: np.ndarray
    lattice: np.ndarray
    pbc: tuple
    occupancy: np.ndarray
    bonds: list[tuple[int, int, np.ndarray]]  # vector from left to right, Å
    conflicts: dict[tuple[int, int], str]
    places: list[Place]  # one per kind
    n_places: int
    empty_sites: int
    used_graph: bool

    def vector(self, left: int, right: int) -> np.ndarray:
        """Shortest vector from ``left`` to ``right`` in Å."""
        delta = self.frac[right] - self.frac[left]
        delta = delta - np.round(delta) * np.asarray(self.pbc, dtype=float)
        return delta @ self.lattice

    def distance(self, left: int, right: int) -> float:
        return float(np.linalg.norm(self.vector(left, right)))


def analyse(path: str | Path, use_graph: bool | None = None) -> Structure:
    """Read a CIF and sort its disorder into places and alternatives."""
    info = scan_cif_disorder(str(path))
    lattice = np.asarray(info.lattice_matrix, dtype=float)
    frac = np.asarray(info.frac_coords, dtype=float)
    occupancy = np.asarray(info.occupancies, dtype=float)
    symbols = ["H" if s == "D" else s for s in info.symbols]
    n = len(symbols)
    pbc = tuple(getattr(info, "pbc", None) or (True, True, True))
    grouping = group_disorder(info)
    if use_graph is None:
        use_graph = n <= GRAPH_ATOM_LIMIT
    conflicts: dict[tuple[int, int], str] = {
        (c.left, c.right): c.kind for c in grouping.conflicts
    }
    if use_graph:
        # "dropped_bond" only says two atoms do not bond; whether they exclude
        # each other is the graph's decision.
        conflicts = {k: v for k, v in conflicts.items() if v != "dropped_bond"}
        graph = DisorderGraphBuilder(info, lattice).build()
        for u, v, data in graph.edges(data=True):
            conflicts[(min(u, v), max(u, v))] = data.get("conflict_type", "unknown")

    bonds = []
    for bond in grouping.bonds:
        delta = frac[bond.right] + np.asarray(bond.right_image_shift) - frac[bond.left]
        bonds.append((bond.left, bond.right, delta @ lattice))

    structure = Structure(
        name=Path(path).stem,
        symbols=symbols,
        labels=[str(label).split("_")[0] for label in info.labels],
        frac=frac,
        lattice=lattice,
        pbc=pbc,
        occupancy=occupancy,
        bonds=bonds,
        conflicts=conflicts,
        places=[],
        n_places=0,
        empty_sites=int((occupancy < 5e-4).sum()),
        used_graph=use_graph,
    )
    _find_places(structure, grouping)
    return structure


def _find_places(s: Structure, grouping) -> None:
    keys = {}
    for i, site in enumerate(grouping.sites):
        if s.occupancy[i] < 5e-4:
            continue
        if site.assembly_id is not None or s.occupancy[i] < 0.999:
            keys[i] = (site.assembly_id, site.alternative_id)

    # A place: atoms of one assembly that compete or share an ordered atom.
    joined = nx.Graph()
    joined.add_nodes_from(keys)
    anchored = defaultdict(list)  # (ordered atom, assembly) -> partial atoms
    for left, right, _ in s.bonds:
        if left in keys and right in keys:
            if keys[left][0] == keys[right][0]:
                joined.add_edge(left, right)
            continue
        for centre, other in ((left, right), (right, left)):
            beside = other in keys and centre not in keys
            if beside and not is_metal_element(s.symbols[centre]):
                anchored[centre, keys[other][0]].append(other)
    for members in anchored.values():
        nx.add_path(joined, members)
    near = [
        pair
        for pair in s.conflicts
        if pair[0] in keys and pair[1] in keys and s.distance(*pair) < NEAR
    ]
    joined.add_edges_from((u, v) for u, v in near if keys[u][0] == keys[v][0])
    groups = [sorted(c) for c in nx.connected_components(joined)]

    # Put small places that exclude each other into one picture.
    where = {i: k for k, atoms in enumerate(groups) for i in atoms}
    parent = list(range(len(groups)))
    units = [{keys[i] for i in atoms} for atoms in groups]

    def root(k):
        while parent[k] != k:
            k = parent[k] = parent[parent[k]]
        return k

    for u, v in near:
        a, b = root(where[u]), root(where[v])
        if a != b and len(units[a] | units[b]) <= MERGE_UNITS:
            parent[b] = a
            units[a] |= units[b]
    merged = defaultdict(list)
    for k, atoms in enumerate(groups):
        merged[root(k)].extend(atoms)

    places, where = [], {}
    for atoms in sorted(merged.values(), key=min):
        by_key = defaultdict(list)
        for i in sorted(atoms):
            by_key[keys[i]].append(i)
        members = sorted(by_key.items(), key=lambda item: min(item[1]))
        place = Place([Unit(a, float(np.mean(s.occupancy[a]))) for _, a in members])
        for u, (_, a) in enumerate(members):
            for i in a:
                where[i] = (len(places), u)
        if not s.used_graph:
            # Without the graph, alternatives of one assembly exclude each other.
            for (u, (ku, _)), (v, (kv, _)) in combinations(enumerate(members), 2):
                if ku[0] is not None and ku[0] == kv[0]:
                    _exclusion(place, u, v)["reasons"]["assembly"] += 0
        places.append(place)

    for (i, j), kind in s.conflicts.items():
        if i not in where or j not in where:
            continue
        (p, u), (q, v) = where[i], where[j]
        if p != q:
            if s.distance(i, j) < NEAR:
                places[p].elsewhere[kind] += 1
                places[q].elsewhere[kind] += 1
        elif u != v:
            if not s.used_graph and kind == "dropped_bond":
                kind = "assembly"
            entry = _exclusion(places[p], u, v)
            entry["reasons"][kind] += 1
            # Only the closest few are drawn: keep a heap of the farthest.
            heapq.heappush(entry["pairs"], (-s.distance(i, j), i, j))
            if len(entry["pairs"]) > 3:
                heapq.heappop(entry["pairs"])
    for place in places:
        for entry in place.exclusions.values():
            entry["pairs"] = sorted((-d, i, j) for d, i, j in entry["pairs"])

    kinds: dict = {}
    for place in places:
        signature = (
            tuple(
                sorted(
                    (formula(s, unit.atoms), round(unit.occupancy, 2))
                    for unit in place.units
                )
            ),
            len(place.exclusions),
        )
        if signature in kinds:
            kinds[signature].copies += 1
        else:
            kinds[signature] = place
    # Real choices first, the largest first.
    s.places = sorted(
        kinds.values(),
        key=lambda p: (len(p.units) == 1, -len(p.atoms) * p.copies),
    )
    s.n_places = len(places)


def _exclusion(place: Place, u: int, v: int) -> dict:
    return place.exclusions.setdefault(
        (min(u, v), max(u, v)), {"reasons": Counter(), "pairs": []}
    )


def formula(s: Structure, atoms) -> str:
    counts = Counter(s.symbols[i] for i in atoms)
    order = sorted(counts, key=lambda e: (e != "C", e != "H", e))
    return "".join(f"{e}{counts[e] if counts[e] > 1 else ''}" for e in order)


def most_together(place: Place) -> int:
    """The most alternatives of the place that no exclusion keeps apart."""
    graph = nx.Graph()
    graph.add_nodes_from(range(len(place.units)))
    graph.add_edges_from(place.exclusions)
    if graph.number_of_nodes() > 40:
        return len(nx.maximal_independent_set(graph, seed=0))
    return max(len(c) for c in nx.find_cliques(nx.complement(graph)))


def choice_text(place: Place) -> str:
    n = len(place.units)
    total = sum(unit.occupancy for unit in place.units)
    if n == 1:
        return f"present or absent (occupancy {total:.2f})"
    most = most_together(place)
    if most == 1:
        text = f"pick 1 of {n}"
    else:
        text = f"at most {most} of these {n} together"
    return f"{text} (occupancies add to {total:.2f})"


def shown_units(place: Place) -> list[int]:
    """The alternatives that get a colour.

    All of them when that stays readable, otherwise a few that exclude each
    other; the rest are drawn as grey dots.
    """
    n = len(place.units)
    size = max(len(unit.atoms) for unit in place.units)
    room = min(n if n <= MAX_COLOURED else 3, max(2, CROWD // size))
    if room >= n:
        return list(range(n))
    chosen = [0]
    for u in range(1, n):
        if all((v, u) in place.exclusions for v in chosen):
            chosen.append(u)
        if len(chosen) == room:
            break
    return chosen


def layout(s: Structure, place: Place, shown: list[int]):
    """Unwrapped positions of the shown atoms and their ordered neighbours."""
    core = [i for u in shown for i in place.units[u].atoms]
    partial = set(place.atoms)
    neighbours = defaultdict(list)
    for left, right, vector in s.bonds:
        neighbours[left].append((right, vector))
        neighbours[right].append((left, -vector))
    ordered, frontier = set(), set(core)
    for _ in range(2):
        frontier = {
            j
            for i in frontier
            for j, _ in neighbours[i]
            if s.occupancy[j] >= 0.999 and j not in partial and j not in ordered
        }
        if len(ordered) + len(frontier) > 40 and ordered:
            break
        ordered |= frontier
    atoms = set(core) | ordered

    # Grow from one atom along the shortest links, so molecules stay whole.
    links = defaultdict(list)
    for i in atoms:
        links[i] = [(j, v) for j, v in neighbours[i] if j in atoms]
    for i, j in s.conflicts:
        if i in atoms and j in atoms:
            vector = s.vector(i, j)
            if np.linalg.norm(vector) < NEAR:
                links[i].append((j, vector))
                links[j].append((i, -vector))
    positions: dict[int, np.ndarray] = {}
    for seed in sorted(ordered) + core:
        if seed in positions:
            continue
        if positions:
            anchor = next(iter(positions))
            start = positions[anchor] + s.vector(anchor, seed)
        else:
            start = s.frac[seed] @ s.lattice
        queue = [(0.0, seed, 0, start)]
        order = 0
        while queue:
            _, i, _, position = heapq.heappop(queue)
            if i in positions:
                continue
            positions[i] = position
            for j, vector in links[i]:
                if j not in positions:
                    order += 1
                    length = float(np.linalg.norm(vector))
                    heapq.heappush(queue, (length, j, order, position + vector))
    return core, sorted(ordered), positions


def screen_axes(points: np.ndarray, lattice: np.ndarray, view: str) -> np.ndarray:
    """Two screen axes (rows) for looking along a cell axis or the clearest way."""
    centred = points - points.mean(axis=0)
    if view != "best":
        directions = [lattice["abc".index(view)]]
    else:
        k = np.arange(240) + 0.5
        z = k / 240
        angle = k * np.pi * (3 - np.sqrt(5))
        r = np.sqrt(1 - z**2)
        directions = np.c_[r * np.cos(angle), r * np.sin(angle), z]
    sample = centred
    if len(sample) > 60:
        sample = sample[np.linspace(0, len(sample) - 1, 60).astype(int)]
    delta = (sample[:, None] - sample[None, :])[np.triu_indices(len(sample), 1)]
    best, chosen = -1.0, None
    for direction in directions:
        w = direction / np.linalg.norm(direction)
        flat = delta - np.outer(delta @ w, w)
        # Count how far apart atoms look, up to a marker's width.
        score = np.minimum(np.linalg.norm(flat, axis=1), 1.2).sum()
        if score > best:
            best, chosen = score, w
    flat = centred - np.outer(centred @ chosen, chosen)
    u = np.linalg.svd(flat, full_matrices=False)[2][0]
    return np.array([u, np.cross(chosen, u)])


def _letters(index: int) -> str:
    return chr(ord("A") + index) if index < 26 else str(index + 1)


def draw_place(ax, s: Structure, place: Place, view: str) -> None:
    shown = shown_units(place)
    core, ordered, positions = layout(s, place, shown)
    everything = core + ordered
    points = np.array([positions[i] for i in everything])
    axes = screen_axes(points, s.lattice, view)
    xy = {i: axes @ (positions[i] - points.mean(axis=0)) for i in everything}
    unit_of = {i: u for u in shown for i in place.units[u].atoms}

    present = set(everything)
    for left, right, vector in s.bonds:
        if left not in present or right not in present:
            continue
        # Skip the image of a bond that is not the one drawn.
        if np.linalg.norm(positions[right] - positions[left] - vector) > 0.1:
            continue
        units = {unit_of.get(left), unit_of.get(right)} - {None}
        colour = COLOURS[shown.index(units.pop()) % 6] if units else "#777777"
        ax.plot(*zip(xy[left], xy[right]), color=colour, lw=2.5, zorder=1)

    # Alternatives that are not coloured, as faint dots.
    ghosts = []
    for u, unit in enumerate(place.units):
        if u not in shown:
            for i in unit.atoms:
                anchor = min(core, key=lambda j: s.distance(j, i))
                ghosts.append(
                    axes @ (positions[anchor] + s.vector(anchor, i) - points.mean(0))
                )
    if ghosts:
        ax.scatter(*np.array(ghosts).T, s=12, color=GHOST, zorder=0)

    for i in ordered:
        small = s.symbols[i] == "H"
        ax.scatter(*xy[i], s=80 if small else 260, c="#dddddd", ec="#555555", zorder=2)
        if not small:
            ax.text(
                *xy[i], s.symbols[i], ha="center", va="center", fontsize=7, zorder=3
            )
    # Later alternatives are smaller, so coincident atoms both stay visible.
    for rank, u in enumerate(shown):
        for i in place.units[u].atoms:
            size = (110 if s.symbols[i] == "H" else 280) * (1 - 0.11 * rank)
            ax.scatter(
                *xy[i], s=size, c=COLOURS[rank % 6], ec="white", lw=1, zorder=4 + rank
            )

    # Labels: atoms that look coincident share one.
    heavy = [i for i in core if s.symbols[i] != "H"]
    named = heavy if len(core) > 14 and heavy else core
    if len(named) > 24:
        named = [i for i in named if unit_of[i] == shown[0]]
    spots: list[tuple[np.ndarray, list[int]]] = []
    for i in named:
        for spot, members in spots:
            if np.linalg.norm(spot - xy[i]) < 0.3:
                members.append(i)
                break
        else:
            spots.append((xy[i], [i]))
    written: set[str] = set()
    for spot, members in spots:
        names: dict[str, list[str]] = defaultdict(list)
        for i in members:
            letter = _letters(shown.index(unit_of[i]))
            if letter not in names[s.labels[i]]:
                names[s.labels[i]].append(letter)
        text = "\n".join(
            f"{name} ({'/'.join(letters)})" for name, letters in list(names.items())[:3]
        )
        # Symmetry copies repeat names; a large picture writes each once.
        if len(core) > 14 and text in written:
            continue
        written.add(text)
        ax.annotate(
            text,
            spot,
            xytext=(7, 7),
            textcoords="offset points",
            fontsize=7.5,
            zorder=30,
            bbox={
                "boxstyle": "round,pad=0.1",
                "fc": "white",
                "ec": "none",
                "alpha": 0.75,
            },
        )

    lines = []
    for (u, v), entry in place.exclusions.items():
        if u in shown and v in shown and entry["pairs"]:
            lines.append(entry["pairs"][0])
    drawn: list[np.ndarray] = []
    for distance, i, j in sorted(lines):
        start = xy[i]
        end = start + axes @ s.vector(i, j)
        if np.linalg.norm(end - xy[j]) > 0.1:  # the drawn image is another one
            end = xy[j]
            distance = float(np.linalg.norm(positions[j] - positions[i]))
        middle = (start + end) / 2
        # One line per spot, so that the distances stay legible.
        if len(drawn) == 4 or any(np.linalg.norm(middle - m) < 0.5 for m in drawn):
            continue
        drawn.append(middle)
        ax.plot(*zip(start, end), color=CONTACT, ls=(0, (3, 2)), lw=1.3, zorder=20)
        ax.text(
            *middle,
            f"{distance:.2f} Å",
            color=CONTACT,
            fontsize=7.5,
            ha="center",
            va="center",
            zorder=25,
            bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": CONTACT, "lw": 0.5},
        )
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.12)
    ax.axis("off")


def why(counts: Counter) -> list[tuple[str, int]]:
    """Atom pairs per plain-words reason, the commonest first."""
    merged: Counter = Counter()
    for kind, count in counts.items():
        merged[reason_text(kind)] += count
    return sorted(merged.items(), key=lambda item: (-item[1], item[0]))


def _pairs(count: int) -> str:
    if not count:
        return ""
    return f", {count} atom pair{'s' if count > 1 else ''}"


def draw_relations(ax, s: Structure, place: Place) -> None:
    """Which alternatives exclude each other, and why."""
    ax.axis("off")
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-2.3, 1.7)
    shown = shown_units(place)
    n = len(place.units)
    order = shown + [u for u in range(n) if u not in shown]
    colour = {
        u: COLOURS[rank % 6] if u in shown else "#888888"
        for rank, u in enumerate(order)
    }
    listed = order if n <= MAX_COLOURED else shown
    lines = [
        (
            f"●  {_letters(rank)}: {formula(s, place.units[u].atoms)}, "
            f"occupancy {place.units[u].occupancy:.2f}"
            + ("" if u in shown else " (grey dots)"),
            colour[u],
        )
        for rank, u in enumerate(listed)
    ]
    if n > MAX_COLOURED:
        lines.append((f"●  {n - len(shown)} more, grey dots", "#888888"))
    for row, (text, shade) in enumerate(lines):
        ax.text(-1.5, -1.25 - 0.2 * row, text, color=shade, fontsize=9)

    total: Counter = Counter()
    for entry in place.exclusions.values():
        for kind, count in entry["reasons"].items():
            total[kind] = total.get(kind, 0) + count

    if n > MAX_COLOURED:
        ax.text(0, 0.9, f"{n} alternatives", ha="center", fontsize=16)
        ax.text(0, 0.35, choice_text(place).split(" (")[0], ha="center", fontsize=13)
        text = "\n".join(text for text, _ in why(total)[:3])
        ax.text(0, -0.1, text, ha="center", va="top", fontsize=10, color=CONTACT)
        return

    slots = 2 * np.pi * np.arange(n) / n
    angle = np.pi / 2 + (np.pi / n if n % 2 == 0 else 0) - slots
    spot = 0.8 * np.c_[np.cos(angle), np.sin(angle)] + [0, 0.05]
    if n == 2:
        spot = np.array([[-0.95, 0.35], [0.95, 0.35]])
    if n == 1:
        spot = np.array([[0.0, 0.35]])
    at = {u: spot[rank] for rank, u in enumerate(order)}
    # One line style per set of reasons, explained in the caption.
    keys = {
        pair: ", ".join(text for text, _ in why(entry["reasons"])[:2])
        for pair, entry in place.exclusions.items()
    }
    styles = dict(zip(sorted(set(keys.values())), ("-", "--", ":", "-.") * 3))
    for (u, v), key in keys.items():
        ax.plot(*zip(at[u], at[v]), color=CONTACT, lw=1.6, ls=styles[key], zorder=1)
    for rank, u in enumerate(order):
        x, y = at[u]
        ax.scatter(x, y, s=520, color=colour[u], zorder=3)
        ax.text(
            x,
            y,
            _letters(rank),
            color="white",
            weight="bold",
            ha="center",
            va="center",
            zorder=4,
        )
    if not keys:
        return
    if len(styles) == 1:
        key = next(iter(styles))
        pairs = why(total)[0][1] // len(keys) if len(why(total)) == 1 else 0
        caption = [f"line = never together: {key}{_pairs(pairs)}"]
    else:
        names = {"-": "solid", "--": "dashed", ":": "dotted", "-.": "dash-dot"}
        caption = ["a line = never together"]
        caption += [f"{names[style]}: {key}" for key, style in styles.items()]
    if len(keys) < n * (n - 1) // 2:
        caption.append("no line = can be together")
    ax.text(
        0,
        1.7,
        "\n".join(textwrap.fill(c, 50) for c in caption),
        ha="center",
        va="top",
        fontsize=8.5,
        color=CONTACT,
    )


def figure_places(s: Structure, view: str, only: int | None = None):
    import matplotlib.pyplot as plt

    if only is not None:
        if not 1 <= only <= len(s.places):
            raise SystemExit(f"--place must be between 1 and {len(s.places)}")
        rows = [(only, s.places[only - 1])]
    else:
        rows = list(enumerate(s.places, 1))[:MAX_ROWS]
    if not rows:
        raise SystemExit(f"{s.name}: no disordered site")
    height = 4.6 * len(rows) + 1.2
    fig = plt.figure(figsize=(11, height))
    grid = fig.add_gridspec(
        len(rows),
        2,
        width_ratios=(1.7, 1),
        top=1 - 1.1 / height,
        bottom=0.35 / height,
        left=0.02,
        right=0.98,
        hspace=0.18,
    )
    for row, (number, place) in enumerate(rows):
        ax = fig.add_subplot(grid[row, 0])
        draw_place(ax, s, place, view)
        times = f"  ×{place.copies} in the cell" if place.copies > 1 else ""
        title = f"Place {number}{times}: {choice_text(place)}"
        if place.elsewhere:
            text = ", ".join(t for t, _ in why(place.elsewhere)[:2])
            title += f"\nalso excludes atoms of neighbouring places ({text})"
        ax.set_title(title, loc="left", fontsize=11)
        draw_relations(fig.add_subplot(grid[row, 1]), s, place)
    fig.suptitle(
        f"{s.name}: what cannot be present together",
        fontsize=15,
        y=1 - 0.2 / height,
    )
    notes = [
        f"{s.n_places} disordered place{'s' if s.n_places > 1 else ''}, "
        f"{len(s.places)} kind{'s' if len(s.places) > 1 else ''}"
        + ("" if len(rows) == len(s.places) else f", {len(rows)} shown (--place N)"),
        "grey = ordered neighbours; dashed = closest excluded atom pairs",
    ]
    if not s.used_graph:
        notes.append("large cell: grouping only (--exclusion-graph for the full one)")
    if s.empty_sites:
        notes.append(f"{s.empty_sites} sites of occupancy 0 not drawn")
    fig.text(0.5, 1 - 0.55 / height, "; ".join(notes[:2]), ha="center", fontsize=9)
    if notes[2:]:
        fig.text(0.5, 1 - 0.75 / height, "; ".join(notes[2:]), ha="center", fontsize=9)
    return fig


def figure_all_edges(s: Structure, view: str):
    """Every excluded atom pair of the cell, as the exclusion graph holds them."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    cartesian = (s.frac % 1.0) @ s.lattice
    axes = screen_axes(cartesian, s.lattice, view)
    xy = (cartesian - cartesian.mean(axis=0)) @ axes.T
    fig, ax = plt.subplots(figsize=(11, 10))

    def lines(pairs):
        segments = [(xy[i], xy[i] + axes @ vector) for i, _, vector in pairs]
        return np.array(segments).reshape(-1, 2, 2)

    ax.add_collection(LineCollection(lines(s.bonds), colors="#444444", lw=1.5))
    by_reason = defaultdict(list)
    for (i, j), kind in s.conflicts.items():
        if kind != "dropped_bond":
            by_reason[reason_text(kind)].append((i, j, s.vector(i, j)))
    for rank, (text, pairs) in enumerate(sorted(by_reason.items())):
        ax.add_collection(
            LineCollection(
                lines(pairs),
                colors=COLOURS[rank % 6],
                lw=0.5,
                alpha=0.5,
                label=f"{text} ({len(pairs)} atom pairs)",
            )
        )
    partial = (s.occupancy < 0.999) & (s.occupancy >= 5e-4)
    size = np.array([get_atomic_radius(e) for e in s.symbols]) * 25
    ax.scatter(*xy[~partial].T, s=size[~partial], c="#dddddd", ec="#555555", lw=0.5)
    ax.scatter(*xy[partial].T, s=size[partial], c=COLOURS[1], ec="#555555", lw=0.5)
    ax.autoscale_view()
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    ax.set_title(f"{s.name}: every excluded atom pair (orange = partial site)")
    if by_reason:
        legend = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), frameon=False)
        for line in legend.get_lines():
            line.set(linewidth=3, alpha=1)
    return fig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("cif", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="png, pdf or svg")
    parser.add_argument("--place", type=int, help="draw only this kind of place")
    parser.add_argument("--all-edges", action="store_true", help="every atom pair")
    parser.add_argument("--view", choices=("a", "b", "c", "best"), default="best")
    parser.add_argument(
        "--exclusion-graph",
        action="store_true",
        help=f"build it above {GRAPH_ATOM_LIMIT} atoms too (several GB)",
    )
    args = parser.parse_args(argv)
    if not args.cif.is_file():
        parser.error(f"no such file: {args.cif}")
    output = args.output or Path(f"{args.cif.stem}_disorder.png")
    if output.suffix.lower() not in (".png", ".pdf", ".svg"):
        parser.error("the output must be a .png, .pdf or .svg file")

    import matplotlib

    matplotlib.use("Agg")
    wanted = True if args.exclusion_graph or args.all_edges else None
    structure = analyse(args.cif, use_graph=wanted)
    if args.all_edges:
        figure = figure_all_edges(structure, args.view)
    else:
        figure = figure_places(structure, args.view, args.place)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160, facecolor="white")
    print(f"wrote {output}")


if __name__ == "__main__":
    logging.getLogger("molcrys_kit").setLevel(logging.ERROR)
    main()
