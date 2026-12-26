"""Rigid units: the alternatives of one place that the solver must keep whole.

:func:`~molcrys_kit.analysis.disorder.grouping.group_disorder` states which
partial sites form which alternative.  The exclusion graph of
:mod:`~molcrys_kit.analysis.disorder.graph` also guesses that, from
coordination numbers and contacts, and a wrong guess makes atoms of one
molecule exclude each other.  This module turns the grouping into *places*:
the alternatives that compete for one site of the crystal.  Within a trusted
place the solver chooses one whole alternative.

A place is a connected part of one assembly: its atoms are joined by a bond, a
conflict, or a shared ordered non-metal neighbour.  Symmetry copies that touch
in none of these ways are separate places and stay independent decisions.

A place is trusted only when the grouping is complete enough to replace the
graph's heuristics:

* at least two alternatives compete, and each holds a non-hydrogen atom
  (hydrogen disorder has its own rules: ice networks, NH4/CH3 rotors);
* it describes part of a molecule: some alternative has two non-hydrogen
  atoms, or one bonded to an ordered atom (lone split water or ions are left
  to the motif logic);
* every alternative is a possible object: no two of its atoms overlap, and no
  two make an impossible angle at a shared ordered centre;
* the refined occupancies allow them to replace each other (their sum does not
  exceed one);
* no alternative is half of a fragment that its own symmetry image completes;
* alternatives that geometry alone inferred have the same composition, the
  signature of one fragment in two orientations.  Groups written in the CIF
  are taken as written.

Everything else is left to the graph as before.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace

import networkx as nx
import numpy as np

from ...constants import get_atomic_radius, has_atomic_radius, is_metal_element
from ...constants.config import DISORDER_GROUPING_CONFIG as CONFIG
from ...io.cif import DisorderInfo
from ...utils.lattice_mic import fractional_minimum_image
from .edge_priority import add_or_promote_edge, add_or_promote_edges
from .grouping import group_disorder
from .orientations import listed_geometry, orientation_places

_HYDROGEN = ("H", "D")


@dataclass(frozen=True)
class Place:
    """Competing alternatives, each a tuple of site indices."""

    alternatives: tuple[tuple[int, ...], ...]


def grouping_places(view: "_View"):
    """Every place with competing non-hydrogen alternatives, trusted or not.

    Returns ``[(place, trusted)]``.
    """
    found = []
    for members in view.places():
        alternatives: dict[str, list[int]] = {}
        for index in members:
            name = view.sites[index].alternative_id
            alternatives.setdefault(name, []).append(index)
        units = tuple(tuple(sorted(v)) for _k, v in sorted(alternatives.items()))
        if len(units) > 1 and all(view.heavy(unit) for unit in units):
            found.append((Place(units), view.trusted(units)))
    return found


def _ordered_fragments(view: "_View") -> list[list[int]]:
    """Molecules that hold ordered atoms, each with all its alternatives.

    Every configuration of such a molecule has the composition its occupancies
    add up to. A molecule that is disordered as a whole has no such count: one
    alternative of it is a connected set of its own.
    """
    graph = nx.Graph()
    graph.add_nodes_from(i for i in range(len(view.symbols)) if not view.metal(i))
    graph.add_edges_from(
        (i, j)
        for i, partners in view.bonded.items()
        for j in partners
        if not view.metal(i) and not view.metal(j)
    )
    return [
        sorted(part)
        for part in nx.connected_components(graph)
        if any(view.full(i) and view.heavy([i]) for i in part)
        and any(not view.full(i) for i in part)
    ]


def _with_lattice(info: DisorderInfo, lattice) -> DisorderInfo:
    if info.lattice_matrix is not None:
        return info
    return replace(info, lattice_matrix=np.asarray(lattice, dtype=float))


class _View:
    """Geometry of one grouped structure."""

    def __init__(self, info, lattice, grouping) -> None:
        self.info = info
        self.sites = grouping.sites
        self.lattice = np.asarray(lattice, dtype=float)
        pbc = getattr(info, "pbc", None)
        self.pbc = (True, True, True) if pbc is None else pbc
        self.symbols = list(info.symbols)
        self.frac = np.asarray(info.frac_coords, dtype=float)
        self.bonded: dict[int, set[int]] = defaultdict(set)
        for bond in grouping.bonds:
            self.bonded[bond.left].add(bond.right)
            self.bonded[bond.right].add(bond.left)
        self.conflicts = [(c.left, c.right) for c in grouping.conflicts]

    def places(self) -> list[list[int]]:
        """Connected parts of each assembly (see the module docstring)."""
        parent = {
            s.site_index: s.site_index
            for s in self.sites
            if s.alternative_id is not None
        }

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def join(i, j):
            if (
                i in parent
                and j in parent
                and self.sites[i].assembly_id == self.sites[j].assembly_id
            ):
                parent[find(i)] = find(j)

        for i, partners in list(self.bonded.items()):
            for j in partners:
                join(i, j)
        for i, j in self.conflicts:
            join(i, j)
        for centre, partners in list(self.bonded.items()):
            if not self.ordered(centre) or self.metal(centre):
                continue
            first: dict[str, int] = {}
            for i in sorted(partners):
                if i in parent:
                    join(i, first.setdefault(self.sites[i].assembly_id, i))
        members: dict[int, list[int]] = defaultdict(list)
        for i in sorted(parent):
            members[find(i)].append(i)
        return list(members.values())

    def full(self, i: int) -> bool:
        return self.sites[i].occupancy >= CONFIG["FULL_OCCUPANCY"]

    def ordered(self, i: int) -> bool:
        """No alternative, or written into one although it is fully occupied."""
        return self.sites[i].alternative_id is None or self.full(i)

    def metal(self, i: int) -> bool:
        return bool(is_metal_element(self.symbols[i]))

    def heavy(self, unit) -> list[int]:
        return [i for i in unit if self.symbols[i] not in _HYDROGEN]

    def trusted(self, units) -> bool:
        if len(units) < 2:
            return False
        heavy = [self.heavy(unit) for unit in units]
        if not all(heavy):
            return False
        if not any(
            len(part) > 1
            or any(
                self.ordered(j)
                and self.symbols[j] not in _HYDROGEN
                for i in part
                for j in self.bonded.get(i, ())
            )
            for part in heavy
        ):
            return False
        occupancy = self.info.occupancies
        total = sum(float(np.mean([occupancy[i] for i in part])) for part in heavy)
        if abs(total - 1.0) > CONFIG["UNIT_OCCUPANCY_SLACK"]:
            return False
        # A split with no CIF group behind it, or across assemblies that the
        # grouping merged, is the grouping's construction.
        written = any(self.info.disorder_groups[i] != 0 for u in units for i in u)
        merged = "+" in self.sites[units[0][0]].assembly_id
        possible = [self.possible(unit) for unit in units]
        if not written and not all(possible):
            return False
        # The preferred alternative must be a possible object.  A written
        # minor one that is not (images on top of each other) stays in pieces.
        major = max(
            range(len(units)),
            key=lambda n: (np.mean([occupancy[i] for i in heavy[n]]), len(heavy[n])),
        )
        if not possible[major]:
            return False
        if written and not merged:
            return True
        formulas = {
            tuple(sorted(Counter(self.symbols[i] for i in part).items()))
            for part, whole in zip(heavy, possible)
            if whole
        }
        return len(formulas) == 1

    def vectors(self, origin: int, others: list[int]) -> np.ndarray:
        delta = fractional_minimum_image(
            self.frac[others] - self.frac[origin], self.lattice, self.pbc
        )
        return np.atleast_2d(delta) @ self.lattice

    def radius(self, i: int) -> float:
        symbol = self.symbols[i]
        return get_atomic_radius(symbol) if has_atomic_radius(symbol) else 0.5

    def overlap(self, i: int, j: int) -> bool:
        distance = float(np.linalg.norm(self.vectors(i, [j])[0]))
        return distance < CONFIG["CLASH_FRACTION"] * (self.radius(i) + self.radius(j))

    def mostly_coincide(self, side, image) -> bool:
        """Whether half the atoms of ``side`` sit on their namesake in ``image``."""
        heavy = self.heavy(side)
        labels = self.info.labels
        return bool(heavy) and 2 * sum(
            any(labels[i] == labels[j] and self.overlap(i, j) for j in image)
            for i in heavy
        ) >= len(heavy)

    def split_sites(self, unit) -> list[set[int]]:
        """Image pairs of one site at half occupancy that ``unit`` lists both of.

        Only in a written PART, and empty unless taking one of each pair
        leaves no two atoms on top of each other.  Angles are not asked of the
        rest: a minor part is often refined distorted.
        """
        occupancy = self.info.occupancies
        labels = self.info.labels
        if not all(self.info.disorder_groups[i] != 0 for i in unit):
            return []
        usual = float(np.median([occupancy[i] for i in unit]))
        half = [
            i
            for i in unit
            if abs(2 * occupancy[i] - usual) <= CONFIG["OCCUPANCY_TOLERANCE"]
        ]
        pairs, dropped = [], set()
        for n, i in enumerate(half):
            for j in half[n + 1 :]:
                if (
                    labels[i] == labels[j]
                    and dropped.isdisjoint((i, j))
                    and not self.possible([i, j])
                ):
                    pairs.append({i, j})
                    dropped.add(j)
        rest = [k for k in unit if k not in dropped]
        if not pairs or any(
            self.overlap(i, j) for n, i in enumerate(rest) for j in rest[n + 1 :]
        ):
            return []
        return pairs

    def possible(self, unit) -> bool:
        """No two atoms overlap or sit impossibly around a shared centre."""
        unit = list(unit)
        radii = np.array([self.radius(i) for i in unit])
        # All pairs in one minimum-image call.
        first, second = np.triu_indices(len(unit), 1)
        members = np.asarray(unit, dtype=int)
        deltas = fractional_minimum_image(
            self.frac[members[second]] - self.frac[members[first]],
            self.lattice,
            self.pbc,
        )
        start = 0
        for n, i in enumerate(unit[:-1]):
            stop = start + len(unit) - n - 1
            distances = np.linalg.norm(deltas[start:stop] @ self.lattice, axis=1)
            start = stop
            limit = CONFIG["CLASH_FRACTION"] * (radii[n] + radii[n + 1 :])
            if np.any(distances < limit):
                return False
        inside = set(unit)
        low, high = CONFIG["RING_ANGLES_DEG"]
        centres = {j for i in unit for j in self.bonded.get(i, ())}
        for centre in centres:
            if self.metal(centre) or not (centre in inside or self.ordered(centre)):
                continue
            arms = sorted(self.bonded[centre] & inside)
            if len(arms) < 2:
                continue
            directions = self.vectors(centre, arms)
            directions /= np.linalg.norm(directions, axis=1)[:, None]
            cosines = np.clip(directions @ directions.T, -1.0, 1.0)
            angles = np.degrees(np.arccos(cosines[np.triu_indices(len(arms), 1)]))
            narrow = angles < CONFIG["IMPOSSIBLE_ANGLE_CENTRE_DEG"]
            if np.any(narrow & ~((angles >= low) & (angles <= high))):
                return False
        return True


def mixed_places(graph, info: DisorderInfo, kept, settled=frozenset()) -> list[str]:
    """Labels of places where ``kept`` holds part of an alternative.

    Only non-hydrogen sites are compared.  Trusted places hold exactly one
    alternative unless something else removed atoms.  Elsewhere several whole
    ones may be there together (the grouping's place was too wide); what is
    reported is atoms that belong to no whole alternative present.  Places with
    ``settled`` sites were chosen by other means and are not looked at.
    """
    kept = {int(i) for i in kept}
    found = []
    for place, _trusted in graph.graph.get("grouping_places", []):
        heavy = [
            {i for i in unit if info.symbols[i] not in _HYDROGEN}
            for unit in place.alternatives
        ]
        if settled and not settled.isdisjoint(set().union(*heavy)):
            continue
        present = kept & set().union(*heavy)
        # One position of a split site stands for the pair.
        for pair in graph.graph.get("split_sites", ()):
            if present & pair:
                present |= pair
        whole = set().union(*(u for u in heavy if u <= present))
        if present not in heavy and (not present or present != whole):
            found.append(str(info.labels[min(set().union(*heavy))]))
    return found


# Guesses of the exclusion graph that a trusted grouping replaces.
_SUPERSEDED = frozenset(
    {"valence", "valence_geometry", "implicit_sp", "symmetry_clash"}
)


def apply_units(graph, info: DisorderInfo, lattice, *, coupled: bool) -> None:
    """Make ``graph`` agree with the trusted places and record the units.

    Atoms of one alternative lose every exclusion between them, alternatives of
    one place exclude each other with all their atoms, and coordination
    guesses between a unit and another place or an ordered atom are dropped
    unless the two atoms overlap.  ``graph.graph["rigid_units"]`` lists the
    atom sets the solver must keep or drop whole.
    """
    graph.graph["rigid_units"] = []
    graph.graph["split_sites"] = []
    graph.graph["grouping_places"] = []
    graph.graph["incomplete_centres"] = ()
    graph.graph["fragments"] = []
    occupancy = np.asarray(info.occupancies, dtype=float)
    if not np.any(occupancy < CONFIG["FULL_OCCUPANCY"]):
        return
    grouping = group_disorder(_with_lattice(info, lattice))
    view = _View(info, lattice, grouping)
    graph.graph["incomplete_centres"] = grouping.incomplete
    graph.graph["grouping_places"] = found = grouping_places(view)
    graph.graph["fragments"] = _ordered_fragments(view)
    # A fragment that its own image completes (negative PART across a symmetry
    # element) is not one alternative per image; SP completion handles it.
    halves = {
        atom
        for pair in graph.graph.get("sp_completion_pairs", ())
        if view.mostly_coincide(*pair)
        for side in pair
        for atom in side
    }
    places = [
        place
        for place, trusted in found
        if trusted and all(halves.isdisjoint(unit) for unit in place.alternatives)
    ]
    unit_of: dict[int, tuple[int, int]] = {}
    whole: set[int] = set()
    for number, place in enumerate(places):
        for alternative, unit in enumerate(place.alternatives):
            unit_of.update(dict.fromkeys(unit, (number, alternative)))
            if view.possible(unit):
                whole.update(unit)

    # A whole alternative needs no half-fragment completion.
    graph.graph["sp_completion_pairs"] = [
        pair
        for pair in graph.graph.get("sp_completion_pairs", ())
        if whole.isdisjoint(pair[0]) and whole.isdisjoint(pair[1])
    ]

    # Every edge once, without a copy of the edge list: a million in a large cell.
    superseded: list[tuple[int, int]] = []
    seen: set[int] = set()
    for u, row in graph.adjacency():
        seen.add(u)
        a, inside = unit_of.get(u), u in whole
        for v, data in row.items():
            if v in seen and v != u:
                continue
            b = unit_of.get(v)
            if a == b:
                if a is not None and inside:
                    superseded.append((u, v))
                continue
            kind = data.get("conflict_type")
            if (
                (a is None) != (b is None)
                and view.full(v if b is None else u)
                and not view.overlap(u, v)
            ):
                # A fully occupied site is in every alternative.
                superseded.append((u, v))
            elif (
                v in view.bonded.get(u, ())
                and (a is None or b is None or a[0] != b[0])
                and all(i in unit_of or view.ordered(i) for i in (u, v))
            ):
                # What the grouping bonds can coexist.
                superseded.append((u, v))
            elif (
                kind in _SUPERSEDED
                and (a is None or b is None or a[0] != b[0])
                and all(i in unit_of or view.ordered(i) for i in (u, v))
                and not view.overlap(u, v)
            ):
                superseded.append((u, v))
    graph.remove_edges_from(superseded)

    # An alternative with one site split by a mirror lists both positions of
    # it.  The pair stays exclusive; the other sites belong together.
    for place in places:
        for unit in place.alternatives:
            if whole.issuperset(unit):
                continue
            pairs = view.split_sites(unit)
            if not pairs:
                continue
            graph.graph["split_sites"].extend(pairs)
            for u, v, kind in list(graph.subgraph(unit).edges(data="conflict_type")):
                if kind in _SUPERSEDED and {u, v} not in pairs:
                    graph.remove_edge(u, v)
            for u, v in pairs:
                add_or_promote_edge(graph, u, v, "alternative")

    for place in places:
        for n, left in enumerate(place.alternatives):
            for right in place.alternatives[n + 1 :]:
                add_or_promote_edges(graph, left, right, "alternative")

    units: dict[object, list[int]] = {}
    for number, place in enumerate(places):
        for alternative, unit in enumerate(place.alternatives):
            if not whole.issuperset(unit):
                continue
            key: object = (number, alternative)
            if coupled and info.disorder_groups[unit[0]] != 0:
                # Symmetry copies of one written group are chosen together.
                site = grouping.sites[unit[0]]
                key = (site.assembly_id, site.alternative_id)
            units.setdefault(key, []).extend(unit)
    graph.graph["rigid_units"] = [sorted(unit) for unit in units.values()]
    trusted = {i for place in places for unit in place.alternatives for i in unit}
    _apply_orientations(graph, info, lattice, trusted)


def _apply_orientations(graph, info: DisorderInfo, lattice, trusted) -> None:
    """Let whole disordered molecules choose one listed orientation each.

    Two sites can coexist only if one orientation holds both.  Sites that
    belong to the same orientations form a rigid unit; a site shared by two
    orientations (on a mirror, say) is a unit of its own.
    """
    listed = listed_geometry(info, lattice)
    for orientations in orientation_places(info, lattice, listed):
        sites = sorted(set().union(*orientations))
        if not trusted.isdisjoint(sites):
            continue
        member: dict[int, frozenset] = {
            i: frozenset(n for n, o in enumerate(orientations) if i in o)
            for i in sites
        }
        excluded = []
        for position, i in enumerate(sites):
            for j in sites[position + 1 :]:
                if member[i] & member[j]:
                    if graph.has_edge(i, j):
                        graph.remove_edge(i, j)
                else:
                    excluded.append((i, j))
        for i, j in excluded:
            add_or_promote_edges(graph, (i,), (j,), "alternative")
        same: dict[frozenset, list[int]] = defaultdict(list)
        for i in sites:
            same[member[i]].append(i)
        inside = set(sites)
        graph.graph["rigid_units"] = [
            unit for unit in graph.graph["rigid_units"] if inside.isdisjoint(unit)
        ] + list(same.values())
        graph.graph["sp_completion_pairs"] = [
            pair
            for pair in graph.graph.get("sp_completion_pairs", ())
            if inside.isdisjoint(pair[0]) and inside.isdisjoint(pair[1])
        ]
        graph.graph["grouping_places"] = [
            (place, sound)
            for place, sound in graph.graph["grouping_places"]
            if all(inside.isdisjoint(unit) for unit in place.alternatives)
        ] + [(Place(tuple(orientations)), True)]
