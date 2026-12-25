"""Choose the partly occupied sites of the whole cell in one integer program.

The cleanup passes repair one selection step by step.  Here the conflict graph,
the number of images of each asymmetric-unit row that its occupancy asks for,
the element totals and the bonds the CIF lists are solved together.  In order
of weight: every row keeps the floor or the ceiling of ``occupancy x images``;
the elements add up to the formula (else to the nearest integer); among such
roundings the one closest to the occupancies is taken.

A solution is only a candidate: it goes through the same cleanup and checks as
every other, and replaces a current structure only when it has strictly fewer
resolver faults, or as few with every count right where the current one has a
row or element total off (see :func:`improve`).

Needs :func:`scipy.optimize.milp` (SciPy 1.10).  Without it nothing is proposed
and the step-by-step structure stands; where the program would have been used,
that is warned about and noted in the provenance.  All limits count work, not
time.  Reaching one is noted in the provenance (:func:`notes`).
"""

from __future__ import annotations

from types import SimpleNamespace

import networkx as nx
import numpy as np

from ...constants.config import DISORDER_GROUPING_CONFIG as CONFIG
from .balance import _alone
from .composition_check import RESOLVER, finding_size
from .orientations import geometry_findings, listed_geometry
from .replica_checks import connectivity_findings

# A row at least this occupied is a whole site and is not chosen.
_FULL = 0.999
# Beyond these sizes the program is not attempted: it rarely ends in time.
_MAX_SITES = 3000
_MAX_CONSTRAINTS = 40_000
# Cost of one image too many or too few, of a listed bond broken, and the
# (much smaller) gain of each occupied site.
_HEAVY_COST, _H_COST, _BREAK_COST, _SITE_GAIN = 4.0, 1.0, 3.0, 1e-3
# Extra cost of each image beyond the floor or ceiling of its row, and the cost
# of each atom an element total is off.
_HEAVY_OFF_COST, _H_OFF_COST, _ELEMENT_COST, _H_ELEMENT_COST = 8.0, 2.0, 2.0, 0.5
# A sum of occupancies this close to an integer is that integer.
_EXACT = 0.05
# Rows of one bond: occupancies this close, and images at the listed length.
_SAME_OCCUPANCY_TOL, _BOND_LENGTH_TOL = 0.02, 0.05
# Work limit of one solve.  No limit is a time: a result must not depend on how
# fast or how busy the machine is.
_NODE_LIMIT = 2000
# Two non-H atoms closer than this are not two atoms of one configuration.
_OVERLAP_A = 0.9
# Candidates that improve nothing before no more are asked for.
_PATIENCE = 2

_UNUSED = "whole-cell program not used, the step-by-step structure stands"
_UNCHECKED = "not checked whether the conflicts leave room for every row"
_NO_SCIPY = (
    "The whole-cell program needs SciPy 1.10 or newer (scipy.optimize.milp), which "
    "is not installed; the step-by-step structure is returned, and with SciPy the "
    "result may differ."
)


def _solver_backend():
    try:
        import scipy
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csr_array
    except ImportError:
        return None
    if [int(part) for part in scipy.__version__.split(".")[:2]] < [1, 10]:
        # 1.9 has ``milp`` but ignores ``node_limit``.
        return None
    return milp, LinearConstraint, Bounds, csr_array


def _note(solver, text: str, *, warn: bool = False) -> None:
    """Say in the provenance (and, if ``warn``, aloud) that the program was not used."""
    found = getattr(solver, "_whole_cell_notes", None)
    if found is None:
        found = solver._whole_cell_notes = {}
    found[text] = found.get(text, False) or warn


def notes(solver) -> tuple[list[str], list[str]]:
    """``(to warn about, for the provenance only)`` since the last call."""
    found = getattr(solver, "_whole_cell_notes", None) or {}
    solver._whole_cell_notes = {}
    return (
        [text for text, warn in found.items() if warn],
        [text for text, warn in found.items() if not warn],
    )


def _reason(result) -> str:
    # Status 1 is "iteration or time limit"; the nodes are the only limit set.
    return (
        f"more than {_NODE_LIMIT} branch-and-bound nodes"
        if result.status == 1
        else str(result.message)
    )


def _cliques(edges) -> list[list[int]]:
    """Cliques that together hold every edge; at most one site of each is kept."""
    graph = nx.Graph(edges)
    covered: set[tuple[int, int]] = set()
    found = []
    for u, v in edges:
        if (u, v) in covered:
            continue
        clique = [u, v]
        common = set(graph[u]) & set(graph[v])
        while common:
            w = min(common)
            clique.append(w)
            common &= set(graph[w])
        covered.update((a, b) for a in clique for b in clique)
        found.append(clique)
    return found


def _row_of(info, site: int) -> int:
    """The asymmetric-unit row of a site; its own row where none is recorded."""
    rows = info.asym_id
    return rows[site] if rows and site < len(rows) else -1 - site


def _image_rows(info) -> dict[int, list[int]]:
    rows: dict[int, list[int]] = {}
    for site in range(len(info.occupancies)):
        rows.setdefault(_row_of(info, site), []).append(site)
    return rows


def lone_sites(info, graph) -> set[int]:
    """Partly occupied sites of rows that nothing competes with.

    There is no choice to make for them: they are kept, and their counts are
    not held to the occupancy.
    """
    lone: set[int] = set()
    for sites in _image_rows(info).values():
        if not any(a in graph and graph.degree(a) for a in sites):
            lone.update(a for a in sites if 0 < info.occupancies[a] < _FULL)
    return lone


def rows_off(info, kept, lone=frozenset()) -> int:
    """Rows of the CIF that hold a whole image more or less than listed."""
    had = set(kept)
    return sum(
        abs(
            sum(site in had for site in sites)
            - sum(info.occupancies[site] for site in sites)
        )
        > _FULL
        for sites in _image_rows(info).values()
        if not lone.issuperset(sites)
    )


def element_aims(solver, lone=None) -> dict[str, tuple[float, float]]:
    """``(aim, sum)`` of the partly occupied sites of each element.

    The aim is what the formula leaves for them, where that is within an atom
    of their occupancy sum, else the nearest integer to that sum.
    """
    info = solver.info
    if lone is None:
        lone = lone_sites(info, solver.graph)
    stated = solver._parse_expected_element_totals() or {}
    totals: dict[str, float] = {}
    fixed: dict[str, int] = {}
    for site, (symbol, x) in enumerate(zip(info.symbols, info.occupancies)):
        if x < _FULL and site not in lone:
            totals[symbol] = totals.get(symbol, 0.0) + x
        else:
            fixed[symbol] = fixed.get(symbol, 0) + 1
    aims = {}
    for symbol, total in totals.items():
        declared = stated.get(symbol, 0) - fixed.get(symbol, 0)
        near = declared if abs(declared - total) < 1.0 else round(total)
        aims[symbol] = (near, total)
    return aims


def shared_sites(solver) -> frozenset[int]:
    """Sites of the rows that trade a position with a row of another element.

    Only here does a row left empty or doubled count against a structure.
    Elsewhere the images of a row are one choice of orientation, which the
    conflict graph, an assembly or a decision may take whole.
    """
    cached = getattr(solver, "_shared_sites", None)
    if cached is not None:
        return cached
    info = solver.info
    symbols, occupancy = info.symbols, info.occupancies
    # Rows of a written assembly are tied by it.
    partial = [
        i
        for i, x in enumerate(occupancy)
        if x < _FULL and not (i < len(info.assemblies) and info.assemblies[i])
    ]
    hit: set = set()
    seen: set[int] = set()
    for i in partial:
        if i in seen:
            continue
        distances = solver._minimum_image_distances(i, partial)
        sites = [j for j, d in zip(partial, distances) if d < CONFIG["SAME_PLACE_A"]]
        seen.update(sites)
        if len({symbols[j] for j in sites}) > 1 and (
            abs(sum(occupancy[j] for j in sites) - 1.0)
            <= CONFIG["CONSERVATION_TOLERANCE"]
            and _alone(solver, sites)
        ):
            hit.update(_row_of(info, j) for j in sites)
    solver._shared_sites = frozenset(
        site for site in partial if _row_of(info, site) in hit
    )
    return solver._shared_sites


def elements_off(solver, kept, only=None) -> int:
    """Atoms by which the non-H element totals miss their aims.

    ``only`` limits the elements to those named.
    """
    info = solver.info
    lone = lone_sites(info, solver.graph)
    had: dict[str, int] = {}
    for site in kept:
        if info.occupancies[site] < _FULL and site not in lone:
            symbol = info.symbols[site]
            had[symbol] = had.get(symbol, 0) + 1
    return int(
        sum(
            abs(had.get(symbol, 0) - aim)
            for symbol, (aim, _total) in element_aims(solver).items()
            if symbol not in ("H", "D") and (only is None or symbol in only)
        )
    )


def _counts_off(solver, kept) -> int:
    """Rows and element totals missed where elements share positions."""
    shared = shared_sites(solver)
    if not shared:
        return 0
    info = solver.info
    lone = lone_sites(info, solver.graph)
    others = frozenset(range(len(info.symbols))) - shared
    return rows_off(info, kept, lone | others) + elements_off(
        solver, kept, {info.symbols[i] for i in shared}
    )


def sampled_counts(solver, rng, lone=None) -> dict[int, int]:
    """A rounding of each partial row, drawn by its fraction.

    Every row gets the floor or the ceiling of ``occupancy x images``, and each
    element the number of ceilings that reaches its aim (systematic sampling in
    proportion to the fractions).  Where the aim differs from the occupancy sum
    the expected counts cannot equal the occupancies; they stay in proportion.
    """
    info = solver.info
    if lone is None:
        lone = lone_sites(info, solver.graph)
    by_element: dict[str, list] = {}
    for row, sites in sorted(_image_rows(info).items()):
        partial = [
            a for a in sites if info.occupancies[a] < _FULL and a not in lone
        ]
        if partial:
            total = float(sum(info.occupancies[a] for a in partial))
            by_element.setdefault(info.symbols[partial[0]], []).append((row, total))
    aims = element_aims(solver, lone)
    counts = {}
    for symbol in sorted(by_element):
        entries = by_element[symbol]
        rng.shuffle(entries)
        fractions = []
        for row, total in entries:
            near = round(total)
            whole = near if abs(total - near) <= _EXACT else int(total)
            counts[row] = whole
            fraction = total - whole
            fractions.append(fraction if abs(fraction) > _EXACT else 0.0)
        extra = int(aims[symbol][0]) - sum(counts[row] for row, _total in entries)
        left = sum(fractions)
        extra = min(max(extra, 0), sum(f > 0 for f in fractions))
        if not extra:
            continue
        offset, reached = rng.random(), 0.0
        taken = 0
        for (row, _total), fraction in zip(entries, fractions):
            before, reached = reached, reached + fraction * extra / left
            if int(reached + offset + 1e-9) > int(before + offset + 1e-9):
                counts[row] += 1
                taken += 1
            if taken == extra:
                break
    return counts


def graph_shortfall(solver) -> list[tuple[str, int, int]]:
    """Rows that no selection the conflicts allow can fill.

    Every row of partly occupied sites should keep at least the floor of
    ``occupancy x images``.  This finds, from the conflicts alone, the fewest
    images by which the rows must miss that, as ``(label, images kept,
    floor)``.  Empty when they can all be kept, or when that was not decided.
    """
    cached = getattr(solver, "_graph_shortfall", None)
    if cached is not None:
        return cached
    solver._graph_shortfall = found = []
    backend = _solver_backend()
    info = solver.info
    occupancy = info.occupancies
    sites = [i for i, x in enumerate(occupancy) if 0 < x < _FULL]
    if backend is None or not 0 < len(sites) <= _MAX_SITES:
        return found
    milp, constraint, bounds, csr_array = backend
    column = {site: n for n, site in enumerate(sites)}
    edges = [(u, v) for u, v in solver.graph.edges() if u in column and v in column]
    rows: dict[int, list[int]] = {}
    for site in sites:
        rows.setdefault(_row_of(info, site), []).append(site)
    floors = [
        (members, int(sum(occupancy[a] for a in members) + _EXACT))
        for members in rows.values()
    ]
    floors = [(members, floor) for members, floor in floors if floor > 0]
    if not edges:
        return found
    # Sites that exclude exactly the same sites (the atoms of one alternative)
    # share a variable, "any of these is kept", that carries their conflicts.
    neighbours: dict[int, set[int]] = {}
    for u, v in edges:
        neighbours.setdefault(u, set()).add(v)
        neighbours.setdefault(v, set()).add(u)
    alike: dict[frozenset[int], list[int]] = {}
    for site in sorted(neighbours):
        alike.setdefault(frozenset(neighbours[site]), []).append(site)
    first = {site: group[0] for group in alike.values() for site in group}
    cliques = _cliques(sorted({tuple(sorted((first[u], first[v]))) for u, v in edges}))
    n, m = len(sites), len(floors)
    shared = {
        group[0]: n + m + k
        for k, group in enumerate(g for g in alike.values() if len(g) > 1)
    }
    excluded = [[(shared.get(a, column[a]), 1.0) for a in clique] for clique in cliques]
    excluded += [
        [(column[a], 1.0), (shared[group[0]], -1.0)]
        for group in alike.values()
        if len(group) > 1
        for a in group
    ]
    if len(excluded) + m > _MAX_CONSTRAINTS:
        _note(solver, f"{_UNCHECKED}: {len(excluded) + m} constraints")
        return found
    data, row_of, col_of = [], [], []
    low = [-np.inf] * len(excluded) + [floor for _members, floor in floors]
    high = [1.0] * len(cliques) + [0.0] * (len(excluded) - len(cliques))
    high += [np.inf] * m
    for q, terms in enumerate(excluded):
        data += [value for _col, value in terms]
        row_of += [q] * len(terms)
        col_of += [col for col, _value in terms]
    for k, (members, _floor) in enumerate(floors):
        data += [1.0] * (len(members) + 1)
        row_of += [len(excluded) + k] * (len(members) + 1)
        col_of += [*(column[a] for a in members), n + k]
    size = n + m + len(shared)
    matrix = csr_array((data, (row_of, col_of)), shape=(len(low), size))
    result = milp(
        np.r_[np.zeros(n), np.ones(m), np.zeros(len(shared))],
        constraints=[constraint(matrix, low, high)],
        integrality=np.r_[np.ones(n), np.zeros(size - n)],
        bounds=bounds(0, np.r_[np.ones(n), np.full(m, np.inf), np.ones(len(shared))]),
        options=dict(node_limit=_NODE_LIMIT),
    )
    if result.status != 0:
        _note(solver, f"{_UNCHECKED}: {_reason(result)}")
        return found
    for k, (members, floor) in enumerate(floors):
        missing = int(round(result.x[n + k]))
        if missing > 0:
            label = str(info.labels[members[0]]).rsplit("_", 1)[0]
            found.append((label, floor - missing, floor))
    return found


class Program:
    """The integer program of one solver's graph, at the given coordinates.

    A partly occupied site of a row that excludes nothing is kept, unless
    ``thin``: then it is chosen by its occupancy like any other.
    """

    def __init__(self, solver, thin: bool = False) -> None:
        self.solver = solver
        info, graph = solver.info, solver.graph
        occupancy = info.occupancies
        self.sites = [i for i, x in enumerate(occupancy) if x < _FULL]
        self.whole = [i for i, x in enumerate(occupancy) if x >= _FULL]
        self.backend = _solver_backend()
        if len(self.sites) > _MAX_SITES:
            _note(solver, f"{_UNUSED}: {len(self.sites)} partly occupied sites")
        if self.backend is None or not 0 < len(self.sites) <= _MAX_SITES:
            self.backend = None
            return
        # Sites without an alternative are kept like whole ones.
        lone = self.lone = frozenset() if thin else lone_sites(info, graph)
        self.sites = [a for a in self.sites if a not in lone]
        self.whole = sorted([*self.whole, *lone])
        if not self.sites:
            self.backend = None
            return
        column = {site: n for n, site in enumerate(self.sites)}
        rows: dict[int, list[int]] = {}
        for site in self.sites:
            rows.setdefault(_row_of(info, site), []).append(site)

        edges = [(u, v) for u, v in graph.edges() if u in column and v in column]
        bonds = self._listed_bonds(solver, rows)
        n, m, k = len(self.sites), len(rows), len(bonds)
        symbols = info.symbols
        elements: dict[str, list[int]] = {}
        for site in self.sites:
            elements.setdefault(symbols[site], []).append(site)
        e = len(elements)
        # sites, row deviations (+, -), broken bonds, row excess (+, -),
        # element deviations (+, -)
        excess, total_off = n + 2 * m + k, n + 4 * m + k
        self.size = total_off + 2 * e

        data, row_of, col_of, low, high = [], [], [], [], []

        def constrain(terms, lower, upper) -> None:
            for col, value in terms:
                row_of.append(len(low))
                col_of.append(col)
                data.append(value)
            low.append(lower)
            high.append(upper)

        # At most one site of every clique of conflicts.
        for clique in _cliques(edges):
            constrain([(column[a], 1.0) for a in clique], -np.inf, 1.0)
        # Each row keeps as many images as its occupancy says, or pays for it,
        # and pays much more for leaving the floor and ceiling of that.
        self.row_ids = sorted(rows)
        self.target_rows = []
        for q, row in enumerate(self.row_ids):
            target = float(sum(occupancy[a] for a in rows[row]))
            if abs(target - round(target)) <= _EXACT:
                floor = ceiling = round(target)
            else:
                floor, ceiling = int(target), int(target) + 1
            terms = [(column[a], 1.0) for a in rows[row]]
            self.target_rows.append(len(low))
            constrain(terms + [(n + q, -1.0), (n + m + q, 1.0)], target, target)
            off = [(excess + q, -1.0), (excess + m + q, 1.0)]
            constrain(terms + off, floor, ceiling)
        # Each element adds up to the formula, else to its occupancies.
        aims = element_aims(solver, lone)
        for q, symbol in enumerate(sorted(elements)):
            aim = aims[symbol][0]
            terms = [(column[a], 1.0) for a in elements[symbol]]
            terms += [(total_off + q, -1.0), (total_off + e + q, 1.0)]
            constrain(terms, aim, aim)
        # ``coupled`` copies of one written group are chosen together.
        if solver._coupled:
            for first, other in self._coupled_sites(info, rows):
                constrain([(column[first], 1.0), (column[other], -1.0)], 0.0, 0.0)
        # Both ends of a listed bond, or neither.
        for q, (a, b) in enumerate(bonds):
            broken = (n + 2 * m + q, -1.0)
            constrain([(column[a], 1.0), (column[b], -1.0), broken], -np.inf, 0.0)
            constrain([(column[b], 1.0), (column[a], -1.0), broken], -np.inf, 0.0)

        if len(low) > _MAX_CONSTRAINTS:
            _note(solver, f"{_UNUSED}: {len(low)} constraints")
            self.backend = None
            return
        _milp, _constraint, _bounds, csr_array = self.backend
        matrix = csr_array((data, (row_of, col_of)), shape=(len(low), self.size))
        self.rows = (matrix, np.array(low), np.array(high))

        light = [symbols[rows[row][0]] in ("H", "D") for row in self.row_ids]
        cost = [_H_COST if h else _HEAVY_COST for h in light]
        off = [_H_OFF_COST if h else _HEAVY_OFF_COST for h in light]
        per_element = [
            _H_ELEMENT_COST if s in ("H", "D") else _ELEMENT_COST
            for s in sorted(elements)
        ]
        self.cost = np.r_[
            [-_SITE_GAIN * occupancy[a] for a in self.sites],
            cost,
            cost,
            np.full(k, _BREAK_COST),
            off,
            off,
            per_element,
            per_element,
        ]
        # Whole sites are kept whatever the graph says about them (a CIF can
        # list PARTs at occupancy one); real overlaps are left to the checks.
        upper = np.r_[
            np.ones(n),
            np.full(2 * m, np.inf),
            # A listed bond is never broken: whole molecules come before the
            # rounding of rows and element totals.
            np.zeros(k),
            np.full(2 * m + 2 * e, np.inf),
        ]
        # A row of occupancy zero is in no configuration.
        for a in self.sites:
            if occupancy[a] <= 0:
                upper[column[a]] = 0.0
        self.upper = upper
        self.integrality = np.r_[np.ones(n), np.zeros(self.size - n)]

    @staticmethod
    def _coupled_sites(info, rows):
        """Pairs of images of one row in one positive PART of an assembly."""
        assemblies, groups = info.assemblies, info.disorder_groups
        for sites in rows.values():
            written = [
                a
                for a in sites
                if a < len(assemblies) and assemblies[a] and groups[a] > 0
            ]
            for other in written[1:]:
                yield written[0], other

    @staticmethod
    def _listed_bonds(solver, rows) -> list[tuple[int, int]]:
        """Pairs of sites that a bond of the CIF joins, where that is unique."""
        info = solver.info
        listed = listed_geometry(info, solver.lattice)
        if not listed:
            return []
        occupancy, frac = info.occupancies, info.frac_coords
        pairs = []
        for (a, b), length in listed.bonds.items():
            if not (a < b and a in rows and b in rows):
                continue
            if abs(occupancy[rows[a][0]] - occupancy[rows[b][0]]) >= _SAME_OCCUPANCY_TOL:
                continue
            others = rows[b]
            for site in rows[a]:
                vectors = solver._mic_fractional(frac[others] - frac[site])
                distances = np.linalg.norm(vectors @ solver.lattice, axis=1)
                near = np.flatnonzero(np.abs(distances - length) < _BOND_LENGTH_TOL)
                if len(near) == 1:
                    pairs.append((site, others[near[0]]))
        return pairs

    def solve(
        self, prefer=None, rng=None, exclude=(), counts=None
    ) -> list[int] | None:
        """One selection (whole sites included), or ``None`` if none is found.

        ``prefer`` are sites to choose among equally good solutions, with
        ``rng`` perturbing the ties; ``exclude`` are selections already had;
        ``counts`` replaces the images aimed at for each row.
        """
        if self.backend is None:
            return None
        milp, constraint, bounds, csr_array = self.backend
        n = len(self.sites)
        cost = self.cost.copy()
        if prefer is not None:
            chosen = set(prefer)
            cost[:n] -= _SITE_GAIN * np.array([a in chosen for a in self.sites])
        if rng is not None:
            cost[:n] -= 0.1 * _SITE_GAIN * np.array([rng.random() for _ in range(n)])
        matrix, low, high = self.rows
        if counts:
            low, high = low.copy(), high.copy()
            for index, row in zip(self.target_rows, self.row_ids):
                if row in counts:
                    low[index] = high[index] = counts[row]
        constraints = [constraint(matrix, low, high)]
        for selection in exclude:
            had = set(selection)
            signs = np.array([1.0 if a in had else -1.0 for a in self.sites])
            cut = csr_array((signs, (np.zeros(n, int), np.arange(n))), (1, self.size))
            constraints.append(constraint(cut, -np.inf, np.sum(signs > 0) - 1.0))
        result = milp(
            cost,
            constraints=constraints,
            integrality=self.integrality,
            bounds=bounds(0.0, self.upper),
            options=dict(node_limit=_NODE_LIMIT, mip_rel_gap=1e-4),
        )
        if result.status != 0:
            # Infeasible with the bonds whole, or out of nodes: an unproven
            # solution is not used, the step-by-step structure stands.
            if result.status != 2:
                _note(self.solver, f"{_UNUSED}: {_reason(result)}")
            return None
        taken = [a for a, x in zip(self.sites, result.x[:n]) if x > 0.5]
        return sorted(self.whole + taken)


class _Judge:
    """What the checks say against a cleaned selection at its coordinates."""

    def __init__(self, solver, check, base_coords, split=True) -> None:
        self.solver, self.check, self.base = solver, check, base_coords
        self.split = split
        self.listed = listed_geometry(solver.info, solver.lattice)
        info = solver.info
        rows: dict[int, list[int]] = {}
        for site, x in enumerate(info.occupancies):
            if x < _FULL:
                rows.setdefault(_row_of(info, site), []).append(site)
        self.bonds = Program._listed_bonds(solver, rows)

    def __call__(self, kept, coords) -> SimpleNamespace:
        solver = self.solver
        info = solver.info
        saved, info.frac_coords = info.frac_coords, coords
        faults, mixed, _from_cif = solver._departures(
            kept, self.check, split=self.split
        )
        distorted = geometry_findings(
            info, solver.lattice, self.listed, self.base, kept
        ) + connectivity_findings(info, solver.lattice, coords, kept)
        had = set(kept)
        partial = 0
        if self.check.declared:
            partial = sum(
                finding["count"]
                for finding in self.check.molecule_findings(
                    SimpleNamespace(molecules=solver._ordered_molecules(kept))
                )
                if finding.get("missing")
            )
        result = SimpleNamespace(
            broken=sum((a in had) != (b in had) for a, b in self.bonds),
            partial=partial,
            faults=faults,
            mixed=mixed,
            geometry=len(distorted),
            formula=not solver._is_formula_valid(kept),
            clash=solver._has_too_close_contact(kept),
            overlaps=self._overlaps(kept, coords),
            counts=_counts_off(solver, kept),
            atoms=sorted(solver.info.symbols[i] for i in kept),
            reported=sum(
                finding_size(f)
                for f in self.check.findings(kept) + self.check.mixed_findings(kept)
                if f["cause"] == RESOLVER
            ),
        )
        info.frac_coords = saved
        return result

    def _overlaps(self, kept, coords) -> int:
        """Pairs of non-H atoms nearly on top of each other."""
        symbols = self.solver.info.symbols
        heavy = [i for i in kept if symbols[i] not in ("H", "D")]
        first, second = np.triu_indices(len(heavy), 1)
        if not len(first):
            return 0
        frac = coords[heavy]
        distances = self.solver._distances_within(
            frac[first] - frac[second], _OVERLAP_A
        )
        return int(np.sum(distances < _OVERLAP_A))


def _better(new, old) -> bool:
    """Fewer resolver faults or the counts made right, and nothing else worse.

    Counts alone only move atoms between rows: the cell keeps its composition.
    """
    fewer = new.faults < old.faults
    counted = (
        new.faults <= old.faults
        and new.mixed <= old.mixed
        and new.counts == 0 < old.counts
        and new.atoms == old.atoms
    )
    return (
        (fewer or counted)
        and new.geometry <= old.geometry
        and new.formula <= old.formula
        and new.clash <= old.clash
        and new.overlaps <= old.overlaps
        and new.broken <= old.broken
        and new.partial <= old.partial
    )


def _as_good(new, best) -> bool:
    """No worse than ``best`` in anything the checks count."""
    return all(
        getattr(new, name) <= getattr(best, name)
        for name in ("faults", "mixed", "geometry", "formula", "clash", "reported")
    )


class _Candidates:
    """Solutions of the program, cleaned, checked and compared with one old one."""

    def __init__(self, solver, check, base_coords, split, old_entry, counts, thin=False) -> None:
        self.solver, self.base = solver, base_coords
        self.judge = _Judge(solver, check, base_coords, split)
        self.old = self.judge(*old_entry)
        self.old.counts = counts
        self.program = Program(solver, thin)
        self.seen: set = set()
        self.faults = np.inf

    def take(self, **options):
        """``(raw, entry)`` of one solve; ``entry`` only if new and better."""
        solver, info = self.solver, self.solver.info
        raw = self.program.solve(**options)
        if raw is None:
            return None, None
        saved = info.frac_coords
        info.frac_coords = self.base.copy()
        kept = sorted(solver._postprocess_independent_set(raw))
        coords = info.frac_coords.copy()
        key = solver._state_key(kept)
        entry = None
        if key not in self.seen:
            self.seen.add(key)
            judged = self.judge(kept, coords)
            if _better(judged, self.old):
                entry, self.faults = (kept, coords), judged.faults
        info.frac_coords = saved
        return raw, entry


def improve(
    solver,
    check,
    current: list,
    base_coords,
    *,
    method: str = "optimal",
    prefer=None,
    rng=None,
    split: bool = True,
):
    """``current`` with structures of the integer program where they are better.

    ``current`` lists ``(kept, coords)`` of the step-by-step path, all of one
    rank; returns the list to use instead, or ``None`` to keep it.  A solution
    is better with strictly fewer resolver faults, or with as few and every row
    and non-H element count right where the replaced structure has one off.

    * ``optimal``: the optimum of the program replaces the one structure.
    * ``random``: entry by entry, so that a shorter list stays a prefix of a
      longer one.  Each is replaced by a solution of its own, drawn with
      ``rng`` (rounding of the rows and ties) close to ``prefer()``.  Where
      the program has fewer faults, one that cannot be replaced is dropped.
    * ``enumerate``: for fewer faults, the list is taken from the program with
      earlier solutions excluded; for counts, only the first entry changes and
      the others must keep its element totals.
    """
    if check is None or not current:
        return None
    info = solver.info
    off = [_counts_off(solver, kept) for kept, _coords in current]
    # Most structures have no fault: leave them before the dearer checks.
    saved = info.frac_coords
    info.frac_coords = current[0][1]
    faults = solver._departures(current[0][0], check, split=split)[0]
    info.frac_coords = saved
    if faults <= 0 and not (any(off) if method == "random" else off[0]):
        return None
    if _solver_backend() is None:
        _note(solver, _NO_SCIPY, warn=True)
        return None
    found = _Candidates(solver, check, base_coords, split, current[0], max(off))
    raw, optimum = found.take()
    # The graph says nothing of a lone partial site, so the program above keeps
    # every image.  Where faults remain, let their occupancy decide as well.
    if found.faults > 0 and lone_sites(info, solver.graph):
        thinned = _Candidates(
            solver, check, base_coords, split, current[0], max(off), thin=True
        )
        other = thinned.take()
        if other[1] is not None and thinned.faults < found.faults:
            found, (raw, optimum) = thinned, other
    # If the optimum itself does not do better, variations are not worth it.
    if optimum is None:
        return None
    fewer = found.judge(*optimum).faults < found.old.faults
    if method == "optimal":
        return [optimum]
    if method == "enumerate":
        return _enumerated(solver, found, current, raw, optimum, fewer)

    wanted = [n for n, bad in enumerate(off) if fewer or bad]
    chosen = list(current)
    keys = {solver._state_key(kept) for n, (kept, _c) in enumerate(chosen) if n not in wanted}
    found.seen = set(keys)
    misses, spare = 0, optimum
    best = found.judge(*optimum)
    for n in wanted:
        entry = None
        while entry is None and misses < _PATIENCE:
            drawn, entry = found.take(
                prefer=prefer(), rng=rng, counts=sampled_counts(solver, rng, found.program.lone)
            )
            # One list holds structures of one quality: none below the optimum.
            if entry and fewer and not _as_good(found.judge(*entry), best):
                entry = None
            misses = 0 if entry else misses + 1
            if drawn is None:
                misses = _PATIENCE
        if entry is None and spare is not None:
            if solver._state_key(spare[0]) not in keys:
                entry = spare
            spare = None
        if entry is not None:
            keys.add(solver._state_key(entry[0]))
            chosen[n] = entry
        elif fewer:
            # Never list a structure with more faults beside one with fewer.
            chosen[n] = None
    chosen = [entry for entry in chosen if entry is not None]
    return chosen if chosen != current else None


def _enumerated(solver, found, current, raw, optimum, fewer) -> list:
    """The ``enumerate`` part of :func:`improve`."""
    if not fewer:
        totals = solver._selected_element_totals(optimum[0])
        key = solver._state_key(optimum[0])
        return [optimum] + [
            (kept, coords)
            for kept, coords in current[1:]
            if solver._state_key(kept) != key
            and solver._selected_element_totals(kept) == totals
        ]
    chosen, had, misses = [optimum], [raw], 0
    totals = solver._selected_element_totals(optimum[0])
    while len(chosen) < len(current) and misses < _PATIENCE:
        raw, entry = found.take(exclude=had)
        if raw is None:
            break
        had.append(raw)
        if entry and solver._selected_element_totals(entry[0]) == totals:
            chosen.append(entry)
            misses = 0
        else:
            misses += 1
    return chosen
