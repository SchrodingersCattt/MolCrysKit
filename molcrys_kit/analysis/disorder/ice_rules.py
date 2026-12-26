"""Ordering of proton-disordered hydrogen-bond networks under the ice rules.

Ice, clathrate hydrates and water or hydroxyl networks are often refined with
a half-occupied H near *both* ends of every O-H...O contact and no PART labels.
The choices are then linked through the whole network, which the exclusion
graph and independent-set solver cannot express: they resolve each contact but
do not keep the number of H on each donor.

An ordered model of such a network satisfies two rules (Bernal and Fowler;
Pauling):

1. at most one H on each hydrogen bond;
2. every donor keeps its own number of H, the rounded sum of the occupancies
   of the H sites bonded to it (2 for water, 1 for a hydroxyl).

Detection uses element, occupancy and periodic geometry only.  A *site* is a
partially occupied H whose nearest non-H atom is a
fully occupied O, N or F.  Two sites on different donors at a donor-donor
hydrogen-bond distance, with a short H...H distance, share one bond.  Sites
joined by a donor or an exclusion form a network.  A network is ordered here
only when it has a shared bond, PART labels only restate local alternatives and every
donor has a whole number of H; anything else stays with the general solver.

The solver is an exact constraint search (propagation and backtracking, with
a bipartite-flow relaxation that proves most infeasible cases at once).  It
returns only assignments that satisfy both rules, or raises
:class:`IceRuleError`.

Scope: the dipole moment of the cell is neither constrained nor used to rank
solutions, and no energy model is applied.  ``random`` sampling is seeded and
reproducible but is not uniform over the configurations.  Parent symmetry is
not imposed on an ordered network.
"""

from __future__ import annotations

import itertools
import math
import random
import warnings
from dataclasses import dataclass, replace
from typing import Iterator, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np

from ...constants.config import (
    DISORDER_CONFIG,
    ICE_RULE_CONFIG,
    PARTIAL_OCCUPANCY_TOLERANCE,
)
from ...geometry.neighbors import iter_neighbor_images
from .composition_check import CompositionCheck
from .diagnostics import UnresolvedDisorderWarning, check_valence_completeness
from .graph import DisorderGraphBuilder
from .replica_checks import final_contacts
from .info import DisorderInfo
from .provenance import resolve_random_seed
from .solver import DisorderSolver, _symmetry_consistent_failure
from .symmetry_audit import audit_parent_symmetry

_HYDROGEN = ("H", "D", "T")


class IceRuleError(ValueError):
    """No ice-rule-compliant ordering exists, or none was found in budget."""


@dataclass(frozen=True)
class HydrogenBondNetwork:
    """One connected proton-disordered network, by ``DisorderInfo`` indices.

    ``donors[k]`` is the donor of ``sites[k]`` and ``occupancies[k]`` its
    refined occupancy.  ``exclusions`` are pairs of sites that cannot both be
    filled; ``bonds`` is the subset that shares a hydrogen bond.  ``counts``
    lists ``(donor, number of its sites to fill)``.
    """

    sites: Tuple[int, ...]
    donors: Tuple[int, ...]
    occupancies: Tuple[float, ...]
    counts: Tuple[Tuple[int, int], ...]
    bonds: Tuple[Tuple[int, int], ...]
    exclusions: Tuple[Tuple[int, int], ...]
    # Sites on a hydrogen bond that a fully occupied H already holds.
    blocked: Tuple[int, ...] = ()

    def is_valid(self, filled: Sequence[int]) -> bool:
        """Return whether filling exactly ``filled`` obeys the ice rules."""
        chosen = set(filled)
        if not chosen <= set(self.sites) or chosen & set(self.blocked):
            return False
        held = {donor: 0 for donor, _ in self.counts}
        for site, donor in zip(self.sites, self.donors):
            held[donor] += site in chosen
        return all(held[donor] == n for donor, n in self.counts) and not any(
            a in chosen and b in chosen for a, b in self.exclusions
        )


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def _part_conflicts(info, by_donor, neighbours):
    """H sites whose PART belongs to more than the H itself, with the reason.

    PART numbers on H only restate which positions exclude each other, however
    they are written: the geometry says it as well.  They mean more where the
    donor carries partly occupied non-H atoms of the same PART (a disordered
    CH3-OH): its H then comes and goes with them.
    """
    groups = info.disorder_groups
    assemblies = info.assemblies or [""] * len(groups)
    problems = {}
    for donor, sites in by_donor.items():
        tied = {
            (assemblies[j], groups[j])
            for j in neighbours.get(donor, ())
            if groups[j]
            and info.symbols[j] not in _HYDROGEN
            and info.occupancies[j] < 1.0 - PARTIAL_OCCUPANCY_TOLERANCE
        }
        for i in sites:
            if groups[i] and (assemblies[i], groups[i]) in tied:
                problems[i] = "the PART of a donor's H also contains heavy atoms"
    return problems


def _aligned(to_h: np.ndarray, to_partner: np.ndarray, config) -> bool:
    """Whether an H points along the line from its donor to another atom."""
    limit = math.cos(math.radians(config["MAX_HBOND_ANGLE_DEG"]))
    lengths = math.sqrt(to_h.dot(to_h)) * math.sqrt(to_partner.dot(to_partner))
    return float(to_h.dot(to_partner)) >= limit * lengths


def _full_hydrogens(info, positions, lattice, pbc, donors):
    """Fully occupied H on the donor elements: ``(donor, vector to it)`` each."""
    config = ICE_RULE_CONFIG
    full = [
        i
        for i, symbol in enumerate(info.symbols)
        if symbol in _HYDROGEN
        and info.occupancies[i] >= 1.0 - PARTIAL_OCCUPANCY_TOLERANCE
    ]
    if not full or not donors:
        return {}, {}
    atoms = [i for i, s in enumerate(info.symbols) if s in config["DONOR_ELEMENTS"]]
    index = full + atoms
    owner: dict[int, tuple[float, int, np.ndarray]] = {}
    for image in iter_neighbor_images(
        positions[index], lattice, pbc, config["MAX_DONOR_H"]
    ):
        for a, b, sign in ((image.first, image.second, 1), (image.second, image.first, -1)):
            if a < len(full) <= b and image.distance >= config["MIN_DONOR_H"]:
                h = index[a]
                if h not in owner or image.distance < owner[h][0]:
                    step = (
                        positions[index[image.second]]
                        + np.asarray(image.shift) @ lattice
                        - positions[index[image.first]]
                    )
                    owner[h] = (image.distance, index[b], sign * step)
    return (
        {h: donor for h, (_d, donor, _v) in owner.items()},
        {h: v for h, (_d, _donor, v) in owner.items()},
    )


def _blocked_by_full(config, positions, lattice, pbc, donor_of, to_donor, full_of, full_to):
    """Partial H sites whose hydrogen bond a full H of the other end holds."""
    if not full_of or not donor_of:
        return set()
    partial, full = sorted(donor_of), sorted(full_of)
    index = partial + full
    blocked = set()
    reach = max(config["SHARED_BOND_H_H"], config["MAX_ALIGNED_H_H"])
    for image in iter_neighbor_images(positions[index], lattice, pbc, reach):
        a, b, sign = image.first, image.second, 1
        if a >= len(partial):
            a, b, sign = b, a, -1
        if not a < len(partial) <= b:
            continue
        h, other = index[a], index[b]
        if donor_of[h] == full_of[other]:
            # On one donor at an acute angle: one H seen twice.
            u, v = -to_donor[h], -full_to[other]
            limit = math.radians(DISORDER_CONFIG["OCCUPANCY_MIN_SIMULTANEOUS_ANGLE_DEG"])
            if u @ v > math.cos(limit) * np.linalg.norm(u) * np.linalg.norm(v):
                blocked.add(h)
            continue
        step = sign * (
            positions[index[image.second]]
            + np.asarray(image.shift) @ lattice
            - positions[index[image.first]]
        )
        between = step + full_to[other] - to_donor[h]
        length = float(np.linalg.norm(between))
        if config["MIN_DONOR_DONOR"] <= length <= config["MAX_DONOR_DONOR"] and (
            image.distance < config["SHARED_BOND_H_H"]
            or _aligned(-to_donor[h], between, config)
            and _aligned(-full_to[other], -between, config)
        ):
            blocked.add(h)
    return blocked


def find_hydrogen_bond_networks(
    info: DisorderInfo, lattice: np.ndarray
) -> Tuple[List[HydrogenBondNetwork], List[str]]:
    """Return the networks that ice rules can order, and why others were left.

    ``info`` must hold the full unit cell (symmetry already expanded, with
    special-position copies merged), as :func:`scan_cif_disorder` returns it.
    """
    occupancy = np.asarray(info.occupancies, dtype=float)
    partial = occupancy < 1.0 - PARTIAL_OCCUPANCY_TOLERANCE
    hydrogen = np.array([symbol in _HYDROGEN for symbol in info.symbols], dtype=bool)
    if not np.any(partial & hydrogen):
        return [], []

    config = ICE_RULE_CONFIG
    lattice = np.asarray(lattice, dtype=float)
    pbc = getattr(info, "pbc", None)
    pbc = (True, True, True) if pbc is None else pbc
    positions = np.asarray(info.frac_coords, dtype=float) @ lattice
    # The longest contact read below; donor-donor distances are built from
    # the vectors to the donors.
    radius = np.nextafter(
        max(
            config["MAX_DONOR_H"],
            config["SHARED_BOND_H_H"],
            config["CLASH_H_H"],
            config["MAX_ALIGNED_H_H"],
        ),
        np.inf,
    )
    # Every pair used below has a partly occupied H.
    images = list(
        iter_neighbor_images(
            positions, lattice, pbc, radius, involving=partial & hydrogen
        )
    )

    def vector(image) -> np.ndarray:
        """Cartesian vector from ``image.first`` to its partner image."""
        return (
            positions[image.second]
            + np.asarray(image.shift) @ lattice
            - positions[image.first]
        )

    # Donor of each partial H: its nearest non-H atom, if that can donate.
    nearest: dict[int, tuple[float, int, np.ndarray]] = {}
    # Plain lists: a dense cell has many images and NumPy scalars are slow.
    hydrogen, partial = hydrogen.tolist(), partial.tolist()
    low, high = config["MIN_DONOR_H"], config["MAX_DONOR_H"]
    for image in images:
        if not low <= image.distance <= high:
            continue
        for h, other, sign in (
            (image.first, image.second, 1.0),
            (image.second, image.first, -1.0),
        ):
            if not (hydrogen[h] and partial[h]) or hydrogen[other]:
                continue
            if h not in nearest or image.distance < nearest[h][0]:
                nearest[h] = (image.distance, other, sign * vector(image))
    # Heavy atoms beside each donor, to read what a PART is about.
    neighbours: dict[int, set[int]] = {}
    donor_of, to_donor = {}, {}
    for h, (_, donor, offset) in nearest.items():
        if info.symbols[donor] in config["DONOR_ELEMENTS"] and not partial[donor]:
            donor_of[h] = donor
            to_donor[h] = offset

    by_donor: dict[int, list[int]] = {}
    for h in sorted(donor_of):
        by_donor.setdefault(donor_of[h], []).append(h)
    if any(info.disorder_groups[h] for h in donor_of):
        heavy = [i for i, h in enumerate(hydrogen) if not h]
        for donor in by_donor:
            delta = info.frac_coords[heavy] - info.frac_coords[donor]
            delta = delta - np.round(delta) * np.asarray(pbc, dtype=float)
            close = np.linalg.norm(delta @ lattice, axis=1) < config["MAX_DONOR_NEIGHBOUR"]
            neighbours[donor] = {heavy[k] for k in np.flatnonzero(close)} - {donor}

    # Full H of the same donors: they hold their bond, and nothing else can.
    full_of, full_to = _full_hydrogens(info, positions, lattice, pbc, set(by_donor))
    blocked = _blocked_by_full(
        config, positions, lattice, pbc, donor_of, to_donor, full_of, full_to
    )

    bonds, exclusions = set(), set()
    shared_h, clash_h = config["SHARED_BOND_H_H"], config["CLASH_H_H"]
    closest, farthest = config["MIN_DONOR_DONOR"], config["MAX_DONOR_DONOR"]
    for image in images:
        a, b = image.first, image.second
        if a == b or a not in donor_of or b not in donor_of:
            continue
        pair = (min(a, b), max(a, b))
        between = vector(image) + to_donor[b] - to_donor[a]
        # np.linalg.norm of one vector, without its overhead
        if closest <= math.sqrt(between.dot(between)) <= farthest and (
            image.distance < shared_h
            or _aligned(-to_donor[a], between, config)
            and _aligned(-to_donor[b], -between, config)
        ):
            bonds.add(pair)
            exclusions.add(pair)
        if image.distance < clash_h and donor_of[a] != donor_of[b]:
            exclusions.add(pair)
    # Two positions on one donor at an acute angle are alternatives.
    cos_limit = np.cos(
        np.radians(DISORDER_CONFIG["OCCUPANCY_MIN_SIMULTANEOUS_ANGLE_DEG"])
    )
    for group in by_donor.values():
        for a, b in itertools.combinations(group, 2):
            u, v = -to_donor[a], -to_donor[b]
            if u @ v > cos_limit * np.linalg.norm(u) * np.linalg.norm(v):
                exclusions.add((a, b))

    graph = nx.Graph()
    graph.add_nodes_from(sorted(donor_of))
    graph.add_edges_from(sorted(exclusions))
    for group in by_donor.values():
        graph.add_edges_from(zip(group, group[1:]))

    problems = _part_conflicts(info, by_donor, neighbours)
    networks, skipped = [], []
    for component in sorted(nx.connected_components(graph), key=min):
        shared = sorted(p for p in bonds if p[0] in component)
        if not shared and not blocked & component:
            continue
        sites = tuple(sorted(component))
        donors = tuple(donor_of[h] for h in sites)
        reasons = sorted({problems[i] for i in sites if i in problems})
        if reasons:
            skipped.extend(reasons)
            continue
        counts, fractional = [], 0
        for donor in sorted(set(donors)):
            total = float(sum(occupancy[h] for h in by_donor[donor]))
            count = int(round(total))
            if count < 1 or abs(total - count) > config["OCCUPANCY_SUM_TOLERANCE"]:
                fractional += 1
            counts.append((donor, count))
        if fractional:
            skipped.append(
                f"{fractional} donor(s) of a hydrogen-bond network do not have "
                "a whole number of H (occupancies do not add up to an integer)"
            )
            continue
        network = (
            HydrogenBondNetwork(
                sites=sites,
                donors=donors,
                occupancies=tuple(float(occupancy[h]) for h in sites),
                counts=tuple(counts),
                bonds=tuple(shared),
                exclusions=tuple(sorted(p for p in exclusions if p[0] in component)),
                blocked=tuple(sorted(blocked & component)),
            )
        )
        if network.blocked and not _flow_feasible(network):
            skipped.append(
                "fully occupied H already hold bonds that partly occupied H need, "
                "so the file itself puts two H on one hydrogen bond"
            )
            network = replace(network, blocked=())
            if not shared:
                continue
        networks.append(network)
    return networks, skipped


# ---------------------------------------------------------------------------
# Exact solver
# ---------------------------------------------------------------------------


class _OutOfSteps(Exception):
    pass


def _disjoint_groups(network: HydrogenBondNetwork) -> dict[int, int]:
    """Group sites into disjoint excluded pairs, shared bonds first."""
    group: dict[int, int] = {}
    for a, b in (*network.bonds, *network.exclusions):
        if a not in group and b not in group:
            group[a] = group[b] = a
    return {site: group.get(site, site) for site in network.sites}


def _flow_feasible(network: HydrogenBondNetwork) -> bool:
    """Necessary condition from a relaxation of the exclusions.

    Keeping only disjoint excluded pairs leaves a bipartite degree-constrained
    problem.  If its maximum flow cannot give every donor its H, neither can
    the full problem.
    """
    group = _disjoint_groups(network)
    flow = nx.DiGraph()
    flow.add_nodes_from(("source", "sink"))
    for donor, count in network.counts:
        flow.add_edge("source", ("donor", donor), capacity=count)
    for site, donor in zip(network.sites, network.donors):
        if site in network.blocked:
            continue
        bond = ("bond", group[site])
        previous = flow.get_edge_data(("donor", donor), bond, {"capacity": 0})
        flow.add_edge(("donor", donor), bond, capacity=previous["capacity"] + 1)
        flow.add_edge(bond, "sink", capacity=1)
    needed = sum(count for _, count in network.counts)
    return nx.maximum_flow_value(flow, "source", "sink") == needed


def _search(
    network: HydrogenBondNetwork, rng: Optional[random.Random], max_steps: int
) -> Iterator[Tuple[int, ...]]:
    """Yield every valid assignment once, as the filled ``DisorderInfo`` sites.

    Propagation also counts empty bonds: with disjoint exclusive groups, only
    ``groups - H`` of them may stay empty.  In ice that number is zero, so
    every bond must receive an H, which removes nearly all dead ends.

    Depth-first with unit propagation.  Without ``rng`` the order is fixed and
    favours higher occupancy.  ``max_steps`` bounds the decisions spent
    between two successive solutions.
    """
    size = len(network.sites)
    local = {site: k for k, site in enumerate(network.sites)}
    donor_ids = {donor: d for d, (donor, _) in enumerate(network.counts)}
    donor = [donor_ids[value] for value in network.donors]
    need = [count for _, count in network.counts]
    members: list[list[int]] = [[] for _ in need]
    for k, d in enumerate(donor):
        members[d].append(k)
    excluded: list[list[int]] = [[] for _ in range(size)]
    for a, b in network.exclusions:
        excluded[local[a]].append(local[b])
        excluded[local[b]].append(local[a])

    grouping = _disjoint_groups(network)
    group_ids = {g: k for k, g in enumerate(dict.fromkeys(grouping.values()))}
    group_of = [group_ids[grouping[site]] for site in network.sites]
    grouped: list[list[int]] = [[] for _ in group_ids]
    for k, g in enumerate(group_of):
        grouped[g].append(k)
    spare = len(grouped) - sum(need)  # how many groups may stay empty
    zeros = [0] * len(grouped)
    empty = 0

    state: list[Optional[int]] = [None] * size
    filled = [0] * len(need)
    free = [len(group) for group in members]
    trail: list[int] = []

    def forced(d: int) -> list[Tuple[int, int]]:
        missing = need[d] - filled[d]
        if free[d] and missing in (0, free[d]):
            value = int(missing > 0)
            return [(k, value) for k in members[d] if state[k] is None]
        return []

    def last_open(g: int) -> list[Tuple[int, int]]:
        if zeros[g] != len(grouped[g]) - 1:
            return []
        return [(k, 1) for k in grouped[g] if state[k] is None]

    def propagate(queue: list[Tuple[int, int]]) -> bool:
        nonlocal empty
        while queue:
            k, value = queue.pop()
            if state[k] is not None:
                if state[k] != value:
                    return False
                continue
            state[k] = value
            trail.append(k)
            d = donor[k]
            filled[d] += value
            free[d] -= 1
            if value:
                queue.extend((other, 0) for other in excluded[k])
            else:
                g = group_of[k]
                zeros[g] += 1
                if zeros[g] == len(grouped[g]):
                    empty += 1
                    if empty > spare:
                        return False
                    if empty == spare:
                        for other in range(len(grouped)):
                            queue.extend(last_open(other))
                elif empty >= spare:
                    queue.extend(last_open(g))
            if not 0 <= need[d] - filled[d] <= free[d]:
                return False
            queue.extend(forced(d))
        return True

    def undo(mark: int) -> None:
        nonlocal empty
        while len(trail) > mark:
            k = trail.pop()
            filled[donor[k]] -= state[k]
            free[donor[k]] += 1
            if not state[k]:
                g = group_of[k]
                empty -= zeros[g] == len(grouped[g])
                zeros[g] -= 1
            state[k] = None

    def branch() -> Optional[Tuple[int, list[int]]]:
        fewest = min((n for n in free if n), default=0)
        if not fewest:
            return None
        if rng is None:
            d = free.index(fewest)
            k = max(
                (k for k in members[d] if state[k] is None),
                key=lambda k: (network.occupancies[k], -k),
            )
            return k, [1, 0]
        d = rng.choice([d for d, n in enumerate(free) if n == fewest])
        k = rng.choice([k for k in members[d] if state[k] is None])
        first = int(rng.random() < network.occupancies[k])
        return k, [first, 1 - first]

    if any(not 0 <= n <= len(group) for n, group in zip(need, members)):
        return
    if spare < 0:
        return
    start = [(local[site], 0) for site in network.blocked]
    start += [item for d in range(len(need)) for item in forced(d)]
    if not spare:
        start += [item for g in range(len(grouped)) for item in last_open(g)]
    if not propagate(start):
        return

    stack: list[Tuple[int, int, list[int]]] = []
    steps = 0
    while True:
        choice = branch()
        if choice is None:
            yield tuple(network.sites[k] for k in range(size) if state[k])
            steps = 0
        else:
            stack.append((len(trail), *choice))
        while stack:
            mark, k, values = stack[-1]
            undo(mark)
            if not values:
                stack.pop()
                continue
            steps += 1
            if steps > max_steps:
                raise _OutOfSteps
            if propagate([(k, values.pop(0))]):
                break
        else:
            return


def _infeasible(network: HydrogenBondNetwork) -> IceRuleError:
    return IceRuleError(
        f"No ordering of a hydrogen-bond network ({len(network.counts)} donors, "
        f"{len(network.bonds)} shared bonds) satisfies the ice rules (at most "
        "one H per bond, each donor keeps its H count). Check the occupancies "
        "and H positions."
    )


def _over_budget(network: HydrogenBondNetwork, max_steps: int) -> IceRuleError:
    return IceRuleError(
        f"Ice-rule search on a network of {len(network.counts)} donors stopped "
        f"after {max_steps} decisions without finding a further ordering; "
        "feasibility is undetermined."
    )


def _enumerate_network(
    network: HydrogenBondNetwork, limit: int, max_steps: int
) -> List[Tuple[int, ...]]:
    """Return up to ``limit`` solutions in the fixed search order."""
    if not _flow_feasible(network):
        raise _infeasible(network)
    try:
        found = list(itertools.islice(_search(network, None, max_steps), limit))
    except _OutOfSteps:
        raise _over_budget(network, max_steps) from None
    if not found:
        raise _infeasible(network)
    return found


def _random_solution(
    network: HydrogenBondNetwork, rng: random.Random, max_steps: int
) -> Tuple[int, ...]:
    """One randomised solution, restarting when a search order stalls."""
    budget, spent = 10 * len(network.sites) + 100, 0
    while spent < max_steps:
        attempt = min(budget, max_steps - spent)
        try:
            solution = next(_search(network, rng, attempt), None)
        except _OutOfSteps:
            spent += attempt
            budget *= 2
            continue
        if solution is None:
            raise _infeasible(network)
        return solution
    raise _over_budget(network, max_steps)


def solve_networks(
    networks: Sequence[HydrogenBondNetwork],
    method: str = "optimal",
    count: Optional[int] = 1,
    random_seed: Optional[int] = None,
    *,
    max_steps: Optional[int] = None,
) -> List[Tuple[int, ...]]:
    """Return distinct valid fillings of all ``networks`` together.

    ``optimal`` gives one deterministic solution, ``random`` up to ``count``
    seeded samples and ``enumerate`` the solutions in a fixed order (all of
    them, up to the solver cap, when ``count`` is not positive).  Fewer than
    ``count`` are returned when no more exist.
    """
    max_steps = ICE_RULE_CONFIG["MAX_SEARCH_STEPS"] if max_steps is None else max_steps
    cap = DisorderSolver._MAX_ENUMERATED_STRUCTURES
    if method == "optimal":
        count = 1
    elif method == "random":
        count = count or 1
    elif not count or count < 0:
        count = cap + 1

    def product(limit: int) -> Iterator[Tuple[int, ...]]:
        parts = [_enumerate_network(n, limit, max_steps) for n in networks]
        for choice in itertools.product(*parts):
            yield tuple(sorted(itertools.chain.from_iterable(choice)))

    if method != "random":
        solutions = list(itertools.islice(product(count), count))
        if len(solutions) > cap:
            warnings.warn(
                f"More than {cap} ice-rule orderings exist; returning {cap}.",
                UnresolvedDisorderWarning,
                stacklevel=2,
            )
            solutions = solutions[:cap]
    else:
        for network in networks:
            if not _flow_feasible(network):
                raise _infeasible(network)
        rng = random.Random(random_seed)
        solutions, seen, repeats = [], set(), 0
        while len(solutions) < count and repeats < ICE_RULE_CONFIG["MAX_REPEATS"]:
            drawn = tuple(
                sorted(
                    itertools.chain.from_iterable(
                        _random_solution(n, rng, max_steps) for n in networks
                    )
                )
            )
            if drawn in seen:
                repeats += 1
                continue
            repeats = 0
            seen.add(drawn)
            solutions.append(drawn)
        if len(solutions) < count:  # few orderings left: take them in order
            for candidate in product(count):
                if len(solutions) >= count:
                    break
                if candidate not in seen:
                    solutions.append(candidate)

    for solution in solutions:
        chosen = set(solution)
        if not all(n.is_valid(chosen.intersection(n.sites)) for n in networks):
            raise AssertionError("ice-rule solver returned a rule-breaking ordering")
    return solutions


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

_PER_SITE_FIELDS = (
    "labels",
    "symbols",
    "frac_coords",
    "occupancies",
    "disorder_groups",
    "assemblies",
    "sym_op_indices",
    "asym_id",
    "site_symmetry_order",
    "uiso",
    "u_cart",
    "raw_type_symbols",
    "isotopes",
    "site_formal_charges",
    "atom_ids",
    "molecule_ids",
    "source_asu_index",
    "source_asu_fractional",
    "atomic_masses",
)


def _subset(info: DisorderInfo, indices: List[int]) -> DisorderInfo:
    changes = {"formula_moiety": None, "z_value": None}
    for name in _PER_SITE_FIELDS:
        value = getattr(info, name)
        if value is None or len(value) != len(info.labels):
            continue
        if isinstance(value, np.ndarray):
            changes[name] = value[indices]
        else:
            changes[name] = [value[i] for i in indices]
    return replace(info, **changes)


def _coupled_sites(
    info: DisorderInfo,
    lattice: np.ndarray,
    networks: Sequence[HydrogenBondNetwork],
    others: Sequence[int],
) -> List[int]:
    """Other disordered sites too close to a network to be chosen separately."""
    if not others:
        return []
    members = {i for n in networks for i in (*n.sites, *n.donors)}
    indices = sorted(members) + list(others)
    positions = np.asarray(info.frac_coords, dtype=float)[indices] @ lattice
    pbc = (True, True, True) if info.pbc is None else info.pbc
    split = len(members)
    return sorted(
        {
            indices[image.second]
            for image in iter_neighbor_images(
                positions, lattice, pbc, ICE_RULE_CONFIG["SHARED_BOND_H_H"]
            )
            if image.first < split <= image.second
        }
    )


def order_hydrogen_bond_networks(
    info: DisorderInfo,
    lattice: np.ndarray,
    *,
    num_structures: Optional[int],
    method: str,
    random_seed: Optional[int],
    return_kept_indices: bool,
    coupled: bool,
    independent_assemblies: bool,
    strict_formula: bool,
    symmetry_audit: bool,
    symmetry_consistent: bool,
):
    """Order a structure containing proton-disordered networks.

    Returns ``None`` when there is no such network, so the caller continues
    with the general pipeline unchanged.  Otherwise the networks are solved
    under the ice rules and every other site goes to the general solver.
    """
    networks, skipped = find_hydrogen_bond_networks(info, lattice)
    for reason in dict.fromkeys(skipped):
        warnings.warn(
            f"Ice rules not applied: {reason}. The general disorder solver does "
            "not enforce H counts per donor; verify the result.",
            UnresolvedDisorderWarning,
            stacklevel=3,
        )
    if not networks:
        return None
    if method not in ("optimal", "random", "enumerate"):
        raise ValueError(
            f"Unknown method: {method}. Use 'optimal', 'random', or 'enumerate'"
        )

    sites = {i for n in networks for i in n.sites}
    rest = [i for i in range(len(info.labels)) if i not in sites]
    disordered = [
        i
        for i in rest
        if info.occupancies[i] < 1.0 - PARTIAL_OCCUPANCY_TOLERANCE
        or info.disorder_groups[i] != 0
    ]
    if _coupled_sites(info, lattice, networks, disordered):
        warnings.warn(
            "Other disordered sites are within contact distance of a "
            "proton-disordered hydrogen-bond network. Their choices are made "
            "independently of the H ordering; check the result for clashes and "
            "missing or extra H.",
            UnresolvedDisorderWarning,
            stacklevel=3,
        )

    seed = None
    if method == "random":
        seed = random_seed = resolve_random_seed(random_seed)
    has_formula = bool(info.formula_moiety and info.z_value)

    fillings = solve_networks(networks, method, num_structures, random_seed)

    graph = nx.Graph()
    graph.add_nodes_from(range(len(info.labels)))
    others = [rest]
    if disordered:
        reduced = _subset(info, rest)
        builder = DisorderGraphBuilder(
            reduced,
            lattice,
            coupled=coupled,
            independent_assemblies=independent_assemblies,
        )
        reduced_graph = builder.build()
        general = DisorderSolver(reduced, reduced_graph, lattice, coupled=coupled)
        rest_count = num_structures
        if method == "random" and has_formula:
            # The formula is only checked on the full cell below; keep spare
            # choices for the other sites.  The first ones do not change.
            rest_count = max(
                num_structures or 1, DISORDER_CONFIG["FORMULA_FILTER_ENUM_CAP"]
            )
        results = general.solve(
            num_structures=rest_count,
            method=method,
            random_seed=random_seed,
            return_kept_indices=True,
            symmetry_audit=False,
            # The composition is checked below, on the whole structure.
            report_unresolved=False,
        )
        mapped = [tuple(sorted(rest[i] for i in kept)) for _, kept in results]
        others = [list(kept) for kept in dict.fromkeys(mapped)] or [rest]
        graph.add_edges_from(
            (rest[a], rest[b], data) for a, b, data in reduced_graph.edges(data=True)
        )

    if method == "optimal":
        target = 1
    elif method == "random":
        target = num_structures or 1
    elif num_structures and num_structures > 0:
        target = num_structures
    else:
        target = DisorderSolver._MAX_ENUMERATED_STRUCTURES
    if method == "enumerate":
        pairs = itertools.product(range(len(fillings)), range(len(others)))
    else:
        # Vary the network and the rest together first, then fill the product.
        pairs = dict.fromkeys(
            itertools.chain(
                (
                    (k % len(fillings), k % len(others))
                    for k in range(max(len(fillings), len(others)))
                ),
                itertools.product(range(len(fillings)), range(len(others))),
            )
        )
    ordered_pairs = (sorted(set(others[j]).union(fillings[i])) for i, j in pairs)
    candidates = list(itertools.islice(ordered_pairs, target))

    solver = DisorderSolver(info, graph, lattice, coupled=coupled)
    solver._resolved_to_one = frozenset(sites)

    if has_formula and solver._parse_expected_element_totals():
        valid = [c for c in candidates if solver._is_formula_valid(c)]
        if method == "random" and disordered and len(valid) < target:
            more = (c for c in ordered_pairs if solver._is_formula_valid(c))
            valid += list(itertools.islice(more, target - len(valid)))
        if valid:
            candidates = valid
        else:
            message = (
                "No ordered candidate matches the declared formula moiety and Z; "
                "the input formula or disorder metadata may be incomplete or "
                "incorrect."
            )
            if strict_formula:
                raise ValueError(message)
            warnings.warn(message, UnresolvedDisorderWarning, stacklevel=3)
    elif strict_formula:
        raise ValueError(
            "Strict formula validation requires a parseable formula moiety and Z; "
            "verify the declared composition before ordering."
        )

    audits = [None] * len(candidates)
    if symmetry_consistent:
        audits = [audit_parent_symmetry(info, c, lattice) for c in candidates]
        statuses = [audit.respects_parent_group for audit in audits]
        kept_pairs = [
            (c, a)
            for c, a, status in zip(candidates, audits, statuses)
            if status is True
        ]
        if not kept_pairs:
            notes = [n for a in audits for n in a.notes if "not assessed" in n]
            raise ValueError(_symmetry_consistent_failure(statuses, notes))
        candidates, audits = map(list, zip(*kept_pairs))

    replicas = []
    check = CompositionCheck(solver)
    per_replica = []
    geometry = []
    for index, (kept, audit) in enumerate(zip(candidates, audits)):
        provenance = solver._build_provenance(
            kept, method, symmetry_audit=symmetry_audit, prepared_audit=audit
        )
        provenance = replace(
            provenance,
            notes=(
                *provenance.notes,
                "proton-disordered hydrogen-bond network ordered under ice rules; "
                "cell dipole not constrained",
            ),
        )
        if method == "random":
            provenance = replace(
                provenance,
                random_seed=seed,
                replica_index=index,
                requested_count=max(1, num_structures or 1),
            )
        crystal = solver._reconstruct_crystal(kept, disorder_provenance=provenance)
        findings = solver._composition_findings(check, kept, crystal)
        per_replica.append(findings)
        geometry.append(final_contacts(info, lattice, kept))
        solver._record_findings(crystal, findings, geometry=geometry[-1])
        for issue in check_valence_completeness(crystal, info):
            warnings.warn(
                f"Valence-completeness check: {issue}",
                UnresolvedDisorderWarning,
                stacklevel=3,
            )
        replicas.append((crystal, kept) if return_kept_indices else crystal)
    solver._warn_unresolved(per_replica, [], geometry=geometry)
    return replicas
