"""Hold a selection to what the CIF occupancies say it must contain.

Both steps use the two relations every refinement obeys and no element list:
a cell holds the occupancy sum of each element, and an atom at ``centre``
keeps ``sum(occupancy of its ligands) / occupancy(centre)`` of them.  Neither
step overrides an occupancy preference or touches a selection that already
obeys the relation.
"""

from __future__ import annotations

import re
from collections import Counter
from itertools import combinations
from math import ceil, comb

import networkx as nx
import numpy as np

from ...constants import get_atomic_radius, has_atomic_radius, is_metal_element
from ...constants.config import DISORDER_GROUPING_CONFIG as CONFIG
from ..formula_moiety import parse_moiety_string
from .split_centres import split_faults

# Two alternatives are equally occupied within this (occupancies are printed
# to two or more decimals).
_TIE = 0.01
_FULL = 0.999


def _integer(value: float):
    count = round(value)
    return count if abs(value - count) <= CONFIG["CONSERVATION_TOLERANCE"] else None


def cell_count(occupancies):
    """Atoms per cell a list of occupancies fixes, or ``None``.

    Each printed occupancy is uncertain by half its last digit (at least two
    decimals).  Where these add up to half an atom or more the sum fixes no
    integer; otherwise it must lie within them, or within the tolerance, of one.
    """
    uncertainty = 0.0
    for value in occupancies:
        if value < _FULL:
            digits = next((k for k in (2, 3, 4) if abs(round(value, k) - value) < 1e-9), 6)
            uncertainty += 0.5 * 10.0**-digits
    if uncertainty >= 0.5:
        return None
    total = float(sum(occupancies))
    count = round(total)
    tolerance = max(uncertainty, CONFIG["CONSERVATION_TOLERANCE"])
    return count if abs(total - count) <= tolerance else None


class SiteContacts:
    """Each site's neighbours at one set of positions, found when first asked.

    Every cleanup step asks the same questions about the same sites, for every
    draw.
    """

    def __init__(self, solver) -> None:
        self.solver = solver
        symbols = solver.info.symbols
        self.everything = np.arange(len(symbols))
        self.radius = np.array(
            [
                get_atomic_radius(s) if has_atomic_radius(s) else 0.5
                for s in symbols
            ]
        )
        self._bonded: dict[int, dict[int, float]] = {}
        self._overlapping: dict[int, frozenset[int]] = {}
        self._thresholds: dict[str, np.ndarray] = {}
        #: see :func:`_least_repulsive`
        self.shells: dict[tuple, list[list[int]]] = {}

    def bonded(self, i: int) -> dict[int, float]:
        """``{j: distance}`` of the sites bonded to ``i``, in input order."""
        found = self._bonded.get(i)
        if found is None:
            solver = self.solver
            symbol = solver.info.symbols[i]
            limits = self._thresholds.get(symbol)
            if limits is None:
                limits = self._thresholds[symbol] = np.array(
                    [solver._bond_threshold(i, j) for j in self.everything]
                )
            distances = solver._minimum_image_distances(i, self.everything)
            near = np.flatnonzero((distances > 0.1) & (distances < limits))
            found = self._bonded[i] = dict(
                zip(near.tolist(), distances[near].tolist())
            )
        return found

    def overlapping(self, i: int) -> frozenset[int]:
        """The sites too close to ``i`` to be there with it (``i`` included)."""
        found = self._overlapping.get(i)
        if found is None:
            distances = self.solver._minimum_image_distances(i, self.everything)
            limits = CONFIG["CLASH_FRACTION"] * (self.radius[i] + self.radius)
            found = self._overlapping[i] = frozenset(
                np.flatnonzero(distances < limits).tolist()
            )
        return found


class _Targets:
    """Integer counts the occupancies fix: per element, and per ordered centre."""

    def __init__(self, solver, atoms):
        info = solver.info
        self.symbols = info.symbols
        # Positions of split centres (:func:`~.split_centres.split_centres`);
        # only ``random`` asks for them, so ``optimal`` is not touched.
        self.split: list = []
        # Substitutional sites are counted by entity, not over the cell
        # (:mod:`~.substitution`).
        plan = getattr(solver, "substitution_plan", None)
        self.apart = frozenset(plan.sites) if plan else frozenset()
        heavy = [
            i
            for i, s in enumerate(self.symbols)
            if s not in ("H", "D") and i not in self.apart
        ]
        sites: dict[str, list[float]] = {}
        for i in heavy:
            sites.setdefault(self.symbols[i], []).append(info.occupancies[i])
        self.cell = {s: n for s, v in sites.items() if (n := cell_count(v)) is not None}
        # Where the declared formula disagrees with the occupancies, the
        # formula wins and the occupancy sum fixes nothing.
        stated = solver._parse_expected_element_totals()
        if stated:
            self.cell = {s: n for s, n in self.cell.items() if stated.get(s, n) == n}
        # The same sum over one molecule: a half N at both ends of a molecule
        # is one N in each, not two in every other one.
        self.molecules = []
        for fragment in solver.graph.graph.get("fragments", ()):
            by_symbol: dict[str, list[int]] = {}
            for i in fragment:
                if self.symbols[i] not in ("H", "D") and i not in self.apart:
                    by_symbol.setdefault(self.symbols[i], []).append(i)
            for members in by_symbol.values():
                values = [info.occupancies[i] for i in members]
                if min(values) < _FULL and (n := cell_count(values)) is not None:
                    self.molecules.append((set(members), n))
        if plan:
            self.molecules.extend((set(sites), n) for sites, n in plan.constraints)
        # Ordered centres that hold a partial site of the atoms in question.
        self.centres = []
        partial = [i for i in heavy if info.occupancies[i] < _FULL]
        asked = set(atoms)
        contacts = solver._site_contacts()
        among = set(partial)
        for centre in heavy:
            if info.occupancies[centre] < _FULL:
                continue
            near = [j for j in contacts.bonded(centre) if j in among]
            if not asked.intersection(near):
                continue
            expected: dict[str, float] = {}
            for j in near:
                expected[self.symbols[j]] = (
                    expected.get(self.symbols[j], 0.0) + info.occupancies[j]
                )
            for symbol, value in expected.items():
                count = _integer(value)
                if count is not None:
                    members = {j for j in near if self.symbols[j] == symbol}
                    self.centres.append((members, count))

    def deviation(self, selected: set[int]) -> int:
        counts: dict[str, int] = {}
        for i in selected - self.apart:
            counts[self.symbols[i]] = counts.get(self.symbols[i], 0) + 1
        total = sum(abs(counts.get(s, 0) - n) for s, n in self.cell.items())
        # Molecules weigh double: correcting one of two complementary molecules
        # first moves the cell away from its own sum.
        total += 2 * sum(abs(len(m & selected) - n) for m, n in self.molecules)
        total += sum(abs(len(m & selected) - n) for m, n in self.centres)
        return total + split_faults(self.split, selected)


def count_targets(solver, atoms):
    """The counts one ``solve`` holds its draws to, computed once."""
    return _Targets(solver, atoms)


def holds_counts(solver, selected) -> bool:
    """Whether the selection already has every count the occupancies fix."""
    partial = [i for i, x in enumerate(solver.info.occupancies) if x < _FULL]
    return not _Targets(solver, partial).deviation(set(selected))


def conserve_elements(
    solver, selected, component_alternatives, *, rng=None, targets=None
) -> list[int]:
    """Among equally occupied alternatives, take those the element sums ask for.

    Symmetry copies and assemblies that the exclusion graph leaves independent
    are otherwise all resolved alike, so that a half NO / half CN ligand pair
    comes out as two NO.  An alternative replaces the chosen one only when its
    non-H atoms have the same mean occupancy and the deviation from the cell
    and per-centre counts strictly falls.

    With ``rng`` the decisions are visited in random order and the replacement
    is drawn by occupancy among those that improve, so that random draws are
    repaired without all ending in one state.  ``targets`` saves recomputing
    the counts for every draw.
    """
    occupancy = solver.info.occupancies
    symbols = solver.info.symbols
    atoms = {a for alts in component_alternatives for atoms, _w in alts for a in atoms}
    targets = targets or _Targets(solver, atoms)
    order = list(range(len(component_alternatives)))
    chosen = set(selected)
    best = targets.deviation(chosen)

    def mean(members):
        values = [occupancy[i] for i in members if symbols[i] not in ("H", "D")]
        return sum(values) / len(values) if values else None

    while best:
        improved = False
        if rng:
            rng.shuffle(order)
        for index in order:
            alternatives = component_alternatives[index]
            own = {a for members, _w in alternatives for a in members}
            current = chosen & own
            better = []
            for members, weight in alternatives:
                new = set(members)
                old_occ, new_occ = mean(current - new), mean(new - current)
                # The first selection is greedy: an alternative that also holds
                # more occupancy than the chosen one is no worse by occupancy.
                fuller = sum(occupancy[i] for i in new) > sum(
                    occupancy[i] for i in current
                ) + _TIE
                if not fuller and (
                    old_occ is None
                    or new_occ is None
                    or abs(old_occ - new_occ) > _TIE
                ):
                    continue
                trial = (chosen - current) | new
                score = targets.deviation(trial)
                if score < best:
                    better.append((score, weight, trial))
                    if not rng:
                        break
            if better:
                pick = better[0]
                if rng:
                    lowest = min(score for score, _w, _t in better)
                    better = [b for b in better if b[0] == lowest]
                    pick = rng.choices(better, [max(b[1], 1e-9) for b in better])[0]
                best, chosen, improved = pick[0], pick[2], True
                if not rng:
                    break
        if not improved:
            break
    if chosen == set(selected):
        return list(selected)
    return sorted(chosen)


def complete_hydrogens(solver, selected) -> list[int]:
    """Give each partly occupied H shell the number of H its occupancies state.

    Disordered H on a special position are listed as more sites than the atom
    holds, and pairwise exclusions alone can stop one or two short (NH4 on an
    inversion centre kept two).  Where the count falls short of
    ``sum(occupancy H) / occupancy(centre)``, take that many sites with the
    lowest sum of 1/r among them, no two closer in angle than two atoms on one
    centre can be.
    """
    info = solver.info
    symbols = info.symbols
    occupancy = info.occupancies
    chosen = set(selected)
    hydrogens = [i for i, s in enumerate(symbols) if s in ("H", "D")]
    partial = [i for i in hydrogens if occupancy[i] < _FULL]
    if not partial:
        return list(selected)
    heavy = [i for i in chosen if symbols[i] not in ("H", "D")]
    contacts = solver._site_contacts()
    shells: dict[int, list[int]] = {}
    owners: dict[int, int] = {}
    for centre in heavy:
        if is_metal_element(symbols[centre]):
            continue
        near = [j for j in contacts.bonded(centre) if symbols[j] in ("H", "D")]
        if any(occupancy[j] < _FULL for j in near):
            shells[centre] = near
            for j in near:
                owners[j] = owners.get(j, 0) + 1
    changed = False
    for centre, shell in sorted(shells.items()):
        if any(owners[j] > 1 for j in shell) or occupancy[centre] <= 0:
            continue
        count = _integer(sum(occupancy[j] for j in shell) / occupancy[centre])
        kept = chosen.intersection(shell)
        fixed = [j for j in shell if occupancy[j] >= _FULL and j in chosen]
        free = [j for j in shell if occupancy[j] < _FULL]
        # Only ever adds: H occupancies are the least reliable numbers in a
        # CIF, and too low a sum must not strip an ammonium of its H.
        if count is None or len(kept) >= count:
            continue
        need = count - len(fixed)
        if not 0 <= need <= len(free) or comb(len(free), need) > CONFIG[
            "CONFIGURATION_LIMIT"
        ]:
            continue
        members = fixed + free
        best = min(
            _least_repulsive(contacts, centre, tuple(members), len(fixed), need),
            # Among equally spread sets, stay closest to the selection.
            key=lambda rows: (-len(kept & {members[r] for r in rows}), rows),
            default=None,
        )
        if best is not None:
            chosen = (chosen - set(shell)) | {members[r] for r in best}
            changed = True
    if not changed:
        return list(selected)
    # The shells must also bring the cell nearer to its H occupancy sum; a
    # shell whose occupancies are mislisted would otherwise move it away.
    stated = sum(occupancy[i] for i in hydrogens)
    before = sum(1 for i in set(selected) if symbols[i] in ("H", "D"))
    after = sum(1 for i in chosen if symbols[i] in ("H", "D"))
    return sorted(chosen) if abs(after - stated) < abs(before - stated) else list(selected)


def _least_repulsive(contacts, centre, members, fixed, need) -> list[list[int]]:
    """Rows of ``members`` tied for the lowest sum of 1/r around ``centre``.

    The first ``fixed`` members are in every set, with ``need`` of the others.
    Sets with two sites closer in angle than atoms can be are not listed.  The
    answer does not depend on the draw, so it is kept with the positions.
    """
    key = (centre, members, fixed, need)
    tied = contacts.shells.get(key)
    if tied is not None:
        return tied
    solver = contacts.solver
    frac = solver.info.frac_coords
    vectors = solver._mic_fractional(frac[list(members)] - frac[centre]) @ (
        solver.lattice
    )
    unit = vectors / np.linalg.norm(vectors, axis=1)[:, None]
    cosine = unit @ unit.T
    gap = np.linalg.norm(vectors[:, None] - vectors[None], axis=2)
    limit = np.cos(np.radians(CONFIG["IMPOSSIBLE_ANGLE_CENTRE_DEG"]))
    lowest = None
    tied = contacts.shells[key] = []
    for pick in combinations(range(fixed, len(members)), need):
        rows = [*range(fixed), *pick]
        pairs = list(combinations(rows, 2))
        if any(cosine[a, b] > limit for a, b in pairs):
            continue
        energy = round(sum(1.0 / gap[a, b] for a, b in pairs), 3)
        if lowest is None or energy < lowest:
            lowest = energy
            tied.clear()
        if energy == lowest:
            tied.append(rows)
    return tied


def _filled_positions(solver, partial) -> list[list[int]]:
    """Places that two elements fill between them, at the current positions."""
    # Kept per set of coordinates where the solver has such a store.
    rows = getattr(solver, "_contact_rows", dict)()
    found = rows.get("filled")
    if found is None:
        symbols = solver.info.symbols
        occupancy = solver.info.occupancies
        among = np.asarray(partial)
        found = rows["filled"] = []
        seen: set[int] = set()
        for i in partial:
            if i in seen:
                continue
            distances = solver._minimum_image_distances(i, among)
            sites = among[distances < CONFIG["SAME_PLACE_A"]].tolist()
            seen.update(sites)
            if (
                len({symbols[j] for j in sites}) > 1
                and abs(sum(occupancy[j] for j in sites) - 1.0)
                <= CONFIG["CONSERVATION_TOLERANCE"]
            ):
                found.append(sites)
    return found


def fill_shared_positions(solver, selected) -> list[int]:
    """One atom on every position that two elements fill between them.

    Where the occupancies of different elements on one position add up to one,
    every configuration has one of them there (N of an ammine or O of a water).
    A position left empty gets the element that the atom it is bound to, then
    the cell, still lacks.
    """
    info = solver.info
    symbols = info.symbols
    occupancy = info.occupancies
    heavy = [i for i, s in enumerate(symbols) if s not in ("H", "D")]
    partial = [i for i in heavy if occupancy[i] < _FULL]
    chosen = set(selected)
    positions = [
        sites for sites in _filled_positions(solver, partial)
        if not chosen.intersection(sites)
    ]
    if not positions:
        return _share_positions(solver, selected, partial)

    def bound(i):
        distances = solver._minimum_image_distances(i, heavy)
        return [
            j
            for j, d in zip(heavy, distances)
            if 0.1 < d < solver._bond_threshold(i, j)
        ]

    cell = {
        s: sum(occupancy[j] for j in heavy if symbols[j] == s)
        for s in {symbols[j] for p in positions for j in p}
    }
    held = {s: sum(symbols[j] == s for j in chosen) for s in cell}
    for sites in positions:
        anchors = [k for k in bound(sites[0]) if occupancy[k] >= _FULL]
        shells = [bound(k) for k in anchors]

        def lack(j):
            symbol = symbols[j]
            local = sum(
                sum(occupancy[n] for n in shell if symbols[n] == symbol)
                - sum(symbols[n] == symbol for n in chosen.intersection(shell))
                for shell in shells
            )
            return (round(local, 3), round(cell[symbol] - held[symbol], 3), occupancy[j], -j)

        pick = max(sites, key=lack)
        chosen.add(pick)
        held[symbols[pick]] += 1
    return _share_positions(solver, sorted(chosen), partial)


def _alone(solver, sites) -> bool:
    """Whether a shared position changes its element without its neighbours.

    Inside a disordered group (BF4 and ClO4 on one position) the species of
    the positions go together, so one atom of it cannot be exchanged.
    """
    occupancy = solver.info.occupancies
    contacts = solver._site_contacts()
    return all(
        occupancy[j] >= _FULL or j in sites or solver.info.symbols[j] in ("H", "D")
        for i in sites
        for j in contacts.bonded(i)
    )


def _share_positions(solver, selected, partial) -> list[int]:
    """Divide positions that elements share so that each gets its sum.

    Every image of a mixed position is resolved alike, so Al 0.75 / Fe 0.25 on
    four positions comes out as four Al.  A position changes its element only
    while the cell holds at least one atom too many of one and one too few of
    the other.
    """
    # A composition the decision model was asked for is kept as asked.
    if getattr(solver, "_keeps_assignment", False):
        return list(selected)
    info = solver.info
    symbols = info.symbols
    occupancy = info.occupancies
    chosen = set(selected)
    positions, seen = [], set()
    # Substitutional sites were chosen by entity (:mod:`~.substitution`).
    plan = getattr(solver, "substitution_plan", None)
    if plan:
        seen.update(plan.sites)
        partial = [i for i in partial if i not in plan.sites]
    for i in partial:
        if i in seen:
            continue
        distances = solver._minimum_image_distances(i, partial)
        sites = [j for j, d in zip(partial, distances) if d < CONFIG["SAME_PLACE_A"]]
        seen.update(sites)
        if (
            len({symbols[j] for j in sites}) > 1
            and len(chosen.intersection(sites)) == 1
            and abs(sum(occupancy[j] for j in sites) - 1.0)
            <= CONFIG["CONSERVATION_TOLERANCE"]
            and _alone(solver, sites)
        ):
            positions.append(sites)
    if not positions:
        return list(selected)
    names = {symbols[j] for p in positions for j in p}
    excess = {
        s: sum(symbols[j] == s for j in chosen)
        - sum(o for name, o in zip(symbols, occupancy) if name == s)
        for s in names
    }
    for sites in positions:
        (held,) = chosen.intersection(sites)
        lacking = min(sites, key=lambda j: (excess[symbols[j]], j))
        give, take = symbols[held], symbols[lacking]
        # A whole atom each way: a fraction leaves the majority in place.
        whole = 1.0 - CONFIG["CONSERVATION_TOLERANCE"]
        if excess[give] >= whole and excess[take] <= -whole:
            chosen.remove(held)
            chosen.add(lacking)
            excess[give] -= 1
            excess[take] += 1
    return sorted(chosen)


def complete_ligands(solver, selected) -> list[int]:
    """Give each centre the number of terminal ligands its occupancies state.

    An orientation need not exist as a set of equally occupied sites (a rotor
    refined site by site, a ligand shared between symmetry images), and pairwise
    exclusions then leave a centre with fewer or more neighbours than any
    configuration has.  A kept non-metal centre holds
    ``sum(occupancy ligand) / occupancy(centre positions)`` of them.  Where the
    count differs, take that many of its sites with no impossible angle, those
    occupied most like the centre first, then the lowest sum of 1/r.  Only
    terminal ligands qualify: non-H sites with no H and no neighbour outside the
    shell.
    """
    info = solver.info
    symbols = info.symbols
    occupancy = info.occupancies
    heavy = [i for i, s in enumerate(symbols) if s not in ("H", "D")]
    if all(occupancy[i] >= _FULL for i in heavy):
        return list(selected)
    chosen = set(selected)
    contacts = solver._site_contacts()
    near = contacts.bonded

    def overlap(i, j):
        return j in contacts.overlapping(i)

    stated: dict[str, int] = {}
    for symbol in {symbols[i] for i in heavy}:
        values = [occupancy[i] for i in heavy if symbols[i] == symbol]
        if (total := cell_count(values)) is not None:
            stated[symbol] = total

    def off(selection):
        held = Counter(symbols[i] for i in selection)
        return sum(abs(held[s] - n) for s, n in stated.items())

    # A partial site none of whose neighbours was chosen is left over from an
    # alternative that is not there.  It goes while the cell holds more of its
    # element than the occupancies add up to.
    excess = {
        symbol: sum(symbols[i] == symbol for i in chosen) - n
        for symbol, n in stated.items()
    }
    for i in sorted(chosen.intersection(heavy), key=lambda i: (occupancy[i], -i)):
        if occupancy[i] >= _FULL or excess.get(symbols[i], 0) <= 0:
            continue
        around = [j for j in near(i) if symbols[j] not in ("H", "D")]
        around = [j for j in around if not overlap(i, j)]
        if around and not chosen.intersection(around):
            chosen.discard(i)
            excess[symbols[i]] -= 1

    for centre in sorted(chosen.intersection(heavy)):
        if centre not in chosen or is_metal_element(symbols[centre]):
            continue
        def another(p, j):
            # A partial site on top of a partial centre is another position of
            # that centre, not its ligand.
            both = max(occupancy[p], occupancy[j]) < _FULL
            return both and overlap(p, j)

        # A metal the group is bound to is not one of its ligands to choose.
        ligands = [
            j
            for j in near(centre)
            if symbols[j] not in ("H", "D")
            and not is_metal_element(symbols[j])
            and not another(centre, j)
        ]
        if all(occupancy[j] >= _FULL for j in ligands):
            continue
        # Positions of a split centre hold the ligands between them.  Overlap
        # is not transitive, so follow it: a count over some of the positions
        # would give them the ligands of the others too (ClO3 as ClO6).
        positions, reached = [centre], {centre}
        for p in positions:
            if occupancy[p] >= _FULL:
                continue
            for j in sorted(contacts.overlapping(p)):
                if (
                    j not in reached
                    and symbols[j] == symbols[centre]
                    and occupancy[j] < _FULL
                ):
                    reached.add(j)
                    positions.append(j)
        total = float(sum(occupancy[j] for j in positions))
        pool = sorted(
            {
                j
                for p in positions
                for j in near(p)
                if symbols[j] not in ("H", "D")
                and not is_metal_element(symbols[j])
                and not another(p, j)
            }
        )
        if total <= 0 or total > 1 + CONFIG["CONSERVATION_TOLERANCE"]:
            continue
        count = _integer(sum(occupancy[j] for j in pool) / total)
        kept = chosen.intersection(ligands)
        # Where the occupancies also fix each element (an SCN read from either
        # end), the ligands must have those too.
        shares: dict[str, float] = {}
        for j in pool:
            shares[symbols[j]] = shares.get(symbols[j], 0.0) + occupancy[j] / total
        wanted = {e: _integer(v) for e, v in shares.items()}
        if None in wanted.values() or sum(wanted.values()) != count:
            wanted = None
        if count is None or (
            len(kept) == count
            and (
                wanted is None
                or all(sum(symbols[j] == e for j in kept) == n for e, n in wanted.items())
            )
        ):
            continue
        inside = set(pool) | set(positions)
        if any(
            (symbols[k] in ("H", "D"))
            or (k not in inside and not is_metal_element(symbols[k]) and not overlap(k, j))
            for j in ligands
            for k in near(j)
        ):
            continue
        if len(positions) > 1:
            # Which ligand goes with which position of a split centre is known
            # only where the occupancies say it.
            ligands_here = [
                j
                for j in ligands
                if abs(occupancy[j] - occupancy[centre]) <= CONFIG["OCCUPANCY_TOLERANCE"]
            ]
            if len(ligands_here) < count:
                continue
        else:
            ligands_here = ligands
        others = [k for k in chosen if k not in inside and symbols[k] not in ("H", "D")]
        others = set(others)
        sites = [j for j in ligands_here if contacts.overlapping(j).isdisjoint(others)]
        best = _pick_ligands(solver, centre, sites, count, wanted, kept)
        if best is None:
            continue
        trial = (chosen - set(ligands)) | set(best)
        # A centre whose own occupancy is listed too low (DAC-4: half of the
        # Cl its O belong to) asks for ligands the cell does not hold.
        if off(trial) <= off(chosen):
            chosen = trial
    if chosen == set(selected):
        return list(selected)
    return sorted(chosen)


def _pick_ligands(solver, centre, sites, count, wanted, kept):
    """``count`` of ``sites`` around ``centre`` that can be there together."""
    info = solver.info
    occupancy = info.occupancies
    if count < 1 or count > len(sites):
        return None
    mismatch = {j: abs(float(occupancy[j] - occupancy[centre])) for j in sites}
    sites = sorted(sites, key=lambda j: (round(mismatch[j], 3), j))
    vectors = solver._mic_fractional(
        info.frac_coords[sites] - info.frac_coords[centre]
    ) @ solver.lattice
    unit = vectors / np.linalg.norm(vectors, axis=1)[:, None]
    cosine = unit @ unit.T
    gap = np.linalg.norm(vectors[:, None] - vectors[None], axis=2)
    for angle in (CONFIG["MIN_ANGLE_CENTRE_DEG"], CONFIG["IMPOSSIBLE_ANGLE_CENTRE_DEG"]):
        limit = np.cos(np.radians(angle))
        fits = (cosine < limit) & (gap > 0.1)
        best: list = [(np.inf,), None]
        budget = [CONFIG["CONFIGURATION_LIMIT"] * 5]

        def search(start, rows, miss, energy):
            budget[0] -= 1
            if budget[0] < 0:
                return
            need = count - len(rows)
            if not need:
                if wanted is not None and any(
                    sum(info.symbols[sites[r]] == e for r in rows) != n
                    for e, n in wanted.items()
                ):
                    return
                score = (
                    round(miss, 2),
                    round(energy, 3),
                    -len(kept & {sites[r] for r in rows}),
                )
                if score < best[0]:
                    best[0], best[1] = score, [sites[r] for r in rows]
                return
            for n in range(start, len(sites) - need + 1):
                # Sites are in order of mismatch: none later can do better.
                if round(miss + need * mismatch[sites[n]], 2) > best[0][0]:
                    return
                if all(fits[n, r] for r in rows):
                    search(
                        n + 1,
                        [*rows, n],
                        miss + mismatch[sites[n]],
                        energy + sum(1.0 / gap[n, r] for r in rows),
                    )

        search(0, [], 0.0, 0.0)
        if best[1] is not None:
            return best[1]
    return None


def thin_vacancies(solver, selected) -> list[int]:
    """Leave empty as many positions of a partly vacant species as are vacant.

    Positions of an ion or solvent that exclude nothing are all chosen, so a
    cell can hold more of them than their occupancies add up to.  Whole
    molecules made only of partial sites go, first those whose images exceed the
    occupancy of the listed atom most, then the least occupied and most crowded,
    while every non-H element in them is in excess of both the
    occupancy sum and the declared formula.
    """
    info = solver.info
    symbols = info.symbols
    occupancy = info.occupancies
    values: dict[str, list[float]] = {}
    for i, s in enumerate(symbols):
        if s not in ("H", "D"):
            values.setdefault(s, []).append(occupancy[i])
    chosen = set(selected)
    stated = solver._parse_expected_element_totals() or {}
    excess: dict[str, int] = {}
    for symbol, sites in values.items():
        # Rounded up: never fewer than the occupancies occupy.
        target = ceil(float(sum(sites)) - CONFIG["CONSERVATION_TOLERANCE"])
        said = stated.get(symbol, 0)
        # ``stated`` rounds 0.61(CHCl3) up to one molecule; where the unrounded
        # moiety is the occupancy sum, that sum is what the file states.
        if said > target and _moiety_is(info, symbol, float(sum(sites))):
            said = 0
        target = max(target, said, _formula_sum(info, symbol))
        excess[symbol] = sum(symbols[i] == symbol for i in chosen) - target
    if not any(n > 0 for n in excess.values()):
        return list(selected)

    order = sorted(chosen)
    bonded = nx.Graph()
    bonded.add_nodes_from(order)
    for n, i in enumerate(order):
        rest = np.asarray(order[n + 1 :], dtype=int)
        if len(rest):
            distances = solver._minimum_image_distances(i, rest)
            near = rest[distances < solver._bond_limits(i)[rest]]
            bonded.add_edges_from((i, j) for j in near.tolist())
    molecules = [
        sorted(part)
        for part in nx.connected_components(bonded)
        if all(occupancy[i] < _FULL for i in part)
        and not _shares_a_position(solver, part)
    ]
    # The occupancy of a listed atom also says how many of its images are there.
    orbit = info.asym_id if len(info.asym_id or ()) == len(symbols) else info.labels
    surplus: dict = {}
    for i, name in enumerate(orbit):
        surplus[name] = surplus.get(name, 0.0) + (i in chosen) - occupancy[i]
    among = np.asarray(order, dtype=int)
    to_all: dict[int, np.ndarray] = {}  # distances to ``order``, per site
    while True:
        best = None
        for part in molecules:
            held: dict[str, int] = {}
            for i in part:
                if symbols[i] not in ("H", "D"):
                    held[symbols[i]] = held.get(symbols[i], 0) + 1
            if not held or any(excess.get(s, 0) < n for s, n in held.items()):
                continue
            others = chosen.difference(part)
            among_others = np.fromiter(
                (i in others and symbols[i] not in ("H", "D") for i in order),
                dtype=bool,
                count=len(order),
            )
            crowding = 0
            for i in part:
                if symbols[i] in ("H", "D") or not among_others.any():
                    continue
                if i not in to_all:
                    with np.errstate(divide="ignore"):
                        to_all[i] = 1.0 / solver._all_distances(i, among)
                crowding += float(np.sum(to_all[i][among_others]))
            key = (
                -round(float(np.mean([surplus[orbit[i]] for i in part])), 3),
                round(float(np.mean([occupancy[i] for i in part])), 3),
                -round(crowding, 6),
                part,
            )
            if best is None or key < best[0]:
                best = (key, part, held)
        if best is None:
            break
        _key, part, held = best
        molecules.remove(part)
        chosen.difference_update(part)
        for s, n in held.items():
            excess[s] -= n
        for i in part:
            surplus[orbit[i]] -= 1
    return sorted(chosen) if chosen != set(selected) else list(selected)


def _formula_sum(info, symbol) -> int:
    """Atoms of ``symbol`` per cell by ``_chemical_formula_sum`` x Z, or 0."""
    text = info.formula_sum
    if not text or not info.z_value:
        return 0
    found = re.findall(rf"(?<![A-Za-z]){symbol}(?![a-z])([0-9.]*)", text)
    total = sum(float(n or 1) for n in found) * info.z_value
    return round(total) if _integer(total) is not None else 0


def _moiety_is(info, symbol, total: float) -> bool:
    """Whether the unrounded moiety times Z gives ``total`` atoms of ``symbol``."""
    fragments = parse_moiety_string(info.formula_moiety or "")
    if not fragments or not info.z_value:
        return False
    exact = info.z_value * sum(
        f.multiplier * f.composition.get(symbol, 0.0) for f in fragments
    )
    return abs(exact - total) <= max(CONFIG["CONSERVATION_TOLERANCE"], 0.005 * total)


def _shares_a_position(solver, part) -> bool:
    """Whether another element sits where an atom of ``part`` does.

    Such a site is one side of a substitution, not a vacancy: how many of each
    are there is a choice between them.
    """
    symbols = solver.info.symbols
    own = {symbols[i] for i in part} | {"H", "D"}
    # An element of the molecule itself overlapping is another orientation of it.
    contacts = solver._site_contacts()
    return any(
        symbols[j] not in own
        for i in part
        if symbols[i] not in ("H", "D")
        for j in contacts.overlapping(i)
    )


def surplus_hydrogens(solver, selected) -> tuple[list[int], list[int]]:
    """Drop H where the replica holds more than the cell's occupancy sum.

    Partly occupied H without a competitor (half an NH on each of four
    ions) excludes nothing, so every site survives.  The cell holds the H sum
    of the occupancies, and each carrier atom ``sum(occupancy H) /
    occupancy(carrier)``; take the surplus from the molecules furthest above
    their own sum.  Nothing is touched where the H occupancies cannot be added
    up or contradict the formula.  Returns the new selection and the H kept on
    the atoms one was taken from.
    """
    info = solver.info
    symbols = info.symbols
    occupancy = info.occupancies
    unchanged = list(selected), []
    hydrogens = [i for i, s in enumerate(symbols) if s in ("H", "D")]
    if all(occupancy[i] >= _FULL for i in hydrogens):
        return unchanged
    chosen = set(selected)
    total = float(sum(occupancy[i] for i in hydrogens))
    stated = solver._parse_expected_element_totals()
    if stated and ("H" in stated or "D" in stated):
        target = stated.get("H", 0) + stated.get("D", 0)
        if abs(total - target) >= 0.5:
            return unchanged
    else:
        target = cell_count([occupancy[i] for i in hydrogens])
    if target is None:
        return unchanged
    surplus = sum(1 for i in hydrogens if i in chosen) - target
    if surplus <= 0:
        return unchanged

    heavy = [i for i, s in enumerate(symbols) if s not in ("H", "D")]
    if not heavy:
        return unchanged
    sites, doubled = _hydrogen_carriers(solver, hydrogens, heavy)
    if doubled:
        return unchanged

    molecule = _molecules(solver, [i for i in heavy if i in chosen])
    excess: dict[int, float] = {}
    for carrier in molecule:
        shell = sites.get(carrier, [])
        kept = len(chosen.intersection(shell))
        if kept:
            expected = sum(occupancy[h] for h in shell) / occupancy[carrier]
            excess[carrier] = kept - expected
    whole: dict[int, float] = {}
    for carrier, value in excess.items():
        whole[molecule[carrier]] = whole.get(molecule[carrier], 0.0) + value

    trimmed = set()
    for _ in range(surplus):
        candidates = [
            c
            for c, value in excess.items()
            if value > _TIE
            and any(occupancy[h] < _FULL for h in chosen.intersection(sites[c]))
        ]
        if not candidates:
            return unchanged
        carrier = max(
            candidates,
            key=lambda c: (round(whole[molecule[c]], 3), round(excess[c], 3), -c),
        )
        shell = sorted(chosen.intersection(sites[carrier]))

        def crowding(h):
            others = [j for j in shell if j != h]
            if not others:
                return 0.0
            return float(np.sum(1.0 / solver._all_distances(h, others)))

        drop = max(
            (h for h in shell if occupancy[h] < _FULL),
            key=lambda h: (round(crowding(h), 3), -occupancy[h], h),
        )
        chosen.remove(drop)
        excess[carrier] -= 1
        whole[molecule[carrier]] -= 1
        trimmed.add(carrier)
    kept = [h for c in trimmed for h in sites[c] if h in chosen]
    return sorted(chosen), kept


def _hydrogen_carriers(solver, hydrogens, heavy) -> tuple[dict, bool]:
    """H sites of each carrier, and whether one is occupied beyond its carriers.

    The same for every selection at the current positions.
    """
    rows = solver._contact_rows()
    found = rows.get("carriers")
    if found is None:
        occupancy = solver.info.occupancies
        among = np.asarray(heavy)
        weights = np.asarray(occupancy, dtype=float)[among]
        sites: dict[int, list[int]] = {}
        doubled = False
        for h in hydrogens:
            distances = solver._minimum_image_distances(h, among)
            near = distances < solver._bond_limits(h)[among]
            nearest = int(np.argmin(distances))
            if near[nearest]:
                sites.setdefault(heavy[nearest], []).append(h)
            # A site occupied beyond its carriers counts something twice.
            if near.any() and occupancy[h] > sum(weights[near].tolist()) + _TIE:
                doubled = True
        found = rows["carriers"] = sites, doubled
    return found


def _molecules(solver, atoms) -> dict[int, int]:
    """Molecule number of each non-metal atom among ``atoms``."""
    symbols = solver.info.symbols
    members = [i for i in atoms if not is_metal_element(symbols[i])]
    parent = {i: i for i in members}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    partners = solver._contact_rows().setdefault("molecule_partners", {})
    position = {i: n for n, i in enumerate(members)}
    every = np.arange(len(symbols))
    for n, i in enumerate(members):
        near = partners.get(i)
        if near is None:
            distances = solver._minimum_image_distances(i, every)
            near = partners[i] = np.flatnonzero(
                distances < solver._bond_limits(i)
            ).tolist()
        for j in sorted((j for j in near if position.get(j, -1) > n)):
            parent[root(i)] = root(j)
    return {i: root(i) for i in members}
