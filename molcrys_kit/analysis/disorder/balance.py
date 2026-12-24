"""Hold a selection to what the CIF occupancies say it must contain.

Both steps use the two relations every refinement obeys and no element list:
a cell holds the occupancy sum of each element, and an atom at ``centre``
keeps ``sum(occupancy of its ligands) / occupancy(centre)`` of them.  Neither
step overrides an occupancy preference or touches a selection that already
obeys the relation.
"""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np

from ...constants import is_metal_element
from ...constants.config import DISORDER_GROUPING_CONFIG as CONFIG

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


class _Targets:
    """Integer counts the occupancies fix: per element, and per ordered centre."""

    def __init__(self, solver, atoms):
        info = solver.info
        self.symbols = info.symbols
        heavy = [i for i, s in enumerate(self.symbols) if s not in ("H", "D")]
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
                if self.symbols[i] not in ("H", "D"):
                    by_symbol.setdefault(self.symbols[i], []).append(i)
            for members in by_symbol.values():
                values = [info.occupancies[i] for i in members]
                if min(values) < _FULL and (n := cell_count(values)) is not None:
                    self.molecules.append((set(members), n))
        # Ordered centres that hold a partial site of the atoms in question.
        self.centres = []
        partial = [i for i in heavy if info.occupancies[i] < _FULL]
        asked = set(atoms)
        for centre in heavy:
            if info.occupancies[centre] < _FULL:
                continue
            distances = solver._minimum_image_distances(centre, partial)
            near = [
                j
                for j, d in zip(partial, distances)
                if 0.1 < d < solver._bond_threshold(centre, j)
            ]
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
        for i in selected:
            counts[self.symbols[i]] = counts.get(self.symbols[i], 0) + 1
        total = sum(abs(counts.get(s, 0) - n) for s, n in self.cell.items())
        # Molecules weigh double: correcting one of two complementary molecules
        # first moves the cell away from its own sum.
        total += 2 * sum(abs(len(m & selected) - n) for m, n in self.molecules)
        return total + sum(abs(len(m & selected) - n) for m, n in self.centres)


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
                if old_occ is None or new_occ is None or abs(old_occ - new_occ) > _TIE:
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
    shells: dict[int, list[int]] = {}
    owners: dict[int, int] = {}
    for centre in heavy:
        if is_metal_element(symbols[centre]):
            continue
        distances = solver._minimum_image_distances(centre, hydrogens)
        near = [
            j
            for j, d in zip(hydrogens, distances)
            if 0.1 < d < solver._bond_threshold(centre, j)
        ]
        if any(occupancy[j] < _FULL for j in near):
            shells[centre] = near
            for j in near:
                owners[j] = owners.get(j, 0) + 1
    changed = False
    limit = np.cos(np.radians(CONFIG["IMPOSSIBLE_ANGLE_CENTRE_DEG"]))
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
        vectors = solver._mic_fractional(
            info.frac_coords[members] - info.frac_coords[centre]
        ) @ solver.lattice
        unit = vectors / np.linalg.norm(vectors, axis=1)[:, None]
        cosine = unit @ unit.T
        gap = np.linalg.norm(vectors[:, None] - vectors[None], axis=2)
        best = None
        for pick in combinations(range(len(fixed), len(members)), need):
            rows = [*range(len(fixed)), *pick]
            pairs = list(combinations(rows, 2))
            if any(cosine[a, b] > limit for a, b in pairs):
                continue
            energy = sum(1.0 / gap[a, b] for a, b in pairs)
            # Among equally spread sets, stay closest to the selection.
            score = (round(energy, 3), -len(kept & {members[r] for r in rows}), rows)
            if best is None or score < best:
                best = score
        if best is not None:
            chosen = (chosen - set(shell)) | {members[r] for r in best[2]}
            changed = True
    if not changed:
        return list(selected)
    # The shells must also bring the cell nearer to its H occupancy sum; a
    # shell whose occupancies are mislisted would otherwise move it away.
    stated = sum(occupancy[i] for i in hydrogens)
    before = sum(1 for i in set(selected) if symbols[i] in ("H", "D"))
    after = sum(1 for i in chosen if symbols[i] in ("H", "D"))
    return sorted(chosen) if abs(after - stated) < abs(before - stated) else list(selected)
