"""Check every returned replica against what the CIF itself states.

Three quantities, none of them chemical knowledge: the number of covalent
neighbours of each ordered centre (the sum of their occupancies), the number of
atoms of each element per cell (the occupancy sum), and the declared formula
(the moiety, else the sum) times Z, which outranks the occupancy sum.  A count
that is not an integer within tolerance fixes nothing and is not checked.

A moiety line need not follow the bonds: several ions may be written as one
unit, and one bonded complex as several.  A molecule it does not list is
reported only if it cannot be one of the unconnected parts of a listed unit.
"""

from __future__ import annotations

import os

import networkx as nx
import numpy as np

from ...analysis.formula_moiety import parse_moiety_string
from ...constants import is_metal_element
from ...constants.config import DISORDER_CONFIG
from ...constants.config import DISORDER_GROUPING_CONFIG as CONFIG
from ...constants.config import KEY_LABEL
from .balance import cell_count

_FULL = 0.999
_SHOWN = 4
# Formula units whose parts are looked for together (a dimer written in halves).
_UNITS_TOGETHER = 4

RESOLVER = "resolver"
DISAGREEMENT = "input_disagreement"
INCOMPLETE = "incomplete_input"


def _integer(value: float):
    count = round(value)
    return count if abs(value - count) <= CONFIG["CONSERVATION_TOLERANCE"] else None


def _element(symbol: str) -> str:
    return "H" if symbol == "D" else symbol


def _cover(target: dict, pieces: list, used: set, budget: list):
    """Unused pieces, mutually unconnected in the input, adding up to ``target``."""
    if not any(target.values()):
        return []
    tried = set()
    for index, (heavy, parts) in enumerate(pieces):
        budget[0] -= 1
        if budget[0] < 0:
            return None
        if index in used or (heavy, parts) in tried:
            continue
        tried.add((heavy, parts))
        if any(target.get(e, 0) < n for e, n in heavy):
            continue
        if any(parts & pieces[j][1] for j in used):
            continue
        rest = dict(target)
        for element, n in heavy:
            rest[element] -= n
        used.add(index)
        found = _cover(rest, pieces, used, budget)
        if found is not None:
            return [index, *found]
        used.remove(index)
    return None


def _exchanged(pieces: list, unit: tuple) -> bool:
    """Whether pieces for several units are copies that traded atoms.

    Two different molecules that each hold every element of the unit stand for
    one unit each (ClO2 and ClO6 are not two ClO4).
    """
    wanted = {element for element, _ in unit}
    return len({p for p in pieces if wanted <= {element for element, _ in p}}) > 1


def _heavy(composition) -> tuple:
    return tuple(
        sorted(
            (element, round(float(count), 2))
            for element, count in composition.items()
            if element not in ("H", "D") and count
        )
    )


class CompositionCheck:
    """Expected counts of one input, evaluated once and applied per replica."""

    def __init__(self, solver):
        self.solver = solver
        info = solver.info
        occupancy = info.occupancies
        self.info = info
        # Elements of a solid solution (and the H that goes with them) differ
        # from cell to cell, so no stated count holds for one structure.
        plan = solver.substitution_plan
        self.solid = {_element(s) for s in plan.solid} | {"H"} if plan and plan.solid else set()
        symbols = [_element(s) for s in info.symbols]
        self.symbols = symbols
        sites: dict[str, list[float]] = {}
        for symbol, value in zip(symbols, occupancy):
            sites.setdefault(symbol, []).append(value)
        self.sums = {s: float(sum(v)) for s, v in sites.items()}
        self.counts = {s: cell_count(v) for s, v in sites.items()}
        # A site listed as full inside an alternative that is itself partly
        # occupied (H of IQUHUY) has no usable occupancy: its sum counts both
        # alternatives at once.
        names = list(zip(info.assemblies, info.disorder_groups))
        shared = {n for n, x in zip(names, occupancy) if n[1] != 0 and x < _FULL}
        for symbol, name, value in zip(symbols, names, occupancy):
            if value >= _FULL and name in shared:
                self.counts[symbol] = None
        self.partial = {s for s, x in zip(symbols, occupancy) if x < _FULL}
        # Heavy elements on a mixed or partly vacant site: the count per cell
        # is not a whole number, but a replica must still round it either way.
        self.mixed = {
            symbol
            for symbol in self.sums
            if symbol != "H" and self.counts[symbol] is None
        }
        self._cap_hydrogens(symbols, occupancy)
        self._parts = None
        self.formula: dict[str, float] = {}
        # Non-H composition of each declared molecule.
        self.declared: set[tuple] = set()
        # H counts of the declared molecules of one non-H composition.
        self.declared_h: dict[tuple, set[float]] = {}
        per_unit: dict[str, float] = {}
        fragments = ()
        if info.formula_moiety:
            fragments = parse_moiety_string(info.formula_moiety) or ()
        for fragment in fragments:
            self.declared.add(_heavy(fragment.composition))
            hydrogens = sum(
                n for s, n in fragment.composition.items() if s in ("H", "D")
            )
            self.declared_h.setdefault(_heavy(fragment.composition), set()).add(
                round(float(hydrogens), 2)
            )
            for symbol, count in fragment.composition.items():
                key = _element(symbol)
                per_unit[key] = per_unit.get(key, 0.0) + fragment.multiplier * count
        self.units: list[tuple[tuple, int]] = []
        if info.z_value:
            self.formula = {s: n * info.z_value for s, n in per_unit.items()}
            for fragment in fragments:
                number = _integer(fragment.multiplier * info.z_value)
                heavy = _heavy(fragment.composition)
                if heavy and number:
                    self.units.append((heavy, number))
        else:
            self.declared = set()
        # _chemical_formula_sum per cell, the second statement of the content.
        self.total: dict[str, float] = {}
        if info.z_value and info.formula_sum:
            for fragment in parse_moiety_string(info.formula_sum) or ():
                for symbol, count in fragment.composition.items():
                    key = _element(symbol)
                    self.total[key] = self.total.get(key, 0.0) + (
                        fragment.multiplier * count * info.z_value
                    )
        # A moiety line written per other than one formula unit (or missing
        # an atom the sum has) names no molecules to compare with.
        if self.total and any(
            abs(self.total.get(s, 0.0) - self.formula.get(s, 0.0)) > 0.5
            for s in {*self.total, *self.formula}
            if s != "H"
        ):
            self.declared = set()
        if not self.formula:
            self.formula = dict(self.total)
        # "Cl2.5 O10" (PAP-M5) counts atoms of several ions; no molecule can
        # have that composition, so the moiety names none to compare with.
        if any(n != round(n) for heavy in self.declared for _symbol, n in heavy):
            self.declared = set()
        self.centres = self._centres(solver)
        # Non-H atoms of one molecule about its ordered part, per element.
        self.fragments = []
        for fragment in solver.graph.graph.get("fragments", ()):
            by_symbol: dict[str, list[int]] = {}
            for i in fragment:
                if symbols[i] != "H":
                    by_symbol.setdefault(symbols[i], []).append(i)
            for symbol, members in sorted(by_symbol.items()):
                values = [occupancy[i] for i in members]
                if min(values) < _FULL and (count := cell_count(values)) is not None:
                    self.fragments.append((symbol, frozenset(members), count))
        self._listed_low = self._short_of_formula(per_unit)

    def _rounds(self, symbol: str, have: int) -> bool:
        total, slack = self.sums[symbol], CONFIG["CONSERVATION_TOLERANCE"]
        return np.floor(total + slack) <= have <= np.ceil(total - slack)

    def _cap_hydrogens(self, symbols, occupancy) -> None:
        """Do not count an H more often than the atom that carries it.

        A full H listed on a half carbon adds up to twice what can be there.
        """
        hydrogens = [i for i, s in enumerate(symbols) if s == "H"]
        carriers = [
            i for i, s in enumerate(symbols) if s != "H" and not is_metal_element(s)
        ]
        if not carriers or all(occupancy[i] >= _FULL for i in carriers):
            return
        values = []
        limits: dict[str, np.ndarray] = {}  # one row per H element
        among = np.asarray(carriers)
        for h in hydrogens:
            distances = self.solver._minimum_image_distances(h, carriers)
            symbol = self.info.symbols[h]
            if symbol not in limits:
                limits[symbol] = np.array(
                    [self.solver._bond_threshold(j, h) for j in carriers]
                )
            near = among[distances < limits[symbol]]
            total = sum(occupancy[j] for j in near.tolist())
            values.append(min(occupancy[h], total) if total else occupancy[h])
        if sum(values) < sum(occupancy[h] for h in hydrogens) - 0.5:
            self.sums["H"] = float(sum(values))
            self.counts["H"] = cell_count(values)

    def _short_of_formula(self, per_unit) -> set[str]:
        """Elements the formula holds more of than the occupancies add up to.

        Without a usable ``_cell_formula_units_Z`` (PAP-4 gives 8.00064) the
        number of units is read off the other elements, for this purpose only.
        """
        units = self.info.z_value
        if not units:
            ratios = sorted(
                self.sums.get(s, 0.0) / n
                for s, n in per_unit.items()
                if s != "H" and n > 0
            )
            if not ratios:
                return set()
            units = round(ratios[len(ratios) // 2])
        return {s for s, n in per_unit.items() if n * units - self.sums.get(s, 0) > 0.5}

    def _centres(self, solver):
        """Ordered non-metal centres with partly occupied covalent neighbours."""
        info = self.info
        occupancy = info.occupancies
        covalent = [i for i, s in enumerate(info.symbols) if not is_metal_element(s)]
        partial = {i for i in covalent if occupancy[i] < _FULL}
        centres = []
        if not partial:
            return centres

        contacts = solver._site_contacts()

        def bonded(centre, others):
            return [j for j in contacts.bonded(centre) if j in others]

        among = set(covalent)
        for centre in covalent:
            if occupancy[centre] < _FULL or self.symbols[centre] == "H":
                continue
            if not bonded(centre, partial):
                continue
            neighbours = bonded(centre, among)
            count = _integer(sum(occupancy[j] for j in neighbours))
            if count is not None:
                centres.append((centre, frozenset(neighbours), count))
        return centres

    def molecule_findings(self, crystal) -> list[dict]:
        """Molecules whose non-H composition the formula does not list.

        H is left to the element counts (D, and protons a moiety line moves
        between ions).  Metal-containing units are not reported: how far a
        framework or complex extends is a matter of the bond criterion.
        """
        if not self.declared or not self.partial or self.solid:
            return []
        molecules, pieces, strange = [], [], []
        for molecule in crystal.molecules:
            symbols = molecule.get_chemical_symbols()
            composition: dict[str, int] = {}
            for symbol in symbols:
                composition[_element(symbol)] = composition.get(_element(symbol), 0) + 1
            heavy = _heavy(composition)
            if not heavy:
                continue
            if heavy not in self.declared and not any(
                is_metal_element(s) for s in symbols
            ):
                strange.append(len(molecules))
            molecules.append(molecule)
            pieces.append(heavy)
        if not strange:
            return []
        explained = self._parts_of_units(molecules, pieces)
        left: dict[str, list] = {}
        for index in strange:
            if index not in explained:
                molecule = molecules[index]
                left.setdefault(molecule.get_chemical_formula(), []).append(molecule)
        found = []
        for formula, group in sorted(left.items()):
            labels = group[0].arrays.get(KEY_LABEL)
            found.append(
                {
                    "check": "molecule",
                    "cause": RESOLVER,
                    "molecule": formula,
                    "atoms": []
                    if labels is None
                    else [str(x) for x in labels[:_SHOWN]],
                    "count": len(group),
                    "missing": self._missing(group[0]),
                }
            )
        return found

    def _missing(self, molecule) -> int:
        """Non-H atoms by which a molecule is short of a listed one it is part of.

        Zero when it is part of none, or the CIF is incomplete.
        """
        # Where the CIF itself lacks atoms, a short molecule is no measure.
        if self.solver.graph.graph.get("incomplete_centres"):
            return 0
        composition: dict[str, int] = {}
        for symbol in molecule.get_chemical_symbols():
            key = _element(symbol)
            composition[key] = composition.get(key, 0) + 1
        heavy = _heavy(composition)
        short = [
            sum(n for _s, n in listed) - sum(n for _s, n in heavy)
            for listed in self.declared
            if all(n <= dict(listed).get(s, 0) for s, n in heavy)
        ]
        return int(min((x for x in short if x > 0), default=0))

    def hydrogen_findings(self, crystal) -> list[dict]:
        """H moved between molecules: all there, on the wrong ones.

        Only when the replica holds exactly the formula's H, and by two or more
        on one molecule: a moiety line may write one proton on either partner.
        """
        if not self.declared or "H" not in self.partial or "H" not in self.formula:
            return []
        total, wrong = 0, {}
        for molecule in crystal.molecules:
            symbols = [_element(s) for s in molecule.get_chemical_symbols()]
            have = symbols.count("H")
            total += have
            if any(is_metal_element(s) for s in symbols):
                continue
            counts: dict[str, int] = {}
            for symbol in symbols:
                counts[symbol] = counts.get(symbol, 0) + 1
            listed = self.declared_h.get(_heavy(counts))
            if listed and min(abs(have - n) for n in listed) >= 2 - 0.5:
                wrong.setdefault(molecule.get_chemical_formula(), []).append(molecule)
        if total != _integer(self.formula["H"]):
            return []
        found = []
        for formula, group in sorted(wrong.items()):
            labels = group[0].arrays.get(KEY_LABEL)
            found.append(
                {
                    "check": "hydrogen",
                    "cause": RESOLVER,
                    "molecule": formula,
                    "atoms": []
                    if labels is None
                    else [str(x) for x in labels[:_SHOWN]],
                    "count": len(group),
                }
            )
        return found

    def mixed_findings(self, kept) -> list[dict]:
        """Elements with a fractional count that the replica does not follow.

        Partial species are rounded one by one, so only a difference of more
        than one atom and a tenth of the count is reported.  Reported only: candidates are not ranked by it, since the sites of one
        element are rounded place by place.
        """
        kept = list(kept)
        found = []
        for symbol in sorted(self.mixed - self.solid):
            have = sum(1 for i in kept if self.symbols[i] == symbol)
            total = self.sums[symbol]
            declared = self.formula.get(symbol)
            if abs(have - total) <= max(1.0, 0.1 * total) or (
                declared is not None and _integer(declared) is not None
            ):
                continue
            found.append(
                {
                    "check": "element",
                    "cause": RESOLVER,
                    "element": symbol,
                    "expected": int(
                        np.floor(total) if have < total else np.ceil(total)
                    ),
                    "found": have,
                    "occupancy_sum": round(total, 3),
                }
            )
        return found

    def _parts_of_units(self, molecules, heavy) -> set[int]:
        """Molecules that together make up units the moiety lists."""
        wanted = [[composition, number] for composition, number in self.units]
        used: set[int] = set()
        for index, composition in enumerate(heavy):
            for unit in wanted:
                if unit[0] == composition and unit[1]:
                    unit[1] -= 1
                    used.add(index)
                    break
        pieces = [
            (composition, self._input_parts(molecule))
            for composition, molecule in zip(heavy, molecules)
        ]
        explained: set[int] = set()
        for unit in wanted:
            together = 1
            while together <= min(unit[1], _UNITS_TOGETHER):
                target = {element: n * together for element, n in unit[0]}
                found = _cover(target, pieces, used, [20000])
                if found is None or (
                    together > 1 and _exchanged([pieces[i][0] for i in found], unit[0])
                ):
                    together += 1
                    continue
                explained.update(found)
                unit[1] -= together
                together = 1
        return explained

    def _input_parts(self, molecule) -> frozenset:
        """Which unconnected parts of the input's non-metal sites it comes from.

        Two molecules that the input joins through any of its alternatives are
        pieces of one, never two ions written as one unit.
        """
        info = self.info
        if self._parts is None:
            sites = self._sites = [
                i
                for i, s in enumerate(self.symbols)
                if s != "H" and not is_metal_element(s)
            ]
            graph = nx.Graph()
            graph.add_nodes_from(sites)
            for position, i in enumerate(sites[:-1]):
                others = sites[position + 1 :]
                distances = self.solver._minimum_image_distances(i, others)
                graph.add_edges_from(
                    (i, j)
                    for j, d in zip(others, distances)
                    if 0.1 < d < self.solver._bond_threshold(i, j)
                )
            self._parts = {
                i: number
                for number, component in enumerate(nx.connected_components(graph))
                for i in component
            }
        sites = self._sites
        if not sites:
            return frozenset()
        fractional = molecule.get_positions() @ np.linalg.inv(self.solver.lattice)
        coords = np.asarray(info.frac_coords)[sites]
        # Draws put molecules at the same positions over and over: the nearest
        # site of each is looked up once while the input sites stay put.
        nearest = self.solver._contact_rows().setdefault("nearest", {})
        found = set()
        for symbol, position in zip(molecule.get_chemical_symbols(), fractional):
            if _element(symbol) == "H" or is_metal_element(symbol):
                continue
            key = np.round(position, 8).tobytes()
            site = nearest.get(key)
            if site is None:
                delta = self.solver._mic_fractional(coords - position)
                distance = np.linalg.norm(delta @ self.solver.lattice, axis=1)
                site = nearest[key] = sites[int(np.argmin(distance))]
            found.add(self._parts[site])
        return frozenset(found)

    def _without_rival(self, findings, kept) -> None:
        """Name surplus atoms that nothing in the input could have removed.

        A partly occupied site whose alternative is missing excludes no other
        site, so it is kept in every replica although its occupancy counts for
        less than one atom.  That is a gap in the input, not a wrong choice.
        """
        graph = self.solver.graph
        for finding in findings:
            if (
                finding["check"] not in ("formula", "element")
                or finding["cause"] != RESOLVER
                or finding["found"] <= finding["expected"]
            ):
                continue
            symbol = finding["element"]
            alone = sum(
                1.0 - self.info.occupancies[i]
                for i in kept
                if self.symbols[i] == symbol
                and self.info.occupancies[i] < _FULL
                and not (graph.has_node(i) and graph.degree(i))
            )
            tolerance = CONFIG["CONSERVATION_TOLERANCE"]
            if alone + tolerance >= finding["found"] - finding["expected"]:
                finding["cause"] = INCOMPLETE
                finding["alone"] = True

    def _lost_full_sites(self, kept, *, final=False) -> list[dict]:
        """Full sites left out without a replacement. Include H on final output.

        Sites of one PART and symmetry operation are one image: it is accounted
        for if any of them overlaps a kept site or excludes one of another PART.
        """
        info, graph = self.info, self.solver.graph
        heavy = [i for i, s in enumerate(self.symbols) if s != "H"]
        left = [i for i in heavy if i not in kept and info.occupancies[i] >= _FULL]
        if final:
            # Group zero makes no alternative claim. Even if a conflicting
            # neighbour was kept, dropping such a site merits a warning.
            # Include ordered H, without changing how candidates are ranked.
            left.extend(
                i
                for i, s in enumerate(self.symbols)
                if s == "H" and i not in kept and info.occupancies[i] >= _FULL
            )
        if not left:
            return []
        there = [i for i in heavy if i in kept]
        parts, operations = info.disorder_groups, info.sym_op_indices
        images: dict[tuple, list[int]] = {}
        for i in left:
            operation = operations[i] if operations else 0
            assembly = info.assemblies[i] if info.assemblies else ""
            images.setdefault((parts[i], assembly, operation), []).append(i)

        def replaced(i):
            if final and not parts[i]:
                return False
            if graph.has_node(i) and any(
                j in kept and parts[j] != parts[i] for j in graph.neighbors(i)
            ):
                return True
            return (
                self.symbols[i] != "H"
                and bool(there)
                and (
                    min(self.solver._minimum_image_distances(i, there))
                    < DISORDER_CONFIG["SHORTEST_HEAVY_BOND_A"]
                )
            )

        lost = [
            i
            for members in images.values()
            if not any(replaced(i) for i in members)
            for i in members
        ]
        if not lost:
            return []
        return [
            {
                "check": "lost",
                "cause": RESOLVER,
                "atoms": sorted({str(info.labels[i]) for i in lost})[:_SHOWN],
                "expected": len(lost),
                "found": 0,
            }
        ]

    def findings(self, kept, *, final=False) -> list[dict]:
        """Count disagreements between one replica and the input, as plain data."""
        found = self._findings(kept, final=final)
        if not self.solid:
            return found
        return [
            f
            for f in found
            if f["check"] != "molecule" and f.get("element") not in self.solid
        ]

    def _findings(self, kept, *, final=False) -> list[dict]:
        info = self.info
        kept = set(kept)
        found = self._lost_full_sites(kept, final=final)
        if not self.partial:
            return found

        short = self._listed_low
        wrong: dict[tuple[int, int, str], list[str]] = {}
        for centre, neighbours, expected in self.centres:
            have = len(neighbours & kept)
            if centre not in kept or have == expected:
                continue
            listed_low = have > expected and any(
                self.symbols[j] in short for j in neighbours
            )
            cause = DISAGREEMENT if listed_low else RESOLVER
            wrong.setdefault((expected, have, cause), []).append(info.labels[centre])
        for (expected, have, cause), labels in sorted(wrong.items()):
            found.append(
                {
                    "check": "centre",
                    "cause": cause,
                    "atoms": labels[:_SHOWN],
                    "count": len(labels),
                    "expected": expected,
                    "found": have,
                }
            )

        uneven: dict[tuple[str, int, int], list[str]] = {}
        for symbol, members, expected in self.fragments:
            have = len(members & kept)
            if have != expected and symbol not in short:
                first = next(i for i in sorted(members) if info.occupancies[i] < _FULL)
                uneven.setdefault((symbol, expected, have), []).append(
                    info.labels[first]
                )
        for (symbol, expected, have), labels in sorted(uneven.items()):
            found.append(
                {
                    "check": "fragment",
                    "cause": RESOLVER,
                    "atoms": labels[:_SHOWN],
                    "count": len(labels),
                    "element": symbol,
                    "expected": expected,
                    "found": have,
                }
            )

        counts: dict[str, int] = {}
        for i in kept:
            counts[self.symbols[i]] = counts.get(self.symbols[i], 0) + 1
        # Atoms that are exactly the formula sum are right whatever the moiety
        # line says.
        matches_sum = bool(self.total) and all(
            _integer(self.total.get(s, 0.0)) == counts.get(s, 0)
            for s in {*self.total, *counts}
        )
        for symbol in sorted({*self.sums, *self.formula}):
            if matches_sum:
                break
            have = counts.get(symbol, 0)
            occupancies = self.counts.get(symbol, 0)
            declared = None
            if symbol in self.formula:
                declared = _integer(self.formula[symbol])
            elif self.formula:
                declared = 0
            if declared is not None:
                if have == declared:
                    continue
                expected, check = declared, "formula"
                # The replica follows the occupancies and these miss the
                # formula: the input's fault.
                total = self.sums.get(symbol, 0.0)
                tolerance = CONFIG["CONSERVATION_TOLERANCE"]
                follows = have == occupancies or (
                    abs(total - declared) > tolerance
                    and total - 1 + tolerance < have < total + 1 - tolerance
                )
                cause = DISAGREEMENT if follows else RESOLVER
            elif (
                occupancies is not None
                and have != occupancies
                and not (
                    _integer(self.sums[symbol]) is None and self._rounds(symbol, have)
                )
            ):
                expected, check, cause = occupancies, "element", RESOLVER
            else:
                continue
            found.append(
                {
                    "check": check,
                    "cause": cause,
                    "element": symbol,
                    "expected": expected,
                    "found": have,
                    "occupancy_sum": round(self.sums.get(symbol, 0.0), 3),
                }
            )
        self._without_rival(found, kept)
        return found


def finding_size(finding: dict) -> float:
    """By how many atoms or molecules one finding is off."""
    if finding["check"] == "molecule":
        # A piece of a listed molecule weighs at least the atoms it lacks.
        return finding["count"] * max(1, finding.get("missing", 0))
    if finding["check"] == "hydrogen":
        return finding["count"]
    off = abs(finding["found"] - finding["expected"])
    return finding["count"] * off if finding["check"] in ("centre", "fragment") else off


_JOINED = {
    "unlisted_bond": "atoms are bonded that the CIF's bond table never joins",
    "mixed_occupancy": (
        "atoms of different occupancy are bonded although an alternative of the "
        "same occupancy was left out"
    ),
}


_IMPOSSIBLE = {
    "overlap": "atom overlap, atoms are closer than any bond",
    "narrow_angle": "two ligands of one atom are at an angle no two neighbours make",
}


def describe(finding: dict) -> str:
    """One finding as a sentence fragment."""
    if finding["check"] == "geometry":
        first, second = finding["atoms"]
        if finding["cause"] == DISAGREEMENT:
            return (
                "the CIF's sites cannot form the molecule with its listed lengths "
                "(an atom bonded to two images of one site has no position that "
                f"fits both): {finding['count']} pair(s) are off, e.g. "
                f"{first}-{second} at {finding['found']} A, listed "
                f"{finding['expected']} A; such an atom is set midway between its images"
            )
        return (
            f"resolver mixed or distorted orientations: {finding['count']} pair(s) of partly "
            f"occupied atoms are not at the listed distance, e.g. {first}-{second} "
            f"at {finding['found']} A, listed {finding['expected']} A"
        )
    if finding["check"] == "unlisted":
        symbol = finding["element"]
        if symbol == "H":
            return (
                f"the CIF lists {finding['found']} H per cell where its formula "
                f"gives {finding['expected']}; H of some occupants is missing"
            )
        if finding.get("bare"):
            return (
                f"the CIF lists no H on the {symbol} that replaces a metal ion; "
                "the hydrogen of that occupant is missing"
            )
        return (
            f"the occupancies of {symbol} add to {finding['found']} in one group, "
            "not a whole number: the CIF leaves out a site or a vacancy"
        )
    if finding["check"] == "overlap" and "distance" in finding:
        first, second = finding["atoms"]
        return (
            f"unresolved atom overlap: {first}-{second} at {finding['distance']:.4f} A "
            f"(image {finding['image']}, {finding['count']} short contact(s))"
        )
    if finding["check"] in _IMPOSSIBLE:
        first, second = finding["atoms"]
        return (
            f"resolver failed: {_IMPOSSIBLE[finding['check']]}, e.g. "
            f"{first}-{second} ({finding['count']} pair(s))"
        )
    if finding["check"] in _JOINED:
        first, second = finding["atoms"]
        return (
            f"resolver mixed alternatives: {_JOINED[finding['check']]}, e.g. "
            f"{first}-{second} ({finding['count']} pair(s))"
        )
    if finding["check"] == "molecule" and finding["cause"] != RESOLVER:
        return (
            f"{finding['count']} molecule(s) {finding['molecule']} are not listed by "
            "the formula, as expected with atoms missing from the CIF"
        )
    if finding["check"] == "hydrogen" and finding["cause"] != RESOLVER:
        return (
            f"{finding['count']} molecule(s) {finding['molecule']} differ in H from "
            "the formula, as expected with atoms missing from the CIF"
        )
    if finding["check"] == "molecule":
        near = ", ".join(finding["atoms"])
        near = f" ({near}, ...)" if near else ""
        return (
            f"resolver failed: {finding['count']} molecule(s) {finding['molecule']}"
            f"{near} that the formula does not list"
        )
    if finding["check"] == "hydrogen":
        return (
            f"resolver failed: the H are all there but {finding['count']} molecule(s) "
            f"are {finding['molecule']}, unlike the formula (near "
            f"{', '.join(finding['atoms'])})"
        )
    if finding["check"] == "fragment":
        return (
            f"resolver failed: {finding['count']} molecule(s) hold "
            f"{finding['found']} {finding['element']} where their occupancies add up "
            f"to {finding['expected']} (near {', '.join(finding['atoms'])})"
        )
    if finding["check"] == "lost":
        return (
            f"resolver left out {finding['expected']} fully occupied site(s) "
            f"({', '.join(finding['atoms'])}) with nothing in their place"
        )
    if finding["check"] == "graph":
        return (
            "resolver failed: its conflicts allow no selection that keeps enough "
            f"of {finding['count']} row(s) ({finding['atoms'][0]}: at most "
            f"{finding['found']} of {finding['expected']} images)"
        )
    if finding["check"] == "incomplete":
        return (
            "the CIF does not contain a complete set of neighbours at "
            f"{finding['count']} site(s) ({finding['atoms'][0]}: occupancies give "
            f"{finding['expected']})"
        )
    if finding["check"] == "centre":
        atoms = ", ".join(finding["atoms"])
        more = finding["count"] - len(finding["atoms"])
        atoms += f" and {more} more" if more > 0 else ""
        if finding["cause"] == DISAGREEMENT:
            return (
                f"the CIF disagrees with itself at {atoms}: the occupancies give "
                f"{finding['expected']} neighbours but the formula holds more atoms "
                f"than they add up to (replica has {finding['found']})"
            )
        return (
            f"resolver failed at {atoms}: {finding['expected']} neighbours "
            f"expected, {finding['found']} kept"
        )
    symbol, expected, have = finding["element"], finding["expected"], finding["found"]
    if finding.get("alone"):
        return (
            f"the CIF lists partly occupied {symbol} without an alternative; all of "
            f"it is kept, {have} per cell where the CIF counts {expected}"
        )
    if finding["cause"] == DISAGREEMENT:
        return (
            f"the CIF disagrees with itself for {symbol}: formula x Z gives "
            f"{expected}, the occupancies give {finding['occupancy_sum']} "
            f"(replica has {have})"
        )
    source = "formula x Z" if finding["check"] == "formula" else "occupancy sum"
    if (
        finding["check"] == "formula"
        and abs(finding["occupancy_sum"] - expected) <= CONFIG["CONSERVATION_TOLERANCE"]
    ):
        source = "formula x Z and the occupancy sum"
    return (
        f"resolver failed to reproduce the CIF: {symbol} {have} per cell where "
        f"{source} gives {expected}"
    )


def summarise(info, per_replica: list[list[dict]]) -> str:
    """One message for all replicas of a call, identical findings merged."""
    where: dict[str, list[int]] = {}
    for index, findings in enumerate(per_replica):
        for finding in findings:
            where.setdefault(describe(finding), []).append(index)
    parts = []
    for text, replicas in list(where.items())[: _SHOWN * 2]:
        shown = ", ".join(map(str, replicas[:_SHOWN]))
        shown += ", ..." if len(replicas) > _SHOWN else ""
        noun = "replica" if len(replicas) == 1 else "replicas"
        parts.append(f"{noun} {shown}: {text}")
    if len(where) > _SHOWN * 2:
        parts.append(f"and {len(where) - _SHOWN * 2} more finding(s)")
    name = getattr(info, "source_name", None) or "disordered crystal"
    return f"{os.path.basename(name)}: " + "; ".join(parts) + "."
