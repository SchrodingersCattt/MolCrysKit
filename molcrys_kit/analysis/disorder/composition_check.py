"""Check every returned replica against what the CIF itself states.

Three quantities, none of them chemical knowledge: the number of covalent
neighbours of each ordered centre (the sum of their occupancies), the number of
atoms of each element per cell (the occupancy sum), and the declared formula
times Z, which outranks the occupancy sum.  A count that is not an integer
within tolerance fixes nothing and is not checked.
"""

from __future__ import annotations

import os

from ...analysis.formula_moiety import parse_moiety_string
from ...constants import is_metal_element
from ...constants.config import DISORDER_GROUPING_CONFIG as CONFIG
from ...constants.config import KEY_LABEL
from .balance import cell_count

_FULL = 0.999
_SHOWN = 4

RESOLVER = "resolver"
DISAGREEMENT = "input_disagreement"
INCOMPLETE = "incomplete_input"


def _integer(value: float):
    count = round(value)
    return count if abs(value - count) <= CONFIG["CONSERVATION_TOLERANCE"] else None


def _element(symbol: str) -> str:
    return "H" if symbol == "D" else symbol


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
        info = solver.info
        occupancy = info.occupancies
        self.info = info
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
        self.formula: dict[str, float] = {}
        # Non-H composition of each declared molecule.
        self.declared: set[tuple] = set()
        per_unit: dict[str, float] = {}
        fragments = ()
        if info.formula_moiety:
            fragments = parse_moiety_string(info.formula_moiety) or ()
        for fragment in fragments:
            self.declared.add(_heavy(fragment.composition))
            for symbol, count in fragment.composition.items():
                key = _element(symbol)
                per_unit[key] = per_unit.get(key, 0.0) + fragment.multiplier * count
        if info.z_value:
            self.formula = {s: n * info.z_value for s, n in per_unit.items()}
        else:
            self.declared = set()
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
        covalent = [
            i for i, s in enumerate(info.symbols) if not is_metal_element(s)
        ]
        partial = [i for i in covalent if occupancy[i] < _FULL]
        centres = []
        if not partial:
            return centres

        def bonded(centre, others):
            distances = solver._minimum_image_distances(centre, others)
            return [
                j
                for j, d in zip(others, distances)
                if 0.1 < d < solver._bond_threshold(centre, j)
            ]

        for centre in covalent:
            if occupancy[centre] < _FULL or self.symbols[centre] == "H":
                continue
            if not bonded(centre, partial):
                continue
            neighbours = bonded(centre, covalent)
            count = _integer(sum(occupancy[j] for j in neighbours))
            if count is not None:
                centres.append((centre, frozenset(neighbours), count))
        return centres

    def molecule_findings(self, crystal) -> list[dict]:
        """Molecules whose non-H composition the formula does not list.

        H is left to the element counts (D, and protons a moiety line moves
        between ions).  Metal-containing units are not compared: how far a
        framework or complex extends is a matter of the bond criterion.
        """
        if not self.declared or not self.partial:
            return []
        strange: dict[str, list] = {}
        for molecule in crystal.molecules:
            symbols = molecule.get_chemical_symbols()
            if any(is_metal_element(s) for s in symbols):
                continue
            composition: dict[str, int] = {}
            for symbol in symbols:
                composition[_element(symbol)] = composition.get(_element(symbol), 0) + 1
            heavy = _heavy(composition)
            if heavy and heavy not in self.declared:
                strange.setdefault(molecule.get_chemical_formula(), []).append(molecule)
        found = []
        for formula, molecules in sorted(strange.items()):
            labels = molecules[0].arrays.get(KEY_LABEL)
            found.append(
                {
                    "check": "molecule",
                    "cause": RESOLVER,
                    "molecule": formula,
                    "atoms": [] if labels is None else [str(x) for x in labels[:_SHOWN]],
                    "count": len(molecules),
                }
            )
        return found

    def findings(self, kept) -> list[dict]:
        """Count disagreements between one replica and the input, as plain data."""
        if not self.partial:
            return []
        info = self.info
        kept = set(kept)
        found: list[dict] = []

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
        for symbol in sorted({*self.sums, *self.formula}):
            have = counts.get(symbol, 0)
            occupancies = self.counts.get(symbol, 0)
            declared = None
            if symbol in self.formula:
                declared = _integer(self.formula[symbol])
            elif self.formula:
                declared = 0
            # Nothing was chosen for an element with only full sites.
            if symbol not in self.partial and have == occupancies:
                continue
            if declared is not None:
                if have == declared:
                    continue
                expected, check = declared, "formula"
                cause = DISAGREEMENT if have == occupancies else RESOLVER
            elif occupancies is not None and have != occupancies:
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
        return found


def finding_size(finding: dict) -> float:
    """By how many atoms or molecules one finding is off."""
    if finding["check"] == "molecule":
        return finding["count"]
    off = abs(finding["found"] - finding["expected"])
    return finding["count"] * off if finding["check"] in ("centre", "fragment") else off


def describe(finding: dict) -> str:
    """One finding as a sentence fragment."""
    if finding["check"] == "molecule":
        near = ", ".join(finding["atoms"])
        near = f" ({near}, ...)" if near else ""
        return (
            f"resolver failed: {finding['count']} molecule(s) {finding['molecule']}"
            f"{near} that the formula does not list"
        )
    if finding["check"] == "fragment":
        return (
            f"resolver failed: {finding['count']} molecule(s) hold "
            f"{finding['found']} {finding['element']} where their occupancies add up "
            f"to {finding['expected']} (near {', '.join(finding['atoms'])})"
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
    for text, replicas in list(where.items())[:_SHOWN * 2]:
        shown = ", ".join(map(str, replicas[:_SHOWN]))
        shown += ", ..." if len(replicas) > _SHOWN else ""
        noun = "replica" if len(replicas) == 1 else "replicas"
        parts.append(f"{noun} {shown}: {text}")
    if len(where) > _SHOWN * 2:
        parts.append(f"and {len(where) - _SHOWN * 2} more finding(s)")
    name = getattr(info, "source_name", None) or "disordered crystal"
    return f"{os.path.basename(name)}: " + "; ".join(parts) + "."
