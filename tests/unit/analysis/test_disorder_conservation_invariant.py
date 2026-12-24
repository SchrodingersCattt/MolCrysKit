"""Every disordered CIF in the repository, against its own occupancies.

For both ``coupled`` settings and all three methods each returned replica must
keep, around every ordered non-metal centre, as many neighbours as their
occupancies add up to, and of every element as many atoms per cell as the
occupancies add up to, whenever those sums are integers.  The relations are
computed here from the CIF, independently of the resolver's own check.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from molcrys_kit.analysis.disorder import (
    generate_ordered_replicas_from_disordered_sites,
)
from molcrys_kit.analysis.interactions.bonding import get_bonding_threshold
from molcrys_kit.constants import get_atomic_radius, is_metal_element
from molcrys_kit.io.cif import scan_cif_disorder
from molcrys_kit.utils.lattice_mic import fractional_minimum_image

DATA = Path(__file__).resolve().parents[2] / "data" / "cif"
TOLERANCE = 0.08
METHODS = {
    "optimal": {},
    "random": {"generate_count": 3, "random_seed": 42},
    "enumerate": {"generate_count": 4},
}


def _integer(value, uncertainty=0.0):
    if uncertainty >= 0.5:
        return None
    close = abs(value - round(value)) <= max(TOLERANCE, uncertainty)
    return round(value) if close else None


@lru_cache(maxsize=None)
def _expected(path: str):
    """(element -> count, [(centre, neighbours, count)]) the occupancies fix."""
    info = scan_cif_disorder(path)
    occupancy = np.asarray(info.occupancies, float)
    symbols = ["H" if s == "D" else s for s in info.symbols]
    if not (occupancy < 0.999).any():
        return info, {}, []
    sums, rounding = {}, {}
    for symbol, value in zip(symbols, occupancy):
        sums[symbol] = sums.get(symbol, 0.0) + value
        if value < 0.999:
            # Half a unit of the last printed decimal, at least the second.
            digits = next((k for k in (2, 3, 4) if abs(round(value, k) - value) < 1e-9), 6)
            rounding[symbol] = rounding.get(symbol, 0.0) + 0.5 * 10.0**-digits
    elements = {s: _integer(sums[s], rounding[s]) for s in rounding}
    elements = {s: n for s, n in elements.items() if n is not None}
    lattice = np.asarray(info.lattice_matrix, float)
    covalent = np.array([i for i, s in enumerate(symbols) if not is_metal_element(s)])
    radius = np.array([get_atomic_radius(s) for s in symbols])
    centres = []
    for centre in covalent:
        if occupancy[centre] < 0.999 or symbols[centre] == "H":
            continue
        delta = fractional_minimum_image(
            info.frac_coords[covalent] - info.frac_coords[centre], lattice
        )
        length = np.linalg.norm(delta @ lattice, axis=1)
        near = [
            int(j)
            for j, d in zip(covalent, length)
            if 0.1 < d < get_bonding_threshold(radius[centre], radius[j], False, False)
        ]
        if not any(occupancy[j] < 0.999 for j in near):
            continue
        count = _integer(sum(occupancy[j] for j in near))
        if count is not None:
            centres.append((int(centre), frozenset(near), count))
    return info, elements, centres


def violations(path: str, method: str, coupled: bool) -> set[str]:
    """What the replicas of one call keep that the occupancies do not allow."""
    info, elements, centres = _expected(path)
    replicas = generate_ordered_replicas_from_disordered_sites(
        path,
        method=method,
        coupled=coupled,
        symmetry_audit=False,
        **METHODS[method],
    )
    found = set()
    for replica in replicas:
        kept = set(replica.disorder_provenance.kept_indices)
        counts = {}
        for index in kept:
            symbol = "H" if info.symbols[index] == "D" else info.symbols[index]
            counts[symbol] = counts.get(symbol, 0) + 1
        found.update(
            symbol for symbol, n in elements.items() if counts.get(symbol, 0) != n
        )
        found.update(
            "centre"
            for centre, near, n in centres
            if centre in kept and len(near & kept) != n
        )
    return found


# Departures the CIF itself explains: (file, coupled) -> names.  ``None`` is
# either setting.
EXCEPTIONS = {
    # Ring C listed at half occupancy although both orientations share them:
    # formula and occupancies both say C6 for the C8 cation.
    ("phenethylammonium_sp_p21m.cif", None): {"C"},
    # coupled=True makes symmetry copies alike, so a ligand pair that is half
    # NO and half CN (NOKGIH01) cannot reach the stated totals.
    ("NOKGIH01.cif", True): {"C", "O"},
}
# Ammonium H occupancies are too low in the CIF.
MAY_DEPART = {"PAP-4.cif": {"H", "centre"}}
# Large structures: optimal mode with the default coupled=False only, to bound CI
# time. The regression table still runs their three modes.
SLOW = (
    "DAC-4",
    "DAN-2",
    "DAP-O4",
    "PAP-4",
    "ZIF-",
    "MAF-4",
    "anhydrousCaffeine",
)
CIFS = sorted(DATA.rglob("*.cif"))


@pytest.mark.parametrize("coupled", (False, True))
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("cif", CIFS, ids=lambda p: p.stem)
def test_replicas_hold_the_counts_of_the_cif(cif: Path, method: str, coupled: bool):
    if cif.name.startswith(SLOW) and (coupled or method != "optimal"):
        pytest.skip("large structure: optimal with coupled=False only")
    _info, elements, centres = _expected(str(cif))
    if not elements and not centres:
        pytest.skip("the occupancies fix no count")
    found = violations(str(cif), method, coupled)
    allowed = EXCEPTIONS.get((cif.name, coupled), EXCEPTIONS.get((cif.name, None)))
    if cif.name in MAY_DEPART:
        assert found <= MAY_DEPART[cif.name]
    else:
        assert found == (allowed or set())
