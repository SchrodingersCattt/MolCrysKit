"""Truth model for substitutional disorder, independent of the resolver.

A *place* is what the CIF lists as competing occupants: a name, the rows of
each occupant (the first row of each is its anchor) and the probability of
each.  The cell holds one *instance* of a place per image of its anchor.  A
replica is read back from ``kept_indices``: every instance must hold exactly
one occupant, whole, and nothing of the others.
"""

from __future__ import annotations

import itertools
import warnings
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.stats import binomtest, chisquare

from molcrys_kit.analysis.disorder.process import (
    generate_ordered_replicas_from_disordered_sites,
)
from molcrys_kit.io.cif import scan_cif_disorder

#: Deterministic seeds: a test either always passes or always fails.
SEEDS = range(1000, 1000 + 4000)
P_MIN = 1e-4


@dataclass(frozen=True)
class Place:
    name: str
    occupants: tuple  # ((occupant name, (row labels, ...)), ...)
    probability: tuple  # same order as occupants

    @property
    def p(self) -> dict:
        return {name: p for (name, _), p in zip(self.occupants, self.probability)}


def place(name, **occupants) -> Place:
    """``place("x", NO=(0.7, "N1", "O1"), ON=(0.3, "O2", "N2"))``."""
    return Place(
        name,
        tuple((key, tuple(value[1:])) for key, value in occupants.items()),
        tuple(value[0] for value in occupants.values()),
    )


@dataclass(frozen=True)
class Exactly:
    """In each entity exactly ``count`` of the places hold ``occupant``.

    ``places`` names them; with ``centre`` the instances are grouped by the
    nearest image of that row (the Fe of a mixed NO/CN sphere), otherwise the
    named places of image 0 form the one entity (files without symmetry).
    """

    places: tuple
    occupant: str
    count: int = 1
    centre: str | None = None


@dataclass
class Case:
    name: str
    path: str
    places: tuple
    rules: tuple = ()
    #: place names whose instances are drawn independently of each other
    independent: tuple = ()
    coupled: bool = False
    notes: tuple = ()  # kinds of message the default run must give
    draws: int = 100
    #: places whose mix in one cell the spec does not fix (orientation flips)
    any_mix: tuple = ()

    def __str__(self) -> str:
        return self.name + ("-coupled" if self.coupled else "")


@lru_cache(maxsize=None)
def _info(path):
    return scan_cif_disorder(path)


def _distance(info, i, j) -> float:
    delta = info.frac_coords[i] - info.frac_coords[j]
    delta -= np.round(delta)
    return float(np.linalg.norm(delta @ np.asarray(info.lattice_matrix)))


@lru_cache(maxsize=None)
def instances(path, places):
    """``{(place, image): {occupant: frozenset of source sites}}``."""
    info = _info(path)
    sites = {}
    for index, label in enumerate(info.labels):
        sites.setdefault(label, []).append(index)
    found = {}
    for item in places:
        first_anchor = item.occupants[0][1][0]
        for image, seed in enumerate(sites[first_anchor]):
            table = {}
            for occupant, rows in item.occupants:
                anchor = min(sites[rows[0]], key=lambda j: _distance(info, seed, j))
                table[occupant] = frozenset(
                    [anchor]
                    + [
                        min(sites[row], key=lambda j: _distance(info, anchor, j))
                        for row in rows[1:]
                    ]
                )
            found[item.name, image] = table
        for occupant, rows in item.occupants:
            used = [found[item.name, k][occupant] for k in range(len(sites[first_anchor]))]
            merged = frozenset().union(*used)
            assert len(merged) == len(used) * len(rows) == sum(
                len(sites[row]) for row in rows
            ), f"truth model does not partition {item.name}/{occupant}"
    return found


def entities(case):
    """``[(rule, [instance keys])]``."""
    info = _info(case.path)
    table = instances(case.path, case.places)
    result = []
    for rule in case.rules:
        keys = [key for key in table if key[0] in rule.places]
        if rule.centre is None:
            result.append((rule, keys))
            continue
        centres = [i for i, label in enumerate(info.labels) if label == rule.centre]
        groups = {}
        for key in keys:
            anchor = next(iter(table[key][rule.occupant]))
            centre = min(centres, key=lambda c: _distance(info, anchor, c))
            groups.setdefault(centre, []).append(key)
        result += [(rule, members) for members in groups.values()]
    return result


def states(case, kept) -> dict:
    """Occupant of every instance; ``BROKEN:...`` where not exactly one is whole."""
    kept = set(kept)
    result = {}
    for key, table in instances(case.path, case.places).items():
        whole = [name for name, sites in table.items() if sites <= kept]
        present = {name for name, sites in table.items() if sites & kept}
        if len(whole) == 1 and present == set(whole):
            result[key] = whole[0]
        else:
            shown = sorted(_info(case.path).labels[i] for s in table.values() for i in s & kept)
            result[key] = f"BROKEN:{'+'.join(shown) or 'empty'}"
    return result


@dataclass
class Run:
    kept: list
    crystal: object
    messages: list
    findings: list


def _run(path, **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = generate_ordered_replicas_from_disordered_sites(
            path, return_kept_indices=True, **options
        )
    spoken = [str(w.message) for w in caught]
    runs = []
    for crystal, kept in results:
        provenance = crystal.disorder_provenance
        findings = list(getattr(provenance, "composition_findings", ()) or ())
        runs.append(
            Run(list(kept), crystal, spoken + list(provenance.notes), findings)
        )
    return runs


@lru_cache(maxsize=None)
def optimal(path, coupled):
    return _run(path, method="optimal", coupled=coupled)[0]


@lru_cache(maxsize=None)
def enumerated(path, coupled):
    return _run(path, method="enumerate", generate_count=64, coupled=coupled)


@lru_cache(maxsize=None)
def _drawn(path, coupled, count):
    return tuple(
        tuple(
            _run(path, method="random", random_seed=seed, coupled=coupled,
                 symmetry_audit=False)[0].kept
        )
        for seed in SEEDS[:count]
    )


def drawn(case):
    """One state table per seed, each an independent draw of one replica."""
    return [states(case, kept) for kept in _drawn(case.path, case.coupled, case.draws)]


# -- checks -------------------------------------------------------------------


def broken(table) -> dict:
    return {key: value for key, value in table.items() if value.startswith("BROKEN")}


def violated(case, table) -> list:
    bad = []
    for rule, members in entities(case):
        have = sum(table[key] == rule.occupant for key in members)
        if have != rule.count:
            bad.append((rule.occupant, have, rule.count, members))
    return bad


def check_marginals(case, draws) -> list:
    """Every occupant of every instance appears with its occupancy."""
    bad = []
    for item in case.places:
        keys = [k for k in draws[0] if k[0] == item.name]
        for occupant, p in item.p.items():
            counts = [sum(d[key] == occupant for d in draws) for key in keys]
            pooled = sum(counts)
            for label, have, n in [
                *((f"image {k[1]}", c, len(draws)) for k, c in zip(keys, counts)),
                ("all images", pooled, len(draws) * len(keys)),
            ]:
                pvalue = binomtest(have, n, p).pvalue
                if pvalue < P_MIN:
                    bad.append(
                        f"{item.name}={occupant} {label}: {have}/{n} = {have / n:.3f}, "
                        f"expected {p:.3f} (p={pvalue:.1e})"
                    )
    return bad


def check_joint(samples, expected: dict) -> str | None:
    """Chi-square of observed categories against ``{category: probability}``."""
    counts = Counter(samples)
    impossible = {k: v for k, v in counts.items() if expected.get(k, 0.0) == 0.0}
    if impossible:
        return f"impossible outcomes {impossible}"
    keys = [k for k, p in expected.items() if p > 0]
    total = sum(expected[k] for k in keys)
    observed = [counts.get(k, 0) for k in keys]
    wanted = [expected[k] / total * len(samples) for k in keys]
    pvalue = chisquare(observed, wanted).pvalue
    if pvalue < P_MIN:
        shown = ", ".join(
            f"{k}: {o} (expected {w:.0f})" for k, o, w in zip(keys, observed, wanted)
        )
        return f"p={pvalue:.1e}: {shown}"
    return None


def independent_pairs(case, draws) -> list:
    """Any two instances of ``case.independent`` places are uncorrelated."""
    keys = [k for k in draws[0] if k[0] in case.independent]
    lookup = {item.name: item.p for item in case.places}
    bad = []
    pairs = list(itertools.combinations(keys, 2))
    # Neighbouring pairs in file order and first-to-last: enough to catch
    # locked images without testing every pair.
    chosen = [p for p in pairs if keys.index(p[1]) - keys.index(p[0]) == 1] + pairs[-1:]
    for a, b in dict.fromkeys(chosen + pairs[: len(keys) - 1]):
        expected = {
            (x, y): px * py
            for x, px in lookup[a[0]].items()
            for y, py in lookup[b[0]].items()
        }
        problem = check_joint([(d[a], d[b]) for d in draws], expected)
        if problem:
            bad.append(f"{a} x {b}: {problem}")
    # Disjoint pairs with the same expectation pooled: enough samples to tell a
    # 9 % combination from a missing one.
    pooled = {}
    for a, b in zip(keys[::2], keys[1::2]):
        expected = tuple(
            ((x, y), px * py)
            for x, px in lookup[a[0]].items()
            for y, py in lookup[b[0]].items()
        )
        pooled.setdefault(expected, []).extend((d[a], d[b]) for d in draws)
    for expected, samples in pooled.items():
        problem = check_joint(samples, dict(expected))
        if problem:
            bad.append(f"pooled disjoint pairs: {problem}")
    return bad


def _isomeric(case, item) -> bool:
    """Every occupant of the place has the same elements (flip, NO/ON)."""
    info = _info(case.path)
    tables = instances(case.path, case.places)[item.name, 0]
    return len({tuple(sorted(info.symbols[i] for i in s)) for s in tables.values()}) == 1


def representative(case, table, *, composition_only=False) -> list:
    """Counts per place in one cell are the integers nearest to the occupancy.

    Where rounding every occupant separately cannot add up to the number of
    instances (three occupants, halves) any floor/ceiling split is accepted.
    Places under a rule are held to the rule, not to this.  With
    ``composition_only`` (enumerate: the composition is fixed, arrangements are
    free) places whose occupants are isomers are not held to it either.
    """
    ruled = {name for rule in case.rules for name in rule.places}
    bad = []
    for item in case.places:
        if item.name in ruled or item.name in case.any_mix:
            continue
        if composition_only and _isomeric(case, item):
            continue
        keys = [k for k in table if k[0] == item.name]
        n = len(keys)
        rounded = {o: int(np.floor(n * p + 0.5)) for o, p in item.p.items()}
        exact = sum(rounded.values()) == n and not any(
            abs((n * p) % 1 - 0.5) < 0.01 for p in item.p.values()
        )
        have = {o: sum(table[k] == o for k in keys) for o in item.p}
        for occupant, p in item.p.items():
            low, high = int(np.floor(n * p + 1e-6)), int(np.ceil(n * p - 1e-6))
            wanted = (rounded[occupant],) if exact else (low, high)
            if have[occupant] not in wanted:
                bad.append(
                    f"{item.name}: {have[occupant]} x {occupant} of {n}, "
                    f"occupancy {p:.3f} asks {'/'.join(map(str, sorted(set(wanted))))}"
                )
    return bad


MESSAGE = {
    "approximate": r"supercell|super-cell|solid solution|representative|approximat|固溶|超胞",
    "ambiguous": r"ambig|interpretation|歧义",
    "charge": r"charge|electroneutral|aliovalent|电荷|异价",
    "missing_h": r"incomplete|missing hydrogen|hydrogen[^.]*missing|no hydrogen|lists no H|缺",
}
