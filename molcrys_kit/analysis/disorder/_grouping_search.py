"""Bounded, deterministic split of one assembly into alternatives.

Private helper of :mod:`molcrys_kit.analysis.disorder.grouping`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...constants.config import DISORDER_GROUPING_CONFIG as CONFIG
from ._grouping_score import Lengths, strain_terms


@dataclass(frozen=True)
class Record:
    """Which alternative one site belongs to, and how that was learnt."""

    assembly: str
    alternative: str
    provenance: str  # "cif_part", "symmetry" or "inferred"


_NARROW = "the best split keeps an implausibly narrow bond angle"
_UNSEPARATED = "no split separates every pair that cannot coexist"
_INCONSISTENT = (_NARROW, _UNSEPARATED)


def assign(sites, geometry, members, assembly_id, budget):
    """Split one assembly into alternatives.

    Returns ``(records, reasons, broken, shared_site)``: the record of every
    site that has alternatives, why the split is a compromise (empty when it is
    not), whether it is inconsistent rather than merely uncertain, and whether
    the alternatives are only species sharing one position. Records are empty
    when nothing competes.
    """
    classes: list[list[int]] = []
    for i in sorted(members, key=lambda i: (-geometry.occ[i], i)):
        if (
            classes
            and abs(geometry.occ[classes[-1][0]] - geometry.occ[i])
            <= CONFIG["OCCUPANCY_TOLERANCE"]
        ):
            classes[-1].append(i)
        else:
            classes.append([i])
    chosen: dict[int, str] = {}
    reasons: list[str] = []
    broken = False
    for rank, group in enumerate(classes):
        colours, reason = _partition(sites, geometry, sorted(group), budget)
        broken |= reason in _INCONSISTENT
        if reason and reason not in reasons:
            reasons.append(reason)
        for i, colour in colours.items():
            chosen[i] = f"{rank}.{colour}"
    implausible = _implausibility(geometry, classes, chosen)
    if implausible:
        reasons.append(implausible)
        broken = True
    for i in list(chosen):
        # A site on a symmetry element is shared by the images it touches.
        if sites[i].site_symmetry_order > 1 and not geometry.clash[i]:
            del chosen[i]
    images: dict[str, set] = {}
    for i, alternative in chosen.items():
        images.setdefault(alternative, set()).add(sites[i].sym_op)
    sets = list(images.values())
    by_symmetry = len(sets) > 1 and not set.intersection(*sets)
    # Species sharing one position have nothing to group, so nothing to report.
    shared_site = all(
        geometry.near[i][j][1] < CONFIG["SAME_PLACE_A"]
        for i in members
        for j in geometry.clash[i]
    )
    if shared_site:
        reasons, broken = [], False
    provenance = "symmetry" if by_symmetry else "inferred"
    records = {
        i: Record(assembly_id, alternative, provenance)
        for i, alternative in chosen.items()
    }
    return records, reasons, broken, shared_site


def _implausibility(geometry, classes, chosen) -> str | None:
    """A stranded atom, or alternatives of one choice that differ in content."""
    stranded = "an atom has no bonded neighbour in its own alternative"
    uneven = "alternatives of one choice differ in composition"
    alternatives: dict[str, list[int]] = {}
    for i, name in chosen.items():
        alternatives.setdefault(name, []).append(i)
    for name, found in alternatives.items():
        if len(found) < 2:
            continue
        for i in found:
            if not any(chosen.get(j, name) == name for j in geometry.bonded[i]):
                return stranded

    def formula(name):
        return sorted(geometry.elem[i] for i in alternatives[name])

    for rank, group in enumerate(classes):
        same = [n for n in alternatives if n.split(".")[0] == str(rank)]
        if any(formula(n) != formula(same[0]) for n in same[1:]):
            return uneven
        for other in range(rank + 1, len(classes)):
            total = geometry.occ[group[0]] + geometry.occ[classes[other][0]]
            if abs(total - 1.0) <= CONFIG["OCCUPANCY_TOLERANCE"]:
                pair = [f"{rank}.0", f"{other}.0"]
                if all(n in alternatives for n in pair) and formula(pair[0]) != formula(
                    pair[1]
                ):
                    return uneven
    return None


def _partition(sites, geometry, group, budget) -> tuple[dict[int, int], str | None]:
    """Colour one equal-occupancy class with as few alternatives as possible.

    Returns the colouring and, when it is a compromise, the reason.
    """
    inside = set(group)
    limit = max(1, int(1.0 / max(geometry.occ[group[0]], 1e-3) + 0.1))
    limit = min(limit, CONFIG["MAX_ALTERNATIVES"])
    fallback = None
    for k in range(1, limit + 1):
        found = _search(sites, geometry, group, inside, k, budget)
        if found is None:
            continue
        colours, acute, reason = found
        if not acute:
            return colours, reason
        fallback = fallback or colours
    if fallback is not None:
        return fallback, _NARROW
    return (
        _least_conflicting(geometry, group, inside, limit),
        _UNSEPARATED,
    )


def _least_conflicting(geometry, group, inside, k) -> dict[int, int]:
    """Deterministic last resort when no clash-free colouring was found."""
    colours: dict[int, int] = {}
    for i in _order(geometry, group, inside):
        colours[i] = min(
            range(k),
            key=lambda c: (sum(colours.get(j) == c for j in geometry.clash[i]), c),
        )
    return colours


def _order(geometry, group, inside) -> list[int]:
    """Breadth first over clashes and bonds, so constraints bind early."""
    seen: set[int] = set()
    out: list[int] = []
    for start in sorted(group, key=lambda i: (-len(geometry.clash[i]), i)):
        if start in seen:
            continue
        queue = [start]
        seen.add(start)
        for i in queue:
            out.append(i)
            for j in sorted(geometry.clash[i]) + sorted(geometry.bonded[i]):
                if j in inside and j not in seen:
                    seen.add(j)
                    queue.append(j)
    return out


def _search(sites, geometry, group, inside, k, budget):
    """Best clash-free ``k``-colouring as ``(colours, acute count, doubt)``.

    Ranked by: fewest narrow angles; bond weight kept minus the angular strain
    at every centre; most even element content; least crowding around shared
    centres; then the label suffix as a fixed tie-break. ``doubt`` says why
    the answer is uncertain (the search ran out of budget, or another picture
    scores nearly as well), else ``None``.
    """
    order = _order(geometry, group, inside)
    bonds = {
        i: {j: geometry.weight(i, j) for j in geometry.bonded[i] if j in inside}
        for i in group
    }

    def clash_free(colours) -> bool:
        return all(
            colours[i] != colours[j]
            for i in colours
            for j in geometry.clash[i]
            if j in colours
        )

    # Seeds: symmetry image, then label suffix. They only win ties or give the
    # large-component search a start.
    seeds = []
    for tokens in (
        {i: sites[i].sym_op for i in order},
        {i: sites[i].label[-1:] for i in order},
    ):
        names = sorted(set(tokens.values()), key=str)
        if len(names) == k:
            seed = {i: names.index(tokens[i]) for i in order}
            if clash_free(seed):
                seeds.append(seed)
    greedy = None
    if len(order) > CONFIG["EXACT_LIMIT"]:
        # No exact search for these classes. Don't build the angular and
        # bond-length tables until there is a colouring to score.
        greedy = _greedy(geometry, order, bonds, k)
        if not seeds and not greedy:
            return None

    acute = [
        (i, j, centre if centre in inside else None)
        for i, j, centre in geometry.acute
        if i in inside
        and j in inside
        # A partial centre from another occupancy class is not simultaneous.
        and (centre in inside or centre not in geometry.clash)
    ]
    acute_at: dict[int, list] = {}
    position = {atom: n for n, atom in enumerate(order)}
    for triple in acute:
        last = max((a for a in triple if a is not None), key=position.__getitem__)
        acute_at.setdefault(last, []).append(triple)
    # Upper bound on the bond weight still to be gained after each position.
    remaining = [0.0] * (len(order) + 1)
    for n in range(len(order) - 1, -1, -1):
        i = order[n]
        remaining[n] = remaining[n + 1] + sum(
            max(0.0, w) for j, w in bonds[i].items() if position[j] < n
        )

    def violations(colours, i) -> int:
        return sum(
            colours.get(a) == colours.get(b)
            and (c is None or colours.get(c) == colours[a])
            for a, b, c in acute_at.get(i, ())
        )

    def imbalance(colours) -> int:
        counts: dict[str, list[int]] = {}
        for i, colour in colours.items():
            counts.setdefault(geometry.elem[i], [0] * k)[colour] += 1
        return sum(max(row) - min(row) for row in counts.values())

    pairs = {
        p: w for p, w in geometry.crowding.items() if p[0] in inside and p[1] in inside
    }
    near_pairs: dict[int, list[tuple[int, float]]] = {}
    for (i, j), w in pairs.items():
        near_pairs.setdefault(i, []).append((j, w))
        near_pairs.setdefault(j, []).append((i, w))

    def added_crowding(colours, i) -> float:
        return sum(w for j, w in near_pairs.get(i, ()) if colours.get(j) == colours[i])

    def crowding(colours) -> float:
        return sum(w for (i, j), w in pairs.items() if colours[i] == colours[j])

    strain_at = strain_terms(geometry, inside, position, k)
    lengths = Lengths(geometry, inside, position)

    def picture(colours) -> frozenset:
        """The bonds this colouring draws: blind to renaming the colours."""
        return frozenset(
            (i, j)
            for i in colours
            for j in bonds[i]
            if i < j and colours[i] == colours[j]
        )

    def evaluate(colours, changed=None, best_bad=None):
        bad = 0
        gain = -sum(
            term(colours) for n in range(len(order)) for term in strain_at.get(n, ())
        )
        gain -= lengths.total(colours, len(order))
        for i in order:
            bad += violations(colours, i)
            gain += sum(
                w
                for j, w in bonds[i].items()
                if position[j] < position[i] and colours[j] == colours[i]
            )
        return (bad, -round(gain, 6), imbalance(colours), round(crowding(colours), 6))

    best = None
    for seed in seeds:
        score = evaluate(seed)
        if best is None or score < best[0]:
            best = (score, dict(seed))

    complete = True
    tied = False
    if len(order) <= CONFIG["EXACT_LIMIT"]:
        allowed = max(0, min(CONFIG["NODE_LIMIT"], budget[0]))
        best, spent, tied = _exact(
            geometry,
            order,
            bonds,
            k,
            remaining,
            (violations, imbalance, added_crowding, strain_at, lengths, picture),
            best,
            allowed,
        )
        budget[0] -= spent
        complete = spent < allowed
    else:
        complete = False
    if not complete:
        if len(order) <= CONFIG["EXACT_LIMIT"]:
            greedy = _greedy(geometry, order, bonds, k)
        else:
            evaluate = _local_evaluator(
                order,
                position,
                geometry,
                bonds,
                acute,
                strain_at,
                lengths,
                pairs,
                k,
                evaluate,
            )
        for start in seeds + ([greedy] if greedy else []):
            improved = _improve(geometry, order, k, dict(start), evaluate)
            if best is None or improved[0] < best[0]:
                best = improved
    if best is None:
        return None
    doubt = None
    if not complete:
        doubt = "the search stopped at its budget before trying every split"
    elif tied:
        doubt = "another split that draws different bonds scores nearly as well"
    return best[1], best[0][0], doubt


def _exact(geometry, order, bonds, k, remaining, measures, best, limit):
    """Branch and bound that never visits more than ``limit`` nodes.

    Returns the best colouring, the nodes spent, and whether a colouring that
    draws different bonds comes within ``TIE_MARGIN`` of it.
    """
    violations, imbalance, added_crowding, strain_at, lengths, picture = measures
    colours: dict[int, int] = {}
    nodes = 0
    drawn = picture(best[1]) if best is not None else None
    # Score of the best credible colouring that draws something else.
    other: tuple | None = None

    def rivals(score) -> bool:
        return (
            score[0] == best[0][0]
            and score[2] <= best[0][2]
            and score[1] - best[0][1] < CONFIG["TIE_MARGIN"]
        )

    def visit(n: int, used: int, bad: int, gain: float, crowd: float) -> None:
        nonlocal best, nodes, drawn, other
        if nodes >= limit:
            return
        nodes += 1
        if best is not None:
            tied = other is not None and rivals(other)
            # Until a rival is known, keep looking within the margin of the best.
            floor = (bad, -round(gain + remaining[n], 6))
            reach = (best[0][0], best[0][1] + (0.0 if tied else CONFIG["TIE_MARGIN"]))
            if floor > reach:
                return
            # Crowding only grows; an even split cannot be improved on.
            if (
                tied
                and floor == best[0][:2]
                and best[0][2] == 0
                and crowd > best[0][3] + 1e-6
            ):
                return
        if n == len(order):
            if used != k:
                return
            score = (bad, -round(gain, 6), imbalance(colours), round(crowd, 6))
            here = picture(colours)
            if best is None or score < best[0]:
                if best is not None and here != drawn:
                    other = best[0]
                best, drawn = (score, dict(colours)), here
            elif here != drawn and (
                other is None or not rivals(other) and rivals(score)
            ):
                other = score
            return
        i = order[n]
        taken = {colours[j] for j in geometry.clash[i] if j in colours}
        options = []
        for colour in range(min(used + 1, k)):
            if colour in taken:
                continue
            extra = sum(w for j, w in bonds[i].items() if colours.get(j) == colour)
            colours[i] = colour
            extra -= sum(term(colours) for term in strain_at.get(n, ()))
            cost, undo = lengths.add(colours, n)
            lengths.undo(undo)
            extra -= cost
            options.append((-extra, added_crowding(colours, i), colour))
            del colours[i]
        for negative, added, colour in sorted(options):
            colours[i] = colour
            _cost, undo = lengths.add(colours, n)
            visit(
                n + 1,
                max(used, colour + 1),
                bad + violations(colours, i),
                gain - negative,
                crowd + added,
            )
            lengths.undo(undo)
            del colours[i]

    visit(0, 0, 0, 0.0, 0.0)
    return best, nodes, other is not None and rivals(other)


def _greedy(geometry, order, bonds, k):
    colours: dict[int, int] = {}
    for i in order:
        options = [
            c for c in range(k) if all(colours.get(j) != c for j in geometry.clash[i])
        ]
        if not options:
            return None
        colours[i] = max(
            options,
            key=lambda c: (
                sum(w for j, w in bonds[i].items() if colours.get(j) == c),
                -c,
            ),
        )
    return colours


def _improve(geometry, order, k, colours, evaluate):
    """Swap colours on connected clash chains while the score improves."""
    score = evaluate(colours)
    trials = 0
    for _pass in range(8):
        changed = False
        for i in order:
            for other in range(k):
                mine = colours[i]
                if other == mine or trials >= CONFIG["TRIAL_LIMIT"]:
                    continue
                trials += 1
                chain = [i]
                seen = {i}
                for a in chain:
                    for b in geometry.clash[a]:
                        if (
                            b in colours
                            and b not in seen
                            and colours[b] in (mine, other)
                        ):
                            seen.add(b)
                            chain.append(b)
                trial = dict(colours)
                for a in chain:
                    trial[a] = other if colours[a] == mine else mine
                trial_score = evaluate(trial, chain, score[0])
                if trial_score < score:
                    colours, score, changed = trial, trial_score, True
                    if hasattr(evaluate, "accept"):
                        evaluate.accept()
        if not changed:
            break
    return score, colours


def _local_evaluator(
    order, position, geometry, bonds, acute, strain_at, lengths, pairs, k, reference
):
    """Score a clash-chain swap without rescoring unaffected neighbourhoods.

    Keep per-term contributions of the last accepted colouring. Bond-length
    scatter is global, so reduce the selected lengths by element pair using
    the same sum of squared deviations as Lengths.add. Near a rounding
    boundary use the original accumulation order.
    """
    affected = {i: set() for i in order}
    terms = []
    for group in strain_at.values():
        for term in group:
            for i in term.dependencies:
                affected[i].add(len(terms))
            terms.append(term)
    strain = [0.0] * len(terms)
    codes = {}
    elements = np.array([codes.setdefault(geometry.elem[i], len(codes)) for i in order])

    def indices(items):
        return np.array([position[i] for i in items], dtype=int)

    left = indices(i for i, _, _ in acute)
    right = indices(j for _, j, _ in acute)
    centre = indices(i if c is None else c for i, _, c in acute)
    edges = [
        (i, j, w)
        for i in order
        for j, w in bonds[i].items()
        if position[j] < position[i]
    ]
    first = indices(i for i, _, _ in edges)
    second = indices(j for _, j, _ in edges)
    weights = np.array([w for _, _, w in edges])
    kinds = {}
    rows = [row for group in lengths.at.values() for row in group]
    start = indices(i for i, _, _, _ in rows)
    end = indices(i if j is None else j for i, j, _, _ in rows)
    kind = np.array(
        [kinds.setdefault(key, len(kinds)) for _, _, key, _ in rows], dtype=int
    )
    distances = np.array([d for _, _, _, d in rows])
    pending = {}

    def accept():
        for n, value in pending.items():
            strain[n] = value

    def evaluate(colours, changed=None, best_bad=None):
        c = np.fromiter((colours[i] for i in order), dtype=int, count=len(order))
        bad = int(np.count_nonzero((c[left] == c[right]) & (c[left] == c[centre])))
        if best_bad is not None and bad > best_bad:
            # Lexicographically worse regardless of strain, bonds or balance.
            return (bad,)
        touched = (
            range(len(terms))
            if changed is None
            else set().union(*(affected[i] for i in changed))
        )
        pending.clear()
        pending.update((n, terms[n](colours)) for n in touched)
        energy = sum(strain) + sum(v - strain[n] for n, v in pending.items())
        if changed is None:
            accept()
        selected = c[start] == c[end]
        d, groups = distances[selected], kind[selected]
        means = np.bincount(groups, weights=d) / np.maximum(1, np.bincount(groups))
        scatter = np.sum((d - means[groups]) ** 2)
        gain = float(
            weights[c[first] == c[second]].sum()
            - energy
            - CONFIG["LENGTH_WEIGHT"] * scatter
        )
        # Guard the six-decimal tie break against reduction-order roundoff.
        if abs(gain - round(gain, 6)) >= 0.4999e-6:
            return reference(colours)
        counts = np.bincount(elements * k + c, minlength=len(codes) * k).reshape(-1, k)
        crowd = sum(w for (i, j), w in pairs.items() if colours[i] == colours[j])
        return bad, -round(gain, 6), int(np.ptp(counts, axis=1).sum()), round(crowd, 6)

    evaluate.accept = accept
    return evaluate
