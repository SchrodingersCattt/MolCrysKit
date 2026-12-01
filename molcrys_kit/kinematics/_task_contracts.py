"""Model-declared requirements on observable tasks."""

from __future__ import annotations

from typing import Any, Sequence


def ring_bond_edge_pairs(model: Any) -> tuple[tuple[str, str], ...]:
    """Ordered unique ring bonds from ``ring_bond_edges``.

    A monocyclic model stores the cycle, including the closing bond. A ring
    system stores each fused, spiro, or bridge edge once. Walking
    ``ring_atoms`` is only the fallback for a scheduled model that predates
    the edge list, and that fallback is a single cycle.
    """
    provenance = getattr(model, "provenance", {}) or {}
    if provenance.get("ring_bond_policy") != "scheduled":
        return ()
    raw = provenance.get("ring_bond_edges")
    if raw:
        pairs: list[tuple[str, str]] = []
        seen: set[frozenset[str]] = set()
        for item in raw:
            if len(tuple(item)) != 2:
                raise ValueError("scheduled ring_bond_edges entries must be pairs")
            source, target = str(item[0]), str(item[1])
            if not source or not target or source == target:
                raise ValueError("scheduled ring_bond_edges has an invalid pair")
            key = frozenset((source, target))
            if key in seen:
                raise ValueError("scheduled ring_bond_edges repeats a bond")
            seen.add(key)
            pairs.append((source, target))
        if len(pairs) < 3:
            raise ValueError("scheduled ring_bond_edges has fewer than three bonds")
        return tuple(pairs)
    atoms = tuple(provenance.get("ring_atoms", ()))
    if len(atoms) < 3 or len(set(atoms)) != len(atoms):
        raise ValueError("scheduled ring has invalid atom metadata")
    return tuple(
        (str(atoms[i]), str(atoms[(i + 1) % len(atoms)])) for i in range(len(atoms))
    )


def scheduled_ring_bonds(model: Any) -> tuple[frozenset[str], ...]:
    """Return the explicit per-bond task requirements of a scheduled ring."""
    return tuple(frozenset(pair) for pair in ring_bond_edge_pairs(model))


def missing_scheduled_bond_tasks(
    model: Any, tasks: Sequence[Any]
) -> tuple[frozenset[str], ...]:
    """Find ring bonds without an explicit hard distance target."""
    from .composite_observable import CompositeObservable
    from .observables import AtomDistance

    required = scheduled_ring_bonds(model)
    if not required:
        return ()

    def leaves(observable: Any):
        if isinstance(observable, CompositeObservable):
            for child in observable.observables:
                yield from leaves(child)
        else:
            yield observable

    present = set()
    for task in tasks:
        if getattr(task, "mode", None) != "hard":
            continue
        for observable in leaves(task.observable):
            if type(observable) is AtomDistance and not any(observable.image_shift):
                present.add(frozenset((observable.atom_id_a, observable.atom_id_b)))
    return tuple(pair for pair in required if pair not in present)
