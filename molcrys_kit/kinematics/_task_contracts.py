"""Model-declared requirements on observable tasks."""

from __future__ import annotations

from typing import Any, Sequence


def scheduled_ring_bonds(model: Any) -> tuple[frozenset[str], ...]:
    """Return the explicit per-bond task requirements of a scheduled ring."""
    provenance = getattr(model, "provenance", {}) or {}
    if provenance.get("ring_bond_policy") != "scheduled":
        return ()
    atoms = tuple(provenance.get("ring_atoms", ()))
    if len(atoms) < 3 or len(set(atoms)) != len(atoms):
        raise ValueError("scheduled ring has invalid atom metadata")
    return tuple(
        frozenset((atoms[i], atoms[(i + 1) % len(atoms)])) for i in range(len(atoms))
    )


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
