"""Model-declared requirements on observable tasks."""

from __future__ import annotations

from typing import Any, Sequence


def _is_multi_ring(provenance: dict[str, Any]) -> bool:
    """True when the model declares more than one ring block."""
    if provenance.get("ring_system_kind"):
        return True
    blocks = provenance.get("ring_atom_blocks")
    return blocks is not None and len(tuple(blocks)) > 1


def _cycle_from_ring_atoms(provenance: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    """Legacy monocycle fallback: walk ``ring_atoms`` once, including the close."""
    atoms = tuple(provenance.get("ring_atoms", ()))
    if len(atoms) < 3 or len(set(atoms)) != len(atoms):
        raise ValueError("scheduled ring has invalid atom metadata")
    return tuple(
        (str(atoms[i]), str(atoms[(i + 1) % len(atoms)])) for i in range(len(atoms))
    )


def _parse_ring_bond_edges(raw: Any) -> tuple[tuple[str, str], ...]:
    """Parse a declared edge list. An empty list is not a cycle walk."""
    if raw is None or len(tuple(raw)) == 0:
        raise ValueError("scheduled ring_bond_edges is missing or empty")
    pairs: list[tuple[str, str]] = []
    seen: set[frozenset[str]] = set()
    for item in raw:
        try:
            source, target = tuple(item)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "scheduled ring_bond_edges entries must be pairs"
            ) from error
        source, target = str(source), str(target)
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


def _invariant_ring_bonds(model: Any) -> set[frozenset[str]]:
    """Zero-image distance invariants that the ring builders name ``ring_bond_*``."""
    from .constraints import DistanceConstraint

    found: set[frozenset[str]] = set()
    for item in getattr(model, "invariants", ()) or ():
        if not isinstance(item, DistanceConstraint) or any(item.image_shift):
            continue
        if not str(getattr(item, "name", "") or "").startswith("ring_bond_"):
            continue
        found.add(frozenset((str(item.atom_id_a), str(item.atom_id_b))))
    return found


def ring_bond_edge_pairs(model: Any) -> tuple[tuple[str, str], ...]:
    """Ordered unique ring bonds from ``ring_bond_edges``.

    A monocyclic model stores the cycle, including the closing bond. A ring
    system stores each fused, spiro, or bridge edge once. Walking
    ``ring_atoms`` is only the fallback for a legacy monocycle that has no
    ``ring_bond_edges`` field. A multi-ring model with a missing, empty, or
    inconsistent edge list is refused. When ring-bond invariants are present,
    a declared edge list must be the same set.
    """
    provenance = dict(getattr(model, "provenance", {}) or {})
    if provenance.get("ring_bond_policy") != "scheduled":
        return ()
    multi_ring = _is_multi_ring(provenance)
    if "ring_bond_edges" not in provenance:
        if multi_ring:
            raise ValueError("scheduled multi-ring model requires ring_bond_edges")
        return _cycle_from_ring_atoms(provenance)
    pairs = _parse_ring_bond_edges(provenance.get("ring_bond_edges"))
    invariants = _invariant_ring_bonds(model)
    declared = {frozenset(pair) for pair in pairs}
    if invariants and declared != invariants:
        raise ValueError(
            "scheduled ring_bond_edges does not match the ring-bond invariants"
        )
    if multi_ring and not invariants:
        raise ValueError(
            "scheduled multi-ring model has ring_bond_edges but no ring-bond invariants"
        )
    return pairs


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
