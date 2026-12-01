"""Reference-geometry checks for explicit atom CIP assertions.

Only definite R/S disagreements are refused. CIP ties, unsupported periodic
ligands and missing chemistry stay indeterminate and never become a claim that
the full path or its bond stereochemistry was independently CIP-verified.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from ..chemistry.models import (
    BondKind,
    Embedding,
    FiniteChemicalEntity,
    PeriodicChemicalEntity,
)
from ..chemistry.stereo import StereoKind, assign_stereochemistry
from .errors import KinematicError


def _reference_atom_cip_checks(view: Any) -> dict[str, dict[str, str | None]]:
    """Compare R/S assertions with CIP assignments on current view positions."""
    entities = list(
        getattr(getattr(view.structure, "chemistry", None), "components", ()) or ()
    )
    labels: dict[str, set[str]] = {}
    for component in view.components:
        arrays = getattr(component.source, "arrays", {})
        for key in ("stereochemistry", "cip_code", "stereo"):
            if key in arrays:
                for atom_id, raw in zip(component.atom_ids, arrays[key]):
                    label = str(raw).strip()
                    if label in {"R", "S"}:
                        labels.setdefault(atom_id, set()).add(label)
        entity = getattr(component.source, "chemical_entity", None)
        if entity is not None and not any(entity is existing for existing in entities):
            entities.append(entity)
    for entity in entities:
        for atom in getattr(entity, "atoms", ()) or ():
            label = getattr(atom, "stereochemistry", None)
            if isinstance(label, str) and label in {"R", "S"}:
                labels.setdefault(str(atom.atom_id), set()).add(label)
    for atom_id, declared in labels.items():
        if atom_id not in view.index_of:
            raise KinematicError(f"typed stereocenter {atom_id!r} is not in the model")
        if len(declared) > 1:
            raise KinematicError(
                f"conflicting R/S declarations for stereocenter {atom_id!r}"
            )
    checks = {
        atom_id: {
            "declared": next(iter(declared)),
            "observed": None,
            "status": "indeterminate",
            "reason": "no compatible typed chemistry graph",
        }
        for atom_id, declared in labels.items()
    }
    outcomes: dict[str, list[tuple[str | None, str]]] = {
        atom_id: [] for atom_id in labels
    }
    seen_entities: set[int] = set()
    for entity in entities:
        if id(entity) in seen_entities:
            continue
        seen_entities.add(id(entity))
        if not isinstance(entity, (FiniteChemicalEntity, PeriodicChemicalEntity)):
            continue
        ids = tuple(atom.atom_id for atom in entity.atoms)
        relevant = set(ids) & set(labels)
        if not relevant:
            continue
        if any(atom_id not in view.index_of for atom_id in ids):
            raise KinematicError("typed chemistry contains an atom outside the model")
        owners = [
            component
            for component in view.components
            if set(component.atom_ids) == set(ids)
        ]
        if len(owners) != 1:
            raise KinematicError(
                "typed chemistry does not match a complete model component"
            )
        if any(
            atom.element != view.symbols[view.index_of[atom.atom_id]]
            for atom in entity.atoms
        ):
            raise KinematicError("typed chemistry element does not match the model")
        from .decomposition import _component_graph

        owner = owners[0]
        graph = _component_graph(
            view, owner, require_finite=True, allow_image_shifts=True
        )
        model_edges = {
            frozenset((owner.atom_ids[int(left)], owner.atom_ids[int(right)]))
            for left, right in graph.edges()
        }
        typed_edges = [
            frozenset((bond.atom1_id, bond.atom2_id))
            for bond in entity.bonds
            if bond.kind not in {BondKind.IONIC, BondKind.METALLIC}
        ]
        if set(typed_edges) != model_edges or len(typed_edges) != len(set(typed_edges)):
            for atom_id in relevant:
                outcomes[atom_id].append((None, "typed and model bond graphs differ"))
            continue
        # CIP's explicit @/@@ token route is independent of coordinates. Clear
        # relevant atom tokens to request only a coordinate-derived assignment.
        geometry_entity = replace(
            entity,
            atoms=tuple(
                replace(atom, stereochemistry=None)
                if atom.atom_id in relevant
                else atom
                for atom in entity.atoms
            ),
        )
        embedding = Embedding(
            coordinates_A=tuple(
                (
                    atom_id,
                    tuple(
                        float(value) for value in view.positions[view.index_of[atom_id]]
                    ),
                )
                for atom_id in ids
            ),
            cell_A=(
                tuple(tuple(float(value) for value in row) for row in view.lattice)
                if view.lattice is not None and any(view.pbc)
                else None
            ),
        )
        try:
            report = assign_stereochemistry(geometry_entity, embedding)
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            for atom_id in relevant:
                outcomes[atom_id].append(
                    (None, f"CIP assignment unavailable: {type(exc).__name__}")
                )
            continue
        for atom_id in relevant:
            descriptor = next(
                (
                    item
                    for item in report.descriptors
                    if item.kind is StereoKind.TETRAHEDRAL
                    and item.center_atom_id == atom_id
                ),
                None,
            )
            observed = descriptor.descriptor if descriptor is not None else None
            if observed not in {"R", "S"}:
                reason = (
                    descriptor.reason
                    if descriptor is not None
                    else "CIP center is incomplete or absent"
                )
                outcomes[atom_id].append((None, reason))
                continue
            declared = checks[atom_id]["declared"]
            if observed != declared:
                raise KinematicError(
                    f"stereocenter {atom_id!r} declares {declared} but reference geometry assigns {observed}"
                )
            outcomes[atom_id].append(
                (observed, "coordinate-derived R/S matches the declaration")
            )
    for atom_id, values in outcomes.items():
        if not values:
            continue
        if all(observed is not None for observed, _ in values):
            checks[atom_id].update(
                observed=values[0][0], status="matched", reason=values[0][1]
            )
        else:
            checks[atom_id].update(
                reason=next(reason for observed, reason in values if observed is None)
            )
    return checks
