"""Independent reference-geometry checks for declared double-bond labels.

The existing CIP kernel is evaluated per edge on a temporary graph with all
bond stereo tokens removed. Unsupported chemistry or image gauges remain
indeterminate; neither a reference match nor the geometric trajectory guard is
a claim of complete stereochemical validation.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..chemistry.models import (
    BondKind,
    Embedding,
    FiniteChemicalEntity,
    PeriodicChemicalEntity,
)
from ..chemistry.stereo import _adjacency, _assign_double_bond
from ..constants.config import CHEMISTRY_PERCEPTION_CONFIG
from .errors import KinematicError

_LABELS = {"E", "Z", "CIS", "TRANS"}


def _stereo_label(raw: Any) -> str | None:
    label = str(raw).strip().upper() if raw is not None else ""
    return label if label in _LABELS else None


def _entities(view: Any) -> list[Any]:
    chemistry = getattr(view.structure, "chemistry", None)
    result = list(getattr(chemistry, "components", ()) or ())
    for component in view.components:
        entity = getattr(component.source, "chemical_entity", None)
        if entity is not None and not any(entity is item for item in result):
            result.append(entity)
    return result


def _graph_stereo_bonds(view: Any) -> list[Any]:
    """Return explicit graph-edge declarations, never geometry-inferred labels."""
    found = []
    for component in view.components:
        graph = getattr(component.source, "_graph", None)
        if graph is None or graph.graph.get("_molcrys_geometry_inferred", False):
            continue
        for first, second, data in graph.edges(data=True):
            raw = data.get("stereochemistry")
            label = _stereo_label(raw)
            if label is None:
                normalized = str(raw).strip().upper() if raw is not None else ""
                if normalized not in {
                    "",
                    ".",
                    "?",
                    "NONE",
                    "NAN",
                    "UNKNOWN",
                    "UNSPECIFIED",
                }:
                    raise KinematicError(
                        f"unsupported graph bond stereochemistry {raw!r}"
                    )
                continue
            first, second = int(first), int(second)
            if (
                first == second
                or min(first, second) < 0
                or max(first, second) >= component.n_atoms
            ):
                raise KinematicError(
                    "stereochemical graph bond has invalid atom indices"
                )
            found.append(
                SimpleNamespace(
                    atom1_id=component.atom_ids[first],
                    atom2_id=component.atom_ids[second],
                    stereochemistry=label,
                    order=data.get("order"),
                    kind=data.get("kind", data.get("role")),
                    aromatic=data.get("aromatic", False),
                )
            )
    return found


def _reference_bond_cip_checks(
    view: Any, *, enabled: bool = True
) -> list[dict[str, Any]]:
    """Check each declared E/Z against the same edge's independent geometry."""
    entities = _entities(view)
    declarations: dict[tuple[str, str], set[str]] = {}
    for entity in entities:
        for bond in getattr(entity, "bonds", ()) or ():
            label = _stereo_label(getattr(bond, "stereochemistry", None))
            if label is not None:
                key = tuple(sorted((str(bond.atom1_id), str(bond.atom2_id))))
                declarations.setdefault(key, set()).add(label)
    for bond in _graph_stereo_bonds(view):
        key = tuple(sorted((bond.atom1_id, bond.atom2_id)))
        declarations.setdefault(key, set()).add(bond.stereochemistry)
    for (first, second), labels in declarations.items():
        if first == second or first not in view.index_of or second not in view.index_of:
            raise KinematicError(
                "stereochemical bond refers to invalid or unknown atoms"
            )
        if {"E", "Z"}.issubset(labels):
            raise KinematicError(
                f"conflicting E/Z declarations for bond {first}-{second}"
            )

    checks = []
    for key in sorted(declarations):
        first, second = key
        for label in sorted(declarations[key]):
            record = {
                "atoms": list(key),
                "declared": label,
                "observed": None,
                "status": "indeterminate",
                "reason": "no compatible typed chemistry graph",
            }
            if not enabled:
                record["reason"] = (
                    "stereochemistry preservation disabled; reference E/Z was not checked"
                )
            elif label in {"CIS", "TRANS"}:
                record["reason"] = (
                    "cis/trans does not specify CIP-ranked E/Z without a ligand mapping"
                )
            else:
                outcomes = []
                for entity in entities:
                    if not isinstance(
                        entity, (FiniteChemicalEntity, PeriodicChemicalEntity)
                    ):
                        continue
                    matches = [
                        b
                        for b in entity.bonds
                        if frozenset((str(b.atom1_id), str(b.atom2_id)))
                        == frozenset(key)
                    ]
                    if not matches:
                        continue
                    if len(matches) != 1:
                        outcomes.append(
                            (None, "multiple typed bonds share the same endpoints")
                        )
                        continue
                    outcomes.append(_geometry_descriptor(view, entity, matches[0]))
                for observed, reason in outcomes:
                    if observed is not None and observed != label:
                        raise KinematicError(
                            f"bond {first}-{second} declares {label} but reference geometry assigns {observed}"
                        )
                if outcomes and all(observed is not None for observed, _ in outcomes):
                    record.update(
                        observed=outcomes[0][0], status="matched", reason=outcomes[0][1]
                    )
                elif outcomes:
                    record["reason"] = next(
                        reason for observed, reason in outcomes if observed is None
                    )
            checks.append(record)
    return checks


def _geometry_descriptor(view: Any, entity: Any, bond: Any) -> tuple[str | None, str]:
    """Run CIP on one explicitly identified edge with current coordinates."""
    from .decomposition import _component_graph

    ids = tuple(str(atom.atom_id) for atom in entity.atoms)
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
    owner = owners[0]
    graph = _component_graph(view, owner, require_finite=True, allow_image_shifts=True)
    model_edges = {
        frozenset((owner.atom_ids[int(a)], owner.atom_ids[int(b)]))
        for a, b in graph.edges()
    }
    typed_edges = [
        frozenset((item.atom1_id, item.atom2_id))
        for item in entity.bonds
        if item.kind not in {BondKind.IONIC, BondKind.METALLIC}
    ]
    if set(typed_edges) != model_edges or len(typed_edges) != len(set(typed_edges)):
        return None, "typed and model bond graphs differ"
    if any(view.pbc):
        from ._ring_unsaturation import _require_contiguous_periodic_reference

        try:
            _require_contiguous_periodic_reference(view, owner, graph)
        except KinematicError:
            return None, "periodic bond images lack a verified current coordinate gauge"
    if bond.kind not in {BondKind.COVALENT, BondKind.UNKNOWN}:
        return None, "double-bond kind is not covalent"
    order_tol = float(CHEMISTRY_PERCEPTION_CONFIG["BOND_ORDER_INTEGRAL_TOLERANCE"])
    if (
        bond.order is None
        or not np.isfinite(bond.order)
        or not np.isclose(bond.order, 2.0, atol=order_tol, rtol=0)
        or bond.aromatic
    ):
        return None, "double-bond order or aromatic character is unresolved"
    if any(
        item.kind not in {BondKind.IONIC, BondKind.METALLIC}
        and not item.aromatic
        and (item.order is None or not np.isfinite(item.order))
        for item in entity.bonds
    ):
        return None, "bond orders needed for CIP ranking are unresolved"
    endpoints = {bond.atom1_id, bond.atom2_id}
    if any(
        item is not bond
        and endpoints.intersection((item.atom1_id, item.atom2_id))
        and (item.aromatic or (item.order is not None and item.order > 1.0 + order_tol))
        for item in entity.bonds
    ):
        return None, "adjacent multiple bonds require a cumulene stereochemistry model"
    atoms = {atom.atom_id: atom for atom in entity.atoms}
    for center, partner in (
        (bond.atom1_id, bond.atom2_id),
        (bond.atom2_id, bond.atom1_id),
    ):
        ligands = [
            item
            for item in entity.bonds
            if center in (item.atom1_id, item.atom2_id)
            and partner not in (item.atom1_id, item.atom2_id)
            and item.kind not in {BondKind.IONIC, BondKind.METALLIC}
        ]
        if atoms[center].explicit_hydrogens not in (None, 0):
            return None, "explicit hydrogen count lacks mapped ligand positions"
        implicit = atoms[center].implicit_hydrogens
        if len(ligands) == 1 and implicit is None:
            return None, "implicit hydrogen count is not explicitly declared"
        if isinstance(implicit, (bool, np.bool_)) or (
            implicit is not None and not isinstance(implicit, (int, np.integer))
        ):
            return None, "implicit hydrogen count is invalid"
        if len(ligands) + int(implicit or 0) != 2 or not 0 <= int(implicit or 0) <= 1:
            return None, "double-bond ligand count is incomplete or unsupported"
    bonds = tuple(entity.bonds)
    if any(any(item.atom2_image_shift) for item in bonds):
        from ..structures.crystal import MolecularCrystal
        from ..structures._supercell_chemistry import _effective_bonds

        if not isinstance(view.structure, MolecularCrystal):
            return None, "periodic bond images lack a verified current coordinate gauge"
        try:
            bonds = _effective_bonds(
                view.structure, owner.index, entity, np.ones(3, dtype=int)
            )
        except (ValueError, TypeError, KeyError, IndexError):
            return None, "periodic bond images lack a verified current coordinate gauge"
        if any(any(item.atom2_image_shift) for item in bonds):
            return (
                None,
                "periodic bond images are nonzero in the current coordinate gauge",
            )
    # Remove all bond stereo tokens, particularly adjacent / and \\, before
    # asking the CIP kernel for a coordinate-derived result for this edge.
    clean_bonds = tuple(replace(item, stereochemistry=None) for item in bonds)
    clean = next(
        item
        for item in clean_bonds
        if frozenset((item.atom1_id, item.atom2_id)) == endpoints
    )
    coordinates = np.asarray(view.positions, dtype=float)
    if coordinates.shape != (view.n_atoms, 3) or not np.isfinite(coordinates).all():
        return None, "reference coordinates are not finite"
    try:
        embedding = Embedding(
            coordinates_A=tuple(
                (atom_id, tuple(float(v) for v in coordinates[view.index_of[atom_id]]))
                for atom_id in ids
            ),
            cell_A=tuple(tuple(float(v) for v in row) for row in view.lattice)
            if view.lattice is not None and any(view.pbc)
            else None,
        )
        descriptor = _assign_double_bond(
            clean, atoms, _adjacency(clean_bonds), embedding
        )
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        return None, f"CIP assignment unavailable: {type(exc).__name__}"
    if descriptor is None or descriptor.descriptor not in {"E", "Z"}:
        return (
            None,
            descriptor.reason
            if descriptor is not None
            else "double-bond CIP assignment is incomplete",
        )
    if descriptor.signed_volume is None or not np.isfinite(descriptor.signed_volume):
        return None, "coordinate-derived E/Z geometry is not finite"
    return descriptor.descriptor, "coordinate-derived E/Z matches the declared bond"
