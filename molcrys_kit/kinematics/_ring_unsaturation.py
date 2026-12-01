"""Reference-torsion guards for declared non-single ring bonds.

The guards preserve or bound measured reference dihedrals. They do not infer
bond orders, impose planarity, or estimate electronic or energetic stability.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..constants.config import (
    CHEMISTRY_PERCEPTION_CONFIG,
    KINEMATICS_CONSTRAINT_ANGLE_TOL_RAD,
    KINEMATICS_POSITION_TOL_A,
)
from .constraints import ConstraintKind
from .errors import KinematicError, UnsupportedStructureError
from .observable_constraints import ObservableConstraint
from .observables import DihedralAngle


@dataclass(frozen=True)
class _AngleFromReference:
    """Shift an angular observable while preserving its exact derivatives."""

    observable: Any
    reference: float

    @property
    def units(self):
        return self.observable.units

    def value(self, geometry):
        return self.observable.residual(
            self.observable.value(geometry), np.array([self.reference])
        )

    def residual(self, value, target):
        return np.asarray(value, dtype=float) - np.asarray(target, dtype=float)

    def jvp(self, geometry, tangent):
        return self.observable.jvp(geometry, tangent)

    def vjp(self, geometry, cotangent):
        return self.observable.vjp(geometry, cotangent)


def _classify_ring_bond(bond: Any) -> tuple[str, float | None, str]:
    """Classify recorded bond data without inferring a bond type from geometry."""
    if bond is None:
        return "unknown", None, "not_declared"
    kind = getattr(getattr(bond, "kind", None), "value", getattr(bond, "kind", None))
    if kind not in (None, "unknown", "covalent"):
        raise UnsupportedStructureError(
            f"ring edge has non-covalent typed kind {kind!r}"
        )
    raw_order = getattr(bond, "order", None)
    try:
        order = None if raw_order is None else float(raw_order)
    except (TypeError, ValueError, OverflowError) as exc:
        raise KinematicError("ring bond order must be finite and positive") from exc
    if order is not None and (not np.isfinite(order) or order <= 0):
        raise KinematicError("ring bond order must be finite and positive")
    aromatic = getattr(bond, "aromatic", False)
    if aromatic is not None and not isinstance(aromatic, (bool, np.bool_)):
        raise KinematicError("ring aromaticity annotation must be boolean")
    if aromatic:
        if order is not None and order > 2.0 + float(
            CHEMISTRY_PERCEPTION_CONFIG["BOND_ORDER_INTEGRAL_TOLERANCE"]
        ):
            raise KinematicError("aromatic ring bond has an incompatible order")
        return "aromatic", order, "declared"
    if order is None:
        return "unknown", None, "declared_without_order"
    tolerance = float(CHEMISTRY_PERCEPTION_CONFIG["BOND_ORDER_INTEGRAL_TOLERANCE"])
    for number, name in (
        (1.0, "single"),
        (1.5, "delocalized"),
        (2.0, "double"),
        (3.0, "triple"),
    ):
        if np.isclose(order, number, atol=tolerance, rtol=0):
            return name, order, "declared"
    return "unsupported_order", order, "declared"


def _explicit_graph_bond(component, first: int, second: int) -> Any:
    """Read typed attributes only from a supplied, not geometry-inferred graph."""
    source_graph = getattr(component.source, "_graph", None)
    if source_graph is None or source_graph.graph.get(
        "_molcrys_geometry_inferred", False
    ):
        return None
    data = source_graph.get_edge_data(first, second) or {}
    if "order" not in data and "aromatic" not in data:
        return None
    return SimpleNamespace(
        order=data.get("order"),
        aromatic=data.get("aromatic", False),
        kind=data.get("kind", data.get("role")),
        evidence=(),
    )


def _entity_bonds(view: Any, key: frozenset[str]) -> list[Any]:
    """Keep all declarations so conflicting sources cannot be silently ignored."""
    chemistry = getattr(view.structure, "chemistry", None)
    entities = list(getattr(chemistry, "components", ()) or ())
    for component in view.components:
        entity = getattr(component.source, "chemical_entity", None)
        if entity is not None and not any(entity is item for item in entities):
            entities.append(entity)
    return [
        bond
        for entity in entities
        for bond in (getattr(entity, "bonds", ()) or ())
        if frozenset((str(bond.atom1_id), str(bond.atom2_id))) == key
    ]


def _require_contiguous_periodic_reference(
    view: Any, component: Any, graph: Any
) -> None:
    """Refuse ambiguous bond images instead of measuring a spurious torsion.

    The current ring chart does not lift independently wrapped inputs. A
    caller must provide contiguous coordinates; exact MIC checks verify this
    without replacing any explicitly declared non-nearest bond by a guessed
    nearest image. CIF bond-image provenance is accepted only when it can be
    rebased to zero on the current coordinates by the existing strict helper.
    """
    if not any(view.pbc):
        return
    if view.lattice is None:
        raise UnsupportedStructureError("periodic ring reference requires a lattice")
    from ..chemistry.topology import analyze_periodic_topology
    from ..structures.crystal import MolecularCrystal
    from ..structures._supercell_chemistry import _effective_bonds
    from ..utils.lattice_mic import (
        minimum_image_cartesian,
        translations_within_cartesian,
    )

    chemistry = getattr(view.structure, "chemistry", None)
    entities = list(getattr(chemistry, "components", ()) or ())
    own = getattr(component.source, "chemical_entity", None)
    if own is not None and not any(own is entity for entity in entities):
        entities.append(own)
    matched_entity = False
    for entity in entities:
        ids = tuple(str(atom.atom_id) for atom in getattr(entity, "atoms", ()) or ())
        if set(ids) != set(component.atom_ids):
            continue
        matched_entity = True
        bonds = tuple(getattr(entity, "bonds", ()) or ())
        if analyze_periodic_topology(ids, bonds, periodic_axes=view.pbc).rank:
            raise UnsupportedStructureError(
                "periodic ring reference has nonzero bond winding"
            )
        if any(any(bond.atom2_image_shift) for bond in bonds):
            if not isinstance(view.structure, MolecularCrystal):
                raise UnsupportedStructureError(
                    "periodic ring reference with nonzero bond images lacks a verified contiguous gauge"
                )
            try:
                effective = _effective_bonds(
                    view.structure, component.index, entity, np.ones(3, dtype=int)
                )
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                raise UnsupportedStructureError(
                    "periodic ring reference bond-image provenance is ambiguous"
                ) from exc
            if any(any(bond.atom2_image_shift) for bond in effective):
                raise UnsupportedStructureError(
                    "periodic ring reference has nonzero bond images in its current coordinate gauge"
                )
    source_graph = getattr(component.source, "_graph", None)
    if (
        not matched_entity
        and source_graph is not None
        and not source_graph.graph.get("_molcrys_geometry_inferred", False)
        and any(
            data.get("image_shift") is not None
            and np.any(np.asarray(data["image_shift"]) != 0)
            for _, _, data in source_graph.edges(data=True)
        )
    ):
        raise UnsupportedStructureError(
            "periodic ring reference has an explicit bond image without a verified gauge"
        )
    for left, right in graph.edges():
        delta = (
            view.positions[component.global_indices[int(right)]]
            - view.positions[component.global_indices[int(left)]]
        )
        nearest = minimum_image_cartesian(delta, view.lattice, view.pbc)
        length = float(np.linalg.norm(nearest))
        choices = translations_within_cartesian(
            delta, view.lattice, view.pbc, length + KINEMATICS_POSITION_TOL_A
        )
        tied = [
            shift
            for shift in choices
            if abs(float(np.linalg.norm(delta + shift @ view.lattice)) - length)
            <= KINEMATICS_POSITION_TOL_A
        ]
        if len(tied) != 1:
            raise UnsupportedStructureError(
                "periodic ring reference has an ambiguous bonded image"
            )
        if np.linalg.norm(delta - nearest) > KINEMATICS_POSITION_TOL_A:
            raise UnsupportedStructureError(
                "periodic ring reference is not contiguous in its coordinate gauge; "
                "independently wrapped or non-nearest bond images are unsupported"
            )


def _merge_declarations(bonds: list[Any]) -> Any:
    """Combine compatible known fields without guessing unknown bond types."""
    if not bonds:
        return None
    orders = []
    kinds = set()
    aromatic = False
    evidence = []
    for bond in bonds:
        _, order, _ = _classify_ring_bond(bond)
        if order is not None:
            orders.append(order)
        kind = getattr(
            getattr(bond, "kind", None), "value", getattr(bond, "kind", None)
        )
        if kind not in (None, "unknown"):
            kinds.add(kind)
        aromatic = aromatic or bool(getattr(bond, "aromatic", False))
        evidence.extend(getattr(bond, "evidence", ()) or ())
    tolerance = float(CHEMISTRY_PERCEPTION_CONFIG["BOND_ORDER_INTEGRAL_TOLERANCE"])
    if len(kinds) > 1 or any(
        not np.isclose(orders[0], value, atol=tolerance, rtol=0) for value in orders[1:]
    ):
        raise KinematicError("conflicting typed ring bond declarations")
    return SimpleNamespace(
        order=orders[0] if orders else None,
        kind=next(iter(kinds)) if kinds else "unknown",
        aromatic=aromatic,
        evidence=tuple(evidence),
    )


def _ring_unsaturation_contract(
    view: Any,
    component: Any,
    graph: Any,
    ring_ids: tuple[str, ...],
    ring_local: tuple[int, ...],
    typed_bonds: dict,
    snapshot: Any,
    *,
    policy: str,
    max_deviation_rad: float,
) -> tuple[list[ObservableConstraint], list[dict], list[str]]:
    """Build hard reference guards and an explicit per-bond coverage record."""
    invariants = []
    records = []
    unknown = []
    for index, first in enumerate(ring_ids):
        second = ring_ids[(index + 1) % len(ring_ids)]
        left, right = ring_local[index], ring_local[(index + 1) % len(ring_ids)]
        key = frozenset((first, second))
        candidates = _entity_bonds(view, key)
        graph_bond = _explicit_graph_bond(component, left, right)
        origin = "typed_entity" if candidates else "none"
        if not candidates and key in typed_bonds:
            candidates.append(typed_bonds[key])
            origin = "typed_entity"
        if graph_bond is not None:
            candidates.append(graph_bond)
            origin = (
                "typed_entity+typed_graph"
                if origin == "typed_entity"
                else "typed_graph"
            )
        bond = _merge_declarations(candidates)
        classification, order, declared = _classify_ring_bond(bond)
        evidence = (
            sorted(
                {
                    str(getattr(source, "value", source))
                    for item in getattr(bond, "evidence", ())
                    if (source := getattr(item, "source", None)) is not None
                }
            )
            if bond is not None
            else []
        )
        record = {
            "atoms": (first, second),
            "classification": classification,
            "order": order,
            "source": origin,
            "declaration": declared,
            "evidence_sources": tuple(evidence),
            "action": "not_applicable",
            "dihedrals": [],
        }
        if classification == "unknown":
            record["action"] = "unknown"
            unknown.append(f"{first}-{second}")
        elif classification in {"triple", "unsupported_order"}:
            if policy != "free":
                raise UnsupportedStructureError(
                    f"ring bond {first}-{second} has {classification} geometry not supported by the reference torsion guard"
                )
            record["action"] = "explicitly_unrestricted"
        elif classification in {"double", "aromatic", "delocalized"}:
            if policy == "free":
                record["action"] = "explicitly_unrestricted"
            else:
                left_neighbors = sorted(
                    node for node in graph.neighbors(left) if node != right
                )
                right_neighbors = sorted(
                    node for node in graph.neighbors(right) if node != left
                )
                if not left_neighbors or not right_neighbors:
                    raise UnsupportedStructureError(
                        f"ring bond {first}-{second} lacks explicit neighboring atoms"
                    )
                for a in left_neighbors:
                    for d in right_neighbors:
                        if a == d:
                            raise UnsupportedStructureError(
                                f"ring bond {first}-{second} has a shared neighbor and no unambiguous torsion"
                            )
                        atom_ids = (
                            component.atom_ids[a],
                            first,
                            second,
                            component.atom_ids[d],
                        )
                        angle = DihedralAngle(*atom_ids)
                        try:
                            reference = float(angle.value(snapshot)[0])
                        except KinematicError as exc:
                            raise UnsupportedStructureError(
                                f"ring bond {first}-{second} has a degenerate reference torsion"
                            ) from exc
                        name = f"ring_unsaturated_{index}_{a}_{d}"
                        if max_deviation_rad == 0.0:
                            guards = [
                                ObservableConstraint(
                                    angle,
                                    target=np.array([reference]),
                                    tolerance=KINEMATICS_CONSTRAINT_ANGLE_TOL_RAD,
                                    units=angle.units,
                                    kind=ConstraintKind.EQUALITY,
                                    name=name,
                                )
                            ]
                        else:
                            shifted = _AngleFromReference(angle, reference)
                            # Two angular inequalities avoid loss of precision
                            # when cos(max_deviation) rounds to one for a tiny
                            # but explicitly requested positive bound.
                            guards = [
                                ObservableConstraint(
                                    shifted,
                                    target=np.array([-max_deviation_rad]),
                                    tolerance=0.0,
                                    units=angle.units,
                                    kind=ConstraintKind.INEQUALITY,
                                    signs=np.array([1.0]),
                                    name=f"{name}_lower",
                                ),
                                ObservableConstraint(
                                    shifted,
                                    target=np.array([max_deviation_rad]),
                                    tolerance=0.0,
                                    units=angle.units,
                                    kind=ConstraintKind.INEQUALITY,
                                    signs=np.array([-1.0]),
                                    name=f"{name}_upper",
                                ),
                            ]
                        invariants.extend(guards)
                        record["dihedrals"].append(
                            {
                                "atoms": atom_ids,
                                "reference_rad": reference,
                                "constraints": tuple(guard.name for guard in guards),
                            }
                        )
                record["action"] = (
                    "reference_guard"
                    if max_deviation_rad == 0.0
                    else "bounded_deviation"
                )
        records.append(record)
    warnings = []
    if unknown:
        warnings.append(
            "ring bond order is unknown for "
            + ", ".join(unknown)
            + "; no unsaturation torsion was inferred"
        )
    if policy == "free" and any(
        item["action"] == "explicitly_unrestricted" for item in records
    ):
        warnings.append(
            "reference-torsion guards for declared non-single ring bonds were explicitly disabled"
        )
    return invariants, records, warnings
