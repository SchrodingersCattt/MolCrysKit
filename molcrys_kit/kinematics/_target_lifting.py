"""Validate and lift mapped finite target structures on periodic lattices."""

from __future__ import annotations

from collections import deque
from numbers import Integral
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

from ..constants import (
    DEFAULT_NEIGHBOR_CUTOFF,
    METAL_NON_METAL_THRESHOLD_FACTOR,
    METAL_THRESHOLD_FACTOR,
    NON_METAL_THRESHOLD_FACTOR,
    get_atomic_radius,
    has_atomic_radius,
    is_metal_element,
)
from ..constants.config import (
    CHEMISTRY_PERCEPTION_CONFIG,
    KEY_FORMAL_CHARGE,
    KEY_FORMAL_CHARGE_KNOWN,
    KEY_ISOTOPE,
)
from ..structures.connectivity import classify_bond_role
from ..utils.lattice_mic import minimum_image_cartesian
from .errors import KinematicError


def _known(value: Any) -> bool:
    return value is not None and str(
        getattr(value, "value", value)
    ).strip().lower() not in {"", "?", "unknown", "unspecified"}


def _bond_fields(bond: Any) -> dict[str, Any]:
    kind = getattr(getattr(bond, "kind", None), "value", getattr(bond, "kind", None))
    kind = kind if _known(kind) else None
    order = getattr(bond, "order", None)
    aromatic = getattr(bond, "aromatic", None)
    # False is a known declaration only with a known covalent bond order.
    aromatic = (
        True
        if aromatic is True
        else False
        if aromatic is False and kind == "covalent" and order is not None
        else None
    )
    stereo = getattr(bond, "stereochemistry", None)
    shift = tuple(int(value) for value in getattr(bond, "atom2_image_shift", (0, 0, 0)))
    if str(bond.atom1_id) > str(bond.atom2_id):
        shift = tuple(-value for value in shift)
    return {
        "kind": kind,
        "order": order,
        "aromatic": aromatic,
        "stereochemistry": stereo if _known(stereo) else None,
        "image_shift": shift,
    }


def _merge_fields(
    existing: dict[str, Any], incoming: Mapping[str, Any], label: str
) -> None:
    for name, value in incoming.items():
        if not _known(value):
            continue
        previous = existing.get(name)
        if _known(previous):
            equal = (
                np.isclose(
                    float(previous),
                    float(value),
                    atol=CHEMISTRY_PERCEPTION_CONFIG["BOND_ORDER_INTEGRAL_TOLERANCE"],
                    rtol=0,
                )
                if name == "order"
                else previous == value
            )
            if not equal:
                raise KinematicError(f"conflicting {label} {name}")
        else:
            existing[name] = value


def _declared_graph(
    view: Any,
) -> tuple[dict[str, dict[str, Any]], dict[frozenset[str], dict[str, Any]], set[str]]:
    """Read explicit chemistry, including the validated ASE/ExtXYZ envelope."""
    from ..structures._chemistry_metadata import (
        CHEMISTRY_INFO_KEY,
        decode_finite_chemistry,
    )

    entities = []
    structure = view.structure
    info = getattr(structure, "info", {})
    if CHEMISTRY_INFO_KEY in info:
        try:
            _ids, decoded, _status = decode_finite_chemistry(
                structure, info[CHEMISTRY_INFO_KEY]
            )
        except (ValueError, TypeError) as error:
            raise KinematicError(
                f"invalid target finite chemistry metadata: {error}"
            ) from error
        entities.extend(decoded)
    chemistry = getattr(structure, "chemistry", None)
    if chemistry is not None:
        entities.extend(getattr(chemistry, "components", ()) or ())
    for component in view.components:
        entity = getattr(component.source, "chemical_entity", None)
        if entity is not None and not any(entity is other for other in entities):
            entities.append(entity)
    atoms: dict[str, dict[str, Any]] = {}
    bonds: dict[frozenset[str], dict[str, Any]] = {}
    graph_atoms: set[str] = set()
    allowed = set(view.atom_ids)
    for entity in entities:
        entity_atoms = tuple(getattr(entity, "atoms", ()) or ())
        ids = {str(atom.atom_id) for atom in entity_atoms}
        if not ids.issubset(allowed):
            raise KinematicError(
                "declared chemical graph references atoms outside the structure"
            )
        graph_atoms.update(ids)
        for atom in entity_atoms:
            identity = str(atom.atom_id)
            fields = {
                "element": getattr(atom, "element", None),
                "isotope": getattr(atom, "isotope", None),
                "formal_charge": getattr(atom, "formal_charge", None),
                "stereochemistry": getattr(atom, "stereochemistry", None),
            }
            _merge_fields(atoms.setdefault(identity, {}), fields, f"atom {identity}")
        for bond in getattr(entity, "bonds", ()) or ():
            key = frozenset((str(bond.atom1_id), str(bond.atom2_id)))
            if len(key) != 2 or not key.issubset(ids):
                raise KinematicError(
                    "declared finite chemical bond has invalid endpoints"
                )
            shift = getattr(bond, "atom2_image_shift", (0, 0, 0))
            if len(shift) != 3 or any(
                not isinstance(value, Integral) for value in shift
            ):
                raise KinematicError(
                    "declared bond image shift must contain three integers"
                )
            if any(value and not periodic for value, periodic in zip(shift, view.pbc)):
                raise KinematicError(
                    "declared bond image shift uses a nonperiodic axis"
                )
            _merge_fields(bonds.setdefault(key, {}), _bond_fields(bond), "bond")
    # A user-supplied NetworkX graph is a topology declaration. The ordinary
    # CrystalMolecule cache is inferred from raw nonperiodic positions, so it
    # must instead be recomputed using the target's current lattice and PBC.
    for component in view.components:
        ids = component.atom_ids
        if set(ids).issubset(graph_atoms):
            continue
        graph = getattr(component.source, "_graph", None)
        if graph is None:
            getter = getattr(component.source, "get_graph", None)
            graph = getter() if callable(getter) else None
        if graph is None or graph.graph.get("_molcrys_geometry_inferred", False):
            continue
        graph_atoms.update(ids)
        for node, fields in graph.nodes(data=True):
            index = int(node)
            if index < 0 or index >= len(ids):
                raise KinematicError("declared graph has an invalid atom index")
            atom_fields = {
                "element": fields.get("element", fields.get("symbol")),
                "isotope": fields.get("isotope"),
                "formal_charge": fields.get("formal_charge"),
                "stereochemistry": fields.get("stereochemistry"),
            }
            _merge_fields(atoms.setdefault(ids[index], {}), atom_fields, "graph atom")
        for left, right, fields in graph.edges(data=True):
            left, right = int(left), int(right)
            if left == right or min(left, right) < 0 or max(left, right) >= len(ids):
                raise KinematicError("declared graph has an invalid bond endpoint")
            kind = fields.get("kind", fields.get("role"))
            if kind is None and fields.get("distance") is not None:
                kind = classify_bond_role(
                    component.symbols[left],
                    component.symbols[right],
                    float(fields["distance"]),
                )
            kind_value = getattr(kind, "value", kind)
            if _known(kind_value) and kind_value != "covalent":
                continue
            shift = fields.get("image_shift")
            if shift is not None and (
                len(shift) != 3
                or any(not isinstance(value, Integral) for value in shift)
                or any(
                    value and not periodic for value, periodic in zip(shift, view.pbc)
                )
            ):
                raise KinematicError("declared graph bond has an invalid image shift")
            bond = SimpleNamespace(
                atom1_id=ids[left],
                atom2_id=ids[right],
                kind=kind,
                order=fields.get("order"),
                aromatic=fields.get("aromatic"),
                stereochemistry=fields.get("stereochemistry"),
                atom2_image_shift=shift if shift is not None else (0, 0, 0),
            )
            bond_fields = _bond_fields(bond)
            if shift is None:
                bond_fields["image_shift"] = None
            _merge_fields(
                bonds.setdefault(frozenset((ids[left], ids[right])), {}),
                bond_fields,
                "graph bond",
            )
    for component in view.components:
        arrays = getattr(component.source, "arrays", {})
        for key in (KEY_ISOTOPE, KEY_FORMAL_CHARGE, KEY_FORMAL_CHARGE_KNOWN):
            if key in arrays and np.asarray(arrays[key]).shape != (component.n_atoms,):
                raise KinematicError(
                    f"declared {key} array must contain one value per atom"
                )
        for index, atom_id in enumerate(component.atom_ids):
            fields = {}
            if KEY_ISOTOPE in arrays:
                isotope = int(arrays[KEY_ISOTOPE][index])
                if isotope > 0:
                    fields["isotope"] = isotope
            if KEY_FORMAL_CHARGE in arrays:
                known = KEY_FORMAL_CHARGE_KNOWN not in arrays or bool(
                    arrays[KEY_FORMAL_CHARGE_KNOWN][index]
                )
                if known:
                    fields["formal_charge"] = int(arrays[KEY_FORMAL_CHARGE][index])
            if fields:
                _merge_fields(atoms.setdefault(atom_id, {}), fields, f"atom {atom_id}")
    return atoms, bonds, graph_atoms


def _partition(view: Any) -> tuple[frozenset[str], ...]:
    structure = view.structure
    arrays = getattr(structure, "arrays", {})
    if "molecule_index" in arrays:
        labels = np.asarray(arrays["molecule_index"])
        if (
            labels.shape != (view.n_atoms,)
            or not np.issubdtype(labels.dtype, np.integer)
            or np.any(labels < 0)
        ):
            raise KinematicError(
                "molecule_index must be a non-negative integer for every atom"
            )
        return tuple(
            frozenset(view.atom_ids[i] for i in np.flatnonzero(labels == label))
            for label in sorted(set(int(x) for x in labels))
        )
    return tuple(frozenset(component.atom_ids) for component in view.components)


def _covalent(kind: Any) -> bool:
    return not _known(kind) or kind == "covalent"


def _source_edges(
    view: Any,
    graph_atoms: set[str],
    bonds: Mapping[frozenset[str], Mapping[str, Any]],
) -> set[frozenset[str]]:
    from .decomposition import _component_graph

    edges: set[frozenset[str]] = set()
    for component in view.components:
        graph = _component_graph(
            view, component, require_finite=False, allow_image_shifts=True
        )
        for first, second in graph.edges():
            edges.add(
                frozenset(
                    (component.atom_ids[int(first)], component.atom_ids[int(second)])
                )
            )
    # When both atoms have declared chemistry, its complete graph is authoritative.
    edges = {edge for edge in edges if not edge.issubset(graph_atoms)}
    edges.update(
        edge for edge, attributes in bonds.items() if _covalent(attributes.get("kind"))
    )
    return edges


def validate_declared_target(
    model: Any, target_view: Any, mapping: Mapping[str, str]
) -> tuple[dict[str, dict[str, Any]], dict[frozenset[str], dict[str, Any]], set[str]]:
    """Validate explicit molecule, atom and bond identities without guessing missing labels."""
    source_atoms, source_bonds, source_graph_atoms = _declared_graph(model.view)
    target_atoms, target_bonds, target_graph_atoms = _declared_graph(target_view)
    source_groups = {
        frozenset(mapping[atom] for atom in group) for group in _partition(model.view)
    }
    target_groups = set(_partition(target_view))
    # A bare ASE Atoms without molecule_index has no declared partition.
    target_arrays = getattr(target_view.structure, "arrays", None)
    if target_arrays is None or "molecule_index" in target_arrays:
        if source_groups != target_groups:
            raise KinematicError(
                "mapped molecule_index partition differs from the model"
            )
    for source, destination in mapping.items():
        if source in source_atoms and destination in target_atoms:
            _merge_fields(
                dict(source_atoms[source]),
                target_atoms[destination],
                f"mapped atom {source}-{destination}",
            )
    reverse = {destination: source for source, destination in mapping.items()}
    for edge, attributes in source_bonds.items():
        mapped = frozenset(mapping[atom] for atom in edge)
        if mapped.issubset(target_graph_atoms) and mapped not in target_bonds:
            raise KinematicError(
                "mapped endpoint declared bond topology is incompatible"
            )
        if mapped in target_bonds:
            _merge_fields(
                {
                    key: value
                    for key, value in attributes.items()
                    if key != "image_shift"
                },
                {
                    key: value
                    for key, value in target_bonds[mapped].items()
                    if key != "image_shift"
                },
                "mapped bond",
            )
    for edge in target_bonds:
        source_edge = frozenset(reverse[atom] for atom in edge)
        if source_edge.issubset(source_graph_atoms) and source_edge not in source_bonds:
            raise KinematicError(
                "mapped endpoint declared bond topology is incompatible"
            )
    # Edge image shifts are gauge-dependent: per-atom wrapping changes an edge
    # by the difference of two integer vertex offsets. Only a nonzero sum
    # around a cycle is a genuine change in periodic bond topology.
    shift_graph: dict[str, list[tuple[str, np.ndarray]]] = {}
    for edge, source_bond in source_bonds.items():
        mapped = frozenset(mapping[atom] for atom in edge)
        if mapped not in target_bonds:
            continue
        first, second = sorted(edge)
        source_shift = source_bond.get("image_shift")
        target_shift = target_bonds[mapped].get("image_shift")
        if source_shift is None or target_shift is None:
            continue
        source_shift = np.asarray(source_shift, dtype=int)
        target_shift = np.asarray(target_shift, dtype=int)
        if mapping[first] > mapping[second]:
            target_shift = -target_shift
        difference = target_shift - source_shift
        shift_graph.setdefault(first, []).append((second, difference))
        shift_graph.setdefault(second, []).append((first, -difference))
    gauges: dict[str, np.ndarray] = {}
    for root in shift_graph:
        if root in gauges:
            continue
        gauges[root] = np.zeros(3, dtype=int)
        queue = deque([root])
        while queue:
            first = queue.popleft()
            for second, difference in shift_graph[first]:
                candidate = gauges[first] + difference
                if second in gauges:
                    if not np.array_equal(gauges[second], candidate):
                        raise KinematicError(
                            "mapped endpoint declared bond image winding is incompatible"
                        )
                else:
                    gauges[second] = candidate
                    queue.append(second)
    return target_atoms, target_bonds, target_graph_atoms


def validate_target_graph(
    model: Any,
    target_view: Any,
    mapping: Mapping[str, str],
    lattice: np.ndarray | None,
    pbc: Sequence[bool],
) -> None:
    """Compare declared/inferred reference and target graphs for every atom pair."""
    _source_atoms, source_bonds, source_graph_atoms = _declared_graph(model.view)
    _target_atoms, target_bonds, target_graph_atoms = validate_declared_target(
        model, target_view, mapping
    )
    expected = _source_edges(model.view, source_graph_atoms, source_bonds)
    index = target_view.index_of
    symbols = model.view.symbols
    positions = np.asarray(
        [target_view.positions[index[mapping[atom]]] for atom in model.atom_ids]
    )
    observed: set[frozenset[str]] = set()
    for first in range(len(model.atom_ids)):
        for second in range(first + 1, len(model.atom_ids)):
            source_pair = frozenset((model.atom_ids[first], model.atom_ids[second]))
            target_pair = frozenset(
                (mapping[model.atom_ids[first]], mapping[model.atom_ids[second]])
            )
            if target_pair.issubset(target_graph_atoms):
                edge = target_bonds.get(target_pair)
                if edge is not None:
                    source_edge = source_bonds.get(source_pair)
                    # A declared bond with unknown role can agree with either
                    # covalent or noncovalent chemistry. Do not turn its default
                    # UNKNOWN value into evidence of a covalent mismatch.
                    uncertain_role = not _known(edge.get("kind")) or (
                        source_edge is not None and not _known(source_edge.get("kind"))
                    )
                    if (uncertain_role and source_pair in expected) or (
                        not uncertain_role and _covalent(edge.get("kind"))
                    ):
                        observed.add(source_pair)
                continue
            difference = positions[second] - positions[first]
            if any(pbc):
                if lattice is None:
                    raise KinematicError("periodic target graph requires a lattice")
                difference = minimum_image_cartesian(difference, lattice, pbc)
            distance = float(np.linalg.norm(difference))
            symbols_pair = (symbols[first], symbols[second])
            metal = tuple(is_metal_element(symbol) for symbol in symbols_pair)
            radii = tuple(
                get_atomic_radius(symbol) if has_atomic_radius(symbol) else 0.5
                for symbol in symbols_pair
            )
            factor = (
                METAL_THRESHOLD_FACTOR
                if all(metal)
                else METAL_NON_METAL_THRESHOLD_FACTOR
                if any(metal)
                else NON_METAL_THRESHOLD_FACTOR
            )
            if (
                distance < DEFAULT_NEIGHBOR_CUTOFF
                and distance < sum(radii) * factor
                and classify_bond_role(*symbols_pair, distance) == "covalent"
            ):
                observed.add(source_pair)
    if expected != observed:
        raise KinematicError(
            "mapped endpoint covalent topology is incompatible under periodic images"
        )


def lift_target_geometry(
    model: Any,
    target_positions: np.ndarray,
    lattice: np.ndarray | None,
    pbc: Sequence[bool],
    tolerance: float,
) -> np.ndarray:
    """Lift every finite target component, checking all graph-cycle windings.

    Coordinates are in model atom order. Each component's common image is
    chosen nearest to the reference anchor; no input array is modified.
    """
    coordinates = np.asarray(target_positions, dtype=float)
    if (
        coordinates.shape != (len(model.atom_ids), 3)
        or not np.isfinite(coordinates).all()
    ):
        raise KinematicError("target positions must be finite and in model atom order")
    if not any(pbc):
        return coordinates.copy()
    if lattice is None:
        raise KinematicError("periodic target lifting requires a lattice")
    _source_atoms, source_bonds, source_graph_atoms = _declared_graph(model.view)
    edges = _source_edges(model.view, source_graph_atoms, source_bonds)
    index_of = model.view.index_of
    adjacency = {index: [] for index in range(len(model.atom_ids))}
    for edge in edges:
        if len(edge) != 2:
            raise KinematicError("target lifting does not support self-image bonds")
        first, second = sorted(index_of[atom] for atom in edge)
        adjacency[first].append(second)
        adjacency[second].append(first)
    lifted = np.empty_like(coordinates)
    visited: set[int] = set()
    closure_tol = max(float(tolerance), model.tolerances.position_A) * max(
        1, len(model.atom_ids)
    )
    for root in range(len(model.atom_ids)):
        if root in visited:
            continue
        reference = np.asarray(model.positions[root], dtype=float)
        lifted[root] = reference + minimum_image_cartesian(
            coordinates[root] - reference, lattice, pbc
        )
        visited.add(root)
        queue = deque([root])
        while queue:
            first = queue.popleft()
            for second in sorted(adjacency[first]):
                vector = minimum_image_cartesian(
                    coordinates[second] - coordinates[first], lattice, pbc
                )
                candidate = lifted[first] + vector
                if second in visited:
                    if float(np.linalg.norm(candidate - lifted[second])) > closure_tol:
                        raise KinematicError(
                            "target covalent graph has nonzero periodic winding or inconsistent image closure"
                        )
                else:
                    lifted[second] = candidate
                    visited.add(second)
                    queue.append(second)
    return lifted
