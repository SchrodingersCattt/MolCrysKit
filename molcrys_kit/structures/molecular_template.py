"""Molecular templates and proper rigid poses shared by construction workflows."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
from ase import Atoms

_UNKNOWN_STEREO = {"", ".", "?", "none", "nan", "unknown", "null"}
_KNOWN_BOND_TYPES = {
    1: "single",
    2: "double",
    3: "triple",
}


DEFAULT_FRACTIONAL_TOLERANCE = 1.0e-7


class ConstructionValidationError(ValueError):
    """Base error for invalid forward-construction input."""



class InvalidOrientationError(ConstructionValidationError):
    """Raised when a pose orientation is not a proper rigid rotation."""

@dataclass(frozen=True)
class PeriodicBondRecord:
    """One typed periodic bond.

    Legacy two-index edges are accepted and keep unknown order and bond type.
    A known order is never inferred from bond length.
    """

    left: int
    right: int
    order: float | None = None
    bond_type: str | None = None
    kind: str | None = None
    image_shift: tuple[int, int, int] = (0, 0, 0)
    order_known: bool | None = None
    bond_type_known: bool | None = None

    def pair(self) -> tuple[int, int]:
        left, right = int(self.left), int(self.right)
        if left <= right:
            return left, right
        return right, left


def _unknown_token(value: Any) -> bool:
    return str(value).strip().lower() in _UNKNOWN_STEREO


def _normalize_bond_record(edge: Any, atom_count: int) -> PeriodicBondRecord:
    """Accept a pair, a typed triple, a mapping, or a :class:`PeriodicBondRecord`."""
    order = None
    bond_type = None
    kind = None
    image_shift = (0, 0, 0)
    order_known = False
    bond_type_known = False
    infer_bond_type = True
    if isinstance(edge, PeriodicBondRecord):
        left, right = _integer_atom_index(edge.left), _integer_atom_index(edge.right)
        infer_bond_type = edge.bond_type_known is None
        order = edge.order
        bond_type = edge.bond_type
        kind = edge.kind
        image_shift = _integer_image_shift(edge.image_shift)
        order_known = bool(
            edge.order is not None if edge.order_known is None else edge.order_known
        )
        bond_type_known = bool(
            (edge.bond_type not in (None, "") and not _unknown_token(edge.bond_type))
            if edge.bond_type_known is None
            else edge.bond_type_known
        )
    elif isinstance(edge, Mapping):
        try:
            left, right = (
                _integer_atom_index(edge["left"]),
                _integer_atom_index(edge["right"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ConstructionValidationError(
                "bond mappings require integer 'left' and 'right' endpoints"
            ) from error
        order = edge.get("order")
        infer_bond_type = "bond_type_known" not in edge
        bond_type = edge.get("bond_type")
        kind = edge.get("kind")
        raw_shift = edge.get("image_shift", (0, 0, 0))
        image_shift = _integer_image_shift(raw_shift)
        order_known = bool(edge.get("order_known", order is not None))
        bond_type_known = bool(
            edge.get(
                "bond_type_known",
                bond_type not in (None, "") and not _unknown_token(bond_type),
            )
        )
    else:
        try:
            if len(edge) not in {2, 3}:
                raise ConstructionValidationError(
                    "connectivity edge must have two endpoints and at most one annotation"
                )
            left, right = _integer_atom_index(edge[0]), _integer_atom_index(edge[1])
        except (TypeError, ValueError, IndexError) as error:
            raise ConstructionValidationError(
                "connectivity edges must contain exactly two atom indices"
            ) from error
        extra = edge[2] if len(edge) >= 3 else None
        if isinstance(extra, Mapping):
            return _normalize_bond_record(
                {"left": left, "right": right, **dict(extra)},
                atom_count,
            )
        if isinstance(extra, str):
            bond_type = extra
            bond_type_known = not _unknown_token(extra)
        elif isinstance(extra, (int, float)) and not isinstance(extra, bool):
            order = float(extra)
            order_known = True
        elif extra is not None:
            raise ConstructionValidationError(
                "connectivity annotation must be a bond type, order, or mapping"
            )
    if isinstance(edge, (Mapping, PeriodicBondRecord)):
        if order_known and order is None:
            raise ConstructionValidationError("known bond order requires a value")
        if not order_known:
            order = None
        if not bond_type_known:
            bond_type = None
    if not 0 <= left < atom_count or not 0 <= right < atom_count:
        raise ConstructionValidationError(
            "connectivity edge index is outside the template"
        )
    if left == right and image_shift == (0, 0, 0):
        raise ConstructionValidationError("connectivity cannot contain self-edges")
    if order is not None:
        order = float(order)
        if not np.isfinite(order) or order <= 0:
            raise ConstructionValidationError("bond order must be positive and finite")
        order_known = True
        if (
            not bond_type_known
            and infer_bond_type
            and int(order) in _KNOWN_BOND_TYPES
            and float(order) == int(order)
        ):
            bond_type = _KNOWN_BOND_TYPES[int(order)]
            bond_type_known = True
    if bond_type is not None:
        bond_type = str(bond_type).strip().lower()
        if _unknown_token(bond_type):
            bond_type = None
            bond_type_known = False
        else:
            bond_type_known = True
    if kind is not None:
        kind = str(kind).strip().lower()
    if left > right:
        left, right = right, left
        image_shift = tuple(-int(value) for value in image_shift)
    elif left == right:
        image_shift = tuple(int(value) for value in image_shift)
    return PeriodicBondRecord(
        left,
        right,
        order if order_known else None,
        bond_type if bond_type_known else None,
        kind,
        image_shift,
        order_known,
        bond_type_known,
    )


def _integer_image_shift(value):
    try:
        array = np.asarray(value, dtype=float)
        if (
            array.shape == (3,)
            and np.all(np.isfinite(array))
            and np.all(array == np.rint(array))
        ):
            return tuple(int(item) for item in array)
    except (TypeError, ValueError):
        pass
    raise ConstructionValidationError("bond image_shift must contain three integers")


def _integer_atom_index(value):
    try:
        result = int(value)
        if not isinstance(value, (bool, np.bool_)) and float(value) == result:
            return result
    except (TypeError, ValueError, OverflowError):
        pass
    raise ConstructionValidationError("bond endpoints must be integer atom indices")


def _readonly_array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape:
        raise ConstructionValidationError(
            f"{name} must have shape {shape}; got {array.shape}"
        )
    if not np.all(np.isfinite(array)):
        raise ConstructionValidationError(f"{name} must contain only finite values")
    result = array.copy()
    result.setflags(write=False)
    return result

def _validate_orientation(value: Any, tolerance: float) -> np.ndarray:
    result = _readonly_array(value, (3, 3), "orientation")
    if not np.allclose(result.T @ result, np.eye(3), atol=tolerance, rtol=0.0):
        raise InvalidOrientationError("orientation must be orthonormal")
    if not np.isclose(float(np.linalg.det(result)), 1.0, atol=tolerance, rtol=0.0):
        raise InvalidOrientationError(
            "orientation must be a proper rotation with determinant +1"
        )
    return result


def _atom_identity_key(atoms: Atoms, index: int) -> tuple[Any, ...]:
    """Return every supplied chemical annotation for one template atom.

    Stabilizer matching must preserve the complete atom identity.  Keeping
    only the first optional annotation (the previous behavior) allowed a
    mapping to ignore a second tag, for example a custom chemical identity
    attached alongside a CIP label.
    """
    symbol = atoms.get_chemical_symbols()[index]
    isotope = atoms.arrays.get("isotope")
    charge = atoms.arrays.get("formal_charge")
    charge_known = atoms.arrays.get("formal_charge_known")
    annotations: list[tuple[str, str]] = []
    for key in (
        "stereochemistry",
        "stereo",
        "cip_code",
        "chemical_identity",
        "atom_identity",
    ):
        values = atoms.arrays.get(key)
        if values is not None and len(values) > index:
            annotations.append((key, str(values[index])))
    return (
        symbol,
        int(isotope[index]) if isotope is not None else 0,
        ("known", float(charge[index]))
        if charge is not None and (charge_known is None or charge_known[index])
        else ("unknown",),
        tuple(annotations),
    )


def _validate_template_annotations(atoms):
    for key in ("isotope", "formal_charge"):
        if key not in atoms.arrays:
            continue
        values = atoms.arrays[key]
        if (
            values.shape != (len(atoms),)
            or not np.all(np.isfinite(values))
            or not np.all(values == np.rint(values))
        ):
            raise ConstructionValidationError(
                f"{key} annotations must be finite integers per atom"
            )
    if "isotope" in atoms.arrays and np.any(atoms.arrays["isotope"] < 0):
        raise ConstructionValidationError("isotope mass numbers must be non-negative")
    if "formal_charge_known" in atoms.arrays and "formal_charge" not in atoms.arrays:
        raise ConstructionValidationError(
            "formal_charge_known requires a formal_charge array"
        )
    if "formal_charge" in atoms.arrays and "formal_charge_known" not in atoms.arrays:
        atoms.set_array("formal_charge_known", np.ones(len(atoms), dtype=bool))
    if "masses" in atoms.arrays and (
        not np.all(np.isfinite(atoms.arrays["masses"]))
        or np.any(atoms.arrays["masses"] <= 0)
    ):
        raise ConstructionValidationError(
            "explicit atomic masses must be positive and finite"
        )



@dataclass(frozen=True)
class MolecularTemplate:
    """Reference molecular geometry and explicit chemical connectivity."""

    atoms: Atoms
    identifier: str = "template"
    anchor_index: int | None = None
    anchor_cartesian: np.ndarray | None = None
    connectivity: tuple[tuple[int, int], ...] = ()
    stereochemistry: tuple[Any, ...] = ()
    chemical_identity: str | None = None
    bonds: tuple[PeriodicBondRecord, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.atoms, Atoms):
            raise TypeError("atoms must be an ASE Atoms object")
        copy_atoms = self.atoms.copy()
        copy_atoms.info = copy.deepcopy(self.atoms.info)
        copy_atoms.set_cell(np.zeros((3, 3)))
        copy_atoms.set_pbc(False)
        copy_atoms.positions = np.asarray(
            self.atoms.get_positions(), dtype=float
        ).copy()
        if not len(copy_atoms) or not np.all(np.isfinite(copy_atoms.positions)):
            raise ConstructionValidationError(
                "template requires nonempty finite atom coordinates"
            )
        _validate_template_annotations(copy_atoms)
        if self.anchor_index is not None and not 0 <= int(self.anchor_index) < len(
            copy_atoms
        ):
            raise ConstructionValidationError("anchor_index is outside the template")
        if self.anchor_cartesian is not None:
            anchor = _readonly_array(self.anchor_cartesian, (3,), "anchor_cartesian")
        else:
            anchor = None
        object.__setattr__(self, "atoms", copy_atoms)
        object.__setattr__(self, "anchor_cartesian", anchor)
        bond_records: list[PeriodicBondRecord] = []
        if self.connectivity:
            bond_records.extend(
                _normalize_bond_record(edge, len(copy_atoms))
                for edge in self.connectivity
            )
        elif getattr(self.atoms, "_graph", None) is not None:
            for left, right, edge_data in self.atoms._graph.edges(data=True):
                payload = {
                    "left": int(left),
                    "right": int(right),
                    "order": edge_data.get("order"),
                    "bond_type": edge_data.get("bond_type"),
                    "kind": edge_data.get("kind"),
                    "image_shift": edge_data.get("image_shift", (0, 0, 0)),
                    "order_known": bool(
                        edge_data.get("order_known", edge_data.get("order") is not None)
                    ),
                    "bond_type_known": bool(
                        edge_data.get(
                            "bond_type_known",
                            edge_data.get("bond_type") not in (None, ""),
                        )
                    ),
                }
                bond_records.append(_normalize_bond_record(payload, len(copy_atoms)))
        if self.bonds:
            bond_records.extend(
                _normalize_bond_record(edge, len(copy_atoms)) for edge in self.bonds
            )
        deduped: dict[tuple[int, int, tuple[int, int, int]], PeriodicBondRecord] = {}
        for record in bond_records:
            key = (record.left, record.right, record.image_shift)
            if key in deduped and deduped[key] != record:
                raise ConstructionValidationError(
                    "conflicting typed bonds name the same endpoint image"
                )
            deduped.setdefault(key, record)
        bond_records = list(deduped.values())
        connectivity = tuple(sorted(record.pair() for record in bond_records))
        object.__setattr__(self, "connectivity", connectivity)
        object.__setattr__(self, "bonds", tuple(bond_records))
        stereo = tuple(self.stereochemistry)
        if stereo and len(stereo) != len(copy_atoms):
            raise ConstructionValidationError(
                "stereochemistry must contain one value per template atom"
            )
        if not stereo:
            for key in ("stereochemistry", "stereo", "cip_code"):
                values = copy_atoms.arrays.get(key)
                if values is not None and len(values) == len(copy_atoms):
                    stereo = tuple(str(value) for value in values)
                    break
        if stereo:
            copy_atoms.set_array("stereochemistry", np.asarray(stereo, dtype=str))
        object.__setattr__(self, "stereochemistry", stereo)
        if self.chemical_identity is not None:
            object.__setattr__(self, "chemical_identity", str(self.chemical_identity))

    @property
    def atom_count(self) -> int:
        return len(self.atoms)

    def anchor(self, mode: str | int | np.ndarray | None = None) -> np.ndarray:
        selected = self.anchor_index if mode is None else mode
        if isinstance(selected, (list, tuple, np.ndarray)):
            return _readonly_array(selected, (3,), "anchor")
        if isinstance(selected, (int, np.integer)):
            return np.asarray(self.atoms.positions[int(selected)], dtype=float).copy()
        if selected in (None, "explicit") and self.anchor_cartesian is not None:
            return np.asarray(self.anchor_cartesian, dtype=float).copy()
        if selected in (None, "geometric_center", "center"):
            return np.asarray(self.atoms.positions, dtype=float).mean(axis=0)
        if selected in ("center_of_mass", "com"):
            return np.asarray(self.atoms.get_center_of_mass(), dtype=float)
        raise ConstructionValidationError(f"unknown anchor definition: {selected!r}")



@dataclass(frozen=True)
class MolecularPose:
    """A complete template pose in a prepared unit cell."""

    template: MolecularTemplate | Atoms
    anchor_fractional: np.ndarray
    orientation: np.ndarray = field(default_factory=lambda: np.eye(3))
    anchor: str | int | np.ndarray | None = None
    species: str | None = None
    occupation: float = 1.0

    def __post_init__(self) -> None:
        template = self.template
        if isinstance(template, Atoms):
            anchor_index = (
                int(self.anchor) if isinstance(self.anchor, (int, np.integer)) else None
            )
            template = MolecularTemplate(template, anchor_index=anchor_index)
            object.__setattr__(self, "template", template)
        if not isinstance(template, MolecularTemplate):
            raise TypeError("template must be a MolecularTemplate or ASE Atoms object")
        anchor = _readonly_array(self.anchor_fractional, (3,), "anchor_fractional")
        orientation = _validate_orientation(
            self.orientation, DEFAULT_FRACTIONAL_TOLERANCE
        )
        occupation = float(self.occupation)
        if not np.isfinite(occupation) or occupation < 0.0 or occupation > 1.0:
            raise ConstructionValidationError(
                "occupation must be finite and lie in [0, 1]"
            )
        object.__setattr__(self, "anchor_fractional", anchor)
        object.__setattr__(self, "orientation", orientation)
        object.__setattr__(self, "occupation", occupation)
    def cartesian_positions(self, lattice: np.ndarray) -> np.ndarray:
        """Position the template's selected anchor at the requested cell position."""
        anchor = self.template.anchor(self.anchor)
        positioned = (self.template.atoms.positions - anchor) @ self.orientation.T
        return positioned + self.anchor_fractional @ lattice


def _bond_record_payload(record: PeriodicBondRecord) -> dict[str, Any]:
    return {
        "left": int(record.left),
        "right": int(record.right),
        "order": record.order,
        "order_known": bool(record.order_known),
        "bond_type": record.bond_type,
        "bond_type_known": bool(record.bond_type_known),
        "kind": record.kind,
        "image_shift": [int(value) for value in record.image_shift],
    }


@dataclass(frozen=True, eq=False)
class MolecularInstance:
    """Identity of one occurrence of a template, independent of pose and conformation."""

    instance_id: str
    template: MolecularTemplate

    def __post_init__(self) -> None:
        if not isinstance(self.instance_id, str) or not self.instance_id.strip():
            raise ValueError("instance_id must be a nonempty string")
        if not isinstance(self.template, MolecularTemplate):
            raise TypeError("instance template must be a MolecularTemplate")

    @property
    def atom_ids(self) -> tuple[str, ...]:
        """Stable IDs in the template atom order."""
        return tuple(f"{self.instance_id}:a{index}" for index in range(self.template.atom_count))


def _template_bond_graph(positions, bonds):
    """Build a local graph exclusively from declared bond records."""
    import networkx as nx

    graph = nx.Graph()
    graph.add_nodes_from(range(len(positions)))
    for record in bonds:
        if record.left == record.right:
            continue
        vector = positions[record.right] - positions[record.left]
        graph.add_edge(
            record.left, record.right, vector=vector.copy(),
            distance=float(np.linalg.norm(vector)),
            image_shift=np.asarray(record.image_shift, dtype=int),
            order=record.order, order_known=bool(record.order_known),
            bond_type=record.bond_type, bond_type_known=bool(record.bond_type_known),
            kind=record.kind,
        )
    return graph
