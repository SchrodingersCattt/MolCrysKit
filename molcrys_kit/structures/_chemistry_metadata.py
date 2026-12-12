"""Versioned chemical graph metadata for ASE/ExtXYZ structures.

MCK-LN1 transports identity, atom and bond attributes, and inference status;
its graph-only use here intentionally drops coordinate embeddings and source
provenance. It does not serialize executable objects. Every decoded graph is
validated against the target atoms and their molecule partition before use.
"""

from __future__ import annotations

from dataclasses import replace
import json
from typing import Any

import numpy as np

from ..chemistry.line_notation import from_line_notation, to_line_notation
from ..chemistry.models import (
    CrystalChemistry,
    Evidence,
    EvidenceSource,
    FiniteChemicalEntity,
    InferenceStatus,
    PeriodicChemicalEntity,
)
from ..chemistry.topology import analyze_periodic_topology
from ..constants.config import (
    CIF_LEGACY_COINCIDENCE_TOLERANCE_A,
    KEY_ATOM_ID,
    KEY_BOND_RECORDS_INFO,
    PERIODIC_NEIGHBOR_TOLERANCE_A,
)
from ..utils.lattice_mic import minimum_image_cartesian
from ._supercell_periodic import contact_images

CHEMISTRY_INFO_KEY = "_molcrys_finite_chemistry_v1"
CHEMISTRY_RETENTION_KEY = "molcrys_chemistry_retention"
# How ``atom2_image_shift`` was counted in a payload. Payloads without the key
# come from releases that copied the bond record's source-site image.
_SHIFT_CONVENTION_KEY = "image_shift_convention"
_EMBEDDING_SHIFTS = "embedding"
# The contact each bond of a component names, so that its image can be counted
# again from the atoms that are imported.
_CONTACT_VECTORS_KEY = "contact_vectors_A"
# Chains, layers and frameworks travel in the same MCK-LN1 notation.
_GRAPHS = (FiniteChemicalEntity, PeriodicChemicalEntity)
_FINITE_STATUS = "complete_finite_graphs"
_PERIODIC_STATUS = "complete_graphs"
_NOT_PRESERVED = (
    "embedding",
    "source_evidence",
    "source_warnings",
    "crystal_alternatives",
)


def _fail(message: str) -> None:
    raise ValueError(f"finite chemistry metadata: {message}")


def _atom_partition(atoms: Any) -> tuple[tuple[str, ...], tuple[dict[str, str], ...]]:
    raw_ids = atoms.arrays.get(KEY_ATOM_ID)
    if raw_ids is None or np.asarray(raw_ids).shape != (len(atoms),):
        _fail("a one-dimensional stable atom ID array is required")
    if any(not isinstance(value, (str, np.str_)) or not value for value in raw_ids):
        _fail("atom IDs must be nonempty strings")
    ids = tuple(str(value) for value in raw_ids)
    if len(set(ids)) != len(ids):
        _fail("duplicate atom IDs")
    indices = atoms.arrays.get("molecule_index")
    if indices is None or np.asarray(indices).shape != (len(atoms),):
        _fail("a molecule_index array is required")
    values = np.asarray(indices)
    if not np.issubdtype(values.dtype, np.integer) or len(values) == 0:
        _fail("molecule_index must contain nonempty integer indices")
    labels = sorted(set(int(value) for value in values))
    if labels != list(range(len(labels))):
        _fail("molecule_index must cover contiguous nonnegative components")
    symbols = atoms.get_chemical_symbols()
    groups = tuple(
        {ids[i]: symbols[i] for i in np.flatnonzero(values == label)}
        for label in labels
    )
    return ids, groups


def _check_graph(entity: FiniteChemicalEntity, expected: dict[str, str]) -> None:
    if not entity.atoms:
        _fail("an empty chemical graph is not supported")
    graph_ids = [atom.atom_id for atom in entity.atoms]
    if any(not isinstance(value, str) or not value for value in graph_ids):
        _fail("graph atom IDs must be nonempty strings")
    if len(set(graph_ids)) != len(graph_ids):
        _fail("duplicate graph atom IDs")
    if set(graph_ids) != set(expected):
        _fail("graph atom IDs do not match the molecule partition")
    for atom in entity.atoms:
        if atom.element != expected[atom.atom_id]:
            _fail(f"element mismatch for atom ID {atom.atom_id!r}")
    for bond in entity.bonds:
        if bond.atom1_id not in expected or bond.atom2_id not in expected:
            _fail("a bond references an unknown atom ID")
        if bond.order is not None and not np.isfinite(bond.order):
            _fail("bond order must be finite")


def _graph_only(entity: FiniteChemicalEntity) -> FiniteChemicalEntity:
    """Remove fields that MCK-LN1 deliberately does not represent."""
    return replace(
        entity,
        atoms=tuple(replace(atom, evidence=()) for atom in entity.atoms),
        bonds=tuple(replace(bond, evidence=()) for bond in entity.bonds),
        embedding=None,
        evidence=(),
        warnings=(),
    )


def _relabel_graph(
    entity: FiniteChemicalEntity, replacement_ids: tuple[str, ...]
) -> FiniteChemicalEntity:
    if len(replacement_ids) != len(entity.atoms) or len(set(replacement_ids)) != len(
        replacement_ids
    ):
        _fail("graph identity mapping must be a bijection")
    lookup = {
        atom.atom_id: replacement
        for atom, replacement in zip(entity.atoms, replacement_ids)
    }
    if len(lookup) != len(entity.atoms):
        _fail("duplicate graph atom IDs")
    try:
        return replace(
            entity,
            atoms=tuple(
                replace(atom, atom_id=lookup[atom.atom_id]) for atom in entity.atoms
            ),
            bonds=tuple(
                replace(
                    bond,
                    atom1_id=lookup[bond.atom1_id],
                    atom2_id=lookup[bond.atom2_id],
                )
                for bond in entity.bonds
            ),
        )
    except KeyError as exc:
        raise ValueError(
            "finite chemistry metadata: bond references an unknown ID"
        ) from exc


def _decode_notation(value: Any) -> FiniteChemicalEntity:
    if not isinstance(value, str) or not value.startswith("MCK-LN1|"):
        _fail("each component requires a nonempty MCK-LN1 graph")
    try:
        entity = from_line_notation(value, dialect="mck-ln")
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        raise ValueError("finite chemistry metadata: invalid MCK-LN1 graph") from exc
    if not isinstance(entity, _GRAPHS) or entity.embedding is not None:
        _fail("only embedding-free finite or periodic MCK-LN1 graphs are supported")
    return entity


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            _fail(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _unsupported(reason: str) -> str:
    return json.dumps({"version": 1, "status": "unsupported", "reason": reason})


def _contact_vectors(entity: Any, atoms: Any, index_of: dict) -> list:
    """The contact of each bond, as a vector from ``atom1`` to ``atom2``.

    A shift counts from the entity's embedding. Atoms that left it by lattice
    translations alone are therefore read at their embedded positions; otherwise
    the exported positions are used.
    """
    cell = np.asarray(atoms.cell, dtype=float)
    inverse = np.linalg.pinv(cell)
    positions = atoms.get_positions()
    embedding = entity.embedding
    if (
        embedding is not None
        and embedding.coordinate_system == "cartesian"
        # An embedding left behind by renamed atoms places none of them.
        and dict(embedding.coordinates_A).keys() >= {a.atom_id for a in entity.atoms}
    ):
        counted = positions.copy()
        for atom in entity.atoms:
            counted[index_of[atom.atom_id]] = embedding.position(atom.atom_id)
        moved = positions - counted
        images = np.where(atoms.pbc, np.rint(moved @ inverse), 0)
        if np.allclose(
            moved, images @ cell, atol=PERIODIC_NEIGHBOR_TOLERANCE_A, rtol=0
        ):
            positions = counted
    return [
        (
            positions[index_of[bond.atom2_id]]
            - positions[index_of[bond.atom1_id]]
            + np.asarray(bond.atom2_image_shift) @ cell
        ).tolist()
        for bond in entity.bonds
    ]


def encode_finite_chemistry(crystal: Any, atoms: Any) -> str | None:
    """Encode complete graphs, or an explicit non-roundtrippable marker."""
    chemistry = crystal.chemistry
    molecule_entities = tuple(
        molecule.chemical_entity for molecule in crystal.molecules
    )
    if chemistry is None and all(entity is None for entity in molecule_entities):
        return None
    if any(
        entity is not None and not isinstance(entity, _GRAPHS)
        for entity in molecule_entities
    ):
        return _unsupported("a molecule has no atom-level chemical graph")
    if chemistry is not None and any(
        not isinstance(component, _GRAPHS) for component in chemistry.components
    ):
        return _unsupported("crystal chemistry has a component without atoms")

    flat_ids, groups = _atom_partition(atoms)
    if len(groups) != len(crystal.molecules):
        _fail("the exported molecule partition is inconsistent")
    for molecule, group in zip(crystal.molecules, groups):
        ids = molecule.arrays.get(KEY_ATOM_ID)
        if (
            ids is None
            or np.asarray(ids).shape != (len(molecule),)
            or any(not isinstance(value, (str, np.str_)) or not value for value in ids)
        ):
            _fail("invalid molecule atom IDs")
        expected = dict(zip(map(str, ids), molecule.get_chemical_symbols()))
        if len(expected) != len(molecule) or expected != group:
            _fail("flat atoms do not match the source molecule partition")

    components: list[FiniteChemicalEntity | None] = [None] * len(groups)
    if chemistry is not None:
        if tuple(chemistry.atom_ids_by_global_index) != flat_ids:
            _fail("crystal chemistry atom order does not match the flat structure")
        for entity in chemistry.components:
            entity_ids = {atom.atom_id for atom in entity.atoms}
            matches = [i for i, group in enumerate(groups) if entity_ids == set(group)]
            if len(matches) != 1:
                _fail("crystal chemistry component does not match a molecule")
            index = matches[0]
            if components[index] is not None:
                _fail("duplicate crystal chemistry component")
            _check_graph(entity, groups[index])
            components[index] = entity
        if any(entity is None for entity in components):
            return _unsupported("crystal chemistry does not cover every molecule")

    for index, entity in enumerate(molecule_entities):
        if entity is None:
            continue
        _check_graph(entity, groups[index])
        if components[index] is not None and _graph_only(
            components[index]
        ) != _graph_only(entity):
            _fail("molecule and crystal chemistry disagree")
        components[index] = entity
    if not components or any(entity is None for entity in components):
        return _unsupported("chemistry is not available for every molecule")

    records = []
    index_of = {atom_id: index for index, atom_id in enumerate(flat_ids)}
    for index, entity in enumerate(components):
        graph = _graph_only(entity)
        ids =tuple(atom.atom_id for atom in graph.atoms)
        # MCK-LN1 uses '~' as an atom-field delimiter but its current writer
        # does not escape '~' in arbitrary stable IDs. Use local aliases only
        # inside the notation and retain the original IDs in the JSON record.
        aliases = tuple(f"a{number}" for number in range(len(ids)))
        aliased = _relabel_graph(graph, aliases)
        value = to_line_notation(aliased, dialect="mck-ln").value
        if _graph_only(_decode_notation(value)) != aliased:
            _fail("the graph cannot be represented faithfully by MCK-LN1")
        records.append(
            {
                "molecule_index": index,
                "atom_ids": ids,
                "graph": value,
                _CONTACT_VECTORS_KEY: _contact_vectors(entity, atoms, index_of),
            }
        )
    return json.dumps(
        {
            "version": 1,
            # Releases that read finite graphs only refuse the other status.
            "status": _FINITE_STATUS
            if all(isinstance(entity, FiniteChemicalEntity) for entity in components)
            else _PERIODIC_STATUS,
            "format": "MCK-LN1",
            _SHIFT_CONVENTION_KEY: _EMBEDDING_SHIFTS,
            "crystal_status": chemistry.status.value if chemistry is not None else None,
            "components": records,
            "not_preserved": list(_NOT_PRESERVED),
        },
        separators=(",", ":"),
    )


def decode_finite_chemistry(atoms: Any, raw: Any) -> tuple:
    """Validate and decode complete graphs before making a crystal."""
    if not isinstance(raw, str) or not raw.strip():
        _fail("payload must be a nonempty JSON string")
    try:
        payload = json.loads(raw, object_pairs_hook=_object_without_duplicate_keys)
    except (ValueError, TypeError) as exc:
        raise ValueError("finite chemistry metadata: invalid JSON payload") from exc
    if (
        not isinstance(payload, dict)
        or type(payload.get("version")) is not int
        or payload["version"] != 1
    ):
        _fail("unsupported or missing metadata version")
    if payload.get("status") == "unsupported":
        _fail(
            f"cannot restore unsupported chemistry: {payload.get('reason', 'unknown reason')}"
        )
    if (
        payload.get("status") not in {_FINITE_STATUS, _PERIODIC_STATUS}
        or payload.get("format") != "MCK-LN1"
    ):
        _fail("unsupported or missing graph format")
    if payload.get("not_preserved") != list(_NOT_PRESERVED):
        _fail("missing or invalid retention declaration")
    if "crystal_status" not in payload:
        _fail("missing crystal chemistry status declaration")
    crystal_status = payload["crystal_status"]
    if crystal_status is not None:
        try:
            crystal_status = InferenceStatus(crystal_status)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                "finite chemistry metadata: invalid crystal status"
            ) from exc
    flat_ids, groups = _atom_partition(atoms)
    records = payload.get("components")
    if not isinstance(records, list) or len(records) != len(groups) or not records:
        _fail("components must cover every molecule")
    entities: list[FiniteChemicalEntity | None] = [None] * len(groups)
    for record in records:
        if not isinstance(record, dict):
            _fail("component record must be an object")
        index = record.get("molecule_index")
        if type(index) is not int or not 0 <= index < len(groups):
            _fail("component index is invalid")
        if entities[index] is not None:
            _fail("duplicate component index")
        aliased = _decode_notation(record.get("graph"))
        if tuple(atom.atom_id for atom in aliased.atoms) != tuple(
            f"a{number}" for number in range(len(aliased.atoms))
        ):
            _fail("MCK-LN1 graph aliases are invalid")
        original_ids = record.get("atom_ids")
        if not isinstance(original_ids, list) or any(
            not isinstance(atom_id, str) or not atom_id for atom_id in original_ids
        ):
            _fail("component atom IDs must be a nonempty string list")
        entity = _relabel_graph(aliased, tuple(original_ids))
        _check_graph(entity, groups[index])
        entities[index] = entity
    if any(entity is None for entity in entities):
        _fail("components must cover every molecule")
    convention = payload.get(_SHIFT_CONVENTION_KEY)
    if convention is None:
        entities = _count_from_coordinates(atoms, flat_ids, entities)
    elif convention != _EMBEDDING_SHIFTS:
        _fail("unsupported image shift convention")
    return flat_ids, tuple(entities), crystal_status


def count_images_from_atoms(atoms: Any, raw: str, decoded: tuple) -> tuple:
    """Count every bond image of ``decoded`` again from ``atoms``.

    For an import that builds a new crystal: atoms may have moved, or been
    moved by lattice vectors, since the payload was written.
    ``decode_finite_chemistry`` itself keeps the declared shifts, for readers
    which check them against the atoms they are given.
    """
    flat_ids, entities, status = decoded
    payload = json.loads(raw)
    if payload.get(_SHIFT_CONVENTION_KEY) != _EMBEDDING_SHIFTS:
        return decoded  # Already counted from these atoms.
    vectors = [None] * len(entities)
    for record in payload["components"]:
        vectors[record["molecule_index"]] = record.get(_CONTACT_VECTORS_KEY)
    entities = _follow_contacts(atoms, flat_ids, entities, vectors)
    return flat_ids, tuple(entities), status


def _follow_contacts(
    atoms: Any, flat_ids: tuple[str, ...], entities: tuple, vectors: list
) -> list:
    """Give each bond the image its stored contact has between ``atoms``.

    A bond whose contact no longer has one clear image is refused.
    """
    cell = np.asarray(atoms.cell, dtype=float)
    inverse = np.linalg.pinv(cell)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    positions = atoms.get_positions()
    index_of = {atom_id: index for index, atom_id in enumerate(flat_ids)}

    def followed(bond, vector):
        first, second = index_of[bond.atom1_id], index_of[bond.atom2_id]
        images = contact_images(
            vector, positions[second] - positions[first], cell, inverse, pbc, True
        )
        if images is None:
            _fail(
                f"cannot tell which periodic contact bond "
                f"{bond.atom1_id}-{bond.atom2_id} means after its atoms moved; "
                f"delete atoms.info[{CHEMISTRY_INFO_KEY!r}] to import the "
                "structure without chemistry"
            )
        return replace(bond, atom2_image_shift=tuple(int(v) for v in images))

    result = []
    for entity, raw in zip(entities, vectors):
        try:
            values = np.asarray(raw, dtype=float).reshape(len(entity.bonds), 3)
        except (TypeError, ValueError):
            values = None
        if values is None or not np.all(np.isfinite(values)):
            _fail("missing or invalid contact vectors")
        bonds = tuple(
            followed(bond, vector) for bond, vector in zip(entity.bonds, values)
        )
        result.append(_with_recounted_bonds(entity, bonds, pbc))
    return result


def _with_recounted_bonds(entity: Any, bonds: tuple, pbc: Any) -> Any:
    """``entity`` with ``bonds``, whose images were counted again.

    Moving atoms by lattice vectors leaves every cycle translation alone. A
    change of cell basis renumbers them, and the generators with them.
    """
    ids = tuple(atom.atom_id for atom in entity.atoms)
    axes = tuple(bool(flag) for flag in pbc)
    before = analyze_periodic_topology(ids, entity.bonds, periodic_axes=axes)
    after = analyze_periodic_topology(ids, bonds, periodic_axes=axes)
    if after == before:
        return replace(entity, bonds=bonds)
    if after.rank != getattr(entity, "periodic_rank", 0):
        _fail("the recounted bond images change the periodicity of a graph")
    if not after.rank:
        return replace(entity, bonds=bonds)
    return replace(
        entity, bonds=bonds, translation_generators=after.translation_generators
    )


def _recorded_contacts(atoms: Any) -> dict[tuple[int, int], list[tuple]]:
    """Read serialized ``(label, vector)`` contacts, ordered low to high index."""
    contacts: dict[tuple[int, int], list[tuple]] = {}
    for raw in atoms.info.get(KEY_BOND_RECORDS_INFO, ()):
        try:
            left, right = int(raw["left"]), int(raw["right"])
            label = np.asarray(raw["right_image_shift"], dtype=int).reshape(3)
            vector = np.asarray(raw["vector"], dtype=float).reshape(3)
        except (KeyError, TypeError, ValueError):
            continue
        if right < left:
            left, right, label, vector = right, left, -label, -vector
        contacts.setdefault((left, right), []).append((label, vector))
    return contacts


def _count_from_coordinates(
    atoms: Any, flat_ids: tuple[str, ...], entities: list
) -> list:
    """Move shifts from a payload without a convention onto the coordinates.

    A pair with several recorded contacts is converted only when the stored
    shift names exactly one of them under both readings. Any other pair has one
    bonded contact (``to_ase`` writes the records whenever a pair has more):
    its recorded vector if that fits the coordinates. Without one, the stored
    shift counts from the two sites wrapped into the cell, which names the
    contact. It is accepted when it is the separation of the stored atoms or
    their minimum image, and refused otherwise: a long bond is never exchanged
    for a shorter image. A self-image shift is the same under both readings.
    """
    cell = np.asarray(atoms.cell, dtype=float)
    if abs(float(np.linalg.det(cell))) <= 1e-12:
        return entities
    positions = atoms.get_positions()
    index_of = {atom_id: index for index, atom_id in enumerate(flat_ids)}
    contacts = _recorded_contacts(atoms)
    fractional = positions @ np.linalg.inv(cell)
    # An atom this close to a face may have been wrapped from either side.
    margin = CIF_LEGACY_COINCIDENCE_TOLERANCE_A / np.linalg.norm(cell, axis=1)
    on_face = np.any(
        (np.abs(fractional - np.rint(fractional)) <= margin) & atoms.pbc, axis=1
    )
    wrapping = np.where(atoms.pbc, np.floor(fractional), 0).astype(int)

    def refuse(bond):
        _fail(
            f"cannot tell which periodic contact bond "
            f"{bond.atom1_id}-{bond.atom2_id} means"
        )

    def named(bond, first, second, shift, separation):
        """Image of a contact that no record of these coordinates names."""
        nearest = minimum_image_cartesian(separation, cell, atoms.pbc)
        if on_face[first] or on_face[second]:
            # The wrapped sites are not known; only agreement is safe.
            if not same(separation, nearest):
                refuse(bond)
            return (0, 0, 0)
        images = np.where(atoms.pbc, shift - (wrapping[second] - wrapping[first]), 0)
        vector = separation + images @ cell
        if not (same(vector, separation) or same(vector, nearest)):
            refuse(bond)
        return tuple(int(value) for value in images)

    def same(left, right) -> bool:
        return np.allclose(left, right, atol=PERIODIC_NEIGHBOR_TOLERANCE_A, rtol=0)

    def images_of(vector, separation):
        """Shift that turns ``separation`` into ``vector``, if any does."""
        images = np.rint(np.linalg.solve(cell.T, vector - separation)).astype(int)
        images[~atoms.pbc] = 0
        if not same(separation + images @ cell, vector):
            return None
        return tuple(int(value) for value in images)

    def converted(bond):
        first, second = index_of[bond.atom1_id], index_of[bond.atom2_id]
        if first == second:
            return bond
        sign = -1 if second < first else 1
        pair = (min(first, second), max(first, second))
        shift = np.asarray(bond.atom2_image_shift, dtype=int)
        separation = positions[second] - positions[first]
        recorded = [(sign * label, sign * v) for label, v in contacts.get(pair, ())]
        if len(recorded) > 1:
            meant = [
                vector
                for label, vector in recorded
                if np.array_equal(label, shift)
                or same(separation + shift @ cell, vector)
            ]
            images = images_of(meant[0], separation) if len(meant) == 1 else None
            if images is None:
                refuse(bond)
        else:
            images = images_of(recorded[0][1], separation) if recorded else None
            if images is None:
                images = named(bond, first, second, shift, separation)
        return replace(bond, atom2_image_shift=images)

    return [
        replace(entity, bonds=tuple(converted(bond) for bond in entity.bonds))
        for entity in entities
    ]


def attach_finite_chemistry(crystal: Any, decoded: tuple) -> None:
    """Attach previously validated graph metadata and disclose fidelity."""
    flat_ids, entities, crystal_status = decoded
    if len(crystal.molecules) != len(entities):
        _fail("reconstructed molecule partition changed")
    for molecule, entity in zip(crystal.molecules, entities):
        molecule.chemical_entity = entity
    kind = (
        "finite graphs"
        if all(isinstance(entity, FiniteChemicalEntity) for entity in entities)
        else "graphs"
    )
    crystal.metadata[CHEMISTRY_RETENTION_KEY] = {
        "format": f"MCK-LN1 {kind}",
        "not_preserved": list(_NOT_PRESERVED),
    }
    if crystal_status is not None:
        evidence = Evidence(
            source=EvidenceSource.LINE_NOTATION,
            method=f"ASE/ExtXYZ MCK-LN1 {kind[:-1]} import",
            detail="Original evidence and embedding were not retained.",
        )
        crystal._set_chemistry(
            CrystalChemistry(
                components=entities,
                atom_ids_by_global_index=flat_ids,
                status=crystal_status,
                evidence=(evidence,),
                warnings=(
                    "ASE/ExtXYZ preserved chemical graphs only; source evidence, "
                    "warnings, alternatives and embeddings were not retained.",
                ),
            )
        )
