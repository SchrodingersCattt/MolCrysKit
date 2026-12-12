"""Transfer finite chemical identities into a replicated crystal safely.

Chemical graphs count bond images from their own unwrapped coordinates.
Graphs saved by earlier releases may count them from the original source
sites instead. Such images must be rebased using the recorded atom images
*and* the original bond vector, not copied blindly into a different lattice.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from ..chemistry.models import (
    CrystalChemistry,
    Embedding,
    Evidence,
    EvidenceSource,
    FiniteChemicalEntity,
)
from ..constants.config import (
    CIF_SYMMETRY_TOLERANCE,
    KEY_ATOM_ID,
    KEY_FRAC_X,
    KEY_FRAC_Y,
    KEY_FRAC_Z,
    KEY_IMAGE_SHIFT,
    PERIODIC_NEIGHBOR_TOLERANCE_A,
)
from ._chemistry_metadata import _check_graph, _graph_only, _relabel_graph

_SUPERCELL_CHEMISTRY_KEY = "molcrys_supercell_chemistry"


class _UnsafeChemistry(ValueError):
    """A source graph cannot be transferred without guessing."""


def _source_images(molecule: Any, lattice: np.ndarray, pbc: tuple) -> np.ndarray | None:
    """Return proven source-site image offsets, when present."""
    arrays = molecule.arrays
    raw = arrays.get(KEY_IMAGE_SHIFT)
    images = None
    if raw is not None:
        raw = np.asarray(raw)
        if raw.shape != (len(molecule), 3) or not np.all(np.isfinite(raw)):
            raise _UnsafeChemistry("invalid per-atom image shifts")
        rounded = np.rint(raw)
        if not np.allclose(raw, rounded, atol=CIF_SYMMETRY_TOLERANCE, rtol=0):
            raise _UnsafeChemistry("nonintegral per-atom image shifts")
        images = rounded.astype(int)
    keys = (KEY_FRAC_X, KEY_FRAC_Y, KEY_FRAC_Z)
    if any(key in arrays for key in keys):
        if not all(key in arrays for key in keys):
            raise _UnsafeChemistry("incomplete source fractional coordinates")
        fractional = np.column_stack([arrays[key] for key in keys]).astype(float)
        difference = (
            np.asarray(molecule.positions) @ np.linalg.inv(lattice) - fractional
        )
        if not np.all(np.isfinite(difference)):
            raise _UnsafeChemistry("non-finite source fractional coordinates")
        rounded = np.rint(difference)
        if not np.allclose(difference, rounded, atol=CIF_SYMMETRY_TOLERANCE, rtol=0):
            raise _UnsafeChemistry(
                "fractional coordinates do not determine lattice images"
            )
        inferred = rounded.astype(int)
        if images is not None and not np.array_equal(images, inferred):
            raise _UnsafeChemistry("stored and fractional per-atom images disagree")
        images = inferred
    if images is not None and np.any(images[:, np.logical_not(pbc)]):
        raise _UnsafeChemistry("atom image occurs on a non-periodic axis")
    return images


def _legacy_edges(crystal: Any, index: int) -> dict[tuple[int, int], list[tuple]]:
    """Read recorded wrapped-image edges, normalized to local atom order."""
    molecule = crystal.molecules[index]
    raw_records = molecule.info.get("bond_records")
    if not raw_records:
        return {}
    global_indices = crystal._molecule_global_indices()[index]
    local_by_global = {int(value): i for i, value in enumerate(global_indices)}
    edges: dict[tuple[int, int], list[tuple]] = {}
    try:
        for record in raw_records:
            left = local_by_global[int(record["left"])]
            right = local_by_global[int(record["right"])]
            raw_shift = np.asarray(record["right_image_shift"], dtype=float)
            vector = np.asarray(record["vector"], dtype=float)
            if (
                raw_shift.shape != (3,)
                or not np.all(np.isfinite(raw_shift))
                or not np.allclose(
                    raw_shift, np.rint(raw_shift), atol=CIF_SYMMETRY_TOLERANCE, rtol=0
                )
                or vector.shape != (3,)
                or not np.all(np.isfinite(vector))
            ):
                raise _UnsafeChemistry("invalid recorded bond geometry")
            shift = np.rint(raw_shift).astype(int)
            if right < left:
                left, right = right, left
                shift, vector = -shift, -vector
            edges.setdefault((left, right), []).append((shift, vector))
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise _UnsafeChemistry("invalid recorded bond geometry") from exc
    return edges


def _same_vector(left: np.ndarray, right: np.ndarray) -> bool:
    return bool(
        np.allclose(left, right, atol=PERIODIC_NEIGHBOR_TOLERANCE_A, rtol=0)
    )


def _embedding_matches(
    entity: FiniteChemicalEntity, molecule: Any, lattice: np.ndarray
) -> bool:
    embedding = entity.embedding
    if (
        embedding is None
        or embedding.coordinate_system != "cartesian"
        or embedding.cell_A is None
    ):
        return False
    if not np.allclose(
        embedding.cell_A, lattice, atol=PERIODIC_NEIGHBOR_TOLERANCE_A, rtol=0
    ):
        return False
    ids = list(map(str, molecule.arrays[KEY_ATOM_ID]))
    try:
        positions = np.asarray(
            [embedding.position(atom_id) for atom_id in ids], dtype=float
        )
    except (KeyError, ValueError, TypeError):
        return False
    return bool(
        np.allclose(
            positions, molecule.positions, atol=PERIODIC_NEIGHBOR_TOLERANCE_A, rtol=0
        )
    )


def _effective_bonds(
    crystal: Any, index: int, entity: FiniteChemicalEntity, repeats: np.ndarray
) -> tuple:
    molecule = crystal.molecules[index]
    lattice = np.asarray(crystal.lattice, dtype=float)
    ids = tuple(map(str, molecule.arrays[KEY_ATOM_ID]))
    _check_graph(entity, dict(zip(ids, molecule.get_chemical_symbols())))
    local = {atom_id: i for i, atom_id in enumerate(ids)}
    images = _source_images(molecule, lattice, tuple(bool(v) for v in crystal.pbc))
    records = _legacy_edges(crystal, index)
    matches_embedding = _embedding_matches(entity, molecule, lattice)
    converted = []
    for bond in entity.bonds:
        first, second = local[bond.atom1_id], local[bond.atom2_id]
        reverse = second < first
        key = (second, first) if reverse else (first, second)
        pair_records = records.get(key, [])
        raw_shift = np.asarray(bond.atom2_image_shift, dtype=float)
        if (
            raw_shift.shape != (3,)
            or not np.all(np.isfinite(raw_shift))
            or not np.allclose(
                raw_shift, np.rint(raw_shift), atol=CIF_SYMMETRY_TOLERANCE, rtol=0
            )
        ):
            raise _UnsafeChemistry("bond image is not integral")
        shift = np.rint(raw_shift).astype(int)
        if np.any(shift[np.logical_not(crystal.pbc)]):
            raise _UnsafeChemistry("bond image is invalid for source PBC")
        if reverse:
            oriented_records = [
                (-record_shift, -vector) for record_shift, vector in pair_records
            ]
        else:
            oriented_records = pair_records
        displacement = molecule.positions[second] - molecule.positions[first]
        effective = shift
        embedded = displacement + shift @ lattice
        if not pair_records:
            if np.any(shift) and not matches_embedding:
                raise _UnsafeChemistry("bond image lacks a matching source embedding")
        elif any(_same_vector(embedded, vector) for _, vector in oriented_records):
            # The same shift must not also name another contact in the records.
            if any(
                np.array_equal(label, shift) and not _same_vector(embedded, vector)
                for label, vector in oriented_records
            ):
                raise _UnsafeChemistry("bond image is ambiguous in source records")
        else:
            # Not counted from these coordinates. Graphs saved by earlier
            # releases repeat the source-site image of their bond record.
            matching = [
                vector for s, vector in oriented_records if np.array_equal(s, shift)
            ]
            if len(matching) != 1:
                raise _UnsafeChemistry("bond image is ambiguous in source records")
            if images is not None:
                effective = shift - (images[second] - images[first])
            if not _same_vector(displacement + effective @ lattice, matching[0]):
                raise _UnsafeChemistry("bond vector and per-atom images disagree")
        if np.any(np.mod(effective, repeats)):
            raise _UnsafeChemistry(
                "bond image cannot be represented by the replicated cell"
            )
        new_shift = tuple(int(value) for value in effective // repeats)
        converted.append(replace(bond, atom2_image_shift=new_shift))
    return tuple(converted)


def _prepare_source(source: Any, repeats: np.ndarray) -> list[tuple]:
    """``(entity, bonds, refusal)`` for every molecule of ``source``."""
    chemistry = source.chemistry
    source_components = tuple(chemistry.components) if chemistry is not None else ()
    complete_source_partition = chemistry is None or (
        len(source_components) == len(source.molecules)
        and all(
            isinstance(component, FiniteChemicalEntity)
            for component in source_components
        )
    )
    if chemistry is not None and complete_source_partition:
        source_ids = [None] * sum(len(molecule) for molecule in source.molecules)
        for molecule, indices in zip(
            source.molecules, source._molecule_global_indices()
        ):
            for atom_id, global_index in zip(molecule.arrays[KEY_ATOM_ID], indices):
                source_ids[global_index] = str(atom_id)
        complete_source_partition = tuple(source_ids) == tuple(
            chemistry.atom_ids_by_global_index
        )
    prepared = []
    for index, molecule in enumerate(source.molecules):
        entity = molecule.chemical_entity
        try:
            if not complete_source_partition:
                raise _UnsafeChemistry(
                    "crystal chemistry does not match its molecule partition"
                )
            ids = tuple(map(str, molecule.arrays[KEY_ATOM_ID]))
            candidates = [
                component
                for component in source_components
                if isinstance(component, FiniteChemicalEntity)
                and {atom.atom_id for atom in component.atoms} == set(ids)
            ]
            if len(candidates) > 1:
                raise _UnsafeChemistry(
                    "duplicate matching crystal chemistry components"
                )
            if chemistry is not None and not candidates:
                raise _UnsafeChemistry("crystal chemistry does not cover this molecule")
            if entity is None and candidates:
                entity = candidates[0]
            if not isinstance(entity, FiniteChemicalEntity):
                raise _UnsafeChemistry("finite source chemistry is unavailable")
            if candidates and _graph_only(candidates[0]) != _graph_only(entity):
                raise _UnsafeChemistry("molecule and crystal chemistry disagree")
            bonds = _effective_bonds(source, index, entity, repeats)
            prepared.append((entity, bonds, None))
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            prepared.append((None, (), str(exc)))
    return prepared


def attach_supercell_chemistry(
    source: Any,
    target: Any,
    copies: list[tuple[int, np.ndarray | None]],
    repeats: tuple[int, int, int],
) -> None:
    """Rebuild finite graphs for every replica, recording any refused copies."""
    attach_replica_chemistry(
        {0: source},
        target,
        [(0, index, translation) for index, translation in copies],
        repeats,
    )


def attach_replica_chemistry(
    sources: dict[int, Any],
    target: Any,
    copies: list[tuple[int, int, np.ndarray | None]],
    repeats: tuple[int, int, int],
) -> None:
    """:func:`attach_supercell_chemistry` for molecules from several crystals.

    ``copies`` gives, per molecule of ``target``, the key of its source in
    ``sources``, the index of the source molecule and the translation from it,
    or ``None`` when its contacts leave it no finite counterpart.
    """
    if all(
        source.chemistry is None
        and all(molecule.chemical_entity is None for molecule in source.molecules)
        for source in sources.values()
    ):
        return
    new_lattice = np.asarray(target.lattice, dtype=float)
    repeats_array = np.asarray(repeats, dtype=int)
    prepared = {
        key: _prepare_source(source, repeats_array) for key, source in sources.items()
    }

    missing = []
    entities = []
    for replica_index, (molecule, (key, source_index, translation)) in enumerate(
        zip(target.molecules, copies)
    ):
        original = sources[key].molecules[source_index]
        entity, bonds, reason = prepared[key][source_index]
        if entity is not None and translation is None:
            entity, reason = None, "contacts join the replicas of this molecule"
        if entity is not None:
            try:
                old_ids = tuple(map(str, original.arrays[KEY_ATOM_ID]))
                new_ids = tuple(map(str, molecule.arrays[KEY_ATOM_ID]))
                if len(old_ids) != len(new_ids) or len(set(new_ids)) != len(new_ids):
                    raise _UnsafeChemistry("replica atom mapping is not bijective")
                if original.get_chemical_symbols() != molecule.get_chemical_symbols():
                    raise _UnsafeChemistry("replica element identities changed")
                if not np.allclose(
                    molecule.positions,
                    original.positions + translation,
                    atol=PERIODIC_NEIGHBOR_TOLERANCE_A,
                    rtol=0,
                ):
                    raise _UnsafeChemistry(
                        "replica coordinates do not match the source translation"
                    )
                new_by_old = dict(zip(old_ids, new_ids))
                graph_ids = tuple(new_by_old[atom.atom_id] for atom in entity.atoms)
                mapped = _relabel_graph(
                    replace(entity, bonds=bonds, embedding=None), graph_ids
                )
                coordinates = dict(zip(new_ids, molecule.positions))
                embedding = Embedding(
                    coordinates_A=tuple(
                        (atom.atom_id, tuple(map(float, coordinates[atom.atom_id])))
                        for atom in mapped.atoms
                    ),
                    cell_A=tuple(tuple(map(float, row)) for row in new_lattice),
                    evidence=(
                        Evidence(
                            EvidenceSource.INFERRED,
                            "supercell coordinate reconstruction",
                        ),
                    ),
                )
                mapped = replace(
                    mapped,
                    entity_id=f"{entity.entity_id}~supercell:{replica_index}",
                    embedding=embedding,
                )
                molecule.chemical_entity = mapped
                entities.append(mapped)
                continue
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                reason = str(exc)
        molecule.chemical_entity = None
        missing.append(
            {
                "replica_index": replica_index,
                "source_molecule_index": source_index,
                "reason": reason,
            }
        )
    target.metadata[_SUPERCELL_CHEMISTRY_KEY] = {
        "finite_graphs": "partial" if missing else "complete",
        "unavailable": missing,
        "source_alternatives_preserved": False,
    }
    chemistries = [source.chemistry for source in sources.values()]
    # One status describes the whole crystal, so sources that differ get none.
    if missing or any(
        chemistry is None or chemistry.status != chemistries[0].status
        for chemistry in chemistries
    ):
        return

    def joined(name: str) -> tuple:
        values = []
        for chemistry in chemistries:
            values += [v for v in getattr(chemistry, name) if v not in values]
        return tuple(values)

    target._set_chemistry(
        CrystalChemistry(
            components=tuple(entities),
            atom_ids_by_global_index=tuple(
                str(atom_id)
                for molecule in target.molecules
                for atom_id in molecule.arrays[KEY_ATOM_ID]
            ),
            status=chemistries[0].status,
            evidence=joined("evidence")
            + (Evidence(EvidenceSource.INFERRED, "supercell graph replication"),),
            warnings=joined("warnings")
            + (
                ("Source chemistry alternatives were not replicated.",)
                if any(chemistry.alternatives for chemistry in chemistries)
                else ()
            ),
        )
    )
