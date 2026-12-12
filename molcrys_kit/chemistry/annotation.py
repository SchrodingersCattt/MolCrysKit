"""Bridge crystal records into immutable chemistry-domain entities."""

from __future__ import annotations

import numpy as np

from ..constants.config import PERIODIC_NEIGHBOR_TOLERANCE_A
from .models import (
    BondKind,
    ChemicalAtom,
    ChemicalBond,
    CrystalChemistry,
    Embedding,
    Evidence,
    EvidenceSource,
    FiniteChemicalEntity,
    ImageShift,
    InferenceStatus,
    PeriodicChemicalEntity,
    Vector3,
)
from .source import apply_published_bond_types
from .topology import analyze_periodic_topology


class ChemistryIndeterminateError(ValueError):
    """Raised when strict annotation encounters unresolved chemistry."""


def _embedding_image_shift(
    embedding: Embedding,
    atom1_id: str,
    atom2_id: str,
    vector_A: Vector3,
    periodic_axes: tuple[bool, bool, bool],
) -> ImageShift:
    """Return the image of ``atom2`` that realises ``vector_A`` in ``embedding``.

    A bond record counts its image shift from the source sites, while the
    embedding holds the unwrapped molecule. The shift is therefore read from
    the contact vector, whichever source image each site was recorded in.

    Raises ``ValueError`` when no lattice translation on the periodic axes
    turns the embedded separation into ``vector_A``: the record then describes
    other coordinates.
    """
    remainder = np.subtract(vector_A, embedding.vector(atom1_id, atom2_id))
    images = np.zeros(3, dtype=int)
    if embedding.cell_A is not None:
        cell = np.asarray(embedding.cell_A, dtype=float)
        images = np.rint(np.linalg.solve(cell.T, remainder)).astype(int)
        images[~np.asarray(periodic_axes, dtype=bool)] = 0
        remainder = remainder - images @ cell
    if not np.allclose(remainder, 0.0, atol=PERIODIC_NEIGHBOR_TOLERANCE_A, rtol=0):
        raise ValueError(
            f"Bond record {atom1_id}-{atom2_id} does not match the current "
            f"coordinates (off by {np.linalg.norm(remainder):.3g} A). Rebuild the "
            "crystal from its coordinates after editing positions directly."
        )
    return tuple(int(image) for image in images)


def annotate_chemistry(structure, *, strict: bool = False) -> CrystalChemistry:
    """Attach connectivity-preserving chemistry entities to a crystal.

    This first-stage annotation deliberately carries the source topology into
    the chemistry domain without inventing bond orders or atomic charges.
    Later perception passes may replace provisional fields. ``strict=True``
    rejects this unresolved state instead of attaching a provisional result.

    Parameters
    ----------
    structure : MolecularCrystal
        Crystal whose public site and bond records define the mapping.
    strict : bool, default False
        Reject unresolved bond orders and charges.
    """
    sites = structure.get_site_records()
    bonds = structure.get_bond_records()
    site_by_global = {site.global_index: site for site in sites}
    bonds_by_molecule: dict[int, list] = {}
    for bond in bonds:
        bonds_by_molecule.setdefault(bond.molecule_index, []).append(bond)

    evidence = Evidence(
        source=EvidenceSource.INFERRED,
        method="molcrys_kit_connectivity_graph",
        detail="Connectivity only; bond orders and atomic charges unresolved.",
    )
    warning = "Bond orders and atomic charges are unresolved; chemistry is provisional."
    if strict and (sites or bonds):
        raise ChemistryIndeterminateError(warning)

    periodic_axes = tuple(bool(value) for value in structure.pbc)
    components = []
    bond_type_notes: list[str] = []
    for molecule_index, molecule in enumerate(structure.molecules):
        molecule_sites = sorted(
            (site for site in sites if site.molecule_index == molecule_index),
            key=lambda site: site.local_index,
        )
        atoms = tuple(
            ChemicalAtom(
                atom_id=site.site_id,
                element=site.symbol,
                label=site.label,
                isotope=site.isotope,
                formal_charge=site.formal_charge,
                evidence=(
                    Evidence(
                        source=EvidenceSource.EXPLICIT_CIF,
                        method="cif_atom_site",
                    ),
                )
                if site.isotope is not None or site.formal_charge is not None
                else (evidence,),
            )
            for site in molecule_sites
        )
        embedding = Embedding(
            coordinates_A=tuple(
                (site.site_id, site.cartesian_position_A) for site in molecule_sites
            ),
            cell_A=tuple(
                tuple(float(value) for value in row)
                for row in np.asarray(structure.lattice, dtype=float)
            )
            if getattr(structure, "lattice", None) is not None
            and np.asarray(structure.lattice).shape == (3, 3)
            else None,
            evidence=(evidence,),
        )
        entity_bonds = []
        for bond in bonds_by_molecule.get(molecule_index, ()):
            atom1_id = site_by_global[bond.left_global_index].site_id
            atom2_id = site_by_global[bond.right_global_index].site_id
            entity_bonds.append(
                ChemicalBond(
                    atom1_id=atom1_id,
                    atom2_id=atom2_id,
                    order=None,
                    kind=BondKind.UNKNOWN,
                    atom2_image_shift=_embedding_image_shift(
                        embedding, atom1_id, atom2_id, bond.vector_A, periodic_axes
                    ),
                    evidence=(evidence,),
                )
            )
        published = (getattr(structure, "metadata", {}) or {}).get("cif_chemistry", {})
        entity_bonds, bond_type_warnings = apply_published_bond_types(
            atoms,
            entity_bonds,
            published.get("published_bonds") if isinstance(published, dict) else None,
        )
        bond_type_notes.extend(bond_type_warnings)
        net_charge = (
            sum(atom.formal_charge for atom in atoms if atom.formal_charge is not None)
            if atoms and all(atom.formal_charge is not None for atom in atoms)
            else None
        )
        topology = analyze_periodic_topology(
            tuple(atom.atom_id for atom in atoms),
            entity_bonds,
            periodic_axes=periodic_axes,
        )
        entity_warnings = (warning, *bond_type_warnings)
        if topology.rank:
            entity = PeriodicChemicalEntity(
                entity_id=f"periodic:{molecule_index}",
                atoms=atoms,
                bonds=entity_bonds,
                periodic_rank=topology.rank,
                translation_generators=topology.translation_generators,
                embedding=embedding,
                net_charge_per_repeat=net_charge,
                status=InferenceStatus.PROVISIONAL,
                evidence=(evidence,),
                warnings=entity_warnings,
            )
        else:
            entity = FiniteChemicalEntity(
                entity_id=f"molecule:{molecule_index}",
                atoms=atoms,
                bonds=entity_bonds,
                embedding=embedding,
                net_charge=net_charge,
                status=InferenceStatus.PROVISIONAL,
                evidence=(evidence,),
                warnings=entity_warnings,
            )
        components.append(entity)

    # Attach only once every molecule has been accepted.
    for molecule, entity in zip(structure.molecules, components):
        molecule.chemical_entity = entity

    ordered_atom_ids = tuple(
        site.site_id for site in sorted(sites, key=lambda site: site.global_index)
    )
    result = CrystalChemistry(
        components=tuple(components),
        atom_ids_by_global_index=ordered_atom_ids,
        status=InferenceStatus.PROVISIONAL
        if components
        else InferenceStatus.INDETERMINATE,
        evidence=(evidence,),
        warnings=tuple(dict.fromkeys((warning, *bond_type_notes)))
        if components
        else ("Crystal contains no chemical components.",),
    )
    structure._set_chemistry(result)
    return result


__all__ = ["ChemistryIndeterminateError", "annotate_chemistry"]
