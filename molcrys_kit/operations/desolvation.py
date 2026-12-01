"""
Desolvation (solvent removal) module for molecular crystals.

This module provides functionality for removing common solvents from molecular crystals.
Explicit targets can be species IDs, solvent names, or formulas.

Species IDs come from
:class:`~molcrys_kit.analysis.stoichiometry.StoichiometryAnalyzer` and are
local to the current structure and molecule traversal order, not stable
cross-structure chemical identifiers.
"""

from dataclasses import dataclass
from typing import List, Sequence

from ..structures.crystal import MolecularCrystal
from ..analysis.stoichiometry import StoichiometryAnalyzer
from ..constants.config import COMMON_SOLVENTS


@dataclass(frozen=True)
class DesolvationPlan:
    """Resolved desolvation selectors for one crystal.

    ``available_species`` and ``species_to_remove`` use species IDs that are
    local to the current structure and molecule traversal order.
    """

    matched_targets: tuple[str, ...]
    unmatched_targets: tuple[str, ...]
    species_to_remove: tuple[str, ...]
    molecule_indices: tuple[int, ...]
    available_species: tuple[str, ...]


def _formula_from_species_id(species_id: str) -> str:
    """Extract the formula prefix from a ``{formula}_{n}`` species ID."""
    return species_id.rsplit("_", 1)[0]


def _species_matching_selector(
    analyzer: StoichiometryAnalyzer,
    target: str,
) -> tuple[str, ...]:
    """Return species IDs matched by one user selector."""
    matched: list[str] = []
    if target in COMMON_SOLVENTS:
        solvent_info = COMMON_SOLVENTS[target]
        formula = solvent_info["formula"]
        heavy_formula = solvent_info["heavy_formula"]
        for species_id in analyzer.species_map:
            species_formula = _formula_from_species_id(species_id)
            if species_formula == formula or (
                species_formula == heavy_formula and "H" not in species_formula
            ):
                matched.append(species_id)
        return tuple(matched)

    for species_id in analyzer.species_map:
        formula = _formula_from_species_id(species_id)
        if species_id == target or formula == target:
            matched.append(species_id)
    return tuple(matched)


def resolve_desolvation_targets(
    crystal: MolecularCrystal,
    targets: Sequence[str],
    *,
    analyzer: StoichiometryAnalyzer | None = None,
) -> DesolvationPlan:
    """Validate each target selector against the shared species classifier.

    Returns matched and unmatched selectors without deleting molecules.
    """
    if analyzer is None:
        analyzer = StoichiometryAnalyzer(crystal)

    matched_targets: list[str] = []
    unmatched_targets: list[str] = []
    species_to_remove: list[str] = []
    seen_species: set[str] = set()
    molecule_indices: set[int] = set()

    for target in targets:
        matching = _species_matching_selector(analyzer, target)
        if matching:
            matched_targets.append(target)
            for species_id in matching:
                if species_id not in seen_species:
                    seen_species.add(species_id)
                    species_to_remove.append(species_id)
                molecule_indices.update(analyzer.species_map[species_id])
        else:
            unmatched_targets.append(target)

    return DesolvationPlan(
        matched_targets=tuple(matched_targets),
        unmatched_targets=tuple(unmatched_targets),
        species_to_remove=tuple(species_to_remove),
        molecule_indices=tuple(sorted(molecule_indices)),
        available_species=tuple(analyzer.species_map.keys()),
    )


def format_unmatched_target_error(plan: DesolvationPlan) -> str:
    """Build a user-facing message for unmatched desolvation selectors."""
    unmatched = ", ".join(plan.unmatched_targets)
    available = ", ".join(plan.available_species) or "(none)"
    return (
        f"Unmatched target selector(s): {unmatched}. "
        f"Available species: {available}. "
        "Species IDs are local to the current structure and molecule "
        "traversal order, not stable cross-structure chemical IDs."
    )


class Desolvator:
    """
    A class to handle desolvation (removal of solvents) from molecular crystals.

    Explicit targets can be species IDs, solvent names, or formulas.
    Species IDs are resolved with :class:`StoichiometryAnalyzer` and are
    local to the current structure and molecule traversal order.
    """

    @staticmethod
    def remove_solvents(
        crystal: MolecularCrystal,
        targets: List[str],
        *,
        allow_unmatched: bool = False,
        plan: DesolvationPlan | None = None,
    ) -> MolecularCrystal:
        """
        Remove specified solvents from the crystal.

        Parameters
        ----------
        crystal : MolecularCrystal
            The molecular crystal to desolvate.
        targets : List[str]
            Exact species IDs (e.g., "H2O_1"), solvent names (e.g., "Water"),
            or formulas (e.g., "H2O"). A name or formula can match multiple
            species. Species IDs are local to this structure and traversal
            order; read them from the same inventory used for desolvation.
        allow_unmatched : bool, optional
            If False (default), reject the request before deletion when any
            selector matches no species. If True, ignore unmatched selectors
            and continue.
        plan : DesolvationPlan, optional
            Precomputed resolution from :func:`resolve_desolvation_targets`.

        Returns
        -------
        MolecularCrystal
            A new crystal object with specified solvents removed.

        Raises
        ------
        ValueError
            If any selector is unmatched and ``allow_unmatched`` is False,
            or if the resulting crystal would be empty after desolvation.
        """
        if plan is None:
            plan = resolve_desolvation_targets(crystal, targets)
        if plan.unmatched_targets and not allow_unmatched:
            raise ValueError(format_unmatched_target_error(plan))

        molecules_to_remove = set(plan.molecule_indices)
        remaining_molecules = [
            mol
            for idx, mol in enumerate(crystal.molecules)
            if idx not in molecules_to_remove
        ]

        if not remaining_molecules:
            raise ValueError("Resulting crystal is empty after removing specified solvents.")

        return MolecularCrystal(
            lattice=crystal.lattice,
            molecules=remaining_molecules,
            pbc=crystal.pbc,
        )


def remove_solvents(
    crystal: MolecularCrystal,
    targets: List[str],
    *,
    allow_unmatched: bool = False,
    plan: DesolvationPlan | None = None,
) -> MolecularCrystal:
    """
    Public API function to remove specified solvents from a crystal.

    Parameters
    ----------
    crystal : MolecularCrystal
        The molecular crystal to desolvate.
    targets : List[str]
        Exact species IDs (e.g., "H2O_1"), solvent names (e.g., "Water"),
        or formulas (e.g., "H2O"). A name or formula can match multiple
        species. Species IDs are local to this structure and traversal
        order.
    allow_unmatched : bool, optional
        If False (default), reject unmatched selectors before deletion.
        Pass True to keep the previous loose behavior.
    plan : DesolvationPlan, optional
        Precomputed resolution from :func:`resolve_desolvation_targets`.

    Returns
    -------
    MolecularCrystal
        A new crystal object with specified solvents removed.
    """
    return Desolvator.remove_solvents(
        crystal,
        targets,
        allow_unmatched=allow_unmatched,
        plan=plan,
    )
