"""
Desolvation (solvent removal) module for molecular crystals.

This module provides functionality for removing common solvents from molecular crystals.
Explicit targets can be species IDs, solvent names, or formulas.
"""

from typing import List
from ..structures.crystal import MolecularCrystal
from ..analysis.stoichiometry import StoichiometryAnalyzer
from ..constants.config import COMMON_SOLVENTS


class Desolvator:
    """
    A class to handle desolvation (removal of solvents) from molecular crystals.
    
    Explicit targets can be species IDs, solvent names, or formulas.
    """

    @staticmethod
    def remove_solvents(crystal: MolecularCrystal, targets: List[str]) -> MolecularCrystal:
        """
        Remove specified solvents from the crystal.

        Parameters
        ----------
        crystal : MolecularCrystal
            The molecular crystal to desolvate.
        targets : List[str]
            Exact species IDs (e.g., "H2O_1"), solvent names (e.g., "Water"),
            or formulas (e.g., "H2O"). A name or formula can match multiple species.

        Returns
        -------
        MolecularCrystal
            A new crystal object with specified solvents removed.

        Raises
        ------
        ValueError
            If the resulting crystal is empty after desolvation.
        """
        target_selectors = set()
        target_heavy_formulas = set()

        for target in targets:
            # Check if target matches a key in COMMON_SOLVENTS
            if target in COMMON_SOLVENTS:
                solvent_info = COMMON_SOLVENTS[target]
                target_selectors.add(solvent_info["formula"])
                target_heavy_formulas.add(solvent_info["heavy_formula"])
            else:
                # Match literal targets against either the species ID or formula.
                target_selectors.add(target)

        # Identify species to remove based on stoichiometry analysis
        analyzer = StoichiometryAnalyzer(crystal)
        
        # Find molecules to remove
        molecules_to_remove = set()
        
        for species_id, molecule_indices in analyzer.species_map.items():
            # Extract formula from species ID (before the underscore and number)
            formula = species_id.rsplit("_", 1)[0]
            
            # Check if this formula matches any target
            should_remove = (
                species_id in target_selectors or formula in target_selectors or
                (formula in target_heavy_formulas and 'H' not in formula)  # Heavy formula match requires no hydrogen
            )
            
            if should_remove:
                molecules_to_remove.update(molecule_indices)

        # Create a new crystal excluding the marked molecules
        remaining_molecules = [
            mol for idx, mol in enumerate(crystal.molecules) 
            if idx not in molecules_to_remove
        ]

        if not remaining_molecules:
            raise ValueError("Resulting crystal is empty after removing specified solvents.")

        # Create new crystal with remaining molecules
        new_crystal = MolecularCrystal(
            lattice=crystal.lattice,
            molecules=remaining_molecules,
            pbc=crystal.pbc
        )

        return new_crystal


def remove_solvents(crystal: MolecularCrystal, targets: List[str]) -> MolecularCrystal:
    """
    Public API function to remove specified solvents from a crystal.

    Parameters
    ----------
    crystal : MolecularCrystal
        The molecular crystal to desolvate.
    targets : List[str]
        Exact species IDs (e.g., "H2O_1"), solvent names (e.g., "Water"),
        or formulas (e.g., "H2O"). A name or formula can match multiple species.

    Returns
    -------
    MolecularCrystal
        A new crystal object with specified solvents removed.
    """
    return Desolvator.remove_solvents(crystal, targets)
