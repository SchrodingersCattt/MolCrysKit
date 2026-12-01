"""
Desolvation (solvent removal) module for molecular crystals.

This module provides functionality for removing common solvents from molecular crystals.
Explicit targets can be species IDs, solvent names, or formulas.

Species IDs come from
:class:`~molcrys_kit.analysis.stoichiometry.StoichiometryAnalyzer` and are
local to the current structure and molecule traversal order, not stable
cross-structure chemical identifiers.
"""

from dataclasses import dataclass, field
from typing import List, Sequence

import networkx as nx

from ..structures.crystal import MolecularCrystal
from ..analysis.stoichiometry import StoichiometryAnalyzer
from ..constants.config import COMMON_SOLVENTS
from ..utils.graph import graph_invariant


@dataclass(frozen=True)
class DesolvationPlan:
    """Resolved desolvation selectors for one crystal.

    A plan is valid only for the structure and selectors it was resolved
    from. Binding keeps a content snapshot of each molecule's
    element-labeled graph, in molecule order. Validation uses the same
    two-stage check as :class:`StoichiometryAnalyzer`: the
    ``graph_invariant`` prefilter, then element-labeled VF2 isomorphism
    at each molecule index. The invariant alone is necessary but not
    sufficient and does not distinguish every same-formula isomer pair
    (for example hydrogen-complete ethanol and dimethyl ether). Local
    species-ID strings and object identity are not used. ``targets``
    stores the selectors passed to :func:`resolve_desolvation_targets`.

    ``available_species`` and ``species_to_remove`` use species IDs that are
    local to the current structure and molecule traversal order.
    """

    matched_targets: tuple[str, ...]
    unmatched_targets: tuple[str, ...]
    species_to_remove: tuple[str, ...]
    molecule_indices: tuple[int, ...]
    available_species: tuple[str, ...]
    targets: tuple[str, ...]
    structure_fingerprint: tuple[int, tuple[tuple, ...]]
    reference_graphs: tuple[nx.Graph, ...] = field(compare=False, hash=False)


def _structure_fingerprint(
    crystal: MolecularCrystal,
) -> tuple[int, tuple[tuple, ...]]:
    """Return the graph-invariant prefilter used in plan binding.

    This is ``(molecule_count, invariants_in_molecule_order)``. It is a
    necessary but not sufficient check: :class:`StoichiometryAnalyzer`
    still applies element-labeled VF2 when invariants match. Plan
    validation therefore also compares each molecule to the plan's
    reference graphs with that VF2 step.
    """
    keys = tuple(graph_invariant(molecule.graph) for molecule in crystal.molecules)
    return (len(crystal.molecules), keys)


def _reference_graphs(crystal: MolecularCrystal) -> tuple[nx.Graph, ...]:
    """Copy each molecule's element-labeled graph, in molecule order."""
    return tuple(molecule.graph.copy() for molecule in crystal.molecules)


def _element_labeled_isomorphic(graph_a: nx.Graph, graph_b: nx.Graph) -> bool:
    """Return whether two molecule graphs match by the analyzer's VF2 check."""

    def node_match(n1, n2):
        return n1["symbol"] == n2["symbol"]

    if graph_invariant(graph_a) != graph_invariant(graph_b):
        return False
    return nx.is_isomorphic(graph_a, graph_b, node_match=node_match)


def _crystal_matches_plan(plan: DesolvationPlan, crystal: MolecularCrystal) -> bool:
    """Return whether each molecule is isomorphic to the plan's graph at that index."""
    molecules = crystal.molecules
    if len(molecules) != len(plan.reference_graphs):
        return False
    if plan.structure_fingerprint != _structure_fingerprint(crystal):
        return False
    return all(
        _element_labeled_isomorphic(molecule.graph, reference)
        for molecule, reference in zip(molecules, plan.reference_graphs)
    )


def _validate_plan_for_crystal(
    plan: DesolvationPlan,
    crystal: MolecularCrystal,
    targets: Sequence[str],
) -> None:
    """Reject a plan that does not belong to this crystal and selectors."""
    if not _crystal_matches_plan(plan, crystal):
        raise ValueError(
            "DesolvationPlan does not belong to this crystal. "
            "A plan is valid only for the structure it was resolved from; "
            "re-resolve the plan against the crystal being desolvated."
        )
    provided = tuple(targets)
    if plan.targets != provided:
        raise ValueError(
            "DesolvationPlan targets do not match the provided targets. "
            f"The plan was resolved from {plan.targets!r}, "
            f"but remove_solvents received {provided!r}. "
            "A plan is valid only for the selectors it was resolved from."
        )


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

    Returns a :class:`DesolvationPlan` bound to this crystal and these
    selectors. The plan is valid only for that structure and selector
    list; it is not portable to a different crystal or to a mutated
    molecule list.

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
        targets=tuple(targets),
        structure_fingerprint=_structure_fingerprint(crystal),
        reference_graphs=_reference_graphs(crystal),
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
            The plan must have been resolved from this structure (by
            content, not object identity) and from the same ``targets``.
            A plan from a different crystal, a mutated molecule list, or
            a different selector list is rejected before any molecule is
            deleted.

        Returns
        -------
        MolecularCrystal
            A new crystal object with specified solvents removed.

        Raises
        ------
        ValueError
            If ``plan`` does not belong to this crystal or was resolved
            from different targets, if any selector is unmatched and
            ``allow_unmatched`` is False, or if the resulting crystal
            would be empty after desolvation.
        """
        if plan is None:
            plan = resolve_desolvation_targets(crystal, targets)
        else:
            _validate_plan_for_crystal(plan, crystal, targets)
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
        The plan is valid only for the structure and selectors it was
        resolved from. A mismatched crystal or target list is rejected
        before deletion.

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
