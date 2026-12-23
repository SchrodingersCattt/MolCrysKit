"""
Main entry point for disorder handling pipeline.

This module orchestrates the full disorder handling workflow:
Phase 1 (Data Extraction) -> Phase 2 (Graph Building) -> Phase 3 (Structure Generation)
"""

from typing import List, Optional, Tuple, Union
from ...structures.crystal import MolecularCrystal
from .graph import DisorderGraphBuilder
from .solver import DisorderSolver
from .ice_rules import order_hydrogen_bond_networks
from ...io.cif import _pymatgen_cif_parser, scan_cif_disorder, DisorderInfo


def generate_ordered_replicas_from_disordered_sites(
    filepath: Optional[str] = None,
    generate_count: int = 1,
    method: str = "optimal",
    random_seed: Optional[int] = None,
    return_kept_indices: bool = False,
    coupled: bool = False,
    *,
    crystal: Optional[MolecularCrystal] = None,
    strict_formula: bool = False,
    independent_assemblies: bool = False,
    symmetry_audit: bool = True,
    symmetry_consistent: bool = False,
) -> Union[List[MolecularCrystal], List[Tuple[MolecularCrystal, List[int]]]]:
    """
    Process a disordered structure through the full disorder handling pipeline.

    Proton-disordered hydrogen-bond networks (ice, hydrates, hydroxyl rings:
    partially occupied H without disorder groups near both ends of O-H...O
    contacts) are ordered under the ice rules, see
    :mod:`molcrys_kit.analysis.disorder.ice_rules`.  For them ``random`` and
    ``enumerate`` return distinct orderings, ``coupled`` does not apply to the
    network, the cell dipole is unconstrained, and
    :class:`~molcrys_kit.analysis.disorder.ice_rules.IceRuleError` is raised
    when no valid ordering is found.

    The disorder metadata can come from either a CIF file (``filepath``) or
    a ``MolecularCrystal`` that already carries the necessary per-atom arrays
    (e.g. loaded from an extxyz file written by :func:`write_extxyz`).
    Exactly one of ``filepath`` and ``crystal`` must be provided.

    Parameters
    ----------
    filepath : str, optional
        Path to the CIF file.  Used when ``crystal`` is *None*.
    generate_count : int
        Number of structures to generate for 'random', and a top-N cap for
        'enumerate' when positive.
    method : str
        'optimal' for single best structure, 'random' for occupancy-weighted
        sampling, or 'enumerate' for deterministic PART/SP alternative
        enumeration.  ``optimal`` may return a packing whose space group is a
        subgroup of the parent group when exclusive components are related by
        a mirror or other parent operation; see each replica's
        ``disorder_provenance``.
    random_seed : int, optional
        Seed forwarded to 'random' mode for reproducible ensembles.
    return_kept_indices : bool, optional
        When True, return ``(crystal, kept_indices)`` tuples.
    coupled : bool, optional
        When False (default), symmetry-expanded copies of the same disorder
        assembly make independent PART/orientation decisions.  When True,
        lock those symmetry copies of one labelled assembly together (legacy
        single-domain behaviour).  Distinct assemblies, distinct ASU sites
        that only share a local group number, and components that are only
        approximate images under the parent group are not locked.
    strict_formula : bool, optional
        Require a parseable formula moiety and Z and reject all candidates
        that do not match the declared composition. Default False warns on
        mismatch and retains legacy best-effort results.
    independent_assemblies : bool, optional
        Interpret distinct assemblies with multiple explicit groups as
        independent. Enable only when the source confirms this convention;
        legacy CIFs may use assembly IDs as alternative fragment labels.
    crystal : MolecularCrystal, optional
        Pre-loaded crystal carrying disorder metadata in its per-atom arrays.
        When provided, ``filepath`` is ignored and no CIF is read from disk.
    symmetry_audit : bool, optional
        Attach a parent-symmetry audit to each replica's
        ``disorder_provenance``. Default True.
    symmetry_consistent : bool, optional
        Keep only candidates whose completed parent-symmetry audit closes.
        An unassessed cell is not kept. An empty beam reports unassessed,
        assessed-and-open, or a mixture of those two separately. Default False.

    Returns
    -------
    List[MolecularCrystal] or List[Tuple[MolecularCrystal, List[int]]]
        List of ordered molecular crystal structures, optionally paired
        with selected source atom indices.  Each crystal carries
        ``disorder_provenance`` with kept/dropped indices and, when
        ``symmetry_audit`` is True, a parent-symmetry audit.

    Raises
    ------
    ValueError
        If neither ``filepath`` nor ``crystal`` is provided, or if both
        are provided simultaneously.
    """
    if crystal is not None and filepath is not None:
        raise ValueError(
            "'filepath' and 'crystal' are mutually exclusive — "
            "provide one or the other, not both."
        )

    if crystal is not None:
        # --- in-memory path: reconstruct DisorderInfo from crystal arrays ---
        info = DisorderInfo.from_crystal(crystal)
        lattice_matrix = info.lattice_matrix
    elif filepath is not None:
        # --- CIF path (backward compatible) ---
        info = scan_cif_disorder(filepath)
        lattice_matrix = info.lattice_matrix
        if lattice_matrix is None:
            # Fallback: parse lattice via pymatgen (should not happen with
            # updated scan_cif_disorder, but keeps backward compat).
            parser = _pymatgen_cif_parser(filepath)
            structure = parser.parse_structures()[0]
            lattice_matrix = structure.lattice.matrix
    else:
        raise ValueError(
            "Either 'filepath' (CIF path) or 'crystal' (MolecularCrystal) "
            "must be provided."
        )

    # Proton-disordered hydrogen-bond networks (ice rules) have their own
    # exact solver; None means there is none and nothing below changes.
    ordered = order_hydrogen_bond_networks(
        info,
        lattice_matrix,
        num_structures=generate_count,
        method=method,
        random_seed=random_seed,
        return_kept_indices=return_kept_indices,
        coupled=coupled,
        independent_assemblies=independent_assemblies,
        strict_formula=strict_formula,
        symmetry_audit=symmetry_audit,
        symmetry_consistent=symmetry_consistent,
    )
    if ordered is not None:
        return ordered

    # Phase 2: Build exclusion graph
    builder = DisorderGraphBuilder(
        info, lattice_matrix, coupled=coupled,
        independent_assemblies=independent_assemblies,
    )
    graph = builder.build()

    # Phase 3: Generate ordered structures
    solver = DisorderSolver(info, graph, lattice_matrix, coupled=coupled)
    results = solver.solve(
        num_structures=generate_count,
        method=method,
        random_seed=random_seed,
        return_kept_indices=return_kept_indices,
        strict_formula=strict_formula,
        symmetry_audit=symmetry_audit,
        symmetry_consistent=symmetry_consistent,
    )

    return results
