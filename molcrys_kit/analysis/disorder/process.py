"""
Main entry point for disorder handling pipeline.

This module orchestrates the full disorder handling workflow:
Phase 1 (Data Extraction) -> Phase 2 (Graph Building) -> Phase 3 (Structure Generation)
"""

import warnings
from typing import List, Optional, Tuple, Union

import networkx as nx

from ...constants.config import PARTIAL_OCCUPANCY_TOLERANCE
from ...utils._progress import monitored, progress
from ...structures.crystal import MolecularCrystal
from .graph import DisorderGraphBuilder
from .solver import DisorderSolver
from .provenance import resolve_random_seed
from .ice_rules import order_hydrogen_bond_networks
from .whole_orientations import (
    atoms_off,
    faults,
    find_places,
    whole_orientation_replicas,
)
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
    partially occupied H near both ends of O-H...O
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
        For 'random', the maximum number of distinct structures to draw (1 if
        not positive); for 'enumerate', a top-N cap when positive.  Ignored by
        'optimal'.
    method : str
        'optimal' for single best structure, 'random' for occupancy-weighted
        sampling, or 'enumerate' for deterministic PART/SP alternative
        enumeration.  Every 'random' replica is a draw, including the first:
        the ``optimal`` structure appears only if it is drawn.  The replicas of
        one call are distinct but are NOT a uniform sample of configurations,
        and fewer than ``generate_count`` are returned (with a warning) when
        no more are found.  A draw is rejected when it does not match a
        parseable declared formula, has a contact below 0.65 A or has fewer
        NH4 molecules than ``optimal``; if every candidate fails, the
        best ones are returned with a warning.  Where the file declares no
        usable formula nothing else checks composition, so verify drawn
        replicas.  ``optimal`` may return a packing whose space group is a
        subgroup of the parent group when exclusive components are related by
        a mirror or other parent operation; see each replica's
        ``disorder_provenance``.
    random_seed : int, optional
        Seed for 'random' mode; ignored otherwise.  When None, a new 32-bit
        seed is drawn from system entropy.  The seed used is recorded in each
        replica's ``disorder_provenance`` with ``replica_index``,
        ``requested_count`` and ``molcrys_kit_version``; passing it back with
        the same input, options and version returns the same list, and a
        smaller ``generate_count`` returns its first items.  A seed does not
        identify a structure across versions; ``kept_indices`` does.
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
    with monitored("Reading disorder sites"):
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

        # Named in warnings about the returned replicas.
        info.source_name = str(filepath) if filepath is not None else None

        if method == "random":
            # Resolve once so that both solver paths record the same seed.
            random_seed = resolve_random_seed(random_seed)

        # Proton-disordered hydrogen-bond networks (ice rules) have their own
        # exact solver; None means there is none and nothing below changes.
        progress("Checking proton networks")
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

        options = dict(
            num_structures=generate_count,
            method=method,
            random_seed=random_seed,
            strict_formula=strict_formula,
            symmetry_audit=symmetry_audit,
        )
        places, whole = None, ([], [])

        def try_whole(conflicts):
            progress("Arranging whole orientations")
            return whole_orientation_replicas(
                info,
                lattice_matrix,
                conflicts,
                places,
                coupled=coupled,
                independent_assemblies=independent_assemblies,
                **options,
            )

        # Orientations that need several images of a listed atom cannot be
        # expressed by the exclusion graph, so they are listed first.
        possible = method in ("optimal", "random", "enumerate") and not symmetry_consistent
        if possible:
            places = find_places(info, lattice_matrix)
            if any(place.several for place in places):
                # Where the places hold all the disorder no conflict is left.
                held = set().union(*(place.sites for place in places))
                if all(
                    i in held or (x >= 1.0 - PARTIAL_OCCUPANCY_TOLERANCE and not group)
                    for i, (x, group) in enumerate(
                        zip(info.occupancies, info.disorder_groups)
                    )
                ):
                    alone = nx.Graph()
                    alone.add_nodes_from(range(len(info.labels)))
                    whole = try_whole(alone)
        if faults(whole[0]) > 0 or atoms_off(info, whole[0]) >= 1.0:
            # Phase 2: Build exclusion graph
            progress(f"Building conflicts for {len(info.labels)} sites")
            builder = DisorderGraphBuilder(
                info, lattice_matrix, coupled=coupled,
                independent_assemblies=independent_assemblies,
            )
            graph = builder.build()
            # Phase 3: Generate ordered structures
            progress("Selecting disorder alternatives")
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                solver = DisorderSolver(info, graph, lattice_matrix, coupled=coupled)
                failure = None
                try:
                    results = solver.solve(
                        symmetry_consistent=symmetry_consistent,
                        return_kept_indices=True,
                        **options,
                    )
                except ValueError as error:
                    results, failure = [], error
            # ``coupled`` makes symmetry copies alike by definition.  One ligand
            # for another is then no reason to choose the copies apart; atoms
            # missing altogether are.
            alike = coupled and all(
                abs(len(kept) - sum(info.occupancies)) < 0.5 for _crystal, kept in results
            )
            found = faults(results, totals=not alike)
            # Orientations are built to the counts of the file.  Where completing
            # a molecule showed those to leave atoms out, they do not apply.
            if any(
                finding["cause"] == "incomplete_input"
                for crystal, _kept in results
                for finding in crystal.disorder_provenance.composition_findings
            ):
                places, whole = None, ([], [])
            if found > 0 and places and not whole[0]:
                whole = try_whole(graph)
            if (
                faults(whole[0]) >= found
                or atoms_off(info, whole[0]) > atoms_off(info, results) + 0.5
            ):
                whole = (results, said)
                if failure is not None:
                    raise failure
        results, said = whole
        for item in said:
            warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
        return results if return_kept_indices else [crystal for crystal, _ in results]
