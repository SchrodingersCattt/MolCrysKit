"""
Structure Generation for Disorder Handling.

This module implements the DisorderSolver that collapses the exclusion graph
into valid, ordered MolecularCrystal objects by solving the Maximum Independent Set problem.
"""

import logging
import heapq
import math
import warnings
import numpy as np
import networkx as nx
import random as _random_module
import re
from collections import Counter
from dataclasses import replace
from functools import cached_property
from itertools import combinations, product
from types import SimpleNamespace
from typing import List, Optional, Tuple

try:
    from ase import Atoms
except ImportError:  # phone / minimal install
    from ...compat.atoms import Atoms

from ...structures.crystal import MolecularCrystal
from .info import DisorderInfo
from .diagnostics import (
    ReplicaCompositionWarning,
    ReplicaGeometryWarning,
    ReplicaInputWarning,
    UnresolvedDisorderWarning,
)
from .provenance import DisorderProvenance, _package_version, resolve_random_seed
from .symmetry_audit import audit_parent_symmetry
from .split_centres import split_centres, split_faults
from .balance import (
    SiteContacts,
    complete_hydrogens,
    complete_ligands,
    conserve_elements,
    count_targets,
    fill_shared_positions,
    holds_counts,
    surplus_hydrogens,
    thin_vacancies,
)
from .composition_check import (
    DISAGREEMENT,
    INCOMPLETE,
    RESOLVER,
    CompositionCheck,
    finding_size,
    summarise,
)
from .orientations import geometry_findings, listed_geometry
from .replica_checks import connectivity_findings, final_contacts
from .units import mixed_places
from . import substitution
from . import whole_cell
from ...io.cif import identify_molecules
from ...constants import get_atomic_radius, has_atomic_radius, is_metal_element
from ...utils.lattice_mic import fractional_minimum_image
from ...constants.config import (
    DISORDER_CONFIG,
    DISORDER_GROUPING_CONFIG,
    KEY_ASSEMBLY,
    KEY_ASYM_ID,
    KEY_ATOM_ID,
    KEY_DISORDER_GROUP,
    KEY_FORMAL_CHARGE,
    KEY_FORMAL_CHARGE_KNOWN,
    KEY_FRAC_X,
    KEY_FRAC_Y,
    KEY_FRAC_Z,
    KEY_ISOTOPE,
    KEY_LABEL,
    KEY_OCCUPANCY,
    KEY_SITE_SYMMETRY_ORDER,
    KEY_SOURCE_ASU_FRAC,
    KEY_SOURCE_ASU_INDEX,
    KEY_SYM_OP_INDEX,
    KEY_U_CART,
    KEY_UISO,
)
from ...analysis.interactions.bonding import get_bonding_threshold
from ...analysis.formula_moiety import parse_moiety_string


logger = logging.getLogger(__name__)


def _symmetry_consistent_failure(statuses: list[bool | None], notes: list[str]) -> str:
    """Explain an empty symmetry_consistent beam without collapsing tri-state."""
    n_closed = sum(status is True for status in statuses)
    n_open = sum(status is False for status in statuses)
    n_unknown = sum(status is None for status in statuses)
    if n_closed:
        raise RuntimeError("closed candidates cannot produce an empty-beam error")
    beam = (
        "symmetry_consistent filters the candidates this call already produced; "
        "a positive enumerate count is a top-N beam, and an exhaustive enumerate "
        "uses count 0."
    )
    if n_unknown and not n_open:
        reason = notes[0] if notes else "parent-symmetry distances were not assessed"
        reason = reason.rstrip(".")
        return (
            "No generated candidate could be assessed for parent symmetry. "
            f"{reason}. An unassessed cell is not a proved failure to close. "
            f"{beam} Disable symmetry_consistent and read the audit notes."
        )
    if n_open and not n_unknown:
        return (
            "No generated candidate closes under every parent symmetry "
            f"operation. All {n_open} candidate(s) were assessed and do not "
            f"close. {beam} Disable symmetry_consistent to inspect that beam."
        )
    return (
        "No generated candidate has a completed parent-symmetry audit that "
        f"closes. {n_open} candidate(s) were assessed and do not close; "
        f"{n_unknown} candidate(s) were not assessed. An unassessed metric "
        f"is not a proved failure. {beam}"
    )


def _is_integral_count(value: float, *, tolerance: float = 1e-9) -> bool:
    """Return whether a parsed formula count is effectively an integer."""
    value = float(value)
    return np.isfinite(value) and abs(value - round(value)) <= tolerance


# Above this many combinations of places a component keeps its own list.
_MAX_PLACE_CHOICES = 4096


def _independent_sets(component):
    """Iterative Bron–Kerbosch on the implicit compatibility graph.

    Match NetworkX find_cliques pivot ties, set operations and branch order:
    a capped scan depends on that prefix. Count pivot non-neighbours with
    bit masks and build compatibility sets only for visited groups. This
    avoids creating a second, often nearly complete NetworkX graph.
    """
    nodes = list(component)
    if not nodes:
        return
    bits = {u: 1 << i for i, u in enumerate(nodes)}
    blocked = {
        u: bits[u] | sum(bits[v] for v in component[u])
        for u in nodes
    }
    compatible = {}

    def neighbours(u):
        if u not in compatible:
            row = component[u]
            compatible[u] = {v for v in nodes if v != u and v not in row}
        return compatible[u]

    def branches(active, candidates):
        mask = sum(map(bits.__getitem__, candidates))
        pivot = min(active, key=lambda u: (mask & blocked[u]).bit_count())
        return candidates - neighbours(pivot)

    candidates = set(iter(nodes))
    active = candidates.copy()
    remaining = branches(active, candidates)
    stack = []
    chosen = []
    while True:
        if not remaining:
            if not stack:
                return
            active, candidates, remaining = stack.pop()
            chosen.pop()
            continue
        u = remaining.pop()
        candidates.remove(u)
        row = neighbours(u)
        child = active & row
        if not child:
            yield [*chosen, u]
        else:
            pending = candidates & row
            if pending:
                stack.append((active, candidates, remaining))
                chosen.append(u)
                active, candidates = child, pending
                remaining = branches(active, candidates)


class DisorderSolver:
    """
    Solves the disorder problem by finding independent sets in the exclusion graph.
    """

    def __init__(
        self,
        info: DisorderInfo,
        graph: nx.Graph,
        lattice: np.ndarray,
        coupled: bool = False,
    ):
        """
        Initialize the solver.

        Parameters:
        -----------
        info : DisorderInfo
            Raw disorder data from Phase 1
        graph : networkx.Graph
            Exclusion graph from Phase 2
        lattice : np.ndarray
            3x3 matrix representing the lattice vectors
        """
        self.info = info
        self.graph = graph
        self.lattice = lattice
        self._input_frac = None  # set before the first site is moved
        self._coupled = coupled
        self.atom_groups = []  # Will store groups of atoms by (disorder_group, assembly)
        self._element_thresholds: dict[tuple[str, str], float] = {}
        self._element_reach: dict[str, float] = {}
        # Sites whose choice was made outside the graph (ice-rule ordering);
        # they are written with occupancy 1.
        self._resolved_to_one: frozenset[int] = frozenset()
        # Selection -> H chosen on a carrier that lists more of them than it
        # holds; kept per selection, so that one draw does not affect another.
        self._sharing_h: dict[frozenset[int], frozenset[int]] = {}

    def _periodic_axes(self) -> np.ndarray:
        raw = getattr(self.info, "pbc", None)
        if raw is None:
            return np.ones(3, dtype=bool)
        values = np.asarray(raw, dtype=bool).reshape(-1)
        if values.size != 3:
            return np.ones(3, dtype=bool)
        return values

    def _mic_fractional(self, delta: np.ndarray) -> np.ndarray:
        """Shortest fractional image on the solver lattice."""
        return fractional_minimum_image(delta, self.lattice, self._periodic_axes())

    def _wrap_periodic(self, fractional: np.ndarray) -> np.ndarray:
        """Fold periodic axes into ``[0, 1)``. Open axes stay unchanged."""
        wrapped = np.array(fractional, dtype=float, copy=True)
        periodic = self._periodic_axes()
        wrapped[periodic] %= 1.0
        return wrapped

    def _identify_atom_groups(self):
        """
        Group atoms by key:
        - For PART >= 0: (disorder_group, assembly)
        - For PART < 0:  (disorder_group, assembly, sym_op_index)

        This separation ensures that symmetry-generated copies (which share the same PART ID
        but have different symmetry origins) are treated as separate Rigid Bodies.
        """
        # Dictionary to map group key to list of atom indices
        groups_map = {}

        # Check availability of symmetry info
        has_sym_info = hasattr(self.info, "sym_op_indices") and self.info.sym_op_indices

        # Images in a solid solution differ from each other however the
        # caller couples orientations.
        solid = {
            i
            for entity in self._entities
            if entity.level == "solid_solution"
            for i in entity.sites
        }
        for i in range(len(self.info.labels)):
            # Get disorder group and assembly for this atom
            disorder_group = self.info.disorder_groups[i]
            assembly = self.info.assemblies[i] if i < len(self.info.assemblies) else ""

            # Symmetry copies of explicit disorder should be independent in
            # decoupled mode.  Negative PARTs are always separated because
            # SHELX uses them for special-position fragments whose symmetry
            # provenance must not be merged into one rigid body.
            if (
                has_sym_info
                and disorder_group != 0
                and (disorder_group < 0 or not self._coupled or i in solid)
            ):
                sym_op = (
                    self.info.sym_op_indices[i]
                    if i < len(self.info.sym_op_indices)
                    else 0
                )
                group_key = (disorder_group, assembly, sym_op)
            else:
                # Legacy coupled behaviour for positive PARTs, and fallback
                # for hand-built DisorderInfo without symmetry provenance.
                group_key = (disorder_group, assembly)

            if group_key not in groups_map:
                groups_map[group_key] = []

            groups_map[group_key].append(i)

        # Process each initial group with spatial clustering
        for group_atoms in groups_map.values():
            if len(group_atoms) == 1:
                # Single atom group - add directly
                self.atom_groups.append(group_atoms)
            else:
                # First check: does the ENTIRE group have any internal conflicts?
                # If not, keep it as one rigid body without spatial clustering.
                # This handles cases like NH4+ where 4 H atoms belong to the same
                # disorder alternative but are not bonded to each other (H-H distance
                # exceeds bonding threshold), so spatial clustering would incorrectly
                # split them into singletons.
                group_set = set(group_atoms)
                whole_group_has_conflict = False
                for idx1 in group_atoms:
                    shared = self.graph.adj[idx1].keys() & group_set
                    if shared - {idx1}:
                        whole_group_has_conflict = True
                        break

                if not whole_group_has_conflict:
                    # No internal conflicts at all — but check if the group
                    # spans multiple crystallographically independent sites
                    # (different asym_id).  If so, split by bond connectivity
                    # so each site becomes an independent decision.
                    # Only applies to explicitly disordered atoms (group!=0);
                    # group=0 atoms are handled by geometric/SP conflict logic.
                    disorder_group = self.info.disorder_groups[group_atoms[0]]
                    has_asym = hasattr(self.info, "asym_id") and self.info.asym_id
                    if has_asym and disorder_group != 0:
                        asym_ids_in_group = set(
                            self.info.asym_id[a]
                            for a in group_atoms
                            if a < len(self.info.asym_id)
                        )
                    else:
                        asym_ids_in_group = set()

                    if len(asym_ids_in_group) <= 1:
                        # All same site — keep as one rigid body
                        self.atom_groups.append(group_atoms)
                        continue
                    # Multiple independent sites with no conflicts: use
                    # asym_id-aware clustering to split by site while keeping
                    # symop copies together.
                    temp_graph = nx.Graph()
                    temp_graph.add_nodes_from(range(len(group_atoms)))
                    # Connect same-asym_id atoms (symop copies of same site)
                    from collections import defaultdict

                    asym_buckets: dict = defaultdict(list)
                    for local_i, atom_idx in enumerate(group_atoms):
                        if atom_idx < len(self.info.asym_id):
                            asym_buckets[self.info.asym_id[atom_idx]].append(local_i)
                    for bucket in asym_buckets.values():
                        for k in range(len(bucket) - 1):
                            temp_graph.add_edge(bucket[k], bucket[k + 1])
                    # Connect bonded atoms
                    temp_graph.add_edges_from(
                        self._bonded_pairs(group_atoms)
                    )
                    # Each connected component becomes a rigid body
                    for comp in nx.connected_components(temp_graph):
                        self.atom_groups.append([group_atoms[i] for i in sorted(comp)])
                    continue

                # There are internal conflicts: use spatial clustering to split into
                # sub-groups (connected components), then check each sub-group.
                # Build a temporary distance graph
                temp_graph = nx.Graph()
                temp_graph.add_nodes_from(range(len(group_atoms)))

                # Connect atoms based on bonding thresholds calculated from atomic radii
                # This keeps molecules (like ClO4 or Methylammonium) together as rigid bodies
                temp_graph.add_edges_from(self._bonded_pairs(group_atoms))

                # Find connected components (potential "Rigid Bodies")
                components = list(nx.connected_components(temp_graph))

                # For each component, check if it contains internal conflicts.
                # When a component has an internal conflict, only the atoms
                # actually participating in that conflict are exploded into
                # singletons.  The remaining "stable" atoms are still bonded
                # to one another (no internal exclusion edge), so they keep
                # their rigid body — possibly split into sub-bodies if the
                # bond subgraph is disconnected after removing the conflict
                # atoms.  This is the case e.g. for DAP-7 hydrazinium where
                # only the H1C protons compete (occ=0.5 within one cation),
                # while N1 + H1D + H1E (full occupancy) should always coexist.
                for comp in components:
                    comp_list = list(comp)
                    comp_atoms = [group_atoms[i] for i in comp_list]

                    conflict_atoms: set = set()
                    if len(comp_atoms) > 1:
                        for ii, idx1 in enumerate(comp_atoms):
                            for idx2 in comp_atoms[ii + 1 :]:
                                if self.graph.has_edge(idx1, idx2):
                                    conflict_atoms.add(idx1)
                                    conflict_atoms.add(idx2)

                    if not conflict_atoms:
                        self._add_body(comp_atoms)
                        continue

                    stable_local = [
                        k for k in comp_list if group_atoms[k] not in conflict_atoms
                    ]
                    if stable_local:
                        stable_subgraph = temp_graph.subgraph(stable_local)
                        for sub_comp in nx.connected_components(stable_subgraph):
                            sub_atoms = [group_atoms[k] for k in sub_comp]
                            self._add_body(sub_atoms)

                    for atom_idx in conflict_atoms:
                        self.atom_groups.append([atom_idx])

        # Step 2: Merge cross-asym-id chemical motifs (e.g., water O+H)
        self._merge_chemical_motifs()

        # Step 3: the alternatives of the site grouping are chosen whole.
        self._keep_units_whole()

    def _bonded_pairs(self, atoms: list):
        """Local indices within bonding distance, using screened exact images."""
        members = np.asarray(atoms, dtype=int)
        for i, atom in enumerate(atoms[:-1]):
            tail = members[i + 1 :]
            coords = self.info.frac_coords
            distances = self._distances_within(
                coords[atom] - coords[tail], self._contact_reach(atom)
            )
            for j in np.flatnonzero(distances < self._bond_limits(atom)[tail]).tolist():
                yield i, i + 1 + j

    def _add_body(self, atoms: list) -> None:
        """Add bonded atoms as one rigid body.

        A partial site that competes with another one must not take ordered
        atoms with it when it is not chosen, so it is a body of its own.
        """
        competing = [
            a
            for a in atoms
            if self.info.symbols[a] not in ("H", "D")
            and self.info.occupancies[a] < 1.0
            and self.graph.degree(a)
        ]
        if competing and any(self.info.occupancies[a] >= 1.0 for a in atoms):
            self.atom_groups.extend([a] for a in competing)
            atoms = [a for a in atoms if a not in competing]
        self.atom_groups.append(atoms)

    def _keep_units_whole(self) -> None:
        units = self.graph.graph.get("rigid_units", [])
        if not units:
            return
        # A unit takes the place of the first group that held one of its atoms,
        # so the order of the other decisions does not change.
        unit_of = {atom: n for n, unit in enumerate(units) for atom in unit}
        groups, placed = [], set()
        for group in self.atom_groups:
            for n in sorted({unit_of[a] for a in group if a in unit_of} - placed):
                groups.append(list(units[n]))
                placed.add(n)
            rest = [a for a in group if a not in unit_of]
            if rest:
                groups.append(rest)
        groups.extend(list(unit) for n, unit in enumerate(units) if n not in placed)
        self.atom_groups = groups

    # Per-element settings for chemical-motif reconstruction
    # (water O + 2 H; ammonium N + 4 H).  Subclasses can extend.
    _MOTIF_BOND_CUTOFF = {"O": 1.4, "N": 1.5}  # Å, X-H upper bound
    _MOTIF_BOND_MIN = {"O": 0.6, "N": 0.7}  # Å, X-H lower bound
    _MOTIF_MAX_H = {"O": 2, "N": 4}  # H atoms per X
    _MOTIF_ANGLE_RANGE = {
        "O": (90.0, 120.0),  # H-X-H bounds
        "N": (95.0, 125.0),
    }
    _MOTIF_HEAVY_CUTOFF = 1.8  # Å, isolation check
    _MOTIF_HARD_CONFLICTS = frozenset(
        {
            "logical_alternative",
            "symmetry_clash",
            "alternative",
            "explicit",
            "valence",
        }
    )
    # Conflict labels that justify promoting a kept site to occupancy 1.0
    # after a dropped neighbour.  Geometric/valence clashes remove illegal
    # overlaps but do not declare a crystallographic occupancy sum.
    _OCCUPANCY_RESOLUTION_CONFLICTS = frozenset(
        {"alternative", "explicit", "implicit_sp"}
    )
    # Soft-conflict types and per-element rejection policy.  Water (O)
    # re-uses the historic pre-fix behaviour of rejecting the whole motif
    # if any pair of picked atoms has a soft conflict edge — this filters
    # out chemically-questionable waters whose H atoms only fall inside
    # the bond cutoff because of overlapping split positions.  Ammonium
    # (N) keeps the permissive policy because its 24-orientation SP
    # disorder produces soft conflict edges between every H pair, so any
    # rejection there drops the whole NH4+ motif (the original PAP-4 bug).
    _MOTIF_SOFT_CONFLICTS = frozenset(
        {
            "geometric",
            "valence_geometry",
            "implicit_sp",
        }
    )
    _MOTIF_REJECT_SOFT = {"O": True, "N": False}
    _MAX_MOTIF_ORIENTATIONS_PER_CENTER = 16
    _MAX_ALTERNATIVES_PER_COMPONENT = 32
    _MAX_ENUMERATED_STRUCTURES = 4096

    def _merge_chemical_motifs(self):
        if self._coupled:
            return self._merge_chemical_motifs_coupled()
        return self._merge_chemical_motifs_decoupled()

    def _merge_chemical_motifs_coupled(self):
        """
        Merge cross-asym-id chemical motifs (water, ammonium) into composite
        atom groups.

        After Step 1 explodes self-conflicting spatial clusters into
        singletons, isolated centers (water O, ammonium N) and their
        partial-occ H atoms end up as independent singleton groups.  This
        pass reconstructs each X(H)_n motif by:

        1. Identifying isolated centers — atoms of supported elements (O, N)
           in singleton groups with no heavy non-H neighbor within
           ``_MOTIF_HEAVY_CUTOFF``.  Framework O and ligand N fail this
           check and are not considered.

        2. Greedily selecting up to ``_MOTIF_MAX_H[element]`` H atoms within
           the X-H bond cutoff, sorted by distance.  An H is accepted iff:
             * it has no *hard* conflict (logical_alternative, symmetry_clash,
               explicit, valence) with an already-picked H, AND
             * the H-X-H angle to every already-picked H lies inside
               ``_MOTIF_ANGLE_RANGE[element]``.

           Soft conflicts (valence_geometry, geometric, implicit_sp) are
           ignored *within* the motif.  Those passes mark every H that
           looks geometrically suspect as exclusive of its neighbours,
           which is over-cautious for highly-disordered SP centres
           (e.g. PAP-4's NH4+ at a 24-orientation special position) where
           any chemically valid tetrahedron of H atoms necessarily uses
           split positions that the SP pass treats as exclusive.

        3. Merging the selected ``{X, H, ...}`` into a single rigid-body
           group, replacing the per-atom singletons.

        Typical cases:
          * MAF-4 / ZIF-8 water — O + 2 H from different asym_ids.
          * PAP-4 NH4+ — N + 4 H from one tetrahedral orientation, picked
            out of ~30 split positions.
        """
        n_atoms = len(self.info.labels)

        atom_to_group = {}
        for gi, group in enumerate(self.atom_groups):
            for a in group:
                atom_to_group[a] = gi

        centers = self._find_motif_centers(atom_to_group)
        if not centers:
            return

        h_singletons = [
            i
            for i in range(n_atoms)
            if self.info.symbols[i] in ("H", "D")
            and 0 < self.info.occupancies[i] < 1.0
            and atom_to_group.get(i) is not None
            and len(self.atom_groups[atom_to_group[i]]) == 1
        ]
        if not h_singletons:
            return

        c_frac = self.info.frac_coords[centers]
        h_frac = self.info.frac_coords[h_singletons]
        diff = c_frac[:, None, :] - h_frac[None, :, :]
        diff = self._mic_fractional(diff)
        cart_vecs = np.einsum("nij,jk->nik", diff, self.lattice)  # (n_c, n_h, 3)
        dists_c_h = np.linalg.norm(cart_vecs, axis=2)  # (n_c, n_h)

        # Each H atom can only be a real X-H bond for at most one center.
        # Pre-assign every H to the *closest* center within that center's
        # chemical bond range so a stretched O-H (e.g. 1.1 Å) on an
        # early-iterated center can't steal an H that has a stronger 0.86 Å
        # bond to a later-iterated center.  The lower bound rejects ghost
        # positions: split-occupancy refinements often place O and H within
        # ~0.4 Å of each other, which would otherwise win the closest-center
        # contest despite being below any chemically valid X-H bond length.
        cutoffs_max = np.array(
            [
                self._MOTIF_BOND_CUTOFF[self.info.symbols[centers[ci]]]
                for ci in range(len(centers))
            ]
        )
        cutoffs_min = np.array(
            [
                self._MOTIF_BOND_MIN[self.info.symbols[centers[ci]]]
                for ci in range(len(centers))
            ]
        )
        within = (dists_c_h < cutoffs_max[:, None]) & (
            dists_c_h >= cutoffs_min[:, None]
        )
        masked = np.where(within, dists_c_h, np.inf)
        best_ci_per_h = np.argmin(masked, axis=0) if len(centers) else np.array([], int)
        any_within = np.any(within, axis=0)

        new_groups = []
        merged_group_indices = set()

        for ci, c_idx in enumerate(centers):
            allowed_h_mask = any_within & (best_ci_per_h == ci)
            picked_atoms = self._select_motif_hydrogens(
                c_idx,
                ci,
                dists_c_h,
                cart_vecs,
                h_singletons,
                allowed_h_mask=allowed_h_mask,
            )
            if not picked_atoms:
                continue

            motif_atoms = [c_idx] + picked_atoms
            motif_group_indices = {atom_to_group[a] for a in motif_atoms}

            if len(motif_group_indices) < 2:
                continue
            if motif_group_indices & merged_group_indices:
                continue

            new_groups.append(motif_atoms)
            merged_group_indices.update(motif_group_indices)

        if not merged_group_indices:
            return

        rebuilt = [
            g for gi, g in enumerate(self.atom_groups) if gi not in merged_group_indices
        ]
        rebuilt.extend(new_groups)
        self.atom_groups = rebuilt

    def _merge_chemical_motifs_decoupled(self):
        """
        Reconstruct isolated X(H)n motifs while preserving alternative
        orientations as competing rigid groups.

        The coupled legacy path keeps only the greedy best orientation for a
        special-position motif.  Decoupled enumeration needs all locally valid
        orientations, so each candidate motif becomes one atom group.  The
        group-level conflict graph later marks groups that share atoms as
        mutually exclusive.
        """
        n_atoms = len(self.info.labels)

        atom_to_group = {}
        for gi, group in enumerate(self.atom_groups):
            for a in group:
                atom_to_group[a] = gi

        centers = self._find_motif_centers(atom_to_group)
        if not centers:
            return

        h_singletons = [
            i
            for i in range(n_atoms)
            if self.info.symbols[i] in ("H", "D")
            and 0 < self.info.occupancies[i] < 1.0
            and atom_to_group.get(i) is not None
            and len(self.atom_groups[atom_to_group[i]]) == 1
        ]
        if not h_singletons:
            return

        c_frac = self.info.frac_coords[centers]
        h_frac = self.info.frac_coords[h_singletons]
        diff = c_frac[:, None, :] - h_frac[None, :, :]
        diff = self._mic_fractional(diff)
        cart_vecs = np.einsum("nij,jk->nik", diff, self.lattice)
        dists_c_h = np.linalg.norm(cart_vecs, axis=2)

        cutoffs_max = np.array(
            [
                self._MOTIF_BOND_CUTOFF[self.info.symbols[centers[ci]]]
                for ci in range(len(centers))
            ]
        )
        cutoffs_min = np.array(
            [
                self._MOTIF_BOND_MIN[self.info.symbols[centers[ci]]]
                for ci in range(len(centers))
            ]
        )
        within = (dists_c_h < cutoffs_max[:, None]) & (
            dists_c_h >= cutoffs_min[:, None]
        )
        masked = np.where(within, dists_c_h, np.inf)
        best_ci_per_h = np.argmin(masked, axis=0) if len(centers) else np.array([], int)
        any_within = np.any(within, axis=0)

        new_groups = []
        merged_group_indices = set()

        for ci, c_idx in enumerate(centers):
            allowed_h_mask = any_within & (best_ci_per_h == ci)
            candidate_h_sets = self._enumerate_motif_candidates(
                c_idx,
                ci,
                dists_c_h,
                cart_vecs,
                h_singletons,
                allowed_h_mask=allowed_h_mask,
            )
            if not candidate_h_sets:
                continue

            center_groups = []
            center_group_indices = set()
            for picked_atoms in candidate_h_sets:
                motif_atoms = [c_idx] + picked_atoms
                motif_group_indices = {atom_to_group[a] for a in motif_atoms}
                if len(motif_group_indices) < 2:
                    continue
                center_groups.append(motif_atoms)
                center_group_indices.update(motif_group_indices)

            if not center_groups or center_group_indices & merged_group_indices:
                continue

            new_groups.extend(center_groups)
            merged_group_indices.update(center_group_indices)

        if not merged_group_indices:
            return

        rebuilt = [
            g for gi, g in enumerate(self.atom_groups) if gi not in merged_group_indices
        ]
        rebuilt.extend(new_groups)
        self.atom_groups = rebuilt

    def _find_motif_centers(self, atom_to_group):
        """Return atom indices of isolated motif centers (water O, ammonium N).

        A center qualifies iff it (1) is in a singleton group from Step 1 and
        (2) has no heavy non-H neighbour of a different element within
        ``_MOTIF_HEAVY_CUTOFF``.  The same-element exclusion lets alternative
        positions of the same chemical site (e.g. two split positions of a
        single water O) coexist without disqualifying each other.
        """
        n_atoms = len(self.info.labels)
        centers = []

        for sym in self._MOTIF_BOND_CUTOFF.keys():
            cands = [
                i
                for i in range(n_atoms)
                if self.info.symbols[i] == sym
                and 0 < self.info.occupancies[i] <= 1.0
                and atom_to_group.get(i) is not None
                and len(self.atom_groups[atom_to_group[i]]) == 1
            ]
            if not cands:
                continue

            disq_mask = np.array([s not in ("H", "D", sym) for s in self.info.symbols])
            disq_indices = np.where(disq_mask)[0]
            if len(disq_indices) == 0:
                centers.extend(cands)
                continue

            c_frac = self.info.frac_coords[cands]
            d_frac = self.info.frac_coords[disq_indices]
            diff = c_frac[:, None, :] - d_frac[None, :, :]
            diff = self._mic_fractional(diff)
            cart = np.einsum("nij,jk->nik", diff, self.lattice)
            dists = np.linalg.norm(cart, axis=2)
            is_isolated = ~np.any(dists < self._MOTIF_HEAVY_CUTOFF, axis=1)
            centers.extend(cands[i] for i in range(len(cands)) if is_isolated[i])

        return centers

    def _select_motif_hydrogens(
        self, c_idx, ci, dists_c_h, cart_vecs, h_singletons, allowed_h_mask=None
    ):
        """Greedy distance-sorted selection of H atoms around one motif center.

        Returns the picked H indices (subset of ``h_singletons``).  Empty
        list means no acceptable H was found.

        ``allowed_h_mask``, when given, restricts the candidate pool to the
        H atoms whose closest motif center is this one.  This prevents a
        center with a stretched X-H distance from claiming an H that has a
        shorter bond to a different center.

        For elements where ``_MOTIF_REJECT_SOFT[element]`` is True, a final
        check rejects the whole motif if any picked-pair has a soft
        conflict edge in the disorder graph.  This keeps water (O) close
        to the historic pre-fix behaviour of "any internal conflict drops
        the merge".
        """
        c_sym = self.info.symbols[c_idx]
        cutoff = self._MOTIF_BOND_CUTOFF[c_sym]
        cutoff_min = self._MOTIF_BOND_MIN[c_sym]
        max_h = self._MOTIF_MAX_H[c_sym]
        ang_min, ang_max = self._MOTIF_ANGLE_RANGE[c_sym]
        reject_soft = self._MOTIF_REJECT_SOFT.get(c_sym, False)

        in_range = (dists_c_h[ci] < cutoff) & (dists_c_h[ci] >= cutoff_min)
        if allowed_h_mask is None:
            near_local = np.where(in_range)[0]
        else:
            near_local = np.where(in_range & allowed_h_mask)[0]
        if len(near_local) == 0:
            return []

        sorted_local = sorted(near_local, key=lambda j: dists_c_h[ci, j])

        picked_atoms = []
        picked_unit = []

        # Guard: when there are at least `max_h` distinct crystallographic H
        # sites around this centre (distinct asym_ids), each valid orientation
        # of the XHn motif uses exactly one H per site.  Enforce "one pick per
        # asym_id" so that the greedy never selects two copies of the same
        # disorder position (e.g. two H1D atoms pointing in slightly different
        # but near-parallel directions) before exhausting the other sites.
        #
        # When fewer distinct asym_ids are present (e.g. DAP-4 NH4+ where only
        # H3A and H3B label two sites but a valid tetrahedron uses 3×H3A +
        # 1×H3B), enforcing the guard would incorrectly cap the count at 2.
        # In that case we fall back to the original angle-only heuristic.
        has_asym = bool(self.info.asym_id)
        if has_asym:
            candidate_asym_ids = {
                self.info.asym_id[h_singletons[j]]
                for j in near_local
                if h_singletons[j] < len(self.info.asym_id)
            }
            enforce_one_per_asym = len(candidate_asym_ids) >= max_h
        else:
            enforce_one_per_asym = False
        picked_asym_ids: set = set()

        for j in sorted_local:
            if len(picked_atoms) >= max_h:
                break
            h = h_singletons[j]

            # One H per crystallographic site (when enough distinct sites exist).
            if enforce_one_per_asym and h < len(self.info.asym_id):
                h_asym = self.info.asym_id[h]
                if h_asym in picked_asym_ids:
                    continue

            has_hard = False
            for p in picked_atoms:
                if self.graph.has_edge(h, p):
                    ct = self.graph[h][p].get("conflict_type", "")
                    if ct in self._MOTIF_HARD_CONFLICTS:
                        has_hard = True
                        break
            if has_hard:
                continue

            uv = -cart_vecs[ci, j] / dists_c_h[ci, j]
            angle_ok = True
            for puv in picked_unit:
                cos_a = float(np.clip(np.dot(uv, puv), -1.0, 1.0))
                ang = np.degrees(np.arccos(cos_a))
                if not (ang_min <= ang <= ang_max):
                    angle_ok = False
                    break
            if not angle_ok:
                continue

            picked_atoms.append(h)
            picked_unit.append(uv)
            if enforce_one_per_asym and h < len(self.info.asym_id):
                picked_asym_ids.add(self.info.asym_id[h])

        if reject_soft and picked_atoms:
            motif_atoms = [c_idx] + picked_atoms
            for i, a in enumerate(motif_atoms):
                for b in motif_atoms[i + 1 :]:
                    if self.graph.has_edge(a, b):
                        ct = self.graph[a][b].get("conflict_type", "")
                        if ct in self._MOTIF_SOFT_CONFLICTS:
                            return []

        return picked_atoms

    def _enumerate_motif_candidates(
        self, c_idx, ci, dists_c_h, cart_vecs, h_singletons, allowed_h_mask=None
    ):
        """Enumerate valid H choices around one isolated motif center.

        Candidates are capped and ranked by local X-H distance so implicit-SP
        sites expose several orientations without letting combinatorics run
        away on highly disordered ammonium centres.
        """
        c_sym = self.info.symbols[c_idx]
        cutoff = self._MOTIF_BOND_CUTOFF[c_sym]
        cutoff_min = self._MOTIF_BOND_MIN[c_sym]
        max_h = self._MOTIF_MAX_H[c_sym]
        ang_min, ang_max = self._MOTIF_ANGLE_RANGE[c_sym]
        reject_soft = self._MOTIF_REJECT_SOFT.get(c_sym, False)

        in_range = (dists_c_h[ci] < cutoff) & (dists_c_h[ci] >= cutoff_min)
        if allowed_h_mask is not None:
            in_range = in_range & allowed_h_mask
        near_local = np.where(in_range)[0]
        if len(near_local) == 0:
            return []

        sorted_local = sorted(near_local, key=lambda j: dists_c_h[ci, j])

        has_asym = bool(self.info.asym_id)
        if has_asym:
            candidate_asym_ids = {
                self.info.asym_id[h_singletons[j]]
                for j in near_local
                if h_singletons[j] < len(self.info.asym_id)
            }
            enforce_one_per_asym = len(candidate_asym_ids) >= max_h
        else:
            enforce_one_per_asym = False

        unit_vectors = {}
        for j in sorted_local:
            dist = dists_c_h[ci, j]
            if dist > 0:
                unit_vectors[j] = -cart_vecs[ci, j] / dist

        candidates: list[tuple[list[int], float]] = []
        seen: set[tuple[int, ...]] = set()

        def _has_hard_conflict(h_atom, picked_atoms):
            for p in picked_atoms:
                if not self.graph.has_edge(h_atom, p):
                    continue
                ct = self.graph[h_atom][p].get("conflict_type", "")
                if ct in self._MOTIF_HARD_CONFLICTS:
                    return True
            return False

        def _angle_ok(uv, picked_unit):
            for puv in picked_unit:
                cos_a = float(np.clip(np.dot(uv, puv), -1.0, 1.0))
                ang = np.degrees(np.arccos(cos_a))
                if not (ang_min <= ang <= ang_max):
                    return False
            return True

        def _rejects_soft(picked_atoms):
            if not reject_soft:
                return False
            motif_atoms = [c_idx] + picked_atoms
            for i, a in enumerate(motif_atoms):
                for b in motif_atoms[i + 1 :]:
                    if not self.graph.has_edge(a, b):
                        continue
                    ct = self.graph[a][b].get("conflict_type", "")
                    if ct in self._MOTIF_SOFT_CONFLICTS:
                        return True
            return False

        def _record(picked_atoms):
            if _rejects_soft(picked_atoms):
                return
            key = tuple(sorted(picked_atoms))
            if key in seen:
                return
            seen.add(key)
            score = sum(
                dists_c_h[ci, sorted_local_idx]
                for sorted_local_idx in sorted_local
                if h_singletons[sorted_local_idx] in key
            )
            candidates.append((list(picked_atoms), score))

        def _search(start, picked_atoms, picked_unit, picked_asym_ids):
            if len(candidates) >= self._MAX_MOTIF_ORIENTATIONS_PER_CENTER:
                return
            if len(picked_atoms) == max_h:
                _record(picked_atoms)
                return
            remaining_slots = max_h - len(picked_atoms)
            if len(sorted_local) - start < remaining_slots:
                return

            for pos in range(start, len(sorted_local)):
                if len(candidates) >= self._MAX_MOTIF_ORIENTATIONS_PER_CENTER:
                    return
                if len(sorted_local) - pos < remaining_slots:
                    return

                j = sorted_local[pos]
                h = h_singletons[j]
                if j not in unit_vectors:
                    continue

                h_asym = None
                next_asym_ids = picked_asym_ids
                if enforce_one_per_asym and h < len(self.info.asym_id):
                    h_asym = self.info.asym_id[h]
                    if h_asym in picked_asym_ids:
                        continue

                if _has_hard_conflict(h, picked_atoms):
                    continue
                uv = unit_vectors[j]
                if not _angle_ok(uv, picked_unit):
                    continue

                if h_asym is not None:
                    next_asym_ids = picked_asym_ids | {h_asym}
                _search(
                    pos + 1,
                    picked_atoms + [h],
                    picked_unit + [uv],
                    next_asym_ids,
                )

        _search(0, [], [], set())

        if not candidates:
            # Preserve legacy tolerance for incomplete motifs when no complete
            # orientation passes the combinatorial checks.
            fallback = self._select_motif_hydrogens(
                c_idx,
                ci,
                dists_c_h,
                cart_vecs,
                h_singletons,
                allowed_h_mask=allowed_h_mask,
            )
            return [fallback] if fallback else []

        candidates.sort(key=lambda item: (len(item[0]), -item[1]), reverse=True)
        return [
            atoms
            for atoms, _score in candidates[: self._MAX_MOTIF_ORIENTATIONS_PER_CENTER]
        ]

    def _max_weight_independent_set_by_groups(
        self, graph=None, weight_attr="occupancy"
    ):
        """
        Find an independent set using Group-Based solving approach (Greedy MWIS).
        This mimics the robust logic of the main branch but applied to molecular groups.

        Parameters:
        -----------
        graph : networkx.Graph, optional
            Graph to work with. If None, uses self.graph
        weight_attr : str
            The node attribute to use as weight (default: occupancy)

        Returns:
        --------
        List[int]
            List of node indices forming the independent set
        """
        # Use provided graph or fallback to self.graph.  Atoms leave through
        # ``removed``: copying a graph with 10^6 edges costs more than the pass.
        working_graph = graph if graph is not None else self.graph
        removed: set = set()

        def available(node) -> bool:
            return node not in removed and working_graph.has_node(node)

        # Calculate weight for each Group (sum of atom weights)
        # Also factor in degree (number of conflicts) to mimic main branch's heuristic:
        # Score = Weight / (Degree + 1) -> Prefer High Weight, Low Conflict
        group_scores = []

        for group in self.atom_groups:
            # Check if group is valid in current graph
            if not all(working_graph.has_node(node) for node in group):
                group_scores.append(-1.0)  # Mark as invalid
                continue

            # [FIX] Skip groups where ALL atoms have zero base occupancy.
            # These are dummy/placeholder atoms (e.g., N01 in caffeine2) that
            # should never appear in a physical structure.  In random mode,
            # tiny noise would give them positive randomized_weight, letting
            # them slip past the score>0 check.  Using the canonical occupancy
            # from DisorderInfo prevents this.
            base_occs = [
                self.info.occupancies[node]
                for node in group
                if node < len(self.info.occupancies)
            ]
            if base_occs and all(occ <= 0.0 for occ in base_occs):
                group_scores.append(-1.0)  # Mark as invalid — zero-occ group
                continue

            # Total Weight of the group
            weight = sum(
                working_graph.nodes[node].get(weight_attr, 1.0) for node in group
            )

            # Total external degree (conflicts with nodes OUTSIDE the group)
            degree = 0
            for node in group:
                for neighbor in working_graph.neighbors(node):
                    if (
                        neighbor not in group
                    ):  # Ignore internal edges (though there shouldn't be any)
                        degree += 1

            # Heuristic score: Weight × GroupSize / (Degree + 1)
            # The GroupSize multiplier ensures that multi-atom rigid bodies
            # (e.g., ClO3 perchlorate) are preferred over their individual
            # fragment atoms that appear as singletons at other symmetry
            # operations.  Without this, a lone O singleton with low degree
            # can outscore a complete ClO3 group, causing Cl to vanish from
            # the resolved structure.
            score = weight * len(group) / (degree + 1.0)
            group_scores.append(score)

        # Sort Groups by score (descending)
        sorted_group_indices = sorted(
            range(len(self.atom_groups)), key=lambda i: group_scores[i], reverse=True
        )

        independent_set = []

        # Iterate Groups in descending order of score
        for group_idx in sorted_group_indices:
            if group_scores[group_idx] <= 0:
                continue

            group = self.atom_groups[group_idx]

            # Check if ALL atoms in the Group are currently available in the graph
            # Neighbours of every chosen atom are removed, so available atoms
            # have no conflict with the set chosen so far.
            if not all(available(node) for node in group):
                continue

            independent_set.extend(group)
            for node in group:
                removed.add(node)
                removed.update(working_graph.neighbors(node))

        return independent_set

    def _group_base_occupancies(self, group: List[int]) -> List[float]:
        return [
            self.info.occupancies[node]
            for node in group
            if node < len(self.info.occupancies)
        ]

    def _is_valid_atom_group(self, group: List[int]) -> bool:
        base_occs = self._group_base_occupancies(group)
        return not (base_occs and all(occ <= 0.0 for occ in base_occs))

    def _group_weight(self, group: List[int]) -> float:
        return float(sum(self._group_base_occupancies(group)))

    def _build_group_conflict_graph(self) -> nx.Graph:
        """
        Build a conflict graph where each node is one rigid atom group.

        Two group nodes are adjacent when any atom pair across the groups has a
        conflict edge in the atom-level exclusion graph.  Connected components
        of this graph are independent disorder decisions.
        """
        group_graph = nx.Graph()

        if self._coupled:
            atom_to_group = {}
            for group_idx, group in enumerate(self.atom_groups):
                if not self._is_valid_atom_group(group):
                    continue
                group_graph.add_node(
                    group_idx,
                    atoms=list(group),
                    weight=self._group_weight(group),
                )
                for atom_idx in group:
                    atom_to_group[atom_idx] = group_idx

            for atom_a, atom_b in self.graph.edges():
                group_a = atom_to_group.get(atom_a)
                group_b = atom_to_group.get(atom_b)
                if group_a is None or group_b is None or group_a == group_b:
                    continue
                group_graph.add_edge(group_a, group_b)

            return group_graph

        atom_to_groups = {}

        for group_idx, group in enumerate(self.atom_groups):
            if not self._is_valid_atom_group(group):
                continue
            group_graph.add_node(
                group_idx,
                atoms=list(group),
                weight=self._group_weight(group),
            )
            for atom_idx in group:
                atom_to_groups.setdefault(atom_idx, []).append(group_idx)

        # Multi-orientation motif groups intentionally share their center (and
        # sometimes H atoms).  Sharing an atom makes the groups alternatives.
        for group_indices in atom_to_groups.values():
            if len(group_indices) < 2:
                continue
            for i, group_a in enumerate(group_indices):
                for group_b in group_indices[i + 1 :]:
                    if group_a != group_b:
                        group_graph.add_edge(group_a, group_b)

        for atom_a, atom_b in self.graph.edges():
            groups_a = atom_to_groups.get(atom_a, [])
            groups_b = atom_to_groups.get(atom_b, [])
            if not groups_a or not groups_b:
                continue
            for group_a in groups_a:
                for group_b in groups_b:
                    if group_a != group_b:
                        group_graph.add_edge(group_a, group_b)

        return group_graph

    def _enumerate_alternatives(
        self,
        group_graph: nx.Graph,
        component_groups,
        max_alts: int = 32,
    ) -> List[Tuple[List[int], float]]:
        """
        Enumerate geometrically valid alternatives for one decision component.

        Alternatives are maximal independent sets of the group-level conflict
        component.  Since the atom-level graph already contains geometric,
        valence, explicit PART, and implicit-SP conflicts, every returned
        alternative is internally conflict-free.
        """
        # Bookkeeping for the decision model: says whether the search below
        # was complete.  Not read by the solver.
        search = {"scan_stopped": False, "collection_overflow": False, "cut": False}
        self._last_alternative_search = search
        component = group_graph.subgraph(component_groups).copy()
        if component.number_of_nodes() == 0:
            return []

        atoms_of = {i: data["atoms"] for i, data in component.nodes(data=True)}
        weights = {i: data["weight"] for i, data in component.nodes(data=True)}
        # Equal occupancies are common across a symmetry orbit. Reuse the
        # same left-to-right sum, including its floating-point rounding.
        cumulative = None
        if len(set(weights.values())) == 1:
            cumulative = [0.0]
            for weight in weights.values():
                cumulative.append(cumulative[-1] + weight)
        max_collect = max(max_alts * 64, 256)
        max_scan = max(max_collect * 16, 32768)
        top_alternatives = []

        for seen, clique in enumerate(_independent_sets(component), start=1):
            if seen > max_scan:
                search["scan_stopped"] = True
                logger.warning(
                    "Stopping disorder alternatives scan at %d cliques for a "
                    "component with %d groups; retaining top %d by occupancy",
                    max_scan,
                    component.number_of_nodes(),
                    max_collect,
                )
                break
            if cumulative is not None:
                weight = cumulative[len(clique)]
            else:
                weight = 0.0
                for group_idx in sorted(clique):
                    weight += weights[group_idx]
            if weight <= 0.0:
                continue
            if len(top_alternatives) == max_collect:
                search["collection_overflow"] = True
                if weight < top_alternatives[0][0]:
                    continue
            atoms = tuple(sorted(set().union(*map(atoms_of.__getitem__, clique))))
            rank_key = (weight, len(atoms), atoms)
            if len(top_alternatives) < max_collect:
                heapq.heappush(top_alternatives, rank_key)
            elif rank_key > top_alternatives[0]:
                heapq.heapreplace(top_alternatives, rank_key)

        search["cut"] = len(top_alternatives) > max_alts
        ranked = sorted(top_alternatives, reverse=True)[:max_alts]
        return [(list(atoms), weight) for weight, _, atoms in ranked]

    def _build_decision_alternatives(
        self, max_alts_per_component: Optional[int] = None
    ) -> List[List[Tuple[List[int], float]]]:
        if max_alts_per_component is None:
            max_alts_per_component = self._MAX_ALTERNATIVES_PER_COMPONENT
        group_graph = self._build_group_conflict_graph()
        if group_graph.number_of_nodes() == 0:
            return []

        optimal_set = set(
            self._max_weight_independent_set_by_groups(
                graph=self.graph, weight_attr="occupancy"
            )
        )
        self._reference_independent_set = sorted(optimal_set)

        all_alternatives = []
        # One report per returned component, for the decision model only.
        search_reports = []
        self._decision_search_reports = search_reports
        for component in nx.connected_components(group_graph):
            alternatives = self._enumerate_alternatives(
                group_graph,
                component,
                max_alts=max_alts_per_component,
            )
            report = dict(self._last_alternative_search, reference_inserted=False)
            optimal_groups = [
                group_idx
                for group_idx in component
                if set(group_graph.nodes[group_idx]["atoms"]).issubset(optimal_set)
            ]
            if optimal_groups:
                optimal_atoms = sorted(
                    atom
                    for group_idx in sorted(optimal_groups)
                    for atom in group_graph.nodes[group_idx]["atoms"]
                )
                optimal_weight = sum(
                    group_graph.nodes[group_idx]["weight"]
                    for group_idx in optimal_groups
                )
                optimal_key = set(optimal_atoms)
                if not any(
                    set(atoms) == optimal_key for atoms, _weight in alternatives
                ):
                    alternatives.insert(0, (optimal_atoms, optimal_weight))
                    report["reference_inserted"] = True
            if alternatives:
                all_alternatives.append(alternatives)
                search_reports.append(report)

        reference = sorted(optimal_set)
        if self._entities or self._linkage:
            self._plan = substitution.plan(
                self.info, self._entities, all_alternatives, self._linkage
            )
            reference = self._representative(reference)
        self._reference_independent_set = sorted(
            conserve_elements(self, reference, all_alternatives)
        )
        return all_alternatives

    def _combine_alternatives(self, picked_alternatives) -> List[int]:
        selected = []
        seen = set()
        for atoms, _weight in picked_alternatives:
            for atom in atoms:
                if atom in seen:
                    continue
                seen.add(atom)
                selected.append(atom)
        return selected

    def _weighted_choice(self, alternatives, rng):
        weights = [max(weight, 0.0) for _atoms, weight in alternatives]
        if not any(weights):
            weights = [1.0] * len(alternatives)
        return rng.choices(alternatives, weights=weights, k=1)[0]

    def _by_occupancy(self, alternatives):
        """What a random draw picks from for one component, with probabilities.

        An orientation is there with its occupancy, however many atoms it has,
        and independent positions multiply.  Where a component is made of
        known places, the choices are one orientation per place that the graph
        lets coexist; otherwise the alternatives and their summed weights stay.
        """
        atoms = set().union(*(set(members) for members, _weight in alternatives))
        places, covered = [], set()
        for place, _sound in self.graph.graph.get("grouping_places", ()):
            inside = set().union(*place.alternatives)
            if inside & atoms:
                places.append([set(unit) for unit in place.alternatives])
                covered |= inside
        if covered != atoms or math.prod(map(len, places)) > _MAX_PLACE_CHOICES:
            return alternatives
        occupancy = self.info.occupancies
        choices = []
        for units in product(*places):
            members = set().union(*units)
            if self.graph.subgraph(members).number_of_edges():
                continue
            probability = math.prod(min(occupancy[i] for i in u) for u in units)
            choices.append((sorted(members), probability))
        return choices or alternatives

    def _enumerate_weighted_products(
        self,
        component_alternatives,
        limit: Optional[int] = None,
    ) -> List[List[int]]:
        return [
            self._combine_alternatives(picked)
            for _prob, picked in self._rank_weighted_picks(
                component_alternatives, limit=limit
            )
        ]

    def _rank_weighted_picks(
        self,
        component_alternatives,
        limit: Optional[int] = None,
    ):
        """Rank one alternative per component by joint occupancy weight.

        This is the ranking loop behind ``_enumerate_weighted_products``; it
        returns ``(weight, picked_alternatives)`` pairs so a caller can keep
        the per-component choice.  With a ``limit`` the list is cut after
        every component.  That cut keeps the true top entries only while the
        components are independent: the weight of a partial pick then bounds
        the weight of each of its completions in the same way for every
        partial pick.  Callers must therefore pass independent components.
        """
        ranked = [(1.0, [])]
        beam_limit = limit if limit is not None else None

        for alternatives in component_alternatives:
            next_ranked = []
            for prob, picked in ranked:
                for alt in alternatives:
                    next_ranked.append((prob * alt[1], picked + [alt]))
            next_ranked.sort(
                key=lambda item: (
                    item[0],
                    sum(len(atoms) for atoms, _weight in item[1]),
                    tuple(sorted(self._combine_alternatives(item[1]))),
                ),
                reverse=True,
            )
            if beam_limit is not None:
                next_ranked = next_ranked[:beam_limit]
            ranked = next_ranked

        return ranked

    def _solve_random(
        self,
        count: int,
        random_seed,
        *,
        strict_formula: bool = False,
        symmetry_consistent: bool = False,
        report_unresolved: bool = True,
    ) -> list:
        """Draw up to ``count`` distinct ordered structures at random.

        One alternative per decision component is drawn with probability
        proportional to its summed occupancy; a draw is kept if the cleaned
        structure is new and passes the filters.  The ``optimal`` structure
        has no special position.  Each draw is first repaired among equally
        occupied alternatives to the counts the occupancies fix
        (:func:`~.balance.conserve_elements`).  Candidates are then ranked by,
        in order: departures from the counts the CIF states
        (:class:`~.composition_check.CompositionCheck`), the declared formula
        (when parseable), then no contact below 0.65 A and no fewer NH4
        molecules than ``optimal``.  Only the best rank found is returned.
        Departures that the CIF itself causes count only beyond those of
        ``optimal``.

        The draws form one stream whose stopping rule does not depend on
        ``count``, so a smaller ``count`` returns a prefix of a larger one.
        When rejection sampling yields too few, the highest-weight
        combinations (and ``optimal``) are tried in a weighted random order.

        Returns a list of ``(kept_indices, frac_coords, symmetry_audit)``.
        ``frac_coords`` belongs to that candidate alone, because the cleanup
        passes move atoms.
        """
        from ...constants.config import DISORDER_CONFIG

        has_formula = bool(
            self.info.formula_moiety
            and self.info.z_value
            and self._parse_expected_element_totals()
        )
        if strict_formula and not has_formula:
            raise ValueError(
                "Strict formula validation requires a parseable formula moiety and Z; "
                "verify the declared composition before ordering."
            )

        rng = _random_module.Random(random_seed)
        space = None
        targets = None
        try:
            alternatives = self._build_decision_alternatives()
            drawn_from = [self._by_occupancy(a) for a in alternatives]
            if alternatives:
                space = math.prod(len(a) for a in alternatives)
                atoms = {i for a in alternatives for members, _w in a for i in members}
                targets = count_targets(self, atoms)
                targets.split = self._split_centres

            plan = self.substitution_plan

            def draw():
                drawn = self._combine_alternatives(
                    [self._weighted_choice(a, rng) for a in drawn_from]
                )
                if plan:
                    drawn = plan.apply(drawn, plan.sample(rng))
                return conserve_elements(
                    self,
                    drawn,
                    alternatives,
                    rng=rng,
                    targets=targets,
                )

        except Exception:
            logger.exception(
                "PART-aware random solve failed; falling back to shuffled MIS"
            )
            alternatives = None

            def draw():
                return self._random_independent_set(rng=rng)

        if alternatives == []:
            if strict_formula:
                raise ValueError(
                    "No ordered candidates were generated for formula validation."
                )
            return []

        base_coords = self.info.frac_coords.copy()
        if alternatives:
            reference = self._reference_independent_set
        else:
            reference = self._max_weight_independent_set_by_groups(
                graph=self.graph, weight_attr="occupancy"
            )
        # A partly solved structure has no counts of its own to be held to.
        check = self._composition_check() if report_unresolved else None
        # NH4 groups are compared as molecules of the cleaned structure.
        # Not where a solid solution trades ammonium for another occupant: a
        # draw with fewer of them than the reference is as sound.
        reference_nh4 = 0
        traded = self._entities and "N" in self.substitution_plan.solid
        if not traded and any(
            self._is_complete_motif_group(g, "N") for g in self.atom_groups
        ):
            reference_nh4 = self._ammonium_count(
                self._postprocess_independent_set(reference)
            )

        cif_faults = self._departures(
            self._postprocess_independent_set(reference), check
        )[2]

        # Keyed by (resolver faults, mixed places, formula mismatch, unsound
        # geometry, CIF faults beyond the reference's); the least is returned.
        ideal = (0.0, 0, False, False, 0.0)
        tiers: dict[tuple, list] = {ideal: []}
        seen_raw: set[tuple[int, ...]] = set()
        seen_cleaned: set[tuple] = set()
        audits: list = []

        def best_tier() -> tuple:
            return min((key for key, tier in tiers.items() if tier), default=ideal)

        def consider(raw) -> bool:
            """Evaluate one draw; True if it extends the best class so far."""
            raw_key = tuple(sorted(raw))
            if raw_key in seen_raw:
                return False
            seen_raw.add(raw_key)
            self.info.frac_coords = base_coords.copy()
            cleaned = self._postprocess_independent_set(raw)
            key = self._state_key(cleaned)
            if key in seen_cleaned:
                return False
            seen_cleaned.add(key)
            audit = None
            if symmetry_consistent:
                audit = audit_parent_symmetry(self.info, cleaned, self.lattice)
                audits.append(audit)
                if audit.respects_parent_group is not True:
                    return False
            worst = best_tier()[:2] if any(tiers.values()) else None
            faults, mixed, from_cif = self._departures(cleaned, check, worst)
            if worst is not None and (faults, mixed) > worst:
                return False
            formula_ok = not has_formula or self._is_formula_valid(cleaned)
            sound = not self._has_too_close_contact(cleaned) and (
                not reference_nh4 or self._ammonium_count(cleaned) >= reference_nh4
            )
            tier = (faults, mixed, not formula_ok, not sound)
            tier += (max(0.0, from_cif - cif_faults),)
            entry = (cleaned, self.info.frac_coords.copy(), audit)
            tiers.setdefault(tier, []).append(entry)
            return tier == best_tier()

        def try_pool() -> None:
            """Weighted random order over the top combinations and ``optimal``."""
            if alternatives is None:
                return
            cap = max(DISORDER_CONFIG.get("FORMULA_FILTER_ENUM_CAP", 64), count)
            pool = [
                (weight, self._combine_alternatives(picked))
                for weight, picked in self._rank_weighted_picks(alternatives, limit=cap)
            ]
            reference_set = set(reference)
            reference_weight = 1.0
            for component in alternatives:
                inside = [alt for alt in component if set(alt[0]) <= reference_set]
                if inside:
                    reference_weight *= max(inside, key=lambda alt: len(alt[0]))[1]
            if not any(set(atoms) == reference_set for _weight, atoms in pool):
                pool.append((reference_weight, list(reference)))
            pool_rng = _random_module.Random(f"pool:{random_seed}")
            keyed = []
            for weight, atoms in pool:
                if weight <= 0.0:
                    continue
                gumbel = -math.log(-math.log(pool_rng.random() or 1e-300))
                keyed.append((math.log(weight) + gumbel, atoms))
            keyed.sort(key=lambda item: item[0], reverse=True)
            for _key, atoms in keyed:
                if len(tiers[ideal]) >= count:
                    return
                seen_raw.discard(tuple(sorted(atoms)))
                consider(atoms)

        patience = DISORDER_CONFIG["RANDOM_MAX_REPEATS"]
        draws = misses = 0
        pooled = False
        while len(tiers[ideal]) < count:
            exhausted = space is not None and len(seen_raw) >= space
            if (
                not pooled
                and not tiers[ideal]
                and (exhausted or draws >= patience or misses >= patience)
            ):
                try_pool()
                pooled = True
                continue
            # No stopping rule may depend on ``count`` (the prefix property).
            if not tiers[ideal] and pooled:
                break
            if exhausted or misses >= patience:
                break
            draws += 1
            misses = 0 if consider(draw()) else misses + 1
        if len(tiers[ideal]) < count and not pooled:
            try_pool()
        if alternatives and 0 < len(tiers[ideal]) < count:
            misses = 0
            for picked in self._tie_broken_sets(alternatives, random_seed):
                misses = 0 if consider(picked) else misses + 1
                if len(tiers[ideal]) >= count or misses >= self._TIE_PATIENCE:
                    break
        self.info.frac_coords = base_coords

        tier = best_tier()
        chosen = tiers[tier][:count]
        if check is not None and alternatives and not symmetry_consistent:
            solved = whole_cell.improve(
                self,
                check,
                [(kept, coords) for kept, coords, _audit in chosen],
                base_coords,
                method="random",
                prefer=draw,
                rng=_random_module.Random(f"whole:{random_seed}"),
            )
            if solved:
                chosen = [(kept, coords, None) for kept, coords in solved]
                mismatch = has_formula and not all(
                    self._is_formula_valid(kept) for kept, _coords in solved
                )
                tier = (0.0, 0, mismatch, False, 0.0)
        if symmetry_consistent:
            if not chosen:
                notes = [
                    note
                    for audit in audits
                    for note in audit.notes
                    if "not assessed" in note
                ]
                raise ValueError(
                    _symmetry_consistent_failure(
                        [audit.respects_parent_group for audit in audits], notes
                    )
                )
            n_unknown = sum(audit.respects_parent_group is None for audit in audits)
            if n_unknown:
                logger.warning(
                    "symmetry_consistent dropped %s unassessed candidate(s). "
                    "An unassessed metric was not treated as a proved failure.",
                    n_unknown,
                )
        if tier[2] and chosen:
            message = (
                "No ordered candidate matches the declared formula moiety and Z; "
                "the input formula or disorder metadata may be incomplete or incorrect."
            )
            if strict_formula:
                raise ValueError(message)
            logger.warning("%s Returning unvalidated candidates.", message)
        if tier[3] and chosen:
            logger.warning(
                "Every random candidate has a contact below 0.65 A or lacks a "
                "complete NH4 group; verify the result."
            )
        if len(chosen) < count:
            logger.warning(
                "method='random' found %d distinct ordered structure(s), "
                "fewer than the %d requested.",
                len(chosen),
                count,
            )
        return chosen

    @cached_property
    def _entities(self) -> list:
        return substitution.analyze(self.info, self.lattice)

    @cached_property
    def _followers(self) -> list:
        return substitution.followers(self.info, self.lattice, self._entities)

    @cached_property
    def _linkage(self) -> list:
        return substitution.linkage_positions(self.info, self.lattice)

    @property
    def substitution_plan(self):
        """:class:`~.substitution.Plan` of the input, ``None`` without any."""
        if not (self._entities or self._linkage):
            return None
        if getattr(self, "_plan", None) is None:
            self._build_decision_alternatives()
        return self._plan

    def _representative(self, selected: List[int]) -> List[int]:
        """``selected`` with a solid solution at its representative content."""
        plan = self.substitution_plan
        if not plan:
            return selected
        picks = plan.representative()
        if plan.linkage:
            # Images that each take their own linkage isomer can clash or join
            # up.  Then the orientations stay as the conflict graph chose them.
            shared = plan.apply(selected, picks)
            if shared != list(selected) and self._breaks(shared, selected):
                picks = {
                    k: n
                    for k, n in picks.items()
                    if k < 0 or not self._holds_linkage(plan, k)
                }
        return plan.apply(selected, picks)

    def _holds_linkage(self, plan, component: int) -> bool:
        places = {i for place in plan.linkage for i in place}
        return any(places.intersection(m) for m, _w in plan.components[component])

    def _breaks(self, kept, reference) -> bool:
        """Whether ``kept`` holds other molecules than ``reference``, or a new
        close contact.  Linkage isomers change neither."""
        coords = self.info.frac_coords.copy()
        found = []
        for sites in (reference, kept):
            self.info.frac_coords = coords.copy()
            cleaned = self._postprocess_independent_set(sites)
            found.append(
                (
                    self._molecule_formulas(cleaned),
                    self._has_too_close_contact(cleaned),
                )
            )
        self.info.frac_coords = coords
        (before, clashed), (after, clashes) = found
        return after != before or (clashes and not clashed)

    @cached_property
    def _split_centres(self) -> list:
        return split_centres(self)

    # Consecutive draws without a new valid state before giving up on ties.
    _TIE_PATIENCE = 8

    def _tie_broken_sets(self, alternatives, seed):
        """``optimal`` again and again, each time breaking its ties anew.

        A component with more alternatives than are kept can hold many states
        of the same occupancy of which the list has one (ClO3 ions on special
        positions, joined by disordered H).  Yields nothing otherwise.
        """
        if not any(
            report["scan_stopped"] or report["collection_overflow"] or report["cut"]
            for report in self._decision_search_reports
        ):
            return
        rng = _random_module.Random(f"ties:{seed}")
        while True:
            for node in self.graph.nodes:
                self.graph.nodes[node]["jittered"] = self.graph.nodes[node].get(
                    "occupancy", 1.0
                ) * (1.0 + 1e-6 * rng.random())
            picked = self._max_weight_independent_set_by_groups(
                graph=self.graph, weight_attr="jittered"
            )
            yield conserve_elements(self, sorted(picked), alternatives)

    def _departures(
        self,
        kept: List[int],
        check,
        worst: Optional[tuple] = None,
        *,
        split: bool = True,
    ) -> tuple[float, int, float]:
        """``(resolver faults, mixed places, faults of the CIF)`` of a candidate.

        A candidate already beyond ``worst`` (faults, mixed places) on the site
        lists alone cannot be chosen; its molecules are then not built.
        """
        if check is None:
            return (0.0, 0, 0.0)
        findings = check.findings(kept)
        # A centre short of its ligands, whether or not the CIF states a moiety.
        own = float(split_faults(self._split_centres, kept)) if split else 0.0
        from_cif = 0.0
        for finding in findings:
            if finding["cause"] == RESOLVER:
                own += finding_size(finding)
            else:
                from_cif += finding_size(finding)
        mixed = len(self._mixed_places(kept))
        if worst is not None and (own, mixed) > worst:
            return (own, mixed, from_cif)
        if (
            check.declared
            and check.partial
            and abs(np.linalg.det(self.lattice)) > 1e-8
            and not any(
                f["cause"] != RESOLVER and f.get("element") != "H" for f in findings
            )
        ):
            # Only molecules the formula does not list: all the resolver's.
            own += sum(
                finding_size(finding)
                for finding in check.molecule_findings(
                    SimpleNamespace(molecules=self._ordered_molecules(kept))
                )
            )
        return (own, mixed, from_cif)

    def _enumerate_states(
        self, num_structures: Optional[int], *, report_unresolved: bool = True
    ) -> list:
        """Distinct ordered structures, ``optimal`` first, then by occupancy.

        Candidates are ranked as ``random`` ranks them and only the best rank
        is returned, so a positive ``num_structures`` is a cap that fewer
        states may fill.  All have the element totals of the first; others are
        dropped.  Returns ``(kept_indices, frac_coords, formula_mismatch)``.
        """
        alternatives = self._build_decision_alternatives()
        if not alternatives:
            return []
        reference = self._reference_independent_set
        count = num_structures if num_structures and num_structures > 0 else None
        cap = self._MAX_ENUMERATED_STRUCTURES
        if count is not None:
            limit = min(max(4 * count, 64), cap)
        else:
            total = math.prod(len(a) for a in alternatives)
            limit = cap if total > cap else None
            if limit is not None:
                logger.warning(
                    "Enumerate mode found more than %d alternative combinations; "
                    "searching the top %d by occupancy",
                    cap,
                    cap,
                )

        def candidates():
            yield reference
            yield from self._enumerate_weighted_products(alternatives, limit=limit)
            # A state of low weight can lie beyond the top products: change one
            # or two decisions of the reference.  "All" already stands for the
            # products, up to the enumeration cap.
            if count is None:
                return
            own = [{i for atoms, _w in a for i in atoms} for a in alternatives]
            for size in (1, 2):
                for chosen in combinations(range(len(alternatives)), size):
                    for picks in product(*(alternatives[i] for i in chosen)):
                        trial = set(reference)
                        for i, (atoms, _weight) in zip(chosen, picks):
                            trial = (trial - own[i]) | set(atoms)
                        yield sorted(trial)

        base_coords = self.info.frac_coords.copy()
        check = self._composition_check() if report_unresolved else None
        has_formula = report_unresolved and bool(
            self.info.formula_moiety
            and self.info.z_value
            and self._parse_expected_element_totals()
        )
        first = self._postprocess_independent_set(reference)
        clashes = self._has_too_close_contact(first)
        nh4 = 0
        if any(self._is_complete_motif_group(g, "N") for g in self.atom_groups):
            nh4 = self._ammonium_count(first)
        _faults, _mixed, cif_faults = self._departures(first, check)

        # A solid solution has one representative content, site by site.
        plan = self.substitution_plan
        mixed_sites = (
            {i for i in plan.sites if self.info.symbols[i] in plan.solid}
            if plan
            else set()
        )

        def content(kept):
            return Counter(self.info.asym_id[i] for i in kept if i in mixed_sites)

        ideal = (0.0, 0, False, False, 0.0)
        tiers: dict[tuple, list] = {}
        seen: set[tuple] = set()
        budget = None if count is None else max(8 * count, 128)

        def consider(raw) -> bool:
            """Evaluate one candidate; True if it joins its rank."""
            self.info.frac_coords = base_coords.copy()
            kept = sorted(self._postprocess_independent_set(raw))
            key = self._state_key(kept)
            if key in seen:
                return False
            seen.add(key)
            if content(kept) != content(first):
                return False
            worst = min(tiers)[:2] if tiers else None
            faults, mixed, from_cif = self._departures(kept, check, worst)
            if worst is not None and (faults, mixed) > worst:
                return False
            rank = (
                faults,
                mixed,
                has_formula and not self._is_formula_valid(kept),
                (not clashes and self._has_too_close_contact(kept))
                or bool(nh4 and self._ammonium_count(kept) < nh4),
                max(0.0, from_cif - cif_faults),
            )
            tier = tiers.setdefault(rank, [])
            totals = self._selected_element_totals(kept)
            if tier and totals != tier[0][3]:
                return False
            tier.append((kept, self.info.frac_coords.copy(), rank[2], totals))
            return True

        for tried, raw in enumerate(candidates()):
            found = len(tiers.get(ideal, ()))
            if count is not None and (found >= count or tried > budget):
                break
            # Without a sound state the changes of pairs are not worth trying.
            if not found and tried > (limit if limit is not None else cap):
                break
            consider(raw)
        if count is not None and 0 < len(tiers.get(ideal, ())) < count:
            misses = 0
            for raw in self._tie_broken_sets(alternatives, "enumerate"):
                misses = 0 if consider(raw) and tiers.get(ideal) else misses + 1
                if len(tiers[ideal]) >= count or misses >= self._TIE_PATIENCE:
                    break
        self.info.frac_coords = base_coords
        if not tiers:
            return []
        states = [entry[:3] for entry in tiers[min(tiers)][:count]]
        solved = whole_cell.improve(
            self,
            check,
            [(kept, coords) for kept, coords, _bad in states],
            base_coords,
            method="enumerate",
        )
        self.info.frac_coords = base_coords
        if solved:
            states = [
                (kept, coords, has_formula and not self._is_formula_valid(kept))
                for kept, coords in solved
            ]
        return states

    def _solve_enumerate(self, num_structures: Optional[int]) -> List[List[int]]:
        component_alternatives = self._build_decision_alternatives()
        if not component_alternatives:
            return []

        # In enumerate mode, any positive num_structures is a top-N cap.
        # Use None or a non-positive value only for exhaustive enumeration.
        limit = num_structures if num_structures and num_structures > 0 else None
        if limit is None:
            total = 1
            for alternatives in component_alternatives:
                total *= len(alternatives)
                if total > self._MAX_ENUMERATED_STRUCTURES:
                    limit = self._MAX_ENUMERATED_STRUCTURES
                    logger.warning(
                        "Enumerate mode found more than %d alternative "
                        "combinations; returning the top %d by occupancy",
                        self._MAX_ENUMERATED_STRUCTURES,
                        self._MAX_ENUMERATED_STRUCTURES,
                    )
                    break
        products = self._enumerate_weighted_products(
            component_alternatives, limit=limit
        )
        reference = getattr(self, "_reference_independent_set", None)
        if not reference:
            return products

        ordered = []
        seen_structures = set()
        for solution in [reference, *products]:
            solution_tuple = tuple(sorted(solution))
            if solution_tuple in seen_structures:
                continue
            seen_structures.add(solution_tuple)
            ordered.append(list(solution_tuple))
            if limit is not None and len(ordered) >= limit:
                break
        return ordered

    def _root_label(self, atom_idx: int) -> str:
        label = self.info.labels[atom_idx]
        match = re.match(r"([A-Za-z]+[0-9]*)", label)
        return match.group(1) if match else label

    def _minimum_image_distance(self, atom_a: int, atom_b: int) -> float:
        diff = self.info.frac_coords[atom_a] - self.info.frac_coords[atom_b]
        diff = self._mic_fractional(diff)
        return float(np.linalg.norm(np.dot(diff, self.lattice)))

    def _bond_threshold(self, atom_a: int, atom_b: int) -> float:
        symbol_a = self.info.symbols[atom_a]
        symbol_b = self.info.symbols[atom_b]
        # Asked for millions of atom pairs, but of a handful of element pairs.
        found = self._element_thresholds.get((symbol_a, symbol_b))
        if found is None:
            radius_a, radius_b = (
                get_atomic_radius(s) if has_atomic_radius(s) else 0.5
                for s in (symbol_a, symbol_b)
            )
            found = self._element_thresholds[symbol_a, symbol_b] = (
                get_bonding_threshold(
                    radius_a,
                    radius_b,
                    is_metal_element(symbol_a),
                    is_metal_element(symbol_b),
                )
            )
        return found

    def _bond_limits(self, atom: int) -> np.ndarray:
        """:meth:`_bond_threshold` of ``atom`` with every site."""
        rows = self.__dict__.setdefault("_limit_rows", {})
        symbol = self.info.symbols[atom]
        row = rows.get(symbol)
        if row is None:
            row = rows[symbol] = np.array(
                [self._bond_threshold(atom, j) for j in range(len(self.info.symbols))]
            )
        return row

    def _bonded_neighbors(self, atom_idx: int, selected: set[int]) -> list[int]:
        others = [other for other in selected if other != atom_idx]
        distances = self._minimum_image_distances(atom_idx, others)
        return [
            other
            for other, distance in zip(others, distances)
            if distance < self._bond_threshold(atom_idx, other)
        ]

    def _minimum_image_distances(self, atom: int, others: list[int]) -> np.ndarray:
        """Batch one site's contacts using the current (possibly repaired) positions.

        For contact tests: ``inf`` stands for a distance that cannot be below
        any bond threshold of ``atom`` (or the too-close H distance).
        """
        rows = self._contact_rows()
        row = rows.get(atom)
        if row is None:
            coords = self.info.frac_coords
            row = rows[atom] = self._distances_within(
                coords[atom] - coords, self._contact_reach(atom)
            )
        return row[np.asarray(others, dtype=int)]

    def _site_contacts(self) -> "SiteContacts":
        """Bonded and overlapping sites of each site at the current positions."""
        rows = self._contact_rows()
        found = rows.get("contacts")
        if found is None:
            found = rows["contacts"] = SiteContacts(self)
        return found

    def _contact_rows(self) -> dict:
        """Rows of distances already asked for at the current positions.

        Cleanup steps and draws ask for the same ones over and over.  Passes
        move sites, in place or by swapping the array, so the rows are kept per
        set of coordinate values: the two used last, one of which is normally
        the input.
        """
        coords = self.info.frac_coords
        states = self.__dict__.setdefault("_contact_states", [])
        for position, (seen, rows) in enumerate(states):
            if np.array_equal(seen, coords):
                if position:
                    states.insert(0, states.pop(position))
                return rows
        states.insert(0, (np.array(coords), {}))
        del states[2:]
        return states[0][1]

    def _all_distances(self, atom: int, others: list[int]) -> np.ndarray:
        """Minimum-image distances however long, for sums over them."""
        coords = self.info.frac_coords
        images = self._mic_fractional(coords[atom] - coords[others])
        return np.linalg.norm(images @ self.lattice, axis=1)

    def _distances_within(self, deltas: np.ndarray, reach: float) -> np.ndarray:
        """Minimum-image lengths of fractional ``deltas``; ``inf`` beyond ``reach``.

        Some lengths above ``reach`` are still given. Only those that cannot be
        within it skip the image search.
        """
        # A displacement is at least as long as its fractional component times
        # the spacing of those lattice planes, whichever image is taken.
        folded = deltas - np.rint(deltas) * self._periodic
        bound = np.max(np.abs(folded) * self._plane_spacing, axis=-1, initial=0.0)
        near = bound <= reach + 1e-6
        distances = np.full(near.shape, np.inf)
        if np.any(near):
            images = self._mic_fractional(deltas[near])
            distances[near] = np.linalg.norm(images @ self.lattice, axis=1)
        return distances

    def _contact_reach(self, atom: int) -> float:
        symbol = self.info.symbols[atom]
        reach = self._element_reach.get(symbol)
        if reach is None:
            present = {s: i for i, s in enumerate(self.info.symbols)}
            reach = self._element_reach[symbol] = max(
                DISORDER_CONFIG["SP_COMPLETION_TOO_CLOSE_H_DISTANCE"],
                *(self._bond_threshold(atom, other) for other in present.values()),
            )
        return reach

    @cached_property
    def _periodic(self) -> np.ndarray:
        pbc = getattr(self.info, "pbc", None)
        return np.asarray((True, True, True) if pbc is None else pbc, dtype=bool)

    @cached_property
    def _plane_spacing(self) -> np.ndarray:
        try:
            return 1.0 / np.linalg.norm(np.linalg.inv(self.lattice), axis=0)
        except np.linalg.LinAlgError:  # no planes, so no pair can be skipped
            return np.zeros(3)

    def _place_h_away_from_anchor_neighbors(
        self, h_atom: int, anchor_atom: int, selected: set[int]
    ) -> None:
        anchor_frac = self.info.frac_coords[anchor_atom]
        anchor_cart = np.dot(anchor_frac, self.lattice)
        seed_direction = np.zeros(3)

        for neighbor in self._bonded_neighbors(anchor_atom, selected):
            if neighbor == h_atom:
                continue
            neigh_frac = self.info.frac_coords[neighbor]
            diff = neigh_frac - anchor_frac
            diff = self._mic_fractional(diff)
            vec = np.dot(diff, self.lattice)
            norm = np.linalg.norm(vec)
            if norm > 0:
                seed_direction -= vec / norm

        directions = []
        norm = np.linalg.norm(seed_direction)
        if norm > 0:
            directions.append(seed_direction / norm)

        # Deterministic low-cost sphere search.  This is only used for rare
        # SP-completion H cleanup, so a few dozen trial directions are enough.
        for x in (-1.0, 0.0, 1.0):
            for y in (-1.0, 0.0, 1.0):
                for z in (-1.0, 0.0, 1.0):
                    vec = np.array([x, y, z], dtype=float)
                    norm = np.linalg.norm(vec)
                    if norm > 0:
                        directions.append(vec / norm)

        inv_lattice = np.linalg.inv(self.lattice)
        best_frac = None
        best_score = -np.inf
        original_frac = self.info.frac_coords[h_atom].copy()
        others = [other for other in selected if other not in (h_atom, anchor_atom)]
        limits = self._bond_limits(h_atom)[np.asarray(others, dtype=int)]

        for direction in directions:
            new_cart = (
                anchor_cart
                + direction * DISORDER_CONFIG["SP_COMPLETION_RELOCATED_C_H_DISTANCE"]
            )
            new_frac = self._wrap_periodic(np.dot(new_cart, inv_lattice))
            self.info.frac_coords[h_atom] = new_frac

            # Rows of distances find the closest contacts; only those are
            # measured again one by one, which the choice between equally good
            # directions depends on.
            min_margin = np.inf
            if others:
                rough = self._all_distances(h_atom, others) - limits
                for n in np.flatnonzero(rough <= rough.min() + 1e-8):
                    dist = self._minimum_image_distance(h_atom, others[n])
                    min_margin = min(min_margin, dist - limits[n])

            if min_margin > best_score:
                best_score = min_margin
                best_frac = new_frac.copy()
            if min_margin > 0.05:
                break

        self.info.frac_coords[h_atom] = (
            best_frac if best_frac is not None else original_frac
        )

    def _is_complete_motif_group(self, group: List[int], center_symbol: str) -> bool:
        symbols = [self.info.symbols[a] for a in group]
        h_count = sum(1 for sym in symbols if sym in ("H", "D"))
        center_count = sum(1 for sym in symbols if sym == center_symbol)
        allowed = {center_symbol, "H", "D"}
        return (
            center_count == 1
            and h_count == self._MOTIF_MAX_H[center_symbol]
            and all(sym in allowed for sym in symbols)
        )

    def _can_add_motif_group(self, motif_atoms: set[int], selected: set[int]) -> bool:
        others = list(selected - motif_atoms)
        for atom in motif_atoms:
            if (self._minimum_image_distances(atom, others) < 0.65).any():
                return False
            adjacent = self.graph.adj[atom]
            for other in adjacent.keys() & selected - motif_atoms:
                if adjacent[other].get("conflict_type", "") in self._MOTIF_HARD_CONFLICTS:
                    return False
        return True

    def _motif_center_atom(self, group: List[int], center_symbol: str) -> Optional[int]:
        centers = [atom for atom in group if self.info.symbols[atom] == center_symbol]
        return centers[0] if len(centers) == 1 else None

    def _has_equivalent_selected_center(
        self, center_atom: int, selected: set[int]
    ) -> bool:
        center_root = self._root_label(center_atom)
        center_symbol = self.info.symbols[center_atom]
        for atom in selected:
            if atom == center_atom or self.info.symbols[atom] != center_symbol:
                continue
            if self._root_label(atom) != center_root:
                continue
            if (
                self.graph.has_edge(center_atom, atom)
                or self._minimum_image_distance(center_atom, atom) < 0.65
            ):
                return True
        return False

    def _repair_motifs_in_set(self, independent_set: List[int]) -> List[int]:
        """
        Recover chemistry-complete motifs that the sampler/enumerator omitted.

        ``_merge_chemical_motifs`` turns isolated NH4+ sites into rigid groups
        before solving.  Random/enumerate can still choose alternatives that
        omit one of those groups, producing NH4 count drift even though the
        group itself is chemically valid.  Re-add complete N(H)4 groups when
        doing so introduces no hard conflict or sub-0.65 A contact.

        Water groups are deliberately not recovered wholesale: random mode is
        allowed to sample different guest-water populations.  If a selected
        water group is ever partially present, though, complete its missing H
        atoms by the same conservative checks.
        """
        selected = set(independent_set)
        ordered = list(independent_set)

        for group in self.atom_groups:
            group_atoms = set(group)
            if group_atoms <= selected:
                continue

            should_repair = False
            if self._is_complete_motif_group(group, "N"):
                # Whole-NH4 recovery is handled after cleanup by comparing
                # each sampled structure with the deterministic reference.
                # Adding an omitted N(H)4 group locally is unsafe for SP sites:
                # another orientation of the same centre may already be present
                # and would produce H7N/H8N artefacts.
                should_repair = False
            elif self._is_complete_motif_group(group, "O") and (group_atoms & selected):
                should_repair = True

            if not should_repair:
                continue
            if not self._can_add_motif_group(group_atoms, selected):
                continue

            for atom in group:
                if atom not in selected:
                    selected.add(atom)
                    ordered.append(atom)

        return ordered

    def _selected_element_totals(self, independent_set: List[int]) -> dict[str, int]:
        totals = {}
        for atom in independent_set:
            symbol = self.info.symbols[atom]
            totals[symbol] = totals.get(symbol, 0) + 1
        return totals

    def _parse_expected_element_totals(self) -> dict[str, int] | None:
        """Parse formula_moiety * Z into expected element-count dict.

        Returns None when metadata is unavailable, signalling that the
        stoichiometry filter should be skipped.
        """
        if hasattr(self, "_cached_expected_element_totals"):
            return self._cached_expected_element_totals
        result = self._do_parse_expected_element_totals()
        self._cached_expected_element_totals = result
        return result

    def _do_parse_expected_element_totals(self) -> dict[str, int] | None:
        """Return integer unit-cell totals, retaining decimal occupancies.

        CIF moiety counts such as ``Cl2.5`` are averages over disordered sites;
        those element contributions are combined across fragments before the
        ``Z`` scaling and final rounding.
        """
        fm = self.info.formula_moiety
        z = self.info.z_value
        if not fm or not z:
            return None
        fragments = parse_moiety_string(fm)
        if not fragments:
            return None
        # Decimal element counts (e.g. ``Cl2.5`` or ``Na0.285``) describe
        # disordered occupancy across the formula unit.  Parse and aggregate
        # their contributions before rounding; rounding each fragment first
        # turns ``Cl2.5 + Cl0.5`` into ``2 + 0`` and silently loses atoms.
        # Preserve the historical per-fragment rounding for formulas whose
        # element counts are all integral, since fractional multipliers in
        # legacy CIFs intentionally use that contract.
        fractional_elements = {
            element
            for frag in fragments
            for element, count in frag.composition.items()
            if not _is_integral_count(count)
        }
        totals: dict[str, int] = {}
        # Keep first-seen element order for stable diagnostics and reproducible
        # formula dictionaries while using a set for fractional membership.
        elements = list(
            dict.fromkeys(element for frag in fragments for element in frag.composition)
        )
        for element in elements:
            if element in fractional_elements:
                # A fractional *element count* is an occupancy averaged over
                # equivalent sites.  Combine all occurrences before scaling
                # by Z, otherwise Cl2.5 + Cl0.5 would lose one chlorine.
                raw = sum(
                    frag.multiplier * frag.composition[element]
                    for frag in fragments
                    if element in frag.composition
                )
                totals[element] = int(round(raw * z))
            else:
                # Keep the established contract for fractional fragment
                # multipliers (e.g. 0.04(H96 N24)): each such fragment is
                # rounded to the nearest formula-unit count before Z scaling.
                per_unit = sum(
                    int(round(frag.multiplier * frag.composition[element]))
                    for frag in fragments
                    if element in frag.composition
                )
                totals[element] = per_unit * z
        # Where the unrounded formula times Z is a whole number, that is the
        # count: rounding 0.5(H2 O) per formula unit would lose its O.
        for element in elements:
            exact = z * sum(
                frag.multiplier * frag.composition.get(element, 0.0)
                for frag in fragments
            )
            if _is_integral_count(exact, tolerance=1e-6):
                totals[element] = int(round(exact))
        # Remove elements with zero count (can happen with fractional multipliers)
        totals = {el: c for el, c in totals.items() if c > 0}
        return totals if totals else None

    def _parse_expected_molecule_counts(self) -> dict[str, int] | None:
        """Parse formula_moiety * Z into expected per-molecule formula counts.

        Returns a dict mapping Hill-notation formula (e.g. 'C5FeN6O') to the
        expected number of occurrences in the unit cell, or None if metadata
        is unavailable.

        Uses Hill system ordering (C first, H second, remaining elements
        alphabetically) to match the output of ASE Atoms.get_chemical_formula().
        """
        if hasattr(self, "_cached_expected_molecule_counts"):
            return self._cached_expected_molecule_counts
        result = self._do_parse_expected_molecule_counts()
        self._cached_expected_molecule_counts = result
        return result

    @staticmethod
    def _hill_formula(elem_dict: dict[str, int]) -> str:
        """Build a Hill-notation formula string from an element-count dict.

        Hill system: C first, H second, then remaining elements in
        alphabetical order.  This matches ASE's default
        ``Atoms.get_chemical_formula()`` output.
        """
        if not elem_dict:
            return ""
        ordered: list[str] = []
        # Carbon first, then Hydrogen, then rest alphabetically
        if "C" in elem_dict:
            ordered.append("C")
            if "H" in elem_dict:
                ordered.append("H")
        remaining = sorted(el for el in elem_dict if el not in ordered)
        ordered.extend(remaining)
        parts: list[str] = []
        for el in ordered:
            c = elem_dict[el]
            parts.append(f"{el}{c}" if c > 1 else el)
        return "".join(parts)

    def _do_parse_expected_molecule_counts(self) -> dict[str, int] | None:
        fm = self.info.formula_moiety
        z = self.info.z_value
        if not fm or not z:
            return None
        fragments = parse_moiety_string(fm)
        if not fragments:
            return None
        # A fragment with fractional element counts is a disorder aggregate,
        # not a single molecule formula.  Enforcing per-molecule identities in
        # that case would manufacture strings such as ``Cl2.5`` and reject
        # otherwise valid selections; the global element-total check remains
        # authoritative for these CIFs.
        if any(
            not _is_integral_count(count)
            for frag in fragments
            for count in frag.composition.values()
        ):
            return None

        counts: dict[str, int] = {}
        for frag in fragments:
            # Preserve the existing discrete-fragment contract.  Fractional
            # multipliers are rounded at the fragment level; decimal element
            # counts were handled above by disabling this second-stage check.
            multiplier = int(round(frag.multiplier))
            formula = self._hill_formula(frag.composition)
            if formula:
                counts[formula] = counts.get(formula, 0) + multiplier * z
        return counts if counts else None

    def _is_formula_valid(self, independent_set: List[int]) -> bool:
        """Return True when selected atoms match formula_moiety * Z.

        Two-stage check:
        1. Global element totals must match (fast).
        2. Per-molecule formulas must match the declared moiety composition.
        """
        expected_totals = self._parse_expected_element_totals()
        if not expected_totals:
            return True
        plan = self.substitution_plan
        if plan and plan.solid:
            # Only the elements outside the solid solution have a cell count.
            totals = self._selected_element_totals(independent_set)
            return all(
                totals.get(s, 0) == n
                for s, n in expected_totals.items()
                if s not in plan.solid and s != "H"
            )
        if self._selected_element_totals(independent_set) != expected_totals:
            return False

        # Per-molecule check: reconstruct crystal, get molecule formulas
        expected_molecules = self._parse_expected_molecule_counts()
        if not expected_molecules:
            return True
        try:
            return self._molecule_formulas(independent_set) == expected_molecules
        except Exception:
            logger.debug("Formula validation reconstruction failed", exc_info=True)
            return False

    def _postprocess_independent_set(self, independent_set: List[int]) -> List[int]:
        """Apply the standard disorder-cleanup pipeline to one candidate set."""
        if not self.info.has_disorder:
            # A short contact in an ordered input is not evidence for which
            # atom to delete. Retain the sites and diagnose the contact.
            return list(range(len(self.info.labels)))
        repaired_set = self._repair_motifs_in_set(
            self._restore_full_sites(independent_set)
        )
        completed_set = self._apply_sp_completion(repaired_set)
        completed_set = self._remove_too_close_sp_hydrogens(completed_set)
        cleaned_set = self._remove_orphan_hydrogens(
            self._hydrogens_follow_their_oxygen(completed_set)
        )
        relocated_set = self._relocate_overcoord_sp_hydrogens(cleaned_set)
        filled_set = fill_shared_positions(self, relocated_set)
        heavy_set = thin_vacancies(self, complete_ligands(self, filled_set))
        completed, shared = surplus_hydrogens(
            self, complete_hydrogens(self, heavy_set)
        )
        if shared:
            self._sharing_h[frozenset(completed)] = frozenset(shared)
        if self._entities:
            completed = substitution.follow(self._followers, completed)
            gone = substitution.displaced_hydrogens(
                self.info, self.lattice, self._entities, completed
            )
            completed = [i for i in completed if i not in gone]
        # A row of occupancy zero is in no configuration.
        return [i for i in completed if self.info.occupancies[i] > 0]

    def _restore_full_sites(self, independent_set: List[int]) -> List[int]:
        """Return the fully occupied sites a whole-group choice took along.

        A group that holds a metal at half occupancy and its full ligands is
        rejected as one, but a full site nothing kept excludes belongs to
        every configuration.
        """
        chosen = set(independent_set)
        restored = []
        for atom, occupancy in enumerate(self.info.occupancies):
            if occupancy < 0.999 or atom in chosen or not self.graph.has_node(atom):
                continue
            if chosen.isdisjoint(self.graph.neighbors(atom)):
                chosen.add(atom)
                restored.append(atom)
        return [*independent_set, *restored]

    def _selected_complete_motif_count(
        self, independent_set: List[int], center_symbol: str
    ) -> int:
        selected = set(independent_set)
        count = 0
        for group in self.atom_groups:
            if (
                self._is_complete_motif_group(group, center_symbol)
                and set(group) <= selected
            ):
                count += 1
        return count

    def _ammonium_count(self, independent_set: List[int]) -> int:
        """Return the number of NH4 molecules in the ordered structure."""
        return self._molecule_formulas(independent_set).get("H4N", 0)

    def _has_too_close_contact(
        self, independent_set: List[int], threshold: float = DISORDER_CONFIG["MIN_REPLICA_CONTACT_A"]
    ) -> bool:
        atoms = list(independent_set)
        if len(atoms) < 2:
            return False

        frac = self.info.frac_coords[atoms]
        first, second = np.triu_indices(len(atoms), 1)
        distances = self._distances_within(frac[first] - frac[second], threshold)
        return bool(np.any(distances < threshold))

    def _apply_sp_completion(self, independent_set: List[int]) -> List[int]:
        """
        Complete negative-PART fragments that straddle a special position.

        The graph builder records conformer pairs where most same-label atoms
        nearly overlap a symmetry mate.  MWIS either keeps one half or both
        halves.  One conformer keeps its sites, its mate's overlapping sites
        are dropped and the mate's other sites complete the molecule.  A site
        keeps its listed position: the mean of two images is a position the
        CIF does not describe, and it collapses a fragment tilted out of the
        mirror onto it.  The one exception is ``_bridge_torn_atoms``.
        """
        pairs = self.graph.graph.get("sp_completion_pairs", [])
        if not pairs:
            return independent_set

        selected = set(independent_set)
        ordered = list(independent_set)
        mate_of: dict[int, int] = {}

        for raw_a, raw_b in pairs:
            conf_a = set(raw_a)
            conf_b = set(raw_b)
            hit_a = selected & conf_a
            hit_b = selected & conf_b
            if not hit_a and not hit_b:
                continue

            if len(hit_b) > len(hit_a):
                kept, partner = conf_b, conf_a
            else:
                kept, partner = conf_a, conf_b

            replaced_partners = set()
            for kept_atom in sorted(kept):
                if kept_atom not in selected:
                    continue
                best_atom = None
                best_dist = np.inf
                kept_root = self._root_label(kept_atom)
                for partner_atom in partner:
                    if self._root_label(partner_atom) != kept_root:
                        continue
                    dist = self._minimum_image_distance(kept_atom, partner_atom)
                    if dist < best_dist:
                        best_dist = dist
                        best_atom = partner_atom
                if (
                    best_atom is None
                    or best_dist >= DISORDER_CONFIG["SP_COMPLETION_MATCH_DISTANCE"]
                ):
                    continue

                replaced_partners.add(best_atom)
                mate_of[kept_atom] = best_atom

            for partner_atom in sorted(replaced_partners):
                selected.discard(partner_atom)

            stray = self._left_with_replaced_parent(partner, replaced_partners, kept)
            selected -= stray
            for partner_atom in sorted(partner - replaced_partners - stray):
                if partner_atom not in selected:
                    selected.add(partner_atom)
                    ordered.append(partner_atom)

        self._bridge_torn_atoms(selected, mate_of)
        return [atom for atom in ordered if atom in selected]

    def _bridge_torn_atoms(self, selected: set, mate_of: dict) -> None:
        """Set an atom that no listed position can hold midway to its image.

        Such an atom bridges two images of one site (ipso C between mirrored
        ring carbons) and neither it nor its image has the listed length to
        both, so the input cannot give the molecule.  The listed positions
        would leave one of the two bonds far shorter than the other; midway is
        the only compromise, and ``geometry_findings`` reports it.
        """
        if self._input_frac is None:
            self._input_frac = self.info.frac_coords.copy()
        listed = listed_geometry(self.info, self.lattice)
        if listed is None:
            return
        rows = self.info.asym_id
        tolerance = DISORDER_GROUPING_CONFIG["ORIENTATION_TOLERANCE_A"]

        def apart(position, atom) -> float:
            delta = self._mic_fractional(self._input_frac[atom] - position)
            return float(np.linalg.norm(delta @ self.lattice))

        for atom, mate in sorted(mate_of.items()):
            if atom not in selected:
                continue
            here, there = self._input_frac[atom], self._input_frac[mate]
            for row in listed.neighbours.get(rows[atom], ()):
                length = listed.bonds[rows[atom], row]
                both = [
                    i
                    for i in selected
                    if rows[i] == row
                    and self._bond_threshold(atom, i) >= apart(here, i)
                ]
                if len(both) != 2 or any(
                    all(abs(apart(site, i) - length) <= tolerance for i in both)
                    for site in (here, there)
                ):
                    continue
                middle = here + 0.5 * self._mic_fractional(there - here)
                self.info.frac_coords[atom] = self._wrap_periodic(middle)
                break

    def _left_with_replaced_parent(
        self, partner: set, replaced: set, kept: set
    ) -> set:
        """Hydrogens of ``partner`` that went out with their parent atom.

        Where a parent is replaced by the kept image of its site, its hydrogen
        completes the molecule only if it fits that image as it fitted the
        parent.  A hydrogen off the mirror does not (the second CH2 hydrogen of
        the other orientation).
        """
        symbols = self.info.symbols
        heavy = [a for a in partner if symbols[a] not in ("H", "D")]
        if not heavy:
            return set()
        tolerance = DISORDER_GROUPING_CONFIG["ORIENTATION_TOLERANCE_A"]
        stray = set()
        for h_atom in partner - replaced:
            if symbols[h_atom] not in ("H", "D"):
                continue
            parent = min(heavy, key=lambda a: self._minimum_image_distance(h_atom, a))
            if parent not in replaced:
                continue
            length = self._minimum_image_distance(h_atom, parent)
            root = self._root_label(parent)
            if not any(
                self._root_label(a) == root
                and abs(self._minimum_image_distance(h_atom, a) - length) <= tolerance
                for a in kept
            ):
                stray.add(h_atom)
        return stray

    def _remove_too_close_sp_hydrogens(self, independent_set: List[int]) -> List[int]:
        if not self.graph.graph.get("sp_completion_pairs"):
            return independent_set

        selected = set(independent_set)
        to_remove = set()
        heavy_atoms = [a for a in selected if self.info.symbols[a] not in ("H", "D")]
        for h_atom in [a for a in selected if self.info.symbols[a] in ("H", "D")]:
            distances = self._minimum_image_distances(h_atom, heavy_atoms)
            if np.any(distances < DISORDER_CONFIG["SP_COMPLETION_TOO_CLOSE_H_DISTANCE"]):
                to_remove.add(h_atom)

        if to_remove:
            logger.debug(
                "Removing %d SP-completion H atom(s) too close to heavy atoms: %s",
                len(to_remove),
                sorted(to_remove),
            )
        return [atom for atom in independent_set if atom not in to_remove]

    def _relocate_overcoord_sp_hydrogens(self, independent_set: List[int]) -> List[int]:
        if not self.graph.graph.get("sp_completion_pairs"):
            return independent_set

        selected = set(independent_set)
        max_coord = {"C": 4, "N": 4, "O": 3}

        for carbon in sorted(a for a in selected if self.info.symbols[a] == "C"):
            neighbors = self._bonded_neighbors(carbon, selected)
            if len(neighbors) <= max_coord["C"]:
                continue

            h_neighbors = [n for n in neighbors if self.info.symbols[n] in ("H", "D")]
            if not h_neighbors:
                continue

            undercoord_carbons = []
            for candidate in selected:
                if candidate == carbon or self.info.symbols[candidate] != "C":
                    continue
                cand_neighbors = self._bonded_neighbors(candidate, selected)
                if len(cand_neighbors) >= max_coord["C"]:
                    continue
                undercoord_carbons.append(candidate)

            moved = False
            for h_atom in sorted(
                h_neighbors,
                key=lambda h: self._minimum_image_distance(carbon, h),
                reverse=True,
            ):
                targets = [
                    c
                    for c in undercoord_carbons
                    if (
                        self._minimum_image_distance(h_atom, c)
                        < DISORDER_CONFIG["SP_COMPLETION_UNDERCOORD_H_SEARCH"]
                    )
                ]
                if not targets:
                    continue
                target = min(
                    targets,
                    key=lambda c: self._minimum_image_distance(h_atom, c),
                )
                self._place_h_away_from_anchor_neighbors(h_atom, target, selected)
                moved = True
                break

            if moved:
                logger.debug(
                    "Relocated an SP-completion H from over-coordinated C%d",
                    carbon,
                )

        return independent_set

    def solve(
        self,
        num_structures: Optional[int] = None,
        method: str = "optimal",
        random_seed: Optional[int] = None,
        return_kept_indices: bool = False,
        strict_formula: bool = False,
        *,
        symmetry_audit: bool = True,
        symmetry_consistent: bool = False,
        report_unresolved: bool = True,
        _decision_enumerator=None,
    ) -> List[MolecularCrystal] | List[Tuple[MolecularCrystal, List[int]]]:
        """
        Solve the disorder problem and generate ordered structures using Group-Based approach.

        Parameters:
        -----------
        num_structures : int, optional
            Number of structures to generate for 'random', and a top-N cap
            for 'enumerate' when positive.  For direct solver use, None keeps
            enumerate mode exhaustive and random mode defaults to one.
        method : str
            'optimal' for the single greedy MWIS structure, 'random' for
            occupancy-weighted sampling across PART/SP alternatives, and
            'enumerate' for Cartesian enumeration of those alternatives.
            ``optimal`` returns one occupancy-favoured packing and may lower
            the detected space group below the parent group when a mirror or
            other operation relates exclusive disorder components.
        random_seed : int, optional
            Seed for 'random' mode; None draws one from system entropy.  It is
            recorded in ``DisorderProvenance``.  Has no effect for 'optimal'
            or 'enumerate'.
        return_kept_indices : bool, optional
            When True, return ``(crystal, kept_indices)`` tuples where
            ``kept_indices`` are indices into ``DisorderInfo`` arrays after
            all SP-completion / orphan-H cleanup passes.

        strict_formula : bool, optional
            Require parseable formula moiety and Z and reject results if no
            candidate matches. Defaults to False for backwards compatibility.
        symmetry_audit : bool, optional
            Attach a parent-symmetry audit to each replica's
            ``DisorderProvenance``. Default True.
        symmetry_consistent : bool, optional
            Keep only candidates that close under every parent operation.
            Default False. When True and no candidate closes, raise
            ``ValueError``.
        report_unresolved : bool, optional
            Issue :class:`~.diagnostics.UnresolvedDisorderWarning` and add
            provenance notes when a returned replica contradicts the declared
            formula or holds part of an alternative.  Default True; a caller
            that solves only part of a structure turns it off.
        _decision_enumerator : callable, optional
            Private hook of the experimental decision model
            (:mod:`molcrys_kit.analysis.disorder.decisions`).  Only read for
            ``method='enumerate'``: ``_decision_enumerator(solver,
            num_structures)`` supplies the candidate atom sets in place of
            ``_solve_enumerate``.  Every later step is unchanged, and the
            fate of each candidate is recorded on ``_decision_trace``.

        Returns:
        --------
        List[MolecularCrystal] or List[Tuple[MolecularCrystal, List[int]]]
            List of ordered molecular crystal structures, optionally paired
            with the selected source atom indices.

        Notes:
        ------
        When ``formula_moiety`` and ``z_value`` are available in the CIF
        metadata, a post-processing stoichiometry filter rejects candidate
        solutions whose element totals or per-molecule formulas do not match
        the declared composition.  'random' mode applies it while drawing, see
        :meth:`_solve_random`.

        ``coupled=True`` locks symmetry-expanded copies of one labelled
        assembly (and legacy motif merge) to the same PART/orientation
        choice.  It does **not** couple distinct assemblies, distinct ASU
        sites that only share a local group number, or components that are
        only approximate images of each other under the parent group.
        """
        # Initialize atom groups (Identify Rigid Bodies)
        self.atom_groups = []
        self._identify_atom_groups()

        # Ensure graph has occupancy weights
        for node in self.graph.nodes():
            if "occupancy" not in self.graph.nodes[node]:
                atom_idx = node
                if atom_idx < len(self.info.occupancies):
                    self.graph.nodes[node]["occupancy"] = self.info.occupancies[
                        atom_idx
                    ]

        # The public ``enumerate`` returns cleaned, distinct states.
        self._keeps_assignment = _decision_enumerator is not None
        states = None
        if method == "optimal":
            # [FIX] Do NOT apply stoichiometry constraints.
            # Rely strictly on the Exclusion Graph + MWIS (Max Weight Independent Set).
            # This matches 'main' branch logic but with added benefit of Rigid Body groups.

            selected = self._max_weight_independent_set_by_groups(
                graph=self.graph, weight_attr="occupancy"
            )
            if not holds_counts(self, selected):
                # Sets the balanced selection every mode starts from.
                self._build_decision_alternatives()
                balanced = self._reference_independent_set
                if balanced != sorted(selected):
                    selected = balanced
            independent_sets = [self._representative(selected)]

        elif method == "random":
            count = max(1, num_structures or 1)
            seed = resolve_random_seed(random_seed)
            chosen = self._solve_random(
                count,
                seed,
                strict_formula=strict_formula,
                symmetry_consistent=symmetry_consistent,
                report_unresolved=report_unresolved,
            )
            return self._emit_replicas(
                [(kept, coords) for kept, coords, _audit in chosen],
                method,
                symmetry_audit=symmetry_audit,
                audits={tuple(int(i) for i in k): a for k, _c, a in chosen},
                return_kept_indices=return_kept_indices,
                report_unresolved=report_unresolved,
                random_record={"random_seed": seed, "requested_count": count},
            )

        elif method == "enumerate" and _decision_enumerator is None:
            states = self._enumerate_states(
                num_structures, report_unresolved=report_unresolved
            )

        elif method == "enumerate":
            independent_sets = _decision_enumerator(self, num_structures)
        else:
            raise ValueError(
                f"Unknown method: {method}. Use 'optimal', 'random', or 'enumerate'"
            )

        # Post-process: remove orphan H/D atoms that lack bonded heavy-atom
        # partners in the survived set.  This fixes cross-asym-id water
        # disorder (e.g., MAF-4) where O and H are clustered independently.
        coords_of: dict[tuple[int, ...], np.ndarray] = {}
        input_coords = self.info.frac_coords.copy()
        if states is None:
            cleaned_sets = []
            for independent_set in independent_sets:
                cleaned_sets.append(self._postprocess_independent_set(independent_set))
        else:
            cleaned_sets = [kept for kept, _coords, _bad in states]
            coords_of = {tuple(kept): coords for kept, coords, _bad in states}

        if method == "optimal" and report_unresolved and not symmetry_consistent:
            solved = whole_cell.improve(
                self,
                self._composition_check(),
                [(cleaned_sets[0], self.info.frac_coords.copy())],
                input_coords,
                # Only ``random`` and ``enumerate`` look for split centres.
                split=False,
            )
            if solved:
                kept, coords = solved[0]
                cleaned_sets = [kept]
                self.info.frac_coords = coords

        # Decision-model bookkeeping only: snapshots of the candidate list at
        # each filter, compared by object identity.  Never read by the solver.
        decision_trace = None
        if _decision_enumerator is not None and method == "enumerate":
            decision_trace = {"postprocessed": list(cleaned_sets)}

        # --- Formula-based stoichiometry filter ---
        if strict_formula and not (
            self.info.formula_moiety
            and self.info.z_value
            and self._parse_expected_element_totals()
        ):
            raise ValueError(
                "Strict formula validation requires a parseable formula moiety and Z; "
                "verify the declared composition before ordering."
            )
        if strict_formula and not cleaned_sets:
            raise ValueError(
                "No ordered candidates were generated for formula validation."
            )
        if cleaned_sets and self.info.formula_moiety and self.info.z_value:
            expected = self._parse_expected_element_totals()
            if expected:
                if states is None:
                    valid = [s for s in cleaned_sets if self._is_formula_valid(s)]
                else:  # ranked already, each on its own coordinates
                    valid = [kept for kept, _coords, bad in states if not bad]
                if valid:
                    cleaned_sets = valid
                else:
                    message = (
                        "No ordered candidate matches the declared formula moiety and Z; "
                        "the input formula or disorder metadata may be incomplete or incorrect."
                    )
                    if strict_formula:
                        raise ValueError(message)
                    logger.warning("%s Returning unvalidated candidates.", message)

        if decision_trace is not None:
            decision_trace["formula_filtered"] = list(cleaned_sets)


        audits_by_candidate: dict[tuple[int, ...], object] = {}
        if symmetry_consistent and cleaned_sets:
            base_coords = self.info.frac_coords
            paired = []
            for candidate in cleaned_sets:
                self.info.frac_coords = coords_of.get(tuple(candidate), base_coords)
                audit = audit_parent_symmetry(self.info, candidate, self.lattice)
                paired.append((candidate, audit))
            self.info.frac_coords = base_coords
            audits_by_candidate = {
                tuple(int(index) for index in candidate): audit
                for candidate, audit in paired
            }
            audits = [audit for _candidate, audit in paired]
            statuses = [audit.respects_parent_group for audit in audits]
            consistent = [
                candidate
                for candidate, status in zip(cleaned_sets, statuses)
                if status is True
            ]
            if not consistent:
                notes = [
                    note
                    for audit in audits
                    for note in audit.notes
                    if "not assessed" in note
                ]
                raise ValueError(_symmetry_consistent_failure(statuses, notes))
            n_unknown = sum(status is None for status in statuses)
            if n_unknown:
                logger.warning(
                    "symmetry_consistent kept %s assessed parent-closed "
                    "candidate(s) and dropped %s unassessed candidate(s). "
                    "An unassessed metric was not treated as a proved failure.",
                    len(consistent),
                    n_unknown,
                )
            cleaned_sets = consistent

        if decision_trace is not None:
            decision_trace["symmetry_filtered"] = list(cleaned_sets)

        if cleaned_sets and method == "enumerate" and states is None:
            # Decision model only: ``_collect`` rejects the repeated entries.
            reference_set = cleaned_sets[0]
            reference_totals = self._selected_element_totals(reference_set)
            stabilised_sets = [reference_set]
            for cleaned_set in cleaned_sets[1:]:
                differs = self._selected_element_totals(cleaned_set) != reference_totals
                stabilised_sets.append(reference_set if differs else cleaned_set)
            cleaned_sets = stabilised_sets

        if decision_trace is not None:
            decision_trace["final"] = list(cleaned_sets)
            self._decision_trace = decision_trace

        shortfall = []
        if (
            states is not None
            and method == "enumerate"
            and num_structures
            and 0 < len(cleaned_sets) < num_structures
        ):
            shortfall.append(
                f"{len(cleaned_sets)} of the {num_structures} requested enumerate "
                "replicas returned: no further distinct structure of this "
                "composition and consistency was found."
            )

        return self._emit_replicas(
            [(s, coords_of.get(tuple(s))) for s in cleaned_sets],
            method,
            symmetry_audit=symmetry_audit,
            audits=audits_by_candidate,
            return_kept_indices=return_kept_indices,
            report_unresolved=report_unresolved,
            shortfall=shortfall,
        )

    def _warn_unresolved(
        self, per_replica, notes, stacklevel: int = 4, geometry=()
    ) -> None:
        """One warning per category for everything a user has to check.

        Wrong geometry, a wrong composition and a CIF that contradicts itself
        are told apart by their classes.
        """
        if any(geometry):
            warnings.warn(
                summarise(self.info, list(geometry)),
                ReplicaGeometryWarning,
                stacklevel=stacklevel,
            )
        ours = [[f for f in r if f["cause"] == "resolver"] for r in per_replica]
        theirs = [[f for f in r if f["cause"] != "resolver"] for r in per_replica]
        if any(theirs):
            warnings.warn(
                summarise(self.info, theirs)
                + " The split cannot be verified against these; inspect the replica.",
                ReplicaInputWarning,
                stacklevel=stacklevel,
            )
        if any(ours):
            category = ReplicaCompositionWarning
            notes = [summarise(self.info, ours), *notes]
        else:
            category = UnresolvedDisorderWarning
        if notes:
            # By default three frames up is the caller of the public entry point.
            warnings.warn(" ".join(notes), category, stacklevel=stacklevel)

    def _record_findings(self, crystal, findings, notes=(), geometry=()) -> None:
        """Store what a check found on the replica's provenance."""
        if findings or geometry:
            notes = [summarise(self.info, [[*findings, *geometry]]), *notes]
        provenance = crystal.disorder_provenance
        crystal.disorder_provenance = replace(
            provenance,
            notes=(*provenance.notes, *notes),
            composition_findings=tuple(findings),
            geometry_findings=tuple(geometry),
        )

    def _composition_findings(self, check, independent_set, crystal) -> list[dict]:
        findings = check.findings(independent_set, final=True)
        findings += check.mixed_findings(independent_set)
        # Where the formula and the occupancies already disagree, molecules
        # that follow the occupancies are not a second fault.
        if not any(
            f["cause"] in (DISAGREEMENT, INCOMPLETE) and f.get("element") != "H"
            for f in findings
        ):
            findings += check.molecule_findings(crystal)
            findings += check.hydrogen_findings(crystal)
        if self._entities:
            stated = self._parse_expected_element_totals() or {}
            said = any(f.get("element") == "H" for f in findings)
            findings += substitution.input_findings(
                self.info,
                self.lattice,
                self._entities,
                None if said else stated.get("H"),
            )
        short = self.graph.graph.get("incomplete_centres", ())
        if short:
            # Molecules cannot be expected to match when atoms are missing.
            for finding in findings:
                if finding["check"] in ("molecule", "hydrogen"):
                    finding["cause"] = INCOMPLETE
            site, total = short[0]
            findings.append(
                {
                    "check": "incomplete",
                    "cause": INCOMPLETE,
                    "atoms": [str(self.info.labels[site])],
                    "count": len(short),
                    "expected": round(float(total), 2),
                }
            )
        # Say where the conflicts themselves rule a row out.  It explains
        # another fault; on its own an occupancy may just round that way.
        if any(f["cause"] == RESOLVER for f in findings):
            rows = whole_cell.graph_shortfall(self)
            if rows:
                label, kept, floor = max(rows, key=lambda r: r[2] - r[1])
                findings.append(
                    {
                        "check": "graph",
                        "cause": RESOLVER,
                        "atoms": [label],
                        "count": len(rows),
                        "found": kept,
                        "expected": floor,
                    }
                )
        return findings

    def _mixed_places(self, kept) -> list[str]:
        """:func:`~.units.mixed_places`, leaving out the positions of a solid
        solution, each of which is filled on its own."""
        plan = self.substitution_plan
        alone = {i for place in plan.positions for i in place} if plan else set()
        return mixed_places(self.graph, self.info, kept, alone)

    def _unresolved_notes(
        self, independent_set: List[int], method: str = "optimal"
    ) -> list[str]:
        """Disordered places of one replica that hold part of an alternative."""
        mixed = self._mixed_places(independent_set)
        plan = self.substitution_plan
        notes = (
            substitution.replica_notes(
                self.info, self._entities, plan, independent_set, method
            )
            if plan
            else []
        )
        if not mixed:
            return notes
        return notes + [
            f"The replica holds a part or a mixture of alternatives at "
            f"{len(mixed)} disordered place(s), e.g. near site {mixed[0]}; "
            "molecules there may be incomplete."
        ]

    def _composition_check(self) -> "CompositionCheck":
        """The check at the current positions, built once for each set."""
        coords = self.info.frac_coords
        kept = self.__dict__.get("_check_at")
        if kept is None or not np.array_equal(kept[0], coords):
            kept = self._check_at = (np.array(coords), CompositionCheck(self))
        return kept[1]

    def _emit_replicas(
        self,
        candidates: list,
        method: str,
        *,
        symmetry_audit: bool,
        audits: dict,
        return_kept_indices: bool,
        report_unresolved: bool,
        random_record: Optional[dict] = None,
        shortfall: list = (),
    ) -> list:
        """Reconstruct the replicas, check them against the CIF, warn once.

        ``candidates`` pairs each site list with the coordinates it was cleaned
        to, or ``None`` for the current ones.  ``random_record`` is the seed and
        requested count of ``method='random'``.
        """
        from .diagnostics import check_valence_completeness

        check = self._composition_check() if report_unresolved and candidates else None
        base_coords = self.info.frac_coords
        crystals = []
        unresolved: dict[str, None] = {}
        per_replica: list[list[dict]] = []
        geometry: list[list[dict]] = []
        listed = listed_geometry(self.info, self.lattice) if check else None
        loud, quiet = [], []  # what the whole-cell program could not do
        for index, (independent_set, coords) in enumerate(candidates):
            self.info.frac_coords = base_coords if coords is None else coords
            provenance = self._build_provenance(
                independent_set,
                method,
                symmetry_audit=symmetry_audit,
                prepared_audit=audits.get(tuple(int(i) for i in independent_set)),
            )
            if random_record is not None:
                provenance = replace(provenance, replica_index=index, **random_record)
            crystal = self._reconstruct_crystal(
                independent_set, disorder_provenance=provenance
            )
            if report_unresolved:
                findings = self._composition_findings(check, independent_set, crystal)
                distorted = geometry_findings(
                    self.info, self.lattice, listed, base_coords, independent_set
                )
                distorted += connectivity_findings(
                    self.info, self.lattice, self.info.frac_coords, independent_set
                )
                contacts = final_contacts(self.info, self.lattice, independent_set)
                if contacts:
                    distorted = contacts + [f for f in distorted if f["check"] != "overlap"]
                per_replica.append(findings)
                geometry.append(distorted)
                for known, new in zip((loud, quiet), whole_cell.notes(self)):
                    known.extend(new)
                notes = [
                    *self._unresolved_notes(independent_set, method),
                    *shortfall,
                    *loud,
                ]
                unresolved.update(dict.fromkeys(notes))
                self._record_findings(crystal, findings, [*notes, *quiet], distorted)
            for issue in check_valence_completeness(crystal, self.info):
                logger.warning("Valence-completeness check: %s", issue)
            if return_kept_indices:
                crystals.append((crystal, list(independent_set)))
            else:
                crystals.append(crystal)
        self.info.frac_coords = base_coords
        self._warn_unresolved(
            per_replica, list(unresolved), stacklevel=5, geometry=geometry
        )
        return crystals

    def _random_independent_set(
        self, rng: Optional[_random_module.Random] = None
    ) -> List[int]:
        """
        Fallback: Generate a random independent set using a randomized greedy algorithm.
        """
        if rng is None:
            rng = _random_module.Random()
        nodes = list(self.graph.nodes())
        rng.shuffle(nodes)
        independent_set = []
        for node in nodes:
            connected_to_set = False
            for selected_node in independent_set:
                if self.graph.has_edge(node, selected_node):
                    connected_to_set = True
                    break
            if not connected_to_set:
                independent_set.append(node)
        return independent_set

    def _listed_water_h(self, oxygens, cutoff: float) -> dict[int, int]:
        """H sites the input lists at each of ``oxygens``."""
        hydrogens = [i for i, s in enumerate(self.info.symbols) if s in ("H", "D")]
        if not hydrogens:
            return dict.fromkeys(oxygens, 0)
        return {
            i: int(np.sum(self._minimum_image_distances(i, hydrogens) < cutoff))
            for i in oxygens
        }

    def _hydrogens_of_every_configuration(self) -> set[int]:
        """Fully occupied H that no choice of alternatives can leave without
        a carrier: a hydride on a metal, or an H on a fully occupied atom."""
        info = self.info
        heavy = [i for i, s in enumerate(info.symbols) if s not in ("H", "D")]
        kept = set()
        for i, (symbol, occupancy) in enumerate(zip(info.symbols, info.occupancies)):
            if symbol not in ("H", "D") or occupancy < 0.999:
                continue
            distances = self._minimum_image_distances(i, heavy)
            near = [
                j
                for j, d in zip(heavy, distances)
                if d < DISORDER_CONFIG["ORPHAN_H_BOND_CUTOFF"]
            ]
            if near:
                if all(info.occupancies[j] >= 0.999 for j in near):
                    kept.add(i)
            elif any(
                is_metal_element(info.symbols[j]) and d < self._bond_threshold(i, j)
                for j, d in zip(heavy, distances)
            ):
                kept.add(i)
        return kept

    def _hydrogens_follow_their_oxygen(self, selected: List[int]) -> List[int]:
        """Move a chosen H image that has no carrier to a chosen O lacking it.

        Symmetry images of one H row are chosen apart from the images of its
        O, so a partly occupied water can be left with its H on an empty site.
        """
        info = self.info
        cutoff = DISORDER_CONFIG["WATER_O_H_CUTOFF"]
        partial = [
            i
            for i, o in enumerate(info.occupancies)
            if o < 0.999 and info.symbols[i] == "O"
        ]
        chosen = set(selected)
        waters = [i for i in partial if i in chosen]
        if not waters:
            return selected
        listed = self._listed_water_h(partial, cutoff)
        hydrogens = [i for i, s in enumerate(info.symbols) if s in ("H", "D")]
        heavy = [i for i in chosen if info.symbols[i] not in ("H", "D")]
        if not hydrogens or not any(listed[i] for i in waters):
            return selected

        def near(i, others, reach):
            distances = self._minimum_image_distances(i, others)
            return [j for j, d in zip(others, distances) if d < reach]

        stray: dict[int, list[int]] = {}
        for h in sorted(chosen.intersection(hydrogens)):
            if info.occupancies[h] < 0.999 and not near(h, heavy, cutoff):
                stray.setdefault(info.asym_id[h], []).append(h)
        for o in waters:
            here = near(o, hydrogens, cutoff)
            lacking = min(2, listed[o]) - len(chosen.intersection(here))
            for h in here:
                if lacking <= 0:
                    break
                spare = stray.get(info.asym_id[h])
                held = list(chosen.intersection(hydrogens))
                if h in chosen or not spare or near(h, held, 1.0):
                    continue
                chosen.discard(spare.pop())
                chosen.add(h)
                lacking -= 1
        return [*[i for i in selected if i in chosen], *sorted(chosen - set(selected))]

    def _remove_orphan_hydrogens(self, independent_set: List[int]) -> List[int]:
        """
        Remove chemically impossible fragments from the independent set.

        Pass 1 — Orphan H: Remove H/D atoms that lack a bonded heavy-atom
        partner within the survived set.  In structures like MAF-4, water O
        and H have different asym_ids and are resolved independently by the
        SP conflict clustering.  An isolated H atom is chemically impossible.

        Pass 2 — Incomplete water: Remove partial-occupancy O atoms (water O)
        that, after Pass 1, still have fewer than 2 bonded H in the survived
        set.  A water molecule by definition has 2 H atoms; an O with only 1
        bonded H (HO fragment) is an artefact of independent O/H resolution.
        We identify "water O" as: partial occupancy AND no bonded C/N/S/P
        heavy atom in the full structure (connectivity-based, not just
        survived set).  When a water O is incomplete we remove the O AND all
        H within O_H_SWEEP_CUTOFF of it that are in the survived set — those
        H belong to this water site and have nowhere valid to go.

        The check uses a generous bond-length cutoff (1.4 Å) to catch
        both standard O-H (~0.96 Å) and the short crystallographic
        H positions (~0.75 Å from X-ray refinement).  The sweep cutoff
        (2.0 Å) is wider to also catch H copies that the random solver
        picked from a nearby but slightly different position.
        """
        from ...constants.config import DISORDER_CONFIG

        H_BOND_CUTOFF = DISORDER_CONFIG["ORPHAN_H_BOND_CUTOFF"]
        O_H_CUTOFF = DISORDER_CONFIG["WATER_O_H_CUTOFF"]
        O_H_SWEEP_CUTOFF = DISORDER_CONFIG["WATER_O_H_SWEEP_CUTOFF"]
        HEAVY_BOND_CUTOFF = DISORDER_CONFIG["WATER_O_HEAVY_BOND_CUTOFF"]

        # Pre-compute O-coordination in the FULL structure (not just survived),
        # to identify "water O": partial-occ O bonded ONLY to H (and other O).
        # Any O bonded to C, N, S, P, Cl, or any metal is NOT water O.
        n_atoms_total = len(self.info.labels)

        # Symbols that, if bonded to O, mean the O is NOT water
        non_water_O_neighbors = {
            s for s in set(self.info.symbols) if s not in ("H", "D", "O")
        }

        # Build boolean mask of "potentially disqualifying" atoms
        disq_mask = np.array(
            [s in non_water_O_neighbors for s in self.info.symbols], dtype=bool
        )
        disq_indices = np.where(disq_mask)[0]

        # Candidate partial-occ O atoms
        partial_O_indices = [
            i
            for i in range(n_atoms_total)
            if (self.info.symbols[i] == "O" and self.info.occupancies[i] < 1.0)
        ]

        is_water_O = {}
        if partial_O_indices and len(disq_indices) > 0:
            # Vectorized PBC distance: partial_O × disqualifying_atoms
            o_frac = self.info.frac_coords[partial_O_indices]  # (n_o, 3)
            d_frac = self.info.frac_coords[disq_indices]  # (n_d, 3)
            diff = o_frac[:, None, :] - d_frac[None, :, :]  # (n_o, n_d, 3)
            diff = self._mic_fractional(diff)
            cart = np.einsum("nij,jk->nik", diff, self.lattice)  # (n_o, n_d, 3)
            dists_o_d = np.linalg.norm(cart, axis=2)  # (n_o, n_d)

            for oi, i in enumerate(partial_O_indices):
                bonded_non_water = bool(np.any(dists_o_d[oi] < HEAVY_BOND_CUTOFF))
                is_water_O[i] = not bonded_non_water
        else:
            for i in partial_O_indices:
                is_water_O[i] = True  # no disqualifying atoms → all are water O

        listed_h = self._listed_water_h(partial_O_indices, O_H_CUTOFF)
        kept_h = self._hydrogens_of_every_configuration()

        def _do_pass(ind_set):
            """One round of orphan-H removal + incomplete-water removal."""
            survived = list(ind_set)
            if not survived:
                return survived

            surv_set = set(survived)

            # --- Pass 1: orphan H ---
            h_atoms = [a for a in survived if self.info.symbols[a] in ("H", "D")]
            hvy_atoms = [a for a in survived if self.info.symbols[a] not in ("H", "D")]

            if h_atoms and hvy_atoms:
                h_frac = self.info.frac_coords[h_atoms]
                hvy_frac = self.info.frac_coords[hvy_atoms]
                dists_h_hvy = self._distances_within(
                    h_frac[:, None, :] - hvy_frac[None, :, :],
                    H_BOND_CUTOFF,
                )

                orphan_H = set()
                for hi, h_idx in enumerate(h_atoms):
                    if np.min(dists_h_hvy[hi]) > H_BOND_CUTOFF:
                        orphan_H.add(h_idx)
                if orphan_H:
                    logger.debug(
                        "Removing %d orphan H/D atom(s) with no heavy-atom "
                        "partner within %.2f Å: indices %s",
                        len(orphan_H),
                        H_BOND_CUTOFF,
                        sorted(orphan_H),
                    )
                surv_set -= orphan_H - kept_h

            # --- Pass 2: incomplete water O ---
            # For each surviving water O, count bonded H in survived set.
            # Water O needs exactly 2 H.  If < 2, remove it.  We also remove
            # any H within O_H_SWEEP_CUTOFF that have NO other surviving heavy
            # atom within H_BOND_CUTOFF — i.e., H that are exclusively bonded
            # to this incomplete O and would become orphans anyway.
            o_atoms = [
                a
                for a in surv_set
                if self.info.symbols[a] == "O" and is_water_O.get(a, False)
            ]
            h_atoms2 = [a for a in surv_set if self.info.symbols[a] in ("H", "D")]

            if o_atoms and h_atoms2:
                o_frac = self.info.frac_coords[o_atoms]
                h_frac2 = self.info.frac_coords[h_atoms2]
                dists_o_h = self._distances_within(
                    o_frac[:, None, :] - h_frac2[None, :, :],
                    max(O_H_CUTOFF, O_H_SWEEP_CUTOFF),
                )

                # Also compute H-to-all-heavy distances to check if H has
                # another heavy anchor besides the incomplete O
                hvy_in_surv = [
                    a for a in surv_set if self.info.symbols[a] not in ("H", "D")
                ]
                if hvy_in_surv:
                    h_frac3 = self.info.frac_coords[h_atoms2]
                    hvy_frac3 = self.info.frac_coords[hvy_in_surv]
                    dists_h_hvy3 = self._distances_within(
                        h_frac3[:, None, :] - hvy_frac3[None, :, :],
                        H_BOND_CUTOFF,
                    )
                else:
                    dists_h_hvy3 = None

                incomplete_O = set()
                h_to_remove = set()
                # O the replica holds beyond the occupancy sum.
                spare_O = sum(
                    self.info.symbols[a] == "O" for a in surv_set
                ) - sum(
                    occ
                    for s, occ in zip(self.info.symbols, self.info.occupancies)
                    if s == "O"
                )
                order = sorted(
                    range(len(o_atoms)),
                    key=lambda k: (self.info.occupancies[o_atoms[k]], o_atoms[k]),
                )
                for oi, o_idx in ((k, o_atoms[k]) for k in order):
                    n_bonded_h = int(np.sum(dists_o_h[oi] < O_H_CUTOFF))
                    # Where the CIF lists no H at this O, the water was not
                    # located: drop it only if the occupancies ask for less O.
                    unlocated = not listed_h[o_idx] and spare_O - len(incomplete_O) > 0.5
                    if unlocated or n_bonded_h < min(2, listed_h[o_idx]):
                        incomplete_O.add(o_idx)
                        # Remove H within sweep range that have no other heavy anchor
                        if dists_h_hvy3 is not None:
                            for hj, h_idx in enumerate(h_atoms2):
                                if dists_o_h[oi, hj] < O_H_SWEEP_CUTOFF:
                                    # Check if H has ANY other surviving heavy atom
                                    # within H_BOND_CUTOFF (i.e., not just this O)
                                    near_hvy_count = 0
                                    for ki, hvy_idx in enumerate(hvy_in_surv):
                                        if (
                                            hvy_idx != o_idx
                                            and dists_h_hvy3[hj, ki] < H_BOND_CUTOFF
                                        ):
                                            near_hvy_count += 1
                                            break
                                    if near_hvy_count == 0:
                                        h_to_remove.add(h_idx)
                if incomplete_O:
                    logger.debug(
                        "Removing %d incomplete water O atom(s) with < 2 bonded H "
                        "within %.2f Å: indices %s",
                        len(incomplete_O),
                        O_H_CUTOFF,
                        sorted(incomplete_O),
                    )
                if h_to_remove:
                    logger.debug(
                        "Removing %d H/D atom(s) near incomplete water O "
                        "(sweep cutoff %.2f Å): indices %s",
                        len(h_to_remove),
                        O_H_SWEEP_CUTOFF,
                        sorted(h_to_remove),
                    )
                surv_set -= incomplete_O
                surv_set -= h_to_remove - kept_h

            return [a for a in survived if a in surv_set]

        # Run until convergence: removing incomplete-O can expose new orphan-H,
        # which in turn may expose more incomplete-O, etc.
        result = list(independent_set)
        for _iteration in range(10):  # hard cap to prevent infinite loops
            next_result = _do_pass(result)
            if next_result == result:
                break
            result = next_result
        return result

    def _build_provenance(
        self,
        independent_set: List[int],
        method: str,
        *,
        symmetry_audit: bool = True,
        prepared_audit=None,
    ) -> DisorderProvenance:
        """Return source-site provenance for a cleaned independent set."""
        kept_indices = [int(i) for i in independent_set]
        kept_set = set(kept_indices)
        dropped_indices = [
            int(i) for i in range(len(self.info.labels)) if i not in kept_set
        ]
        source_sym_ops = getattr(self.info, "sym_op_indices", None)
        sym_op_indices = None
        if source_sym_ops is not None and len(source_sym_ops) >= len(self.info.labels):
            sym_op_indices = [int(source_sym_ops[i]) for i in kept_indices]

        audit = None
        notes: list[str] = []
        if method == "optimal":
            notes.append(
                "method='optimal' returns one occupancy-favoured packing and "
                "may lower the space group below the parent group"
            )
        if symmetry_audit:
            audit = (
                prepared_audit
                if prepared_audit is not None
                else audit_parent_symmetry(self.info, kept_indices, self.lattice)
            )
            notes.extend(audit.notes)
            return DisorderProvenance(
                kept_indices=kept_indices,
                dropped_indices=dropped_indices,
                method=method,
                coupled=bool(self._coupled),
                sym_op_indices=sym_op_indices,
                symmetry_audit=audit,
                parent_space_group_number=audit.parent_space_group_number,
                parent_space_group_symbol=audit.parent_space_group_symbol,
                respects_parent_group=audit.respects_parent_group,
                notes=tuple(dict.fromkeys(notes)),
                molcrys_kit_version=_package_version(),
            )

        parent = getattr(self.info, "crystal_symmetry", None) or getattr(
            self.info, "source_symmetry", None
        )
        return DisorderProvenance(
            kept_indices=kept_indices,
            dropped_indices=dropped_indices,
            method=method,
            coupled=bool(self._coupled),
            sym_op_indices=sym_op_indices,
            parent_space_group_number=(
                None if parent is None else parent.space_group_number
            ),
            parent_space_group_symbol=(
                None if parent is None else parent.space_group_symbol
            ),
            notes=tuple(dict.fromkeys(notes)),
            molcrys_kit_version=_package_version(),
        )

    def _pair_resolves_occupancy_to_one(self, kept: int, dropped: int) -> bool:
        """Return whether winning over ``dropped`` sets ``kept`` to occupancy 1.0."""
        if kept == dropped or not self.graph.has_edge(kept, dropped):
            return False
        conflict_type = self.graph[kept][dropped].get("conflict_type", "")
        kept_group = int(self.info.disorder_groups[kept])
        dropped_group = int(self.info.disorder_groups[dropped])
        if conflict_type in self._OCCUPANCY_RESOLUTION_CONFLICTS:
            if conflict_type == "explicit":
                return kept_group != dropped_group
            return True
        if conflict_type == "logical_alternative":
            return (
                kept_group != 0
                and dropped_group != 0
                and kept_group != dropped_group
            )
        if conflict_type == "symmetry_clash":
            asym_id = getattr(self.info, "asym_id", None)
            if asym_id and kept < len(asym_id) and dropped < len(asym_id):
                return int(asym_id[kept]) == int(asym_id[dropped])
        return False

    def _resolved_occupancy_for_site(
        self,
        source_index: int,
        *,
        dropped_indices: Optional[List[int]] = None,
    ) -> float:
        """Map a source site to the occupancy stored on an ordered replica.

        Refined occupancies are preserved unless this site survived over a
        dropped neighbour that was a genuine occupancy alternative (explicit
        PART/assembly, labelled logical alternative between non-zero groups,
        implicit special-position clustering, or a symmetry clash between
        copies of the same asymmetric-unit site).
        """
        refined = float(self.info.occupancies[source_index])
        if source_index in self._resolved_to_one:
            return 1.0
        if not dropped_indices:
            return refined
        # Only a conflict partner can resolve the site.
        neighbours = self.graph._adj.get(source_index, {})
        for other in neighbours.keys() & dropped_indices:
            if self._pair_resolves_occupancy_to_one(source_index, other):
                return 1.0
        return refined

    def _attach_source_metadata_to_molecules(
        self,
        molecules,
        independent_set: List[int],
        *,
        disorder_provenance: Optional[DisorderProvenance] = None,
    ) -> None:
        """Attach per-site CIF metadata after molecule identification.

        Bonding and component splitting use default full occupancies on the
        transient ASE object; refined occupancies are restored here so they
        cannot perturb graph-based molecule boundaries.
        """
        kept = [int(i) for i in independent_set]
        dropped = (
            list(disorder_provenance.dropped_indices) if disorder_provenance else None
        )
        sharing = self._sharing_h.get(frozenset(kept), frozenset())
        for molecule in molecules:
            flat_indices = [
                int(i)
                for i in molecule.info.get(
                    "atom_indices", list(range(len(molecule)))
                )
            ]
            source_indices = [kept[flat] for flat in flat_indices]
            frac_coords = np.asarray(self.info.frac_coords, dtype=float)[source_indices]
            molecule.set_array(
                KEY_OCCUPANCY,
                np.array(
                    [
                        1.0
                        if i in sharing
                        else self._resolved_occupancy_for_site(
                            i, dropped_indices=dropped
                        )
                        for i in source_indices
                    ],
                    dtype=float,
                ),
            )
            molecule.set_array(
                KEY_DISORDER_GROUP,
                np.array(
                    [int(self.info.disorder_groups[i]) for i in source_indices],
                    dtype=int,
                ),
            )
            molecule.set_array(
                KEY_ASSEMBLY,
                np.array([self.info.assemblies[i] for i in source_indices]),
            )
            molecule.set_array(
                KEY_LABEL, np.array([self.info.labels[i] for i in source_indices])
            )
            if self.info.atom_ids and len(self.info.atom_ids) >= len(self.info.labels):
                molecule.set_array(
                    KEY_ATOM_ID,
                    np.asarray([self.info.atom_ids[i] for i in source_indices], dtype=str),
                )
            if (
                self.info.molecule_ids
                and len(self.info.molecule_ids) == len(self.info.labels)
            ):
                molecule.set_array(
                    "mck_molecule_id",
                    np.asarray(
                        [self.info.molecule_ids[i] for i in source_indices], dtype=int
                    ),
                )
            if self.info.sym_op_indices and len(self.info.sym_op_indices) >= len(
                self.info.labels
            ):
                molecule.set_array(
                    KEY_SYM_OP_INDEX,
                    np.array(
                        [int(self.info.sym_op_indices[i]) for i in source_indices],
                        dtype=int,
                    ),
                )
            if self.info.asym_id and len(self.info.asym_id) >= len(self.info.labels):
                molecule.set_array(
                    KEY_ASYM_ID,
                    np.array([int(self.info.asym_id[i]) for i in source_indices], dtype=int),
                )
            if self.info.site_symmetry_order and len(
                self.info.site_symmetry_order
            ) >= len(self.info.labels):
                molecule.set_array(
                    KEY_SITE_SYMMETRY_ORDER,
                    np.array(
                        [
                            int(self.info.site_symmetry_order[i])
                            for i in source_indices
                        ],
                        dtype=int,
                    ),
                )
            if self.info.uiso is not None and len(self.info.uiso) >= len(self.info.labels):
                molecule.set_array(
                    KEY_UISO,
                    np.asarray([self.info.uiso[i] for i in source_indices], dtype=float),
                )
            if self.info.u_cart is not None and len(self.info.u_cart) >= len(
                self.info.labels
            ):
                molecule.set_array(
                    KEY_U_CART,
                    np.asarray(self.info.u_cart, dtype=float).reshape(-1, 9)[
                        source_indices
                    ],
                )
            if self.info.isotopes and any(value > 0 for value in self.info.isotopes):
                molecule.set_array(
                    KEY_ISOTOPE,
                    np.asarray([self.info.isotopes[i] for i in source_indices], dtype=int),
                )
            if (
                self.info.source_asu_index
                and len(self.info.source_asu_index) == len(self.info.labels)
            ):
                molecule.set_array(
                    KEY_SOURCE_ASU_INDEX,
                    np.asarray(
                        [self.info.source_asu_index[i] for i in source_indices], dtype=int
                    ),
                )
                molecule.set_array(
                    KEY_SOURCE_ASU_FRAC,
                    np.asarray(self.info.source_asu_fractional, dtype=float).reshape(
                        -1, 3
                    )[source_indices],
                )
            if self.info.atomic_masses and any(
                value is not None for value in self.info.atomic_masses
            ):
                masses = np.asarray(molecule.get_masses(), dtype=float)
                for local_index, source_index in enumerate(source_indices):
                    mass = self.info.atomic_masses[source_index]
                    if mass is not None and np.isfinite(float(mass)):
                        masses[local_index] = float(mass)
                molecule.set_masses(masses)
            if self.info.site_formal_charges and any(
                value is not None for value in self.info.site_formal_charges
            ):
                molecule.set_array(
                    KEY_FORMAL_CHARGE,
                    np.asarray(
                        [
                            0
                            if self.info.site_formal_charges[i] is None
                            else self.info.site_formal_charges[i]
                            for i in source_indices
                        ],
                        dtype=int,
                    ),
                )
                molecule.set_array(
                    KEY_FORMAL_CHARGE_KNOWN,
                    np.asarray(
                        [
                            self.info.site_formal_charges[i] is not None
                            for i in source_indices
                        ],
                        dtype=bool,
                    ),
                )
            molecule.set_array(KEY_FRAC_X, frac_coords[:, 0].copy())
            molecule.set_array(KEY_FRAC_Y, frac_coords[:, 1].copy())
            molecule.set_array(KEY_FRAC_Z, frac_coords[:, 2].copy())

    def _periodicity(self):
        pbc = getattr(self.info, "pbc", None)
        return pbc if pbc is not None else (True, True, True)

    def _ordered_atoms(self, independent_set: List[int]) -> Atoms:
        """Return the selected sites as a periodic ASE ``Atoms`` object."""
        return Atoms(
            symbols=[self.info.symbols[i] for i in independent_set],
            scaled_positions=self.info.frac_coords[independent_set],
            cell=self.lattice,
            pbc=self._periodicity(),
        )

    def _state_key(self, independent_set: List[int]) -> tuple:
        """Elements and positions: two site lists can spell one structure."""
        frac = np.round(self.info.frac_coords[list(independent_set)], 3)
        frac = np.where(self._periodic_axes(), np.round(frac % 1.0, 3) % 1.0, frac)
        return tuple(
            sorted(
                (self.info.symbols[i], *row)
                for i, row in zip(independent_set, frac.tolist())
            )
        )

    def _ordered_molecules(self, independent_set: List[int]) -> list:
        """Molecules of one candidate, without building a ``MolecularCrystal``."""
        key = (
            tuple(independent_set),
            self.info.frac_coords[list(independent_set)].tobytes(),
        )
        cached = getattr(self, "_last_molecules", None)
        if cached is None or cached[0] != key:
            molecules = identify_molecules(
                self._ordered_atoms(independent_set), disorder_policy="as_refined"
            )
            self._last_molecules = cached = (key, molecules)
        return cached[1]

    def _molecule_formulas(self, independent_set: List[int]) -> dict[str, int]:
        """Count molecules per formula without building a ``MolecularCrystal``."""
        counts: dict[str, int] = {}
        for molecule in self._ordered_molecules(independent_set):
            formula = molecule.get_chemical_formula()
            counts[formula] = counts.get(formula, 0) + 1
        return counts

    def _reconstruct_crystal(
        self,
        independent_set: List[int],
        *,
        disorder_provenance: Optional[DisorderProvenance] = None,
    ) -> MolecularCrystal:
        """Reconstruct a MolecularCrystal from an independent set of atoms."""
        atoms = self._ordered_atoms(independent_set)
        pbc = self._periodicity()
        molecules = identify_molecules(atoms, disorder_policy="as_refined")
        self._attach_source_metadata_to_molecules(
            molecules,
            independent_set,
            disorder_provenance=disorder_provenance,
        )
        crystal = MolecularCrystal(
            self.lattice,
            molecules,
            pbc,
            disorder_provenance=disorder_provenance,
            # Made here from new molecules: no defensive copy needed.
            _take_ownership=True,
        )

        return crystal
