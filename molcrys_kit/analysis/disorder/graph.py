"""
Exclusion Graph Construction for Disorder Handling.

This module implements the "Referee" logic that determines which atoms cannot
coexist in the same physical structure based on raw disorder data.
"""

import logging
import numpy as np
import networkx as nx
import re
from collections import defaultdict
from typing import List
from itertools import combinations
from .info import DisorderInfo
from .edge_priority import add_or_promote_edge, add_or_promote_edges
from .units import apply_units
from ...constants import is_metal_element
from ...constants.config import (
    DISORDER_CONFIG,
    BONDING_THRESHOLDS,
    MAX_COORDINATION_NUMBERS,
    DEFAULT_MAX_COORDINATION,
    TRANSITION_METALS,
)
from ...utils.geometry import (
    angle_between_vectors,
    frac_to_cart,
)
from ...utils.lattice_mic import fractional_minimum_image

logger = logging.getLogger(__name__)


def _complete_linkage_maxclust(dist: np.ndarray, n_clusters: int) -> np.ndarray:
    """Complete-linkage clustering cut like SciPy's ``maxclust`` criterion.

    Equivalent to ``fcluster(linkage(squareform(dist), "complete"), t=n_clusters,
    criterion="maxclust")`` without importing SciPy. ``dist`` is a symmetric
    ``(n, n)`` distance matrix. The cut height is that of the merge that leaves
    ``n_clusters`` clusters; every merge at or below that height is applied, so
    tied heights can yield fewer clusters, as in SciPy. Returns 1-based labels.
    Group membership matches SciPy; label numbering is not guaranteed to.
    """
    dist = np.asarray(dist, dtype=float)
    n = dist.shape[0]
    if n_clusters >= n:
        return np.arange(1, n + 1)
    work = dist.copy()
    np.fill_diagonal(work, np.inf)
    active = np.ones(n, dtype=bool)
    merges = []  # (height, kept, absorbed)
    for _ in range(n - 1):
        masked = np.where(active[:, None] & active[None, :], work, np.inf)
        flat = int(np.argmin(masked))
        a, b = divmod(flat, n)
        if a > b:
            a, b = b, a
        merges.append((float(masked[a, b]), a, b))
        row = np.maximum(work[a], work[b])
        work[a, :] = row
        work[:, a] = row
        work[a, a] = np.inf
        active[b] = False
    cut = merges[n - n_clusters - 1][0]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for height, a, b in merges:
        if height <= cut:
            parent[find(b)] = find(a)
    roots = {}
    labels = np.empty(n, dtype=int)
    for k in range(n):
        labels[k] = roots.setdefault(find(k), len(roots) + 1)
    return labels


# Distances up to here are exact in every cell; no limit reaches this far.
_EXACT_REACH = 3.5
# Cells with at most this many sites get every distance.
_DENSE_SITES = 500


class DisorderGraphBuilder:
    """
    Builds an exclusion graph from DisorderInfo data.
    """

    def __init__(
        self,
        info: DisorderInfo,
        lattice: np.ndarray,
        coupled: bool = False,
        independent_assemblies: bool = False,
    ):
        """Initialize the graph builder.

        Parameters
        ----------
        coupled:
            When True, preserve the legacy behaviour where symmetry copies
            that share a disorder group are locked to the same PART choice.
            The lock is skipped for a pair of distinct assemblies only when
            both labels already contain more than one disorder group, or when
            ``independent_assemblies=True``. The default treats each symmetry
            copy as an independent disorder decision when symmetry provenance
            is available.
        """
        self.info = info
        self.lattice = lattice
        self._coupled = coupled
        _pbc = getattr(info, 'pbc', None)
        self._pbc = _pbc if _pbc is not None else (True, True, True)
        self.graph = nx.Graph()
        self.conformers = []
        self.sp_completion_pairs = []
        self._sp_completion_pair_keys = set()
        self._centroid_cache = {}
        # A labelled assembly with multiple explicit groups has a complete
        # local choice set. Single-group assembly labels occur in legacy CIFs
        # as fragment labels rather than independent disorder families; keep
        # the existing geometry heuristic for those ambiguous encodings.
        groups_by_assembly = defaultdict(set)
        for index, group in enumerate(info.disorder_groups):
            assembly = info.assemblies[index] if index < len(info.assemblies) else ""
            if assembly and group != 0:
                groups_by_assembly[assembly].add(group)
        complete_families = {
            assembly for assembly, groups in groups_by_assembly.items()
            if len(groups) > 1
        }
        self._multi_group_assemblies = complete_families if independent_assemblies else set()
        # An assembly whose groups add up to one by themselves has no
        # alternative left to share with another such assembly.
        share = defaultdict(list)
        for occupancy, assembly, group in zip(
            info.occupancies, info.assemblies, info.disorder_groups
        ):
            if assembly in complete_families and group != 0:
                share[assembly, group].append(occupancy)
        self._closed_assemblies = {
            assembly
            for assembly in complete_families
            if abs(
                sum(
                    np.mean(share[assembly, group])
                    for group in groups_by_assembly[assembly]
                )
                - 1.0
            )
            < 0.02
        }
        if not independent_assemblies and len(complete_families) > 1:
            logger.warning(
                "Multiple multi-group assemblies detected. Legacy disorder "
                "heuristics may couple or exclude choices across assemblies. "
                "If source metadata confirms independent assemblies, enable "
                "independent_assemblies; verify molecular composition and topology."
            )

        # Add nodes
        for i in range(len(info.labels)):
            self.graph.add_node(
                i,
                label=info.labels[i],
                symbol=info.symbols[i],
                frac_coord=info.frac_coords[i],
                occupancy=info.occupancies[i],
                disorder_group=info.disorder_groups[i],
                assembly=info.assemblies[i] if i < len(info.assemblies) else "",
            )

        self._precompute_metrics()

    def _mic_fractional(self, delta: np.ndarray) -> np.ndarray:
        """Shortest fractional image. Non-periodic axes stay unwrapped."""
        return fractional_minimum_image(delta, self.lattice, self._pbc)

    def _screen_spacing(self, n: int):
        """Spacings of the lattice planes, to skip the images of far pairs.

        ``None`` for a small cell, whose distances are all computed, and for a
        singular lattice.
        """
        if n <= _DENSE_SITES:
            return None
        try:
            return 1.0 / np.linalg.norm(np.linalg.inv(self.lattice), axis=0)
        except np.linalg.LinAlgError:
            return None

    def _lengths(self, coord_diffs: np.ndarray) -> np.ndarray:
        """Minimum-image lengths of ``(rows, columns, 3)`` differences."""
        # Minimum image only along periodic axes. A slab vacuum direction
        # stays unwrapped so atoms across the gap are not folded together.
        coord_diffs = self._mic_fractional(coord_diffs)
        cart_diffs = np.einsum("nij,jk->nik", coord_diffs, self.lattice)
        return np.linalg.norm(cart_diffs, axis=2)

    def _distance(self, i: int, j: int) -> float:
        """``dist_matrix[i, j]``, also where the pair is beyond its reach."""
        found = self.dist_matrix[i, j]
        if found == np.inf:
            coords = self.info.frac_coords
            found = self._lengths((coords[i] - coords[j])[None, None])[0, 0]
        return found

    def _precompute_metrics(self):
        coords = self.info.frac_coords
        n = len(coords)
        # Warn for large structures: N×N distance matrix can be slow/memory-heavy
        # (e.g. 5000×5000 = 200 MB for float64).
        if n > 2000:
            logger.warning(
                "Large structure: %d atoms after symmetry expansion. "
                "Distance matrix will be %.0f MB. This may be slow.",
                n, n * n * 8 / 1e6
            )
        # Precompute distance matrix with PBC (respecting actual periodicity).
        # In a large cell, pairs that are certainly beyond _EXACT_REACH (more
        # than any limit they are compared with) hold inf; _distance() gives
        # their length to the two callers that rank far pairs.
        # A few rows at a time: the images of all n x n differences at once take
        # several GB for a few thousand sites.
        self.dist_matrix = np.empty((n, n))
        spacing = self._screen_spacing(n)
        step = max(1, 40_000 // max(n, 1))
        for start in range(0, n, step):
            stop = start + step
            if spacing is None:
                coord_diffs = coords[start:stop, None, :] - coords[None, :, :]
                self.dist_matrix[start:stop] = self._lengths(coord_diffs)
                continue
            near = True
            for axis in range(3):
                delta = coords[start:stop, None, axis] - coords[None, :, axis]
                if self._pbc is None or self._pbc[axis]:
                    delta -= np.rint(delta)
                near &= np.abs(delta) * spacing[axis] <= _EXACT_REACH
            rows, columns = np.nonzero(near)
            block = np.full(near.shape, np.inf)
            block[rows, columns] = self._lengths(
                (coords[start + rows] - coords[columns])[None]
            )[0]
            self.dist_matrix[start:stop] = block

        # Precompute close pairs: all (i, j) with i < j and dist < cutoff.
        # This is the maximum distance at which ANY edge (bond or conflict)
        # can be generated.  Derived from constants so it auto-updates if
        # thresholds are changed.
        self._close_pair_cutoff = max(
            BONDING_THRESHOLDS["GENERAL_THRESHOLD_MAX"],
            DISORDER_CONFIG["DISORDER_CLASH_THRESHOLD"],
            DISORDER_CONFIG["ASSEMBLY_CONFLICT_THRESHOLD"],
        )
        close_mask = np.triu(self.dist_matrix < self._close_pair_cutoff, k=1)
        self._close_pairs = np.argwhere(close_mask)  # shape (K, 2)
        self._close_pair_dists = self.dist_matrix[
            self._close_pairs[:, 0], self._close_pairs[:, 1]
        ]
        logger.debug(
            "Close pairs: %d / %d total (cutoff=%.2f Å)",
            len(self._close_pairs), n * (n - 1) // 2, self._close_pair_cutoff
        )

        self.root_labels = []
        for label in self.info.labels:
            match = re.match(r"([A-Za-z]+[0-9]*)", label)
            root_label = match.group(1) if match else label
            self.root_labels.append(root_label)

    def build(self) -> nx.Graph:
        """
        Build the exclusion graph using the Conformer-Centric Architecture.
        """
        self._identify_conformers()
        self._identify_sp_completion_pairs()
        self._add_conformer_conflicts()
        self._add_explicit_conflicts()
        self._add_geometric_conflicts()
        self._add_implicit_sp_conflicts()
        self._resolve_valence_conflicts()
        self.graph.graph["sp_completion_pairs"] = self.sp_completion_pairs
        apply_units(self.graph, self.info, self.lattice, coupled=self._coupled)
        self._release_coexisting()
        return self.graph

    def _release_coexisting(self) -> None:
        """Drop exclusions between two sites that some configuration must share.

        Exclusive sites are never both present, so their occupancies add up to
        one at most.  A rule that pairs sites adding up to more would leave
        them short of their occupancy.  A short contact stays: no two atoms
        are that close, whatever the occupancies say.  Two full sites keep
        their edge, as their PARTs were written without occupancies.  An H
        is there no more often than the atom that carries it, whatever its
        own row says.
        """
        occupancy = np.array(self.info.occupancies, dtype=float)
        symbols = self.info.symbols
        heavy = [k for k, s in enumerate(symbols) if s not in ("H", "D")]
        for h, symbol in enumerate(symbols):
            if symbol in ("H", "D") and heavy:
                carrier = heavy[int(np.argmin(self.dist_matrix[h, heavy]))]
                if self.dist_matrix[h, carrier] <= 1.25:
                    occupancy[h] = min(occupancy[h], occupancy[carrier])
        rows = getattr(self.info, "asym_id", None) or range(len(symbols))
        limit = 1.0 + DISORDER_CONFIG["OCCUPANCY_SUM_TOLERANCE"]
        self.graph.remove_edges_from(
            [
                (u, v)
                for u, v, kind in self.graph.edges(data="conflict_type")
                if kind != "geometric"
                and rows[u] != rows[v]
                and occupancy[u] + occupancy[v] > limit
                and min(occupancy[u], occupancy[v]) < 0.999
                and min(occupancy[u], occupancy[v]) > 0.001
                and self.dist_matrix[u, v] >= DISORDER_CONFIG["HARD_SPHERE_THRESHOLD"]
            ]
        )

    def _identify_conformers(self):
        """
        Identify discrete conformers (clusters) using connectivity, PART rules, AND Symmetry.
        Prevents 'Frankenstein' merging of symmetry images.

        A conformer is a group of atoms that belong to the same disorder alternative
        and the same symmetry-operation copy. The key is (part_id, sym_op).
        """
        n_atoms = len(self.info.labels)
        has_sym_info = hasattr(self.info, "sym_op_indices") and self.info.sym_op_indices

        bond_graph = nx.Graph()
        bond_graph.add_nodes_from(range(n_atoms))

        # Vectorized pre-filtering: only iterate close pairs (dist < cutoff)
        dg = self.info.disorder_groups
        symbols = self.info.symbols
        sym_ops = self.info.sym_op_indices if has_sym_info else None

        for idx in range(len(self._close_pairs)):
            i, j = int(self._close_pairs[idx, 0]), int(self._close_pairs[idx, 1])
            group_i = dg[i]
            group_j = dg[j]

            # Check bonding validity
            if (group_i == group_j and group_i != 0) or (
                group_i == 0 or group_j == 0
            ):
                # Anti-Frankenstein: Do not bond two disordered atoms if they come from different SymOps
                if group_i != 0 and group_j != 0 and has_sym_info:
                    idx_i = sym_ops[i] if i < len(sym_ops) else 0
                    idx_j = sym_ops[j] if j < len(sym_ops) else 0
                    if idx_i != idx_j:
                        continue

                dist = self._close_pair_dists[idx]
                symbol_i = symbols[i]
                symbol_j = symbols[j]

                if self._are_bonded(symbol_i, symbol_j, dist, group_i, group_j):
                    if not (group_i < 0 and group_j < 0 and group_i != group_j):
                        bond_graph.add_edge(i, j)

        molecule_components = list(nx.connected_components(bond_graph))
        self.conformers = []

        for component in molecule_components:
            atoms_by_key = {}
            for atom_idx in component:
                part_id = self.info.disorder_groups[atom_idx]
                if part_id != 0:
                    sym_op = 0
                    if has_sym_info and atom_idx < len(self.info.sym_op_indices):
                        sym_op = self.info.sym_op_indices[atom_idx]

                    assembly = self.info.assemblies[atom_idx] if atom_idx < len(self.info.assemblies) else ""
                    # Under the explicit independent-assembly policy, equal
                    # local group numbers in different assemblies are not a
                    # single joint conformer.
                    scope = assembly if assembly in self._multi_group_assemblies else ""
                    key = (part_id, scope, sym_op)

                    if key not in atoms_by_key:
                        atoms_by_key[key] = set()
                    atoms_by_key[key].add(atom_idx)

            for key, atom_set in atoms_by_key.items():
                if atom_set:
                    self.conformers.append(atom_set)

    def _get_robust_centroid(self, atom_indices: List[int]) -> np.ndarray:
        """
        Calculate centroid handling PBC by unwrapping molecule around the first atom.
        """
        if not atom_indices:
            return np.array([0.0, 0.0, 0.0])

        cache_key = tuple(int(index) for index in atom_indices)
        cached = self._centroid_cache.get(cache_key)
        if cached is not None:
            return cached

        coords = self.info.frac_coords[list(atom_indices)]
        if len(coords) == 1:
            result = coords[0].copy()
            self._centroid_cache[cache_key] = result
            return result

        # Unwrap coordinates relative to the first atom
        ref = coords[0]
        diffs = self._mic_fractional(coords - ref)
        unwrapped_coords = ref + diffs

        # Calculate mean
        mean_coord = np.mean(unwrapped_coords, axis=0)

        # Representative in the periodic unit cell. Open axes stay put.
        result = np.array(mean_coord, dtype=float, copy=True)
        periodic = np.asarray(self._pbc, dtype=bool)
        result[periodic] -= np.floor(result[periodic])
        self._centroid_cache[cache_key] = result
        return result

    def _conformer_pair_key(self, atoms_a, atoms_b):
        return frozenset((frozenset(atoms_a), frozenset(atoms_b)))

    def _is_sp_completion_pair(self, atoms_a, atoms_b) -> bool:
        return self._conformer_pair_key(atoms_a, atoms_b) in self._sp_completion_pair_keys

    def _sp_completion_match_fraction(self, atoms_a, atoms_b) -> float:
        """
        Fraction of atoms in ``atoms_a`` that have a same-label near partner in
        ``atoms_b``.  Whole-molecule PART -n disorder on a special position has
        many nearly overlapping symmetry mates plus a few off-mirror atoms that
        complete the molecule; ordinary ghost clashes do not.
        """
        if not atoms_a or not atoms_b:
            return 0.0

        matches = 0
        for aa in atoms_a:
            best = np.inf
            root = self.root_labels[aa]
            for bb in atoms_b:
                if self.root_labels[bb] != root:
                    continue
                dist = self.dist_matrix[aa, bb]
                if dist < best:
                    best = dist
            if best < DISORDER_CONFIG["SP_COMPLETION_MATCH_DISTANCE"]:
                matches += 1

        return matches / len(atoms_a)

    def _identify_sp_completion_pairs(self):
        """
        Mark symmetry-related negative-PART conformers that represent a single
        molecule straddling a special position, rather than mutually-exclusive
        ghost copies.
        """
        self.sp_completion_pairs = []
        self._sp_completion_pair_keys = set()

        for i, conf_a in enumerate(self.conformers):
            for j, conf_b in enumerate(self.conformers):
                if i >= j:
                    continue

                atoms_a = list(conf_a)
                atoms_b = list(conf_b)
                if not atoms_a or not atoms_b:
                    continue
                if (
                    min(len(atoms_a), len(atoms_b))
                    < DISORDER_CONFIG["SP_COMPLETION_MIN_ATOMS"]
                ):
                    continue
                min_occ = min(
                    self.info.occupancies[atom]
                    for atom in atoms_a + atoms_b
                    if atom < len(self.info.occupancies)
                )
                if min_occ < DISORDER_CONFIG["SP_COMPLETION_MIN_OCCUPANCY"]:
                    continue

                part_a = self.info.disorder_groups[atoms_a[0]]
                part_b = self.info.disorder_groups[atoms_b[0]]
                if part_a != part_b or part_a >= 0:
                    continue
                if not self._has_different_symmetry_provenance(atoms_a, atoms_b):
                    continue

                centroid_a = self._get_robust_centroid(atoms_a)
                centroid_b = self._get_robust_centroid(atoms_b)
                diff_vec = centroid_a - centroid_b
                diff_vec = self._mic_fractional(diff_vec)
                centroid_dist = np.linalg.norm(np.dot(diff_vec, self.lattice))
                if centroid_dist >= DISORDER_CONFIG["SP_COMPLETION_SITE_RADIUS"]:
                    continue

                match_fraction = max(
                    self._sp_completion_match_fraction(atoms_a, atoms_b),
                    self._sp_completion_match_fraction(atoms_b, atoms_a),
                )
                if not (
                    DISORDER_CONFIG["SP_COMPLETION_MIN_MATCH_FRAC"]
                    <= match_fraction
                    <= DISORDER_CONFIG["SP_COMPLETION_MAX_MATCH_FRAC"]
                ):
                    continue

                key = self._conformer_pair_key(atoms_a, atoms_b)
                if key in self._sp_completion_pair_keys:
                    continue
                self._sp_completion_pair_keys.add(key)
                self.sp_completion_pairs.append((tuple(sorted(atoms_a)), tuple(sorted(atoms_b))))

    def _add_conformer_conflicts(self):
        """
        Add conflicts using Dual-Track Logic with Bonded Immunity for Framework.
        """
        centroids = np.array(
            [self._get_robust_centroid(list(conf)) for conf in self.conformers]
        )
        for i, conf_a in enumerate(self.conformers):
            # One minimum-image call per row: one per pair costs O(n^2) calls.
            diff_vecs = self._mic_fractional(centroids[i] - centroids[i + 1 :])
            # Every conflict below needs centroids within the site radius, so
            # only those partners are looked at (with a margin for rounding).
            near = np.linalg.norm(diff_vecs @ self.lattice, axis=1) < (
                DISORDER_CONFIG["SP_COMPLETION_SITE_RADIUS"] + 1e-6
            )
            for j in (np.flatnonzero(near) + i + 1).tolist():
                conf_b = self.conformers[j]
                atoms_a = list(conf_a)
                atoms_b = list(conf_b)

                part_a = self.info.disorder_groups[atoms_a[0]]
                part_b = self.info.disorder_groups[atoms_b[0]]
                assembly_a = self.info.assemblies[atoms_a[0]] if atoms_a[0] < len(self.info.assemblies) else ""
                assembly_b = self.info.assemblies[atoms_b[0]] if atoms_b[0] < len(self.info.assemblies) else ""
                # Different explicit assemblies are independent. Atom-level
                # geometry still checks for actual clashes later.
                if assembly_a != assembly_b and any(
                    assembly_a in known and assembly_b in known
                    for known in (self._multi_group_assemblies, self._closed_assemblies)
                ):
                    continue

                is_bonded_framework_interaction = False

                if part_a == 0 or part_b == 0:
                    for aa in atoms_a:
                        for bb in atoms_b:
                            dist = self.dist_matrix[aa, bb]
                            if dist < 2.5:
                                symbol_a = self.info.symbols[aa]
                                symbol_b = self.info.symbols[bb]
                                if self._are_bonded(symbol_a, symbol_b, dist, part_a, part_b):
                                    is_bonded_framework_interaction = True
                                    break
                        if is_bonded_framework_interaction:
                            break
                
                if is_bonded_framework_interaction:
                    continue 
                diff_vec = diff_vecs[j - i - 1]
                cart_dist_vec = np.dot(diff_vec, self.lattice)
                centroid_dist = np.linalg.norm(cart_dist_vec)

                if part_a != part_b:
                    if centroid_dist < DISORDER_CONFIG["SP_COMPLETION_SITE_RADIUS"]:
                        # For NEGATIVE PART groups (e.g. -1 vs -2 in same
                        # assembly), the assembly label is shared across ALL
                        # symmetry copies of the disordered fragment, so
                        # centroid-proximity alone over-fires.  Two negative
                        # PARTs are logical alternatives only when they
                        # describe the SAME crystallographic site, i.e. share
                        # at least one sym_op_index.  When the sym_op sets
                        # are disjoint they're distinct sites and must
                        # coexist (this is the SHELXL convention used by
                        # e.g. DAI-X1, where -2 and -1 jointly fill the 8
                        # symmetry copies of one ligand).
                        if part_a < 0 and part_b < 0:
                            if self.info.sym_op_indices:
                                sop_a = {
                                    self.info.sym_op_indices[aa]
                                    for aa in atoms_a
                                    if aa < len(self.info.sym_op_indices)
                                }
                                sop_b = {
                                    self.info.sym_op_indices[bb]
                                    for bb in atoms_b
                                    if bb < len(self.info.sym_op_indices)
                                }
                                if sop_a.isdisjoint(sop_b):
                                    continue
                        elif not self._coupled and self._separate_places(
                            atoms_a, atoms_b
                        ):
                            continue
                        self._add_conflict_edge(atoms_a, atoms_b, "logical_alternative")
                        continue

                is_diff_sym = self._has_different_symmetry_provenance(atoms_a, atoms_b)

                if part_a == part_b and is_diff_sym:
                    if centroid_dist < DISORDER_CONFIG["SP_COMPLETION_SITE_RADIUS"]:
                        if self._is_sp_completion_pair(atoms_a, atoms_b):
                            continue
                        has_clash = False
                        for aa in atoms_a:
                            for bb in atoms_b:
                                if (
                                    self.dist_matrix[aa, bb]
                                    < DISORDER_CONFIG["SYMMETRY_GHOST_CLASH_THRESHOLD"]
                                ):
                                    has_clash = True
                                    break
                            if has_clash:
                                break

                        if has_clash and not self._full_images_apart(atoms_a, atoms_b):
                            self._add_conflict_edge(atoms_a, atoms_b, "symmetry_clash")

    def _full_images_apart(self, atoms_a, atoms_b) -> bool:
        """Whether two symmetry images of one PART are both there.

        Full occupancy says so (a ring across a mirror written as PART 1),
        unless the images overlap, as for a molecule disordered over an
        inversion centre with its occupancies left at 1.  The images are judged
        as wholes.  Negative PARTs exclude their images by definition.
        """
        parts, assemblies = self.info.disorder_groups, self.info.assemblies
        atoms = [*atoms_a, *atoms_b]
        if (
            parts[atoms_a[0]] <= 0
            or len({assemblies[i] for i in atoms if self.info.symbols[i] not in ("H", "D")}) > 1
            or any(self.info.occupancies[i] < 0.999 for i in atoms)
        ):
            return False
        symbols = self.info.symbols
        heavy_a = [i for i in atoms_a if symbols[i] not in ("H", "D")]
        heavy_b = [i for i in atoms_b if symbols[i] not in ("H", "D")]
        # H alone says nothing about where the molecules are.
        return bool(heavy_a and heavy_b) and (
            self.dist_matrix[np.ix_(heavy_a, heavy_b)].min()
            >= DISORDER_CONFIG["SHORTEST_HEAVY_BOND_A"]
        )

    def _separate_places(self, atoms_a, atoms_b) -> bool:
        """Whether two symmetry copies have nothing that makes them exclusive.

        With ``coupled=False`` each copy chooses for itself, so PARTs of two
        copies compete only where they meet: the same operation, a contact
        between them, or an atom bonded to both.  Half an N and half a CH at
        both ends of a centrosymmetric molecule are two such places, although
        the ends are closer than the site radius.
        """
        sym_ops = self.info.sym_op_indices
        if not sym_ops or {sym_ops[i] for i in atoms_a} & {
            sym_ops[i] for i in atoms_b
        }:
            return False
        if (
            self.dist_matrix[np.ix_(atoms_a, atoms_b)].min()
            < DISORDER_CONFIG["DISORDER_CLASH_THRESHOLD"]
        ):
            return False
        symbols = self.info.symbols
        parts = self.info.disorder_groups

        def bonded_to(third, atoms):
            return any(
                self._are_bonded(
                    symbols[third],
                    symbols[i],
                    self.dist_matrix[third, i],
                    parts[third],
                    parts[i],
                )
                for i in atoms
            )

        return not any(
            bonded_to(third, atoms_a) and bonded_to(third, atoms_b)
            for third in range(len(symbols))
            if parts[third] == 0
        )

    def _add_conflict_edge(self, atoms_a, atoms_b, type_str):
        add_or_promote_edges(self.graph, atoms_a, atoms_b, type_str)

    def _has_different_symmetry_provenance(
        self, atoms_a: List[int], atoms_b: List[int]
    ) -> bool:
        if not hasattr(self.info, "sym_op_indices") or not self.info.sym_op_indices:
            return False
        for a in atoms_a:
            for b in atoms_b:
                if a < len(self.info.sym_op_indices) and b < len(
                    self.info.sym_op_indices
                ):
                    if self.info.sym_op_indices[a] != self.info.sym_op_indices[b]:
                        return True
        return False

    def _add_explicit_conflicts(self):
        n_atoms = len(self.info.labels)
        dg = self.info.disorder_groups
        sym_ops = self.info.sym_op_indices if self.info.sym_op_indices else None

        # --- Path 1: Same-assembly conflicts (distance-independent) ---
        # Group disordered atoms by assembly label for O(A × D_a²) iteration
        assembly_groups = defaultdict(list)  # assembly_label -> list of atom indices
        no_assembly_disordered = []  # disordered atoms without assembly label

        for i in range(n_atoms):
            if dg[i] == 0:
                continue
            assembly = self.graph.nodes[i]["assembly"]
            if assembly:
                assembly_groups[assembly].append(i)
            else:
                no_assembly_disordered.append(i)

        groups = np.asarray(dg)
        # An atom without a symmetry operation is never guarded.
        operations = np.asarray(sym_ops[:n_atoms]) if sym_ops else None
        for _assembly_label, members in assembly_groups.items():
            member_array = np.asarray(members)
            for mi, i in enumerate(members):
                g_i = dg[i]
                rest = member_array[mi + 1 :]
                conflicting = groups[rest] != g_i
                # Sym-op guard: in decoupled mode (or negative PARTs),
                # only atoms from the same symmetry provenance compete.
                if operations is not None and i < len(operations):
                    guarded = rest < len(operations)
                    if self._coupled:
                        guarded &= (groups[rest] < 0) & (g_i < 0)
                    guarded[guarded] = operations[rest[guarded]] != operations[i]
                    conflicting &= ~guarded
                add_or_promote_edges(
                    self.graph, (i,), rest[conflicting].tolist(), "explicit"
                )

        # --- Path 2: No-assembly conflicts (distance-dependent, use close_pairs) ---
        if no_assembly_disordered:
            no_asm_set = set(no_assembly_disordered)
            threshold = DISORDER_CONFIG["ASSEMBLY_CONFLICT_THRESHOLD"]
            for idx in range(len(self._close_pairs)):
                i, j = int(self._close_pairs[idx, 0]), int(self._close_pairs[idx, 1])
                if i not in no_asm_set or j not in no_asm_set:
                    continue
                if dg[i] == dg[j]:
                    continue
                if self._close_pair_dists[idx] < threshold:
                    add_or_promote_edge(self.graph, i, j, "explicit")

    def _add_geometric_conflicts(self):
        has_asym_info = hasattr(self.info, "asym_id") and self.info.asym_id
        dg = self.info.disorder_groups
        occs = self.info.occupancies
        symbols = self.info.symbols
        asym_ids = self.info.asym_id if has_asym_info else None
        sym_ops = self.info.sym_op_indices if self.info.sym_op_indices else None

        # Most close pairs are beyond every limit below: only two explicit
        # groups use the clash distance, and only H pairs (< 1 A) and metals
        # are too close to coexist at more than the hard-sphere one.
        parts = np.asarray(dg)[self._close_pairs]
        explicit = (parts > 0).all(axis=1) & (parts[:, 0] != parts[:, 1])
        near = max(DISORDER_CONFIG["HARD_SPHERE_THRESHOLD"], 1.0)
        limit = np.where(
            explicit, max(DISORDER_CONFIG["DISORDER_CLASH_THRESHOLD"], near), near
        )
        for idx in np.flatnonzero(self._close_pair_dists < limit).tolist():
            i, j = int(self._close_pairs[idx, 0]), int(self._close_pairs[idx, 1])
            dist = self._close_pair_dists[idx]
            g_i = dg[i]
            g_j = dg[j]

            # Skip same-parent pairs that are true periodic copies (NOT
            # competing disorder alternatives).  Full-occupancy same-parent
            # atoms and explicit-dg same-parent atoms are always periodic
            # copies.  But partial-occ dg=0 same-parent atoms are genuinely
            # overlapping copies that need geometric conflict detection.
            if has_asym_info:
                ai_i = asym_ids[i] if i < len(asym_ids) else -1
                ai_j = asym_ids[j] if j < len(asym_ids) else -1
                if ai_i == ai_j and g_i == g_j:
                    occ_i = occs[i]
                    occ_j = occs[j]
                    if not (g_i == 0
                            and 0 < occ_i < 1.0
                            and 0 < occ_j < 1.0):
                        continue

            # Check if this is an implicit special-position disorder pair:
            # same parent, same dg=0, both partial occupancy.
            is_implicit_sp_disorder = False
            if has_asym_info and g_i == 0 and g_j == 0:
                ai_i = asym_ids[i] if i < len(asym_ids) else -1
                ai_j = asym_ids[j] if j < len(asym_ids) else -1
                if (ai_i == ai_j
                        and 0 < occs[i] < 1.0
                        and 0 < occs[j] < 1.0):
                    is_implicit_sp_disorder = True

            symbol_i = symbols[i]
            symbol_j = symbols[j]

            # Threshold selection:
            # - Explicit disorder pairs (different positive dg, same sym site):
            #   use DISORDER_CLASH_THRESHOLD (2.2 Å)
            # - Everything else: HARD_SPHERE_THRESHOLD (0.85 Å)
            same_sym_site = True
            if (
                not self._coupled
                and sym_ops
                and i < len(sym_ops)
                and j < len(sym_ops)
            ):
                same_sym_site = (sym_ops[i] == sym_ops[j])
            asm_i = self.info.assemblies[i] if i < len(self.info.assemblies) else ""
            asm_j = self.info.assemblies[j] if j < len(self.info.assemblies) else ""
            independent_assemblies = (asm_i != asm_j and asm_i in self._multi_group_assemblies
                                      and asm_j in self._multi_group_assemblies)
            if g_i > 0 and g_j > 0 and g_i != g_j and same_sym_site and not independent_assemblies:
                threshold = DISORDER_CONFIG["DISORDER_CLASH_THRESHOLD"]
            else:
                threshold = DISORDER_CONFIG["HARD_SPHERE_THRESHOLD"]

            ghost = self._too_close_to_coexist(i, j, dist) or (
                # No real bond between non-H atoms is this short, so two
                # positions whose occupancies leave room for one are one atom.
                symbol_i not in ("H", "D")
                and symbol_j not in ("H", "D")
                and dist < DISORDER_CONFIG["SHORTEST_HEAVY_BOND_A"]
                and occs[i] + occs[j] <= 1.0 + DISORDER_CONFIG["OCCUPANCY_SUM_TOLERANCE"]
                # Within one negative PART are images that completion merges.
                and (g_i != g_j or g_i == 0)
            )
            if dist < threshold or ghost:
                overlap = dist < DISORDER_CONFIG["OVERLAP_SITE_THRESHOLD"]
                bond_group_j = g_i if independent_assemblies else g_j
                if is_implicit_sp_disorder or overlap or ghost or not self._are_bonded(symbol_i, symbol_j, dist, g_i, bond_group_j):
                    add_or_promote_edge(
                        self.graph, i, j, "geometric", distance=dist
                    )

    def _too_close_to_coexist(self, i: int, j: int, dist: float) -> bool:
        """Two partial sites that one configuration cannot both hold.

        No two metals are this close, and neither are two H on two different
        ordered atoms (both positions of one proton), whatever their names.
        Elsewhere the disorder of the carrier decides; light-atom ligands are
        also listed as split positions that other rules pair up.
        """
        first, second = self.info.symbols[i], self.info.symbols[j]
        occupancy = self.info.occupancies
        if max(occupancy[i], occupancy[j]) >= 0.999:
            return False
        if first in ("H", "D") and second in ("H", "D"):
            if dist >= 1.0:
                return False
            carriers = self._ordered_carrier(i), self._ordered_carrier(j)
            return None not in carriers and carriers[0] != carriers[1]
        return (
            is_metal_element(first)
            and is_metal_element(second)
            and dist < DISORDER_CONFIG["HARD_SPHERE_THRESHOLD"]
        )

    def _ordered_carrier(self, hydrogen: int):
        """The nearest non-H atom of an H, if it is fully occupied and bonded."""
        # Asked for every close pair of H: found once per H.
        carriers = self.__dict__.setdefault("_carriers", {})
        if hydrogen not in carriers:
            if "_heavy_atoms" not in self.__dict__:
                self._heavy_atoms = [
                    k
                    for k, s in enumerate(self.info.symbols)
                    if s not in ("H", "D")
                ]
            carriers[hydrogen] = None
            heavy = self._heavy_atoms
            if heavy:
                nearest = heavy[int(np.argmin(self.dist_matrix[hydrogen, heavy]))]
                if (
                    self.dist_matrix[hydrogen, nearest] <= 1.25
                    and self.info.occupancies[nearest] >= 0.999
                ):
                    carriers[hydrogen] = nearest
        return carriers[hydrogen]

    def _add_implicit_sp_conflicts(self):
        """
        Add mutual-exclusion edges for implicit special-position disorder.

        Atoms with dg=0 and 0 < occ < 1 are copies of the same atom placed at
        symmetry-equivalent positions on a special position.  Instead of using a
        fixed distance threshold (which fails when intra-site and inter-site
        distances overlap), we use proximity clustering:

        1. Group atoms by asym_id (all copies of same asymmetric-unit atom).
        2. Compute expected site multiplicity = round(1/occ).
        3. Cluster the N copies into N/multiplicity groups using hierarchical
           clustering on the pairwise distance matrix.
        4. Add all-pairs conflict edges within each cluster.

        This correctly identifies same-site copies regardless of absolute
        distances.

        H atoms are included ONLY when they lack a full-occupancy bonded center
        that would handle them via valence/tetrahedral decomposition.  Specifically,
        H atoms whose nearest bonded non-H neighbor is partial-occupancy (e.g.,
        water H bonded to O with occ<1) are included because C2b skips such
        centers.  H atoms bonded to full-occ centers (e.g., N4 in DAP-4) are
        excluded — their disorder is orientational and handled by tetrahedral
        decomposition from that full-occ center.
        """
        has_asym_info = hasattr(self.info, "asym_id") and self.info.asym_id
        if not has_asym_info:
            return

        from collections import defaultdict

        # Pre-compute: for each H atom with dg=0, occ<1, find if it has a
        # full-occupancy bonded non-H center.  If so, valence decomposition
        # from that center will handle it; exclude from SP clustering.
        #
        # Exception: "multi-site" SP disorder.  When a group of symmetry-
        # equivalent H copies (same asym_id) has round(n_copies * occ) > 1,
        # the H is NOT pure orientational disorder about a single center
        # (DAP-4 NH4+ case, round(4 * 0.25) = 1).  It is genuine multi-site
        # SP disorder where only a subset of the copies coexist (DAP-7
        # hydrazinium H1C case, round(4 * 0.5) = 2).  Valence decomposition
        # cannot resolve this because it only sees one center at a time;
        # include such H atoms in SP clustering so pairwise conflicts are
        # added correctly.
        h_needs_sp_clustering = set()
        n_atoms = len(self.info.labels)

        h_asym_copies: dict = defaultdict(list)
        for i in range(n_atoms):
            if (self.info.symbols[i] in ("H", "D")
                    and self.info.disorder_groups[i] == 0
                    and 0 < self.info.occupancies[i] < 1.0
                    and i < len(self.info.asym_id)):
                h_asym_copies[self.info.asym_id[i]].append(i)

        multi_site_h: set = set()
        for asym_id, h_indices in h_asym_copies.items():
            n_copies = len(h_indices)
            if n_copies < 2:
                continue
            occ = self.info.occupancies[h_indices[0]]
            n_sites = max(1, round(n_copies * occ))
            if n_sites > 1:
                multi_site_h.update(h_indices)

        for i in range(n_atoms):
            if (self.info.symbols[i] in ("H", "D")
                    and self.info.disorder_groups[i] == 0
                    and 0 < self.info.occupancies[i] < 1.0):
                if i in multi_site_h:
                    h_needs_sp_clustering.add(i)
                    continue
                # Check if any bonded non-H neighbor has full occupancy
                has_full_occ_center = False
                for j in range(n_atoms):
                    if i == j:
                        continue
                    if self.info.symbols[j] in ("H", "D"):
                        continue
                    dist = self.dist_matrix[i, j]
                    if dist < DISORDER_CONFIG["SP_H_BOND_DETECTION_CUTOFF"]:
                        if self.info.occupancies[j] >= 1.0:
                            has_full_occ_center = True
                            break
                if not has_full_occ_center:
                    h_needs_sp_clustering.add(i)

        # Collect implicit SP disorder atoms grouped by asym_id:
        # - Non-H atoms: always included
        # - H atoms: only if they lack a full-occ bonded center
        #
        # When site_symmetry_order data is available, use it as a positive
        # confirmation that the atom is on a special position (order > 1).
        # Atoms with order == 1 (general position) are excluded even if they
        # happen to be partial-occupancy — they are not SP disorder.
        # When site_symmetry_order is absent (older CIFs), fall back to the
        # occupancy-only heuristic (backward compatible).
        sp_groups = defaultdict(list)
        for i in range(n_atoms):
            if (self.info.disorder_groups[i] == 0
                    and 0 < self.info.occupancies[i] < 1.0
                    and i < len(self.info.asym_id)):
                # Gate on site_symmetry_order when available.
                # Only skip atoms that are on a strict general position (order=1)
                # AND whose occupancy implies all copies can coexist (occ≈1/n_symops
                # but n_copies*occ ≈ n_copies).  We cannot compute n_copies here,
                # so we defer that check to the downstream n_sites >= n_copies guard
                # (line ~486).  We only use site_sym_order as a positive signal:
                # order > 1 guarantees SP disorder; order == 1 is ambiguous and
                # must be allowed through so the downstream check can decide.
                # (Removing the order<=1 skip fixes NatComm-1 S1/N1 which are on
                # general positions but still have fractional occupancy because
                # 24 symops generate 24 copies of which only 6 can coexist.)
                if self.info.symbols[i] in ("H", "D"):
                    if i not in h_needs_sp_clustering:
                        continue
                sp_groups[self.info.asym_id[i]].append(i)

        # Pre-compute connected-component fragment ids over full-occupancy
        # heavy atoms.  This is only needed when there are multi-site H
        # atoms whose proximity-only clustering can be misled by lattice
        # coincidences (DAP-7 H1C: copies anchored to different hydrazinium
        # cations happen to lie 1.44 Å apart, making them look like SP
        # equivalents even though they belong to chemically distinct
        # cations).  Bucketing H copies by their nearest full-occ anchor's
        # fragment restores the correct semantics: only H atoms anchored
        # to the same chemical fragment compete for the same proton site.
        heavy_anchor_fragment: dict = {}
        if multi_site_h:
            heavy_graph = nx.Graph()
            for a in range(n_atoms):
                if self.info.symbols[a] in ("H", "D"):
                    continue
                if self.info.occupancies[a] < 1.0:
                    continue
                heavy_graph.add_node(a)
            for a in heavy_graph.nodes():
                for b in heavy_graph.nodes():
                    if a >= b:
                        continue
                    d = self.dist_matrix[a, b]
                    if d >= 2.0:
                        continue
                    if self._are_bonded(
                        self.info.symbols[a], self.info.symbols[b], d,
                        self.info.disorder_groups[a],
                        self.info.disorder_groups[b],
                    ):
                        heavy_graph.add_edge(a, b)
            for fid, comp in enumerate(nx.connected_components(heavy_graph)):
                for atom in comp:
                    heavy_anchor_fragment[atom] = fid

        def _bucket_indices_by_anchor(indices_list):
            """Partition multi-site H copies by full-occ anchor fragment.

            Returns a list of buckets (each a list of atom indices) ready for
            independent proximity clustering.  Non-H atoms and H atoms that
            have no full-occ heavy anchor fall through as a single bucket so
            existing behaviour is preserved.
            """
            if not heavy_anchor_fragment:
                return [list(indices_list)]
            # Only re-bucket multi-site H copies; everything else stays whole.
            if not all(idx in multi_site_h for idx in indices_list):
                return [list(indices_list)]

            cutoff = DISORDER_CONFIG["SP_H_BOND_DETECTION_CUTOFF"]
            buckets: dict = defaultdict(list)
            unbucketed: list = []
            for h_idx in indices_list:
                best_anchor = None
                best_dist = np.inf
                for j in range(n_atoms):
                    if j == h_idx:
                        continue
                    if self.info.symbols[j] in ("H", "D"):
                        continue
                    if j not in heavy_anchor_fragment:
                        continue
                    d = self.dist_matrix[h_idx, j]
                    if d < cutoff and d < best_dist:
                        best_dist = d
                        best_anchor = j
                if best_anchor is None:
                    unbucketed.append(h_idx)
                else:
                    buckets[heavy_anchor_fragment[best_anchor]].append(h_idx)
            if not buckets:
                return [list(indices_list)]
            result = list(buckets.values())
            if unbucketed:
                # Unbucketed H copies (no full-occ anchor) keep the legacy
                # all-pairs proximity behaviour amongst themselves.
                result.append(unbucketed)
            return result

        for asym_id, indices in sp_groups.items():
            for bucket in _bucket_indices_by_anchor(indices):
                self._cluster_and_add_sp_edges(bucket)

    def _cluster_and_add_sp_edges(self, indices):
        """Run hierarchical proximity clustering over a single SP bucket and
        add mutual-exclusion edges within each resulting cluster."""
        n_copies = len(indices)
        if n_copies < 2:
            return

        occ = self.info.occupancies[indices[0]]

        # Compute expected number of physical sites.
        # Primary method: n_sites = round(n_copies * occ)
        # This is more robust than round(1/occ) for non-standard
        # occupancies like 0.06 or 0.04.
        n_sites = max(1, round(n_copies * occ))
        multiplicity = n_copies // n_sites if n_sites > 0 else n_copies

        # If division isn't clean, try round(1/occ) as fallback
        if n_copies % n_sites != 0:
            multiplicity_alt = max(1, round(1.0 / occ))
            if n_copies % multiplicity_alt == 0:
                multiplicity = multiplicity_alt
                n_sites = n_copies // multiplicity

        if n_sites < 1 or n_sites >= n_copies:
            return

        # Recover screened-out distances in one minimum-image call per
        # symmetry orbit. Keep the global screening matrix unchanged.
        sub_dists = self.dist_matrix[np.ix_(indices, indices)]
        rows, cols = np.nonzero(np.triu(np.isinf(sub_dists), k=1))
        if len(rows):
            coords = self.info.frac_coords[indices]
            distances = self._lengths((coords[rows] - coords[cols])[None])[0]
            sub_dists[rows, cols] = sub_dists[cols, rows] = distances

        # NumPy-only equivalent of scipy.cluster.hierarchy
        # linkage(method="complete") + fcluster(criterion="maxclust"), so the
        # phone profile (NumPy + NetworkX) needs no SciPy here.
        labels = _complete_linkage_maxclust(sub_dists, n_sites)
        for cluster_id in set(labels):
            cluster_members = [k for k in range(n_copies)
                               if labels[k] == cluster_id]
            for ii in range(len(cluster_members)):
                for jj in range(ii + 1, len(cluster_members)):
                    a, b = cluster_members[ii], cluster_members[jj]
                    u, v = indices[a], indices[b]
                    add_or_promote_edge(
                        self.graph,
                        u,
                        v,
                        "implicit_sp",
                        distance=sub_dists[a, b],
                    )

    def _are_bonded(self, s1, s2, dist, group1=0, group2=0):
        if group1 != 0 and group2 != 0 and group1 != group2:
            return False

        is_metal1 = s1 in TRANSITION_METALS
        is_metal2 = s2 in TRANSITION_METALS
        is_nonmetal1 = not is_metal1
        is_nonmetal2 = not is_metal2
        
        if (is_metal1 and is_nonmetal2) or (is_metal2 and is_nonmetal1):
            if dist > BONDING_THRESHOLDS["METAL_NONMETAL_COVALENT_MAX"]: # 2.05
                return False
            else:
                return True

        if bool({"H", "D"}.intersection({s1, s2})):
            if bool({"C", "N", "O", "S", "P"}.intersection({s1, s2})):
                return (
                    BONDING_THRESHOLDS["H_CNO_THRESHOLD_MIN"]
                    < dist
                    < BONDING_THRESHOLDS["H_CNO_THRESHOLD_MAX"]
                )
            elif bool({"H", "D"}.intersection({s1, s2})):
                return BONDING_THRESHOLDS["HH_BOND_POSSIBLE"]
            else:
                return (
                    BONDING_THRESHOLDS["H_OTHER_THRESHOLD_MIN"]
                    < dist
                    < BONDING_THRESHOLDS["H_OTHER_THRESHOLD_MAX"]
                )
        elif bool({"C", "N", "O"}.intersection({s1, s2})):
            return (
                BONDING_THRESHOLDS["CNO_THRESHOLD_MIN"]
                < dist
                < BONDING_THRESHOLDS["CNO_THRESHOLD_MAX"]
            )
        elif bool(
            {"C", "N", "O"}.intersection({s1}) and {"C", "N", "O"}.intersection({s2})
        ):
            return (
                BONDING_THRESHOLDS["CNO_PAIR_THRESHOLD_MIN"]
                < dist
                < BONDING_THRESHOLDS["CNO_PAIR_THRESHOLD_MAX"]
            )
        else:
            return (
                BONDING_THRESHOLDS["GENERAL_THRESHOLD_MIN"]
                < dist
                < BONDING_THRESHOLDS["GENERAL_THRESHOLD_MAX"]
            )

    def _resolve_valence_conflicts(self):
        n_atoms = len(self.info.labels)
        has_asym_info = hasattr(self.info, "asym_id") and self.info.asym_id
        has_site_sym = (
            hasattr(self.info, "site_symmetry_order")
            and self.info.site_symmetry_order
        )
        connectivity_graph = nx.Graph()
        for i in range(n_atoms):
            connectivity_graph.add_node(i)

        # Simple connectivity for valence check — iterate only close pairs
        symbols = self.info.symbols
        dg = self.info.disorder_groups
        for idx in range(len(self._close_pairs)):
            if self._close_pair_dists[idx] >= 2.0:
                continue
            i, j = int(self._close_pairs[idx, 0]), int(self._close_pairs[idx, 1])
            if self._are_bonded(
                symbols[i], symbols[j],
                self._close_pair_dists[idx],
                dg[i], dg[j],
            ):
                connectivity_graph.add_edge(i, j)

        for center_idx in range(n_atoms):
            neighbors = list(connectivity_graph.neighbors(center_idx))
            if not neighbors:
                continue
            sym = self.info.symbols[center_idx]
            max_c = MAX_COORDINATION_NUMBERS.get(sym, DEFAULT_MAX_COORDINATION)

            # Change C2: When asym_id is available, filter out neighbors that are
            # symmetry copies of the center atom itself (same asym_id AND same dg).
            # This prevents metals on special positions from seeing their own
            # periodic copies as spurious "too many neighbors".
            if has_asym_info:
                center_asym = (
                    self.info.asym_id[center_idx]
                    if center_idx < len(self.info.asym_id)
                    else -1
                )
                neighbors = [
                    n for n in neighbors
                    if not (
                        n < len(self.info.asym_id)
                        and self.info.asym_id[n] == center_asym
                        and self.info.disorder_groups[n] == self.info.disorder_groups[center_idx]
                    )
                ]

            if len(neighbors) > max_c:
                # C2b: Skip _decompose_cliques entirely for dg=0 centers
                # with occupancy < 1.0.  These are special-position framework
                # atoms whose partial occupancy arises from sso > 1, NOT from
                # genuine disorder.  Their expanded neighbours are all legitimate
                # framework bonds; generating mutual-exclusion edges between them
                # would incorrectly forbid co-existing framework atoms (e.g.
                # S1/N1/C1/Cd1 in NatComm-1).
                center_dg = self.info.disorder_groups[center_idx]
                center_occ = self.info.occupancies[center_idx]
                if center_dg == 0 and center_occ < 1.0:
                    continue

                # Skip valence decomposition for centers with explicit disorder
                # groups (dg != 0).  These are already handled by conformer and
                # explicit conflict logic; adding valence conflicts would create
                # spurious exclusion edges (e.g. Cl3-O in ClO4- of PAP-HM4).
                if center_dg != 0:
                    continue

                low_occ = [n for n in neighbors if self.info.occupancies[n] < 1.0]

                # When center has dg=0, only consider neighbors that ALSO have
                # dg=0.  Neighbors with dg!=0 are already handled by conformer/
                # explicit conflict logic and should not be double-processed.
                if center_dg == 0:
                    low_occ = [n for n in low_occ
                               if self.info.disorder_groups[n] == 0]

                if len(low_occ) > 1:
                    _max_n = DISORDER_CONFIG["CLIQUE_DECOMP_MAX_NEIGHBORS"]
                    # SP-center pre-filtering: when n_low exceeds the clique-decomp
                    # cap AND the center sits on a special position (sso > 1), the
                    # large neighbor count is caused by symmetry expansion producing
                    # many copies of each unique H site.  Pre-filter to one
                    # representative per asym_id group (nearest to center), run
                    # tetrahedral/trigonal decomposition on the reduced set, then
                    # expand the picked representatives back to their full site
                    # clusters and mark the non-picked clusters as conflicting.
                    center_sso = 1
                    if has_site_sym and center_idx < len(self.info.site_symmetry_order):
                        center_sso = self.info.site_symmetry_order[center_idx]

                    if len(low_occ) > _max_n and has_asym_info and center_sso > 1:
                        low_occ, asym_id_to_cluster = self._prefilter_sp_neighbors(
                            low_occ, center_idx
                        )
                    else:
                        asym_id_to_cluster = None

                    self._decompose_cliques(low_occ, center_idx,
                                           asym_id_to_cluster=asym_id_to_cluster)

    def _prefilter_sp_neighbors(self, low_occ: List[int], center_idx: int):
        """
        Pre-filter low-occupancy neighbors for a special-position center.

        When a full-occupancy center on a special position (sso > 1) has far
        more partial-occ neighbors than CLIQUE_DECOMP_MAX_NEIGHBORS, the excess
        is caused by symmetry expansion: each unique asymmetric-unit H site
        generates many symmetry copies, all of which appear as neighbors.

        This method:
        1. Groups low_occ neighbors by asym_id.
        2. For each asym_id group, picks the single representative nearest to
           the center atom.
        3. Returns the reduced list of representatives plus a mapping
           {asym_id: [all_copies_in_group]} for later expansion.

        Parameters
        ----------
        low_occ : List[int]
            Indices of low-occupancy neighbor atoms.
        center_idx : int
            Index of the center atom.

        Returns
        -------
        representatives : List[int]
            One representative index per asym_id group.
        asym_id_to_cluster : dict
            Maps asym_id → list of all atom indices in that group.
        """
        from collections import defaultdict
        asym_id_to_cluster = defaultdict(list)
        for n in low_occ:
            ai = (
                self.info.asym_id[n]
                if n < len(self.info.asym_id)
                else n  # fallback: treat each atom as its own group
            )
            asym_id_to_cluster[ai].append(n)

        representatives = []
        for ai, cluster in asym_id_to_cluster.items():
            # Pick the atom nearest to the center
            nearest = min(cluster, key=lambda n: self._distance(center_idx, n))
            representatives.append(nearest)

        logger.debug(
            "SP pre-filter: center=%d sso>1, reduced %d neighbors → %d "
            "representatives (%d asym_id groups)",
            center_idx, len(low_occ), len(representatives), len(asym_id_to_cluster)
        )
        return representatives, dict(asym_id_to_cluster)

    def _is_same_parent_pair(self, i_idx: int, j_idx: int) -> bool:
        """
        Return True if i_idx and j_idx are symmetry copies of the same
        asymmetric-unit atom (same asym_id AND same disorder_group) AND
        both have full occupancy.

        Full-occupancy same-parent pairs must never receive conflict edges —
        they are the same physical atom at different unit-cell positions and
        must always coexist in the ordered structure.

        Partial-occupancy (occ < 1.0) same-parent pairs with dg=0 are
        genuinely competing copies on special positions — they MUST be
        allowed to have conflict edges.
        """
        has_asym_info = hasattr(self.info, "asym_id") and self.info.asym_id
        if not has_asym_info:
            return False
        if i_idx >= len(self.info.asym_id) or j_idx >= len(self.info.asym_id):
            return False
        same_parent = (
            self.info.asym_id[i_idx] == self.info.asym_id[j_idx]
            and self.info.disorder_groups[i_idx] == self.info.disorder_groups[j_idx]
        )
        if not same_parent:
            return False
        # Partial-occupancy atoms with dg=0 are genuinely competing copies,
        # NOT identical atoms at different unit-cell positions.
        # Require strictly positive occupancy: zero-occ atoms are dummy/
        # placeholder positions, not disorder copies.
        occ_i = self.info.occupancies[i_idx]
        occ_j = self.info.occupancies[j_idx]
        if (self.info.disorder_groups[i_idx] == 0
                and 0 < occ_i < 1.0
                and 0 < occ_j < 1.0):
            return False
        return True

    def _decompose_cliques(self, atom_indices: List[int], center_idx: int,
                           asym_id_to_cluster=None):
        """
        Decompose a set of low-occupancy neighbors into mutually-exclusive groups.

        Parameters
        ----------
        atom_indices : List[int]
            Indices of low-occupancy neighbor atoms (may be pre-filtered
            representatives when asym_id_to_cluster is provided).
        center_idx : int
            Index of the center atom.
        asym_id_to_cluster : dict or None
            When provided (SP pre-filter case), maps asym_id → list of all
            atom indices in that site cluster.  After geometry matching on
            the representative level, the disjoint-group constraints are
            expanded back to full clusters.
        """
        center_frac = self.info.frac_coords[center_idx]
        relative_positions = []
        for idx in atom_indices:
            atom_frac = self.info.frac_coords[idx]
            delta = self._mic_fractional(atom_frac - center_frac)
            relative_positions.append(delta)

        cart_positions = [frac_to_cart(rel, self.lattice) for rel in relative_positions]

        center_sym = self.info.symbols[center_idx]
        n_low = len(atom_indices)

        _max_n = DISORDER_CONFIG["CLIQUE_DECOMP_MAX_NEIGHBORS"]

        # SP pre-filter case: asym_id_to_cluster is provided.
        # atom_indices are one representative per asym_id group (e.g., 4 reps
        # for NH4+: H1C, H1D, H1E, H1F).
        #
        # Strategy:
        #   1. Within each cluster, add mutual-exclusion edges (only 1 copy
        #      per H site can survive).
        #   2. Run geometry matching (tetrahedral/trigonal) on the
        #      representative positions to find valid coordination groups.
        #   3. Expand the geometry results back to full clusters so that
        #      atoms in incompatible clusters are properly excluded.
        if asym_id_to_cluster is not None:
            # Step 1: within-cluster mutual exclusion
            self._apply_sp_cluster_conflicts(asym_id_to_cluster)

            # Step 2+3: geometry matching on representatives, expanded to clusters
            if n_low == 4 and center_sym in ["N", "P", "S"]:
                # Exactly 4 groups — check if they form a single valid tetrahedron
                self._sp_tetrahedral_single(
                    atom_indices, cart_positions, asym_id_to_cluster,
                    center_idx
                )
            elif n_low >= 8 and center_sym in ["N", "P", "S"]:
                # Multiple tetrahedral alternatives — enumerate on representatives
                self._sp_geometry_match(
                    atom_indices, cart_positions, asym_id_to_cluster,
                    group_size=4, target_angle=109.5
                )
            elif n_low == 3 and center_sym in ["N", "C"]:
                # Exactly 3 groups — check if they form a single valid trigonal
                self._sp_trigonal_single(
                    atom_indices, cart_positions, asym_id_to_cluster,
                    center_idx
                )
            elif n_low >= 6 and center_sym in ["N", "C"]:
                # Multiple trigonal alternatives
                self._sp_geometry_match(
                    atom_indices, cart_positions, asym_id_to_cluster,
                    group_size=3, target_angle=109.5
                )
            else:
                # Fallback: mutual exclusion on representatives, expanded
                self._sp_fallback_exclusion(
                    atom_indices, asym_id_to_cluster
                )
            return

        # --- Normal (non-SP) path ---

        # Tetrahedral decomposition: NH4+, PO4, SO4, etc.
        if n_low >= 8 and n_low <= _max_n and center_sym in ["N", "P", "S"]:
            self._find_tetrahedral_groups(atom_indices, cart_positions)

        # Trigonal decomposition: NH3, CH3 (methyl rotation disorder)
        elif n_low >= 6 and n_low <= _max_n and center_sym in ["N", "C"]:
            self._find_trigonal_groups(atom_indices, cart_positions)

        else:
            # Fallback: mutually exclusive.  That leaves one of them, so
            # neighbours whose occupancies ask for more than one are not all
            # alternatives: only those sharing a position are.
            crowd = sum(self.info.occupancies[k] for k in atom_indices) > (
                1.0 + DISORDER_CONFIG["OCCUPANCY_SUM_TOLERANCE"]
            )
            for i_idx in atom_indices:
                for j_idx in atom_indices:
                    if i_idx < j_idx:
                        if self._is_same_parent_pair(i_idx, j_idx):
                            continue
                        g_i = self.info.disorder_groups[i_idx]
                        g_j = self.info.disorder_groups[j_idx]
                        if g_i != 0 and g_j != 0 and g_i == g_j:
                            continue
                        if crowd and self.dist_matrix[i_idx, j_idx] >= (
                            DISORDER_CONFIG["SHORTEST_HEAVY_BOND_A"]
                        ):
                            continue
                        add_or_promote_edge(self.graph, i_idx, j_idx, "valence")

    # ------------------------------------------------------------------
    # SP cluster helpers
    # ------------------------------------------------------------------

    def _apply_sp_cluster_conflicts(self, asym_id_to_cluster: dict):
        """
        Add within-cluster mutual-exclusion edges for SP pre-filtered sites.

        For each asym_id group (e.g., all copies of H1C bonded to a given N1),
        add conflict edges between every pair of copies so the MWIS solver
        picks at most one copy per H site.

        NOTE: This method intentionally does NOT touch cross-cluster edges.
        Cross-cluster relationships (compatible vs incompatible groups) are
        determined by the geometry-matching methods that run after this.
        """
        for ai, cluster in asym_id_to_cluster.items():
            for ii in range(len(cluster)):
                for jj in range(ii + 1, len(cluster)):
                    u, v = cluster[ii], cluster[jj]
                    if self._is_same_parent_pair(u, v):
                        continue
                    add_or_promote_edge(self.graph, u, v, "valence_geometry")

    def _sp_tetrahedral_single(self, reps, cart_positions,
                               asym_id_to_cluster, center_idx):
        """
        Handle exactly 4 representative groups around a tetrahedral center.

        Finds all valid tetrahedra (1-per-cluster combos with good geometry)
        and applies disjoint-group constraints: atoms in the same tetrahedron
        are compatible (no cross-cluster conflict); atoms in different
        tetrahedra conflict.  Any atom not in any valid tetrahedron conflicts
        with all atoms from other clusters.
        """
        valid_groups = self._sp_collect_valid_groups(
            asym_id_to_cluster, center_idx,
            group_size=4, target_angle=109.5, threshold=60.0,
            max_collect=200
        )
        self._sp_apply_group_constraints(
            valid_groups, asym_id_to_cluster, group_size=4
        )
        logger.debug(
            "SP tetrahedral single: found %d valid tetrahedra for center %d",
            len(valid_groups), center_idx
        )

    def _sp_trigonal_single(self, reps, cart_positions,
                            asym_id_to_cluster, center_idx):
        """
        Handle exactly 3 representative groups around a trigonal center.
        """
        valid_groups = self._sp_collect_valid_groups(
            asym_id_to_cluster, center_idx,
            group_size=3, target_angle=109.5, threshold=30.0,
            max_collect=200
        )
        self._sp_apply_group_constraints(
            valid_groups, asym_id_to_cluster, group_size=3
        )
        logger.debug(
            "SP trigonal single: found %d valid trigonal groups for center %d",
            len(valid_groups), center_idx
        )

    def _sp_collect_valid_groups(self, asym_id_to_cluster, center_idx,
                                 group_size, target_angle, threshold,
                                 max_collect=200):
        """
        Enumerate 1-per-cluster combinations and collect those with geometry
        scores below threshold.  Uses vectorized numpy angle matrices to avoid
        per-combo trig calls.

        Returns list of tuples, each tuple = (score, atom_indices) where
        atom_indices is a tuple of `group_size` atom indices (one per cluster).
        """
        center_frac = self.info.frac_coords[center_idx]
        cluster_keys = list(asym_id_to_cluster.keys())[:group_size]

        # Build atom lists and unit-vector arrays per cluster
        cluster_atoms = []   # cluster_atoms[k] = list of atom indices
        cluster_units = []   # cluster_units[k] = (n_k, 3) unit vectors
        for ai in cluster_keys:
            atoms = asym_id_to_cluster[ai]
            # Compute relative Cartesian positions via MIC
            delta_fracs = self.info.frac_coords[atoms] - center_frac
            delta_fracs = self._mic_fractional(delta_fracs)
            rel_carts = delta_fracs @ self.lattice  # (n_k, 3)
            norms = np.linalg.norm(rel_carts, axis=1, keepdims=True)
            norms = np.where(norms < 1e-8, 1.0, norms)  # avoid /0
            units = rel_carts / norms
            cluster_atoms.append(list(atoms))
            cluster_units.append(units)

        # Pre-compute pairwise angle matrices for all cluster pairs
        # angle_mats[(ki, kj)] is shape (n_ki, n_kj) in degrees
        pair_indices = [(ki, kj)
                        for ki in range(group_size)
                        for kj in range(ki + 1, group_size)]
        angle_mats = {}
        for ki, kj in pair_indices:
            # dot product matrix: (n_ki, n_kj)
            dots = cluster_units[ki] @ cluster_units[kj].T
            dots = np.clip(dots, -1.0, 1.0)
            angle_mats[(ki, kj)] = np.abs(
                np.degrees(np.arccos(dots)) - target_angle
            )  # pre-compute |angle - target|

        cluster_sizes = [len(c) for c in cluster_atoms]
        total_combos = 1
        for s in cluster_sizes:
            total_combos *= s

        MAX_ENUM = 200000
        MAX_SAMPLE = 50000

        valid_groups = []

        if group_size == 4 and total_combos <= MAX_ENUM:
            # Fully vectorized for tetrahedral case (most common)
            # Build all combos as index arrays and score in batches
            s0, s1, s2, s3 = cluster_sizes
            # Sum up 6 pairwise deviation matrices
            # For combo (a,b,c,d): score = AM01[a,b] + AM02[a,c] + AM03[a,d]
            #                              + AM12[b,c] + AM13[b,d] + AM23[c,d]
            AM01 = angle_mats[(0, 1)]  # (s0, s1)
            AM02 = angle_mats[(0, 2)]  # (s0, s2)
            AM03 = angle_mats[(0, 3)]  # (s0, s3)
            AM12 = angle_mats[(1, 2)]  # (s1, s2)
            AM13 = angle_mats[(1, 3)]  # (s1, s3)
            AM23 = angle_mats[(2, 3)]  # (s2, s3)

            # Build 4D score array via broadcasting:
            # score[a,b,c,d] = AM01[a,b] + AM02[a,c] + AM03[a,d]
            #                + AM12[b,c] + AM13[b,d] + AM23[c,d]
            scores_4d = (
                AM01[:, :, None, None]   # (s0,s1,1,1)
                + AM02[:, None, :, None] # (s0,1,s2,1)
                + AM03[:, None, None, :] # (s0,1,1,s3)
                + AM12[None, :, :, None] # (1,s1,s2,1)
                + AM13[None, :, None, :] # (1,s1,1,s3)
                + AM23[None, None, :, :] # (1,1,s2,s3)
            )

            # Find all combos below threshold
            valid_mask = scores_4d < threshold
            valid_indices = np.argwhere(valid_mask)  # (N_valid, 4)

            if len(valid_indices) > 0:
                valid_scores = scores_4d[valid_mask]
                # Sort by score, keep top max_collect
                order = np.argsort(valid_scores)[:max_collect]
                for idx in order:
                    combo = valid_indices[idx]
                    score = valid_scores[idx]
                    atoms = tuple(
                        cluster_atoms[k][combo[k]] for k in range(4)
                    )
                    valid_groups.append((float(score), atoms))

        elif group_size == 3 and total_combos <= MAX_ENUM:
            # Vectorized for trigonal case
            s0, s1, s2 = cluster_sizes
            AM01 = angle_mats[(0, 1)]
            AM02 = angle_mats[(0, 2)]
            AM12 = angle_mats[(1, 2)]

            scores_3d = (
                AM01[:, :, None]
                + AM02[:, None, :]
                + AM12[None, :, :]
            )

            valid_mask = scores_3d < threshold
            valid_indices = np.argwhere(valid_mask)

            if len(valid_indices) > 0:
                valid_scores = scores_3d[valid_mask]
                order = np.argsort(valid_scores)[:max_collect]
                for idx in order:
                    combo = valid_indices[idx]
                    score = valid_scores[idx]
                    atoms = tuple(
                        cluster_atoms[k][combo[k]] for k in range(3)
                    )
                    valid_groups.append((float(score), atoms))

        else:
            # Fallback: sampling for very large combo spaces
            import random
            from itertools import product as iproduct

            def _score_combo(combo):
                total = 0.0
                for ki, kj in pair_indices:
                    total += angle_mats[(ki, kj)][combo[ki], combo[kj]]
                return total

            if total_combos <= MAX_ENUM:
                index_lists = [list(range(s)) for s in cluster_sizes]
                for combo in iproduct(*index_lists):
                    s = _score_combo(combo)
                    if s < threshold:
                        atoms = tuple(cluster_atoms[k][combo[k]]
                                      for k in range(group_size))
                        valid_groups.append((float(s), atoms))
                        if len(valid_groups) >= max_collect:
                            break
            else:
                seen = set()
                for _ in range(MAX_SAMPLE):
                    combo = tuple(random.randint(0, cluster_sizes[k] - 1)
                                  for k in range(group_size))
                    if combo in seen:
                        continue
                    seen.add(combo)
                    s = _score_combo(combo)
                    if s < threshold:
                        atoms = tuple(cluster_atoms[k][combo[k]]
                                      for k in range(group_size))
                        valid_groups.append((float(s), atoms))
                        if len(valid_groups) >= max_collect:
                            break

        valid_groups.sort(key=lambda x: x[0])
        return valid_groups

    def _sp_apply_group_constraints(self, valid_groups, asym_id_to_cluster,
                                     group_size):
        """
        Apply graph constraints based on valid geometry groups.

        Uses numpy boolean arrays for fast compatibility checks instead of
        Python set intersections.
        """
        cluster_keys = list(asym_id_to_cluster.keys())[:group_size]

        if not valid_groups:
            # No valid geometry found — fallback: all cross-cluster pairs conflict
            for ki in range(len(cluster_keys)):
                for kj in range(ki + 1, len(cluster_keys)):
                    for u in asym_id_to_cluster[cluster_keys[ki]]:
                        for v in asym_id_to_cluster[cluster_keys[kj]]:
                            if self._is_same_parent_pair(u, v):
                                continue
                            add_or_promote_edge(self.graph, u, v, "valence_geometry")
            return

        n_groups = len(valid_groups)

        # For each cluster, build atom→local_index map and
        # a boolean matrix: membership[local_idx, group_idx]
        cluster_local_maps = []  # list of {atom_idx: local_idx}
        cluster_memberships = []  # list of (n_atoms_in_cluster, n_groups) bool arrays
        for ki, ai in enumerate(cluster_keys):
            atoms = asym_id_to_cluster[ai]
            local_map = {a: li for li, a in enumerate(atoms)}
            membership = np.zeros((len(atoms), n_groups), dtype=bool)
            cluster_local_maps.append(local_map)
            cluster_memberships.append(membership)

        # Fill membership arrays from valid_groups
        for gi, (score, group_atoms) in enumerate(valid_groups):
            for ki in range(group_size):
                a = group_atoms[ki]
                local_map = cluster_local_maps[ki]
                if a in local_map:
                    cluster_memberships[ki][local_map[a], gi] = True

        # For each pair of clusters, compute compatibility matrix
        # compatible[u_local, v_local] = any(membership_ki[u] & membership_kj[v])
        for ki in range(group_size):
            for kj in range(ki + 1, group_size):
                atoms_ki = asym_id_to_cluster[cluster_keys[ki]]
                atoms_kj = asym_id_to_cluster[cluster_keys[kj]]
                mem_ki = cluster_memberships[ki]  # (n_ki, n_groups)
                mem_kj = cluster_memberships[kj]  # (n_kj, n_groups)

                # compatible_mat[u, v] = True if they share any group
                # = (mem_ki @ mem_kj.T) > 0
                compatible_mat = (mem_ki.astype(np.int8) @ mem_kj.astype(np.int8).T) > 0

                for ui, u in enumerate(atoms_ki):
                    for vi, v in enumerate(atoms_kj):
                        if self._is_same_parent_pair(u, v):
                            continue
                        if compatible_mat[ui, vi]:
                            # Compatible — remove geometric conflict if present
                            if self.graph.has_edge(u, v):
                                if self.graph[u][v].get("conflict_type") == "geometric":
                                    self.graph.remove_edge(u, v)
                        else:
                            add_or_promote_edge(self.graph, u, v, "valence_geometry")

    def _sp_geometry_match(self, reps, cart_positions, asym_id_to_cluster,
                           group_size, target_angle):
        """
        Geometry matching on representatives with >= 2*group_size candidates.

        Enumerate combinations of `group_size` representatives, score each by
        angular deviation from `target_angle`, then apply disjoint-group
        constraints expanded to full clusters.
        """
        n = len(reps)
        candidates = []
        for combo in combinations(range(n), group_size):
            combo_pos = [cart_positions[i] for i in combo]
            angles = []
            for i in range(group_size):
                for j in range(i + 1, group_size):
                    v1 = combo_pos[i]
                    v2 = combo_pos[j]
                    if np.allclose(v1, 0) or np.allclose(v2, 0):
                        continue
                    angles.append(np.degrees(angle_between_vectors(v1, v2)))
            if angles:
                score = sum(abs(a - target_angle) for a in angles)
                candidates.append((score, [reps[i] for i in combo]))

        candidates.sort(key=lambda x: x[0])

        # Apply disjoint groups expanded to clusters
        self._expand_sp_disjoint_groups(candidates, reps, asym_id_to_cluster)

    def _sp_fallback_exclusion(self, reps, asym_id_to_cluster):
        """
        Fallback: make all representative groups mutually exclusive.

        Adds conflict edges between ALL atoms in different clusters.
        """
        cluster_keys = list(asym_id_to_cluster.keys())
        for ki in range(len(cluster_keys)):
            for kj in range(ki + 1, len(cluster_keys)):
                for u in asym_id_to_cluster[cluster_keys[ki]]:
                    for v in asym_id_to_cluster[cluster_keys[kj]]:
                        if self._is_same_parent_pair(u, v):
                            continue
                        add_or_promote_edge(self.graph, u, v, "valence_geometry")

    def _remove_cross_cluster_geometric_edges(self, asym_id_to_cluster):
        """
        Remove geometric / valence_geometry conflict edges between atoms in
        different asym_id clusters.  Called only when geometry matching has
        confirmed that the clusters are compatible (e.g., valid tetrahedron).
        """
        cluster_keys = list(asym_id_to_cluster.keys())
        removed = 0
        for ki in range(len(cluster_keys)):
            for kj in range(ki + 1, len(cluster_keys)):
                for u in asym_id_to_cluster[cluster_keys[ki]]:
                    for v in asym_id_to_cluster[cluster_keys[kj]]:
                        if self.graph.has_edge(u, v):
                            ct = self.graph[u][v]["conflict_type"]
                            if ct in ("geometric", "valence_geometry"):
                                self.graph.remove_edge(u, v)
                                removed += 1
        if removed > 0:
            logger.debug(
                "Removed %d cross-cluster geometric edges between %d groups",
                removed, len(cluster_keys)
            )

    def _expand_sp_disjoint_groups(self, candidates, reps, asym_id_to_cluster):
        """
        Apply disjoint-group constraints from geometry matching on
        representatives, expanded to full clusters.

        Works like ``_apply_disjoint_groups()`` but each representative atom
        is expanded to its full asym_id cluster for edge generation.
        """
        # Build rep → asym_id mapping
        rep_to_ai = {}
        for ai, cluster in asym_id_to_cluster.items():
            for idx in cluster:
                if idx in set(reps):
                    rep_to_ai[idx] = ai
                    break

        all_reps_set = set(reps)

        for i in range(len(candidates)):
            part_a_reps = candidates[i][1]
            for j in range(i + 1, len(candidates)):
                part_b_reps = candidates[j][1]
                if set(part_a_reps).isdisjoint(set(part_b_reps)):
                    rogue_reps = list(
                        all_reps_set - set(part_a_reps) - set(part_b_reps)
                    )

                    # Expand to clusters
                    part_a_atoms = []
                    for r in part_a_reps:
                        ai = rep_to_ai.get(r)
                        if ai is not None:
                            part_a_atoms.extend(asym_id_to_cluster[ai])
                        else:
                            part_a_atoms.append(r)

                    part_b_atoms = []
                    for r in part_b_reps:
                        ai = rep_to_ai.get(r)
                        if ai is not None:
                            part_b_atoms.extend(asym_id_to_cluster[ai])
                        else:
                            part_b_atoms.append(r)

                    rogue_atoms = []
                    for r in rogue_reps:
                        ai = rep_to_ai.get(r)
                        if ai is not None:
                            rogue_atoms.extend(asym_id_to_cluster[ai])
                        else:
                            rogue_atoms.append(r)

                    # Part A vs Part B: mutual exclusion
                    for u in part_a_atoms:
                        for v in part_b_atoms:
                            if self._is_same_parent_pair(u, v):
                                continue
                            add_or_promote_edge(self.graph, u, v, "valence_geometry")

                    # Rogues vs Part A + Part B
                    for r in rogue_atoms:
                        for t in part_a_atoms + part_b_atoms:
                            if self._is_same_parent_pair(r, t):
                                continue
                            add_or_promote_edge(self.graph, r, t, "valence_geometry")
                    return

    def _find_tetrahedral_groups(self, atom_indices, cart_positions):
        self._apply_disjoint_groups(
            self._angle_ranked_groups(atom_indices, cart_positions, 4), atom_indices
        )

    def _find_trigonal_groups(self, atom_indices, cart_positions):
        """Find 2 sets of 3 atoms (NH3 geometry)"""
        self._apply_disjoint_groups(
            self._angle_ranked_groups(atom_indices, cart_positions, 3), atom_indices
        )

    def _angle_ranked_groups(self, atom_indices, cart_positions, size):
        """``(score, atoms)`` of every group of ``size``, closest to 109.5 first."""
        # Each pair's angle once: groups share most of their pairs.
        usable = [not np.allclose(v, 0) for v in cart_positions]
        deviation = {
            (i, j): abs(
                np.degrees(angle_between_vectors(cart_positions[i], cart_positions[j]))
                - 109.5
            )
            for i, j in combinations(range(len(atom_indices)), 2)
            if usable[i] and usable[j]
        }
        candidates = []
        for combo in combinations(range(len(atom_indices)), size):
            found = [deviation[p] for p in combinations(combo, 2) if p in deviation]
            if found:
                candidates.append((sum(found), [atom_indices[i] for i in combo]))
        candidates.sort(key=lambda x: x[0])
        return candidates

    def _apply_disjoint_groups(self, candidates, all_atoms):
        """Helper to apply exclusions based on best disjoint candidate groups."""
        all_atoms_set = set(all_atoms)
        for i in range(len(candidates)):
            part_a = candidates[i][1]
            for j in range(i + 1, len(candidates)):
                part_b = candidates[j][1]
                if set(part_a).isdisjoint(set(part_b)):
                    rogue_atoms = list(all_atoms_set - set(part_a) - set(part_b))

                    # Mutually exclude Part A and Part B
                    for u in part_a:
                        for v in part_b:
                            if self._is_same_parent_pair(u, v):
                                continue
                            add_or_promote_edge(self.graph, u, v, "valence_geometry")

                    # Exclude rogue atoms from both part_a and part_b
                    for r in rogue_atoms:
                        for target in list(part_a) + list(part_b):
                            if self._is_same_parent_pair(r, target):
                                continue
                            add_or_promote_edge(
                                self.graph, r, target, "valence_geometry"
                            )
                    return
