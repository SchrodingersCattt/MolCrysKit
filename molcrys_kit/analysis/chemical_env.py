"""
Chemical environment analyzer for molecular crystals.

This module provides classes and functions to analyze the local environment
of atoms in a molecule or molecular fragment, including coordination numbers,
bond angles, and ring detection.
"""

import warnings
import numpy as np
from typing import List, Dict, Optional, Set
import networkx as nx
from abc import ABC, abstractmethod
from ..utils.geometry import angle_between_vectors


def _ordered_cycle(graph: nx.Graph, cycle_nodes) -> List[int]:
    """Return a deterministic edge-connected order for one cycle node set."""
    nodes = {int(node) for node in cycle_nodes}
    if len(nodes) < 3:
        return sorted(nodes)
    start = min(nodes)

    def _search(path: List[int]) -> Optional[List[int]]:
        if len(path) == len(nodes):
            return path if graph.has_edge(path[-1], start) else None
        current = path[-1]
        for neighbor in sorted(int(node) for node in graph.neighbors(current)):
            if neighbor not in nodes or neighbor in path:
                continue
            result = _search(path + [neighbor])
            if result is not None:
                return result
        return None

    result = _search([start])
    if result is None:
        raise ValueError(f"Cycle nodes are not edge-connected: {sorted(nodes)}")

    reverse = [result[0], *reversed(result[1:])]
    return min(result, reverse)


def _short_cycles(graph: nx.Graph, max_size: int) -> List[List[int]]:
    """Return one shortest cycle through each edge, up to ``max_size`` atoms."""
    cycles = {}
    for start, end in graph.edges():
        parents = {start: None}
        frontier = [start]
        for _ in range(max_size - 1):
            next_frontier = []
            for node in frontier:
                for neighbor in sorted(graph.neighbors(node)):
                    if neighbor in parents or (node == start and neighbor == end):
                        continue
                    parents[neighbor] = node
                    next_frontier.append(neighbor)
            frontier = next_frontier
            if end in parents:
                break
        if end not in parents:
            continue
        path = [end]
        while parents[path[-1]] is not None:
            path.append(parents[path[-1]])
        cycles.setdefault(frozenset(path), path)
    return list(cycles.values())


class ChemicalEnvironment:
    """
    Analyzes the local chemical environment of atoms in a molecule.
    
    Provides methods to calculate coordination numbers, bond angles, 
    planarity, and ring membership for atoms in a molecular graph.
    """
    
    def __init__(self, crystal_molecule, anion_positions=None, cation_positions=None, chemistry=None):
        """
        Initialize with a CrystalMolecule or graph + positions.
        
        Parameters
        ----------
        crystal_molecule : CrystalMolecule or tuple
            Either a CrystalMolecule object or a tuple containing
            (graph, positions) where graph is a NetworkX graph and 
            positions is a list of 3D coordinates.
        anion_positions : Optional[List]
            Caller-supplied Cartesian positions of likely anion sites in the
            parent crystal. Used for charge-aware protonation heuristics.
        cation_positions : Optional[List]
            Caller-supplied Cartesian positions of likely cation sites in the
            parent crystal. Used for context-aware isolated ion/water heuristics.
        """
        if hasattr(crystal_molecule, 'graph') and hasattr(crystal_molecule, 'get_positions'):
            # It's a CrystalMolecule object
            self.graph = crystal_molecule.graph
            self.positions = crystal_molecule.get_positions()
        else:
            # It's a (graph, positions) tuple
            self.graph, self.positions = crystal_molecule

        self.chemistry = chemistry
        self.anion_positions = (
            np.array(anion_positions, dtype=float)
            if anion_positions is not None and len(anion_positions) > 0
            else np.empty((0, 3), dtype=float)
        )
        self.cation_positions = (
            np.array(cation_positions, dtype=float)
            if cation_positions is not None and len(cation_positions) > 0
            else np.empty((0, 3), dtype=float)
        )
        # A canonical chemistry result may be attached by callers that need
        # authoritative aromatic flags.  The graph-only path remains a
        # geometry evidence provider for legacy hydrogen-completion workflows.
        self.aromaticity_source = "geometry-evidence"
        
        # Precompute cycle basis ONCE per molecule to avoid repeated heavy calculations
        self._precompute_ring_info()
    
    def _precompute_ring_info(self):
        """Precompute ring membership for all atoms to avoid repeated heavy calculations.

        Note: nx.minimum_cycle_basis can fail when graph node IDs are numpy integer
        types (np.int64) because networkx 3.5's internal Dijkstra compares node IDs
        with ``==`` which may raise a ValueError for numpy arrays.  We work around
        this by relabelling the graph with plain Python ints before calling the
        function, then mapping the results back.

        A graph that carries a ``max_ring_size`` attribute describes a periodic
        component with image atoms.  Only cycles up to that size are rings
        there; a cycle basis would add the pores of the net, and is slow.
        """
        try:
            max_ring_size = self.graph.graph.get("max_ring_size")
            if max_ring_size:
                found = _short_cycles(self.graph, max_ring_size)
            else:
                # Convert node IDs to plain Python ints to avoid numpy
                # comparison issues
                node_ids = list(self.graph.nodes())
                int_to_orig = {i: n for i, n in enumerate(node_ids)}
                orig_to_int = {n: i for i, n in enumerate(node_ids)}
                relabelled = nx.relabel_nodes(self.graph, orig_to_int)
                found = [
                    [int_to_orig[node] for node in cycle]
                    for cycle in nx.minimum_cycle_basis(relabelled, weight=None)
                ]
            ordered_cycles = [_ordered_cycle(self.graph, cycle) for cycle in found]

            self._atom_rings = {}
            for idx in self.graph.nodes():
                atom_cycles = [
                    list(cycle)
                    for cycle in ordered_cycles
                    if idx in cycle
                ]
                self._atom_rings[idx] = atom_cycles
        except (ValueError, TypeError, nx.NetworkXError) as e:
            warnings.warn(
                f"Ring detection failed ({type(e).__name__}: {e}). "
                "Hydrogen completion may be inaccurate for ring atoms. "
                "This is usually caused by unusual graph node types or a "
                "disconnected graph — please report if it occurs on a valid CIF.",
                RuntimeWarning,
                stacklevel=4,
            )
            self._atom_rings = {}

        self._precompute_aromatic_rings()

    def _precompute_aromatic_rings(self):
        """
        Identify aromatic rings and cache membership per atom.

        Aromaticity is detected geometrically (no Hückel) using three criteria:
        1. Ring size ∈ {5, 6, 7}
        2. All ring atoms are C, N, O (S excluded: C-S ~1.71 Å exceeds length window)
        3. All consecutive ring-bond lengths ∈ [1.20, 1.45] Å
           The lower bound is 1.20 (not 1.30) to accommodate short N=N double bonds
           (~1.25 Å) in pseudo-aromatic rings such as sydnones, oxadiazines, and
           triazine-like heterocycles.  Bonds below ~1.20 Å do not occur between
           ring heavy atoms in organic molecules.
        4. Ring is planar by the max-out-of-plane criterion

        Result: self._atom_aromatic_ring_sizes[atom_idx] -> list of ring sizes
        (empty list means not in any aromatic ring).
        """
        _AROM_ATOMS = {'C', 'N', 'O'}
        _BOND_MIN = 1.20  # allows N=N (~1.25 Å) in pseudo-aromatic rings
        _BOND_MAX = 1.45

        self._atom_aromatic_ring_sizes: Dict[int, List[int]] = {
            idx: [] for idx in self.graph.nodes()
        }

        all_cycles = []
        for cycles in self._atom_rings.values():
            for c in cycles:
                # Use frozenset to deduplicate cycles across atoms
                key = frozenset(c)
                if key not in {frozenset(x) for x in all_cycles}:
                    all_cycles.append(c)

        for cycle in all_cycles:
            n = len(cycle)
            if n not in (5, 6, 7):
                continue

            # Criterion 2: all atoms must be C/N/O
            symbols = [self.graph.nodes[i].get('symbol', '') for i in cycle]
            if not all(s in _AROM_ATOMS for s in symbols):
                continue

            # Prefer explicit chemistry edge annotations whenever present.
            # Geometry can suggest conjugation, but cannot override an explicit
            # non-aromatic source assertion or establish aromaticity for a
            # chemically unsupported ring.
            edge_flags = [
                self.graph.get_edge_data(cycle[k], cycle[(k + 1) % n], {}).get("aromatic")
                for k in range(n)
            ]
            # A canonical immutable entity can be supplied explicitly.  Map
            # graph nodes by their stable ID when present, otherwise by the
            # entity's deterministic atom order used by CrystalMolecule.
            if self.chemistry is not None:
                atoms = tuple(getattr(self.chemistry, "atoms", ()))
                atom_ids = [getattr(atom, "atom_id", None) for atom in atoms]
                node_ids = {
                    node: self.graph.nodes[node].get("atom_id", self.graph.nodes[node].get("site_id", node))
                    for node in self.graph.nodes()
                }
                if not all(node_ids.get(node) in atom_ids for node in cycle):
                    if all(isinstance(node, (int, np.integer)) and 0 <= int(node) < len(atom_ids) for node in cycle):
                        node_ids = {node: atom_ids[int(node)] for node in cycle}
                if all(node_ids.get(node) in atom_ids for node in cycle):
                    canonical = {
                        frozenset((bond.atom1_id, bond.atom2_id)): bool(bond.aromatic)
                        for bond in getattr(self.chemistry, "bonds", ())
                    }
                    mapped_flags = [
                        canonical.get(frozenset((node_ids[cycle[k]], node_ids[cycle[(k + 1) % n]])))
                        for k in range(n)
                    ]
                    if all(flag is not None for flag in mapped_flags):
                        edge_flags = mapped_flags
            if any(flag is not None for flag in edge_flags):
                if not all(flag is True for flag in edge_flags):
                    continue
                self.aromaticity_source = "explicit-graph-evidence"
                for idx in cycle:
                    self._atom_aromatic_ring_sizes[idx].append(n)
                continue

            # Criterion 3: consecutive ring-bond lengths in the legacy
            # aromatic-like window.  This branch is deliberately labelled
            # evidence rather than authoritative chemistry above.
            ok = True
            for k in range(n):
                a, b = cycle[k], cycle[(k + 1) % n]
                if not self.graph.has_edge(a, b):
                    ok = False
                    break
                d = np.linalg.norm(self.positions[b] - self.positions[a])
                if not (_BOND_MIN <= d <= _BOND_MAX):
                    ok = False
                    break
            if not ok:
                continue

            # Criterion 4: planarity
            if not self._is_ring_planar(cycle):
                continue

            # All criteria met -> mark atoms
            for idx in cycle:
                self._atom_aromatic_ring_sizes[idx].append(n)

    def atom_aromatic_ring_sizes(self, atom_index: int) -> List[int]:
        """
        Return list of aromatic ring sizes the atom belongs to (empty if none).

        Parameters
        ----------
        atom_index : int
            Index of the atom to query.

        Returns
        -------
        List[int]
            Sizes of aromatic rings containing this atom.  Empty list means the
            atom is not in any detected aromatic ring.
        """
        return self._atom_aromatic_ring_sizes.get(atom_index, [])

    def atom_rings(self, atom_index: int) -> List[List[int]]:
        """Return ring cycles containing an atom.

        This public accessor exposes the ring membership computed during
        initialization without requiring downstream analysis modules to reach
        into private cache attributes.
        """
        return [list(cycle) for cycle in self._atom_rings.get(atom_index, [])]

    def rings(self) -> List[List[int]]:
        """Return deduplicated ring cycles for the molecule."""
        seen: Set[frozenset] = set()
        rings: List[List[int]] = []
        for cycles in self._atom_rings.values():
            for cycle in cycles:
                key = frozenset(int(i) for i in cycle)
                if key in seen:
                    continue
                seen.add(key)
                rings.append([int(i) for i in cycle])
        return rings

    def _heavy_neighbors(self, atom_index: int) -> List[int]:
        """Return non-hydrogen neighbours of an atom."""
        return [
            nb for nb in self.graph.neighbors(atom_index)
            if self.graph.nodes[nb].get('symbol', '') != 'H'
        ]

    def _is_sulfonate_like_S(self, atom_index: int) -> bool:
        """Return True for S centers with three or more terminal O neighbours."""
        if self.graph.nodes[atom_index].get('symbol', '') != 'S':
            return False

        oxygen_neighbors = [
            nb for nb in self._heavy_neighbors(atom_index)
            if self.graph.nodes[nb].get('symbol', '') == 'O'
        ]
        terminal_oxygen_count = sum(
            len(self._heavy_neighbors(o_idx)) == 1
            for o_idx in oxygen_neighbors
        )
        return terminal_oxygen_count >= 3

    def _is_phosphonate_like_P(self, atom_index: int) -> bool:
        """Return True for P centers with three or more terminal O neighbours."""
        if self.graph.nodes[atom_index].get('symbol', '') != 'P':
            return False

        oxygen_neighbors = [
            nb for nb in self._heavy_neighbors(atom_index)
            if self.graph.nodes[nb].get('symbol', '') == 'O'
        ]
        terminal_oxygen_count = sum(
            len(self._heavy_neighbors(o_idx)) == 1
            for o_idx in oxygen_neighbors
        )
        return terminal_oxygen_count >= 3

    def _is_hypercoordinate_oxo_center(self, atom_index: int) -> bool:
        """Return True for inorganic oxo anion centers such as ClO4 or NO3."""
        center_symbol = self.graph.nodes[atom_index].get('symbol', '')
        if center_symbol not in {'Cl', 'S', 'P', 'N'}:
            return False

        oxygen_neighbors = [
            nb for nb in self._heavy_neighbors(atom_index)
            if self.graph.nodes[nb].get('symbol', '') == 'O'
        ]
        terminal_oxygen_count = sum(
            len(self._heavy_neighbors(o_idx)) == 1
            for o_idx in oxygen_neighbors
        )

        if center_symbol == 'N':
            return terminal_oxygen_count >= 3
        if center_symbol == 'Cl':
            return terminal_oxygen_count >= 4
        return terminal_oxygen_count >= 3

    def _is_carboxylate_like_C(self, atom_index: int) -> bool:
        """Return True for carbon centers with two terminal O neighbours."""
        if self.graph.nodes[atom_index].get('symbol', '') != 'C':
            return False

        oxygen_neighbors = [
            nb for nb in self._heavy_neighbors(atom_index)
            if self.graph.nodes[nb].get('symbol', '') == 'O'
        ]
        if len(oxygen_neighbors) != 2:
            return False

        if not all(len(self._heavy_neighbors(o_idx)) == 1 for o_idx in oxygen_neighbors):
            return False

        c_pos = self.positions[atom_index]
        co_lengths = [
            float(np.linalg.norm(self.positions[o_idx] - c_pos))
            for o_idx in oxygen_neighbors
        ]

        # In carboxylates the two C-O distances are both short and similar.
        # Neutral carboxylic acids have one short C=O and one longer C-OH and
        # should still receive the hydroxyl H on the longer terminal O.
        return max(co_lengths) <= 1.32 and (max(co_lengths) - min(co_lengths)) <= 0.08

    def _is_carbonyl_like_C(self, atom_index: int) -> bool:
        """Return True for C centers with a terminal C=O-like oxygen."""
        if self.graph.nodes[atom_index].get('symbol', '') != 'C':
            return False

        c_pos = self.positions[atom_index]
        for nb in self._heavy_neighbors(atom_index):
            if self.graph.nodes[nb].get('symbol', '') != 'O':
                continue
            if len(self._heavy_neighbors(nb)) != 1:
                continue
            co_len = float(np.linalg.norm(self.positions[nb] - c_pos))
            if co_len < 1.30:
                return True
        return False

    def _is_deprotonated_aromatic_n_heterocycle_ring(
        self, ring_atoms: List[int]
    ) -> bool:
        """Return True iff ``ring_atoms`` is an aromatic N-heterocycle ring
        whose nitrogens are all deprotonated (no parent N-H).

        The ring is considered an *anionic* aromatic N-heterocycle when

        * the ring is small (size <= 6) -- only chemically reasonable
          pyrazolate / imidazolate / triazolate / tetrazolate;
        * it contains two or more N atoms (a single-N ring such as
          pyridine is *neutral* even without N-H and is excluded);
        * none of its N atoms carries a parent-bonded H (the anionic
          ring is fully deprotonated; rings with even one parent N-H
          are already neutral and need no further protonation).

        Used by :meth:`compute_anion_protonation_groups` to dedup cap H
        placement so that a triazolate ring losing several metal
        contacts ends up as 1H-triazole (one ring N-H) instead of a
        chemically impossible dihydro form.
        """
        if len(ring_atoms) > 6:
            return False
        symbols = [
            self.graph.nodes[int(i)].get('symbol', '') for i in ring_atoms
        ]
        n_indices = [int(i) for i, s in zip(ring_atoms, symbols) if s == 'N']
        if len(n_indices) < 2:
            return False
        for ni in n_indices:
            for nb in self.graph.neighbors(int(ni)):
                if self.graph.nodes[int(nb)].get('symbol', '') == 'H':
                    return False
        return True

    def compute_anion_protonation_groups(self) -> Dict[int, int]:
        """Return a per-atom map ``{atom_index: group_id}`` that groups
        the parent atoms into *anion sites* whose protonation must be
        handled jointly.

        Two atoms with the same ``group_id`` together carry **one** net
        negative charge in the parent crystal and should collectively
        receive **at most one** proton when their metal coordination is
        severed.  Recognised groups:

        * **Carboxylate** ``-COO^-`` -- one C with two terminal O at
          C-O <= 1.32 A and within 0.08 A of each other
          (:meth:`_is_carboxylate_like_C`).
        * **Sulfonate** ``-SO3^-`` -- one S with >= 3 terminal O
          (:meth:`_is_sulfonate_like_S`).
        * **Phosphonate** ``-PO3^-`` -- one P with >= 3 terminal O
          (:meth:`_is_phosphonate_like_P`).
        * **Hypercoordinate oxo anion** ``NO3^-`` / ``ClO4^-`` --
          (:meth:`_is_hypercoordinate_oxo_center`).
        * **Deprotonated aromatic N-heterocycle ring** (pyrazolate,
          imidazolate, 1,2,4-triazolate, tetrazolate, ...)
          (:meth:`_is_deprotonated_aromatic_n_heterocycle_ring`).

        Atoms not in any recognised anion group keep a unique group id
        equal to their own atom index, so the *one-cap-per-atom* dedup
        behaviour of isolated keepers is preserved.

        This grouping is the chemistry that
        :func:`molcrys_kit.operations.cluster._finalize_cluster` uses
        to avoid the pathological cap configurations the
        ``add_hydrogens`` pipeline would otherwise refuse to produce on
        a parent crystal (geminal ``-C(OH)2`` diols on carboxylates,
        1,2,4-trihydrotriazoles on triazolate rings, etc.).
        """
        n = len(self.positions)
        group_id: Dict[int, int] = {i: i for i in self.graph.nodes()}
        next_gid = n

        symbols = {
            i: self.graph.nodes[int(i)].get('symbol', '')
            for i in self.graph.nodes()
        }

        # --- Sulfonate / Phosphonate / hypercoordinate oxo --------------
        for i in self.graph.nodes():
            s = symbols[int(i)]
            terminal_o: List[int] = []
            if s == 'S' and self._is_sulfonate_like_S(int(i)):
                terminal_o = [
                    j for j in self._heavy_neighbors(int(i))
                    if symbols[int(j)] == 'O'
                    and len(self._heavy_neighbors(int(j))) == 1
                ]
            elif s == 'P' and self._is_phosphonate_like_P(int(i)):
                terminal_o = [
                    j for j in self._heavy_neighbors(int(i))
                    if symbols[int(j)] == 'O'
                    and len(self._heavy_neighbors(int(j))) == 1
                ]
            elif s in ('Cl', 'N') and self._is_hypercoordinate_oxo_center(int(i)):
                terminal_o = [
                    j for j in self._heavy_neighbors(int(i))
                    if symbols[int(j)] == 'O'
                    and len(self._heavy_neighbors(int(j))) == 1
                ]
            else:
                continue
            gid = next_gid
            next_gid += 1
            group_id[int(i)] = gid
            for j in terminal_o:
                group_id[int(j)] = gid

        # --- Carboxylate ------------------------------------------------
        for i in self.graph.nodes():
            if symbols[int(i)] != 'C':
                continue
            if not self._is_carboxylate_like_C(int(i)):
                continue
            o_nbrs = [
                j for j in self._heavy_neighbors(int(i))
                if symbols[int(j)] == 'O'
            ]
            gid = next_gid
            next_gid += 1
            if group_id[int(i)] == int(i):
                group_id[int(i)] = gid
            for j in o_nbrs:
                if group_id[int(j)] == int(j):
                    group_id[int(j)] = gid

        # --- Deprotonated aromatic N-heterocycle anion ------------------
        # We enumerate the rings from the cached
        # ``_atom_rings`` cycle basis and apply
        # :meth:`_is_deprotonated_aromatic_n_heterocycle_ring` which is
        # *purely topological* (size <= 6, >= 2 N, no parent N-H).
        # The geometric aromatic-window / planarity filter is
        # intentionally NOT applied here because in periodic crystals
        # a chemically aromatic ring whose atoms span the cell border
        # may look non-planar in raw Cartesian coordinates.  For the
        # anion-grouping use case the topological identity is what
        # matters: any small all-CNO ring fully deprotonated on N must
        # receive **one** proton when its metal contacts are severed,
        # whether the ring is aromatic or saturated.
        seen_rings: Set[frozenset] = set()
        for cycles in self._atom_rings.values():
            for cycle in cycles:
                key = frozenset(int(i) for i in cycle)
                if key in seen_rings:
                    continue
                seen_rings.add(key)
                if not self._is_deprotonated_aromatic_n_heterocycle_ring(cycle):
                    continue
                gid = next_gid
                next_gid += 1
                for j in cycle:
                    if symbols[int(j)] != 'N':
                        continue
                    if group_id[int(j)] == int(j):
                        group_id[int(j)] = gid

        return group_id

    def nearest_anion_distance(self, atom_index: int) -> float:
        """Return nearest distance to caller-supplied likely anion positions."""
        if len(self.anion_positions) == 0:
            return float('inf')

        center = self.positions[atom_index]
        distances = np.linalg.norm(self.anion_positions - center, axis=1)
        return float(distances.min())

    def nearest_cation_distance(self, atom_index: int) -> float:
        """Return nearest distance to caller-supplied likely cation positions."""
        if len(self.cation_positions) == 0:
            return float('inf')

        center = self.positions[atom_index]
        distances = np.linalg.norm(self.cation_positions - center, axis=1)
        return float(distances.min())

    def has_conjugated_ring_bond(self, atom_index: int, threshold: float = 1.43) -> bool:
        """
        Return True if any ring bond *not* directly involving *atom_index* has length
        ≤ *threshold* Å.

        This is a robust indicator of π-delocalization in the ring around the atom.
        Unlike checking the atom's own bond lengths (which can be contracted by ring
        strain), the OTHER ring bonds sharply distinguish aromatic and sp3 rings:

        * Aromatic C–C / C–N:  ~1.33–1.42 Å  →  comfortably ≤ 1.43 Å
        * sp3 C–C:             ~1.50–1.54 Å  →  clearly  >  1.43 Å  (Δ ≈ 0.10 Å)
        * sp3 C–N:             ~1.46–1.48 Å  →  clearly  >  1.43 Å  (Δ ≈ 0.07 Å)

        Checking only bonds that do NOT touch the query atom avoids the ambiguity of
        the atom's own bonds, which may be shortened by strain (sp3 cage O–C ~1.38 Å)
        yet still fail the conjugated-ring criterion because the adjacent C–C bonds
        (~1.52 Å) exceed the threshold.

        Parameters
        ----------
        atom_index : int
            The ring atom whose neighbouring ring bonds are checked.
        threshold : float
            Upper bound for "aromatic-like" bond length (Å).  Default 1.43 Å.

        Returns
        -------
        bool
            True if the ring contains at least one bond (not touching atom_index)
            shorter than *threshold*.
        """
        rings = self._atom_rings.get(atom_index, [])
        for ring in rings:
            n = len(ring)
            for k in range(n):
                a, b = ring[k], ring[(k + 1) % n]
                if atom_index in (a, b):
                    continue  # skip bonds that touch the query atom
                d = float(np.linalg.norm(self.positions[a] - self.positions[b]))
                if d <= threshold:
                    return True
        return False

    def get_local_geometry_stats(self, atom_index: int) -> Dict:
        """
        Calculate raw geometry statistics. Does NOT make decisions (e.g. is_planar).
        Returns raw angles and lengths for heuristics to decide.
        
        Parameters
        ----------
        atom_index : int
            Index of the atom to analyze
            
        Returns
        -------
        dict
            Dictionary containing:
            - coordination_number: Number of neighbors
            - bond_angle_sum: Sum of angles between all neighbor pairs
            - bond_angle_single: Specifically for coordination=2, the angle between the two neighbors
            - average_bond_length: Average distance to neighbors
        """
        neighbors = list(self.graph.neighbors(atom_index))
        n_neighbors = len(neighbors)
        
        center_pos = self.positions[atom_index]
        
        distances = []
        neighbor_positions = []
        for neighbor_idx in neighbors:
            neighbor_pos = self.positions[neighbor_idx]
            dist = np.linalg.norm(neighbor_pos - center_pos)
            distances.append(dist)
            neighbor_positions.append(neighbor_pos)
        avg_bond_length = sum(distances) / len(distances) if distances else 0.0
        
        # Calculate angle statistics
        bond_angle_sum = 0.0
        bond_angle_avg = 0.0  # Only meaningful for coord=2
        
        if n_neighbors >= 2:
            angles = []
            for i in range(len(neighbor_positions)):
                for j in range(i + 1, len(neighbor_positions)):
                    vec1 = neighbor_positions[i] - center_pos
                    vec2 = neighbor_positions[j] - center_pos
                    angle = np.degrees(angle_between_vectors(vec1, vec2))
                    angles.append(angle)
            
            bond_angle_sum = sum(angles)
            if n_neighbors == 2 and angles:
                bond_angle_avg = angles[0]  # For coord=2, there is only 1 angle
        
        return {
            'coordination_number': n_neighbors,
            'bond_angle_sum': bond_angle_sum,
            'bond_angle_single': bond_angle_avg,  # Specifically for coord=2
            'average_bond_length': avg_bond_length
        }
    
    def detect_ring_info(self, atom_index: int) -> Dict:
        """
        Detect ring information for an atom using precomputed ring info.
        
        Parameters
        ----------
        atom_index : int
            Index of the atom to analyze
            
        Returns
        -------
        dict
            Dictionary containing:
            - in_ring: Boolean indicating if atom is in a ring
            - ring_sizes: List of sizes of rings this atom belongs to
            - is_ring_planar: Boolean for the smallest ring, whether it's planar
        """
        atom_cycles = self._atom_rings.get(atom_index, [])

        if not atom_cycles:
            return {'in_ring': False, 'ring_sizes': [], 'is_ring_planar': False}

        ring_sizes = [len(cycle) for cycle in atom_cycles]

        # Check planarity of the smallest ring.  _is_ring_planar does SVD on
        # a small point set; wrap only that call so a degenerate geometry
        # (e.g. collinear atoms after coordinate noise) produces a warning
        # rather than a hard crash.
        is_ring_planar = False
        smallest_ring = min(atom_cycles, key=len)
        try:
            is_ring_planar = self._is_ring_planar(smallest_ring)
        except (ValueError, np.linalg.LinAlgError) as e:
            warnings.warn(
                f"Planarity check failed for ring {smallest_ring} "
                f"({type(e).__name__}: {e}); treating ring as non-planar.",
                RuntimeWarning,
                stacklevel=3,
            )

        return {
            'in_ring': True,
            'ring_sizes': sorted(ring_sizes),
            'is_ring_planar': is_ring_planar,
        }
    
    def _is_ring_planar(self, ring_atom_indices: List[int], max_dev_tolerance: float = 0.25) -> bool:
        """
        Check if the atoms in a ring lie on a plane using max-out-of-plane deviation.

        Uses SVD to find the best-fit plane normal, then reports the maximum
        perpendicular distance of any ring atom from that plane.  This is
        more robust than the previous smallest-singular-value criterion, which
        grows with ring size and was sensitive to CSD refinement noise (~0.1 Å).

        Parameters
        ----------
        ring_atom_indices : List[int]
            Indices of atoms forming the ring.
        max_dev_tolerance : float
            Maximum allowed out-of-plane deviation in Angstroms.  Default 0.25 Å
            is chosen to accept aromatic rings in structures refined to R~0.07
            (typical CSD noise ±0.04-0.06 Å) while still rejecting sp3 chair-
            like distortions (~0.5 Å).

        Returns
        -------
        bool
            True if the maximum out-of-plane deviation is below the tolerance.
        """
        if len(ring_atom_indices) < 3:
            return False

        pts = np.array([self.positions[idx] for idx in ring_atom_indices], dtype=float)
        centroid = pts.mean(axis=0)
        centered = pts - centroid

        _, _, Vt = np.linalg.svd(centered, full_matrices=False)
        # Last row of Vt is the direction of minimum variance (ring normal)
        normal = Vt[-1]

        deviations = np.abs(centered @ normal)
        return float(deviations.max()) < max_dev_tolerance

    def get_site(self, atom_index: int) -> 'HybridizedSite':
        """
        Factory method to create the appropriate HybridizedSite subclass based on the atom's symbol.
        
        Parameters
        ----------
        atom_index : int
            Index of the atom in the molecule
            
        Returns
        -------
        HybridizedSite
            An instance of the appropriate subclass based on the atom's symbol
        """
        atom_symbol = self.graph.nodes[atom_index]['symbol'] if 'symbol' in self.graph.nodes[atom_index] else self.graph.nodes[atom_index]
        if isinstance(atom_symbol, dict):
            atom_symbol = atom_symbol.get('symbol', 'X')  # Fallback to 'X' if no symbol
        elif hasattr(atom_symbol, 'symbol'):
            atom_symbol = atom_symbol.symbol
        
        if atom_symbol == 'C':
            return CarbonSite(atom_index, atom_symbol, self)
        elif atom_symbol == 'N':
            return NitrogenSite(atom_index, atom_symbol, self)
        else:
            return GenericSite(atom_index, atom_symbol, self)


class HybridizedSite(ABC):
    """
    Abstract base class for representing hybridized sites in a chemical environment.
    """
    
    def __init__(self, atom_index: int, element: str, env: 'ChemicalEnvironment'):
        """
        Initialize with atom index, element, and chemical environment.
        
        Parameters
        ----------
        atom_index : int
            Index of the atom in the molecule
        element : str
            Element symbol
        env : ChemicalEnvironment
            The chemical environment of the molecule
        """
        self.atom_index = atom_index
        self.element = element
        self.env = env
    
    @property
    def geometry_stats(self) -> Dict:
        """
        Lazy access to local geometry statistics.
        """
        return self.env.get_local_geometry_stats(self.atom_index)
    
    @property
    def ring_info(self) -> Dict:
        """
        Lazy access to ring information.
        """
        return self.env.detect_ring_info(self.atom_index)
    
    @abstractmethod
    def get_hydrogen_completion_strategy(self) -> Dict:
        """
        Abstract method to determine hydrogen_completion strategy for this site.
        
        Returns
        -------
        dict
            Contains 'num_h', 'geometry', and 'bond_length' keys
        """
        pass


class CarbonSite(HybridizedSite):
    """
    Carbon-specific hybridized site implementation.
    """
    
    def get_hydrogen_completion_strategy(self) -> Dict:
        """
        Determine hydrogen_completion strategy for carbon based on its environment.

        Aromatic-ring membership (detected by geometric pre-pass) short-circuits
        the local-geometry heuristic to avoid misclassifying 5-membered aromatic
        ring carbons as sp3 (their internal angle ~108° is nearly identical to the
        tetrahedral ideal of 109.5°).

        Isolated carbon (coord=0) defaults to methane-like tetrahedral C-H4.

        Returns
        -------
        dict
            Contains 'num_h', 'geometry', and 'bond_length' keys
        """
        from ..constants.config import BOND_LENGTHS

        bond_length = BOND_LENGTHS.get(f"{self.element}-H", 1.0)

        # Aromatic short-circuit: if the atom is in a detected aromatic ring,
        # decide purely from coordination number (no geometry scoring needed).
        arom_sizes = self.env.atom_aromatic_ring_sizes(self.atom_index)
        if arom_sizes:
            coord = self.geometry_stats['coordination_number']
            if coord == 2:
                # Aromatic CH (e.g. indole C2, pyrrole C3/C4, benzene CH)
                return {'num_h': 1, 'geometry': 'trigonal_planar', 'bond_length': bond_length}
            elif coord == 3:
                # Aromatic C with three ring/substituent bonds — no H needed
                return {'num_h': 0, 'geometry': 'trigonal_planar', 'bond_length': bond_length}
            # coord==1 or coord==4 in an aromatic ring: fall through to general logic
            # (unusual but possible in distorted/disordered structures)

        coord = self.geometry_stats['coordination_number']
        avg_len = self.geometry_stats['average_bond_length']

        # Defaults
        num_h = 0
        geometry = 'tetrahedral'

        if coord == 0:
            num_h = 4
            geometry = 'tetrahedral'

        elif coord == 3:
            # Case: sp2 (Planar, ~360 sum) vs sp3 (Pyramidal, ~328.5 sum)
            # Previous logic was flawed: it prioritized ring planarity over local geometry
            # New logic: Local geometry takes precedence over global ring properties
            
            angle_sum = self.geometry_stats['bond_angle_sum']
            # --- NEW LOGIC: Local Geometry First ---
            
            # 1. Definitely sp3 region (Pyramidal)
            # Ideal tetrahedral is 328.5 degrees. With tolerance to 345 degrees.
            # If less than this value, regardless of ring environment, it must be pyramidal.
            if angle_sum < 345.0:
                num_h = 1
                geometry = 'tetrahedral'
                
            # 2. Definitely sp2 region (Planar)
            # Close to 360 degrees, definitely planar.
            elif angle_sum > 355.0:
                num_h = 0
                geometry = 'trigonal_planar'
                
            # 3. Ambiguous region (Distorted/Intermediate)
            # E.g. 348 degrees. Could be a strained sp3 or a distorted sp2.
            # Only in this case do we consider the ring environment for arbitration.
            else:
                if self.ring_info['in_ring'] and self.ring_info['is_ring_planar']:
                    # Ring is planar -> likely aromatic/conjugated system -> sp2
                    num_h = 0
                    geometry = 'trigonal_planar'
                else:
                    # Ring not planar, or not in ring -> default to sp3
                    num_h = 1
                    geometry = 'tetrahedral'

        elif coord == 2:
            # Case: -CH2- (sp3) vs =CH- (sp2 aromatic) vs =C= (sp linear)
            angle = self.geometry_stats['bond_angle_single']
            
            # --- SCORING SYSTEM ---
            # Ideal models
            # sp:   Angle 180,   Len ~1.2-1.3 (cumulene)
            # sp2:  Angle 120,   Len ~1.34-1.42 (aromatic)
            # sp3:  Angle 109.5, Len ~1.50-1.54 (aliphatic)
            
            # 1. Angle Penalty (Weighted heavily)
            score_sp   = abs(angle - 180.0)
            score_sp2  = abs(angle - 120.0)
            score_sp3  = abs(angle - 109.5)
            
            # 2. Bond Length Bias (Adjust scores based on length)
            # If length > 1.46 (typical single bond), heavily penalize sp/sp2
            if avg_len > 1.46:
                score_sp3 -= 15.0  # Strong bonus for sp3
                score_sp  += 20.0  # Penalty for sp
            # If length < 1.42 (aromatic / double bond range), penalize sp3.
            # Threshold raised from 1.38 to 1.42: covers aromatic C-C/C-N up to
            # ~1.42 Å (e.g. indole C2-C3 1.385 Å), acting as a safety net when
            # the aromatic pre-pass misses a distorted ring.
            elif avg_len < 1.42:
                score_sp2 -= 10.0  # Bonus for sp2
                score_sp3 += 20.0  # Penalty for sp3
            
            # 3. Decision
            best_match = min(score_sp, score_sp2, score_sp3)
            
            if best_match == score_sp and score_sp < 15.0: # Must be reasonably close
                num_h = 0
                geometry = 'linear'
            elif best_match == score_sp2:
                num_h = 1
                geometry = 'trigonal_planar'
            else:
                # Default to sp3 if ambiguous or matches sp3 best
                num_h = 2
                geometry = 'tetrahedral'
                
        elif coord == 1:
            # Case: Terminal Carbon
            # Possibilities:
            # 1. Alkyne (-C#C-H) or Isonitrile (-NC): sp, Triple bond (~1.20 A)
            # 2. Terminal Alkene (=CH2) or Imine (=CH2): sp2, Double bond (~1.34 A)
            # 3. Methyl (-CH3): sp3, Single bond (~1.54 A, C-N ~1.47 A)
            
            # Thresholds:
            # Triple < 1.28 (Safe cutoff for 1.20)
            # 1.28 <= Double < 1.42 (Safe cutoff between 1.34 and 1.47)
            # Single >= 1.42
            
            if avg_len < 1.28 and avg_len > 0.1: 
                # Case 1: Triple Bond (sp) -> Add 1 H
                num_h = 1
                geometry = 'linear'
                
            elif avg_len <= 1.42:
                # Case 2: Double Bond (sp2) -> Add 2 H (Terminal Alkene)
                # Note: "trigonal_planar" for a terminal atom means adding 2 H 
                # in the plane defined by the double bond vector (if possible)
                num_h = 2
                geometry = 'trigonal_planar'
                
            else:
                # Case 3: Single Bond (sp3) -> Add 3 H (Methyl)
                num_h = 3
                geometry = 'tetrahedral'
        
        return {
            'num_h': num_h,
            'geometry': geometry,
            'bond_length': bond_length
        }


class NitrogenSite(HybridizedSite):
    """
    Nitrogen-specific hybridized site implementation.
    
    Hybridization is inferred primarily from the shortest heavy-atom bond length,
    which is the most reliable single indicator of bond order and hybridization.
    
    Reference bond lengths (literature values, Å):
      N≡C (nitrile):   ~1.16   → sp
      N=C (imine):     ~1.28   → sp2
      N-C(amide):      ~1.34   → sp2 (partial double bond character)
      N-C(aniline):    ~1.40   → sp2 (resonance)
      N-C(amine sp3):  ~1.47   → sp3
      N=N (azo):       ~1.25   → sp2
      N-N (hydrazine): ~1.45   → sp3
    """
    
    def _min_heavy_bond_len(self) -> float:
        """Return the shortest bond length to a non-H neighbor."""
        import numpy as np
        graph = self.env.graph
        positions = self.env.positions
        center = positions[self.atom_index]
        dists = [
            np.linalg.norm(positions[nb] - center)
            for nb in graph.neighbors(self.atom_index)
            if graph.nodes[nb].get('symbol', '') != 'H'
        ]
        return min(dists) if dists else self.geometry_stats['average_bond_length']

    def _is_secondary_amide_like(self) -> bool:
        """Return True for coord-2 N attached to at least one carbonyl C."""
        if self.geometry_stats['coordination_number'] != 2:
            return False

        min_heavy = self._min_heavy_bond_len()
        if min_heavy < 1.30:
            return False

        neighbors = self.env._heavy_neighbors(self.atom_index)
        return any(
            self.env.graph.nodes[nb].get('symbol', '') == 'C'
            and self.env._is_carbonyl_like_C(nb)
            for nb in neighbors
        )

    def _is_protonated_tertiary_amine_like(self) -> bool:
        """Return True for tertiary amine N close to an anion site."""
        neighbors = self.env._heavy_neighbors(self.atom_index)
        if len(neighbors) != 3:
            return False
        if any(self.env.graph.nodes[nb].get('symbol', '') != 'C' for nb in neighbors):
            return False

        center = self.env.positions[self.atom_index]
        n_c_lengths = [
            float(np.linalg.norm(self.env.positions[nb] - center))
            for nb in neighbors
        ]
        if min(n_c_lengths) < 1.42:
            return False

        return self.env.nearest_anion_distance(self.atom_index) < 3.20
    
    def get_hydrogen_completion_strategy(self) -> Dict:
        """
        Determine hydrogen_completion strategy for nitrogen based on its environment.

        Aromatic-ring membership (detected by geometric pre-pass) short-circuits
        the heuristic to correctly distinguish pyridine-like N (coord=2, 0H) from
        pyrrole-like N (coord=2, 1H) and N-substituted aromatic N (coord=3, 0H).

        Primary decision criterion (non-aromatic): shortest heavy-atom bond length.
        Secondary criterion: ring planarity (for aromatic systems).
        Tertiary criterion: bond angle (for linear sp detection).

        Isolated nitrogen (coord=0) defaults to NH3, or NH4-like when a
        caller-supplied anion probe is nearby.
        """
        from ..constants.config import BOND_LENGTHS

        bond_length = BOND_LENGTHS.get(f"{self.element}-H", 1.0)

        # Aromatic short-circuit
        arom_sizes = self.env.atom_aromatic_ring_sizes(self.atom_index)
        if arom_sizes:
            coord = self.geometry_stats['coordination_number']
            if coord == 2:
                min_heavy = self._min_heavy_bond_len()
                # Pyridine-like (lone pair in plane, 0H): 6-membered ring, OR
                # bond to a neighbouring aromatic C is short (imidazole C2-N ~1.32 Å)
                # indicating genuine imine character.
                if 6 in arom_sizes or min_heavy < 1.32:
                    return {'num_h': 0, 'geometry': 'planar_aromatic', 'bond_length': bond_length}
                else:
                    # Pyrrole-like (lone pair in π system, 1H): typically 5-ring,
                    # N–C bonds ~1.37–1.40 Å (longer than the imine threshold).
                    return {'num_h': 1, 'geometry': 'planar_bisector', 'bond_length': bond_length}
            elif coord == 3:
                # N-substituted aromatic N (e.g. indole N, N-methyl pyrrole) — no H
                return {'num_h': 0, 'geometry': 'trigonal_planar', 'bond_length': bond_length}
            # coord==1 or coord==4: unusual in aromatic context, fall through

        coord = self.geometry_stats['coordination_number']

        # Defaults
        num_h = 0
        geometry = 'tetrahedral'

        # Shortest heavy-atom bond: most reliable hybridization indicator
        min_heavy = self._min_heavy_bond_len()
        
        in_ring = self.ring_info['in_ring']
        is_planar_ring = self.ring_info['is_ring_planar']
        ring_sizes = self.ring_info['ring_sizes']

        if coord == 0:
            if self.env.nearest_anion_distance(self.atom_index) < 3.20:
                num_h = 4
            else:
                num_h = 3
            geometry = 'tetrahedral'
            return {'num_h': num_h, 'geometry': geometry, 'bond_length': bond_length}
        
        # Strained 3-membered rings (aziridine): usually sp3, BUT if there is an
        # exocyclic bond with double-bond character (min_heavy < 1.38, e.g. C=N
        # amidine, C=O amide attached to ring N), the N is sp2 (planar).
        # The lone pair participates in conjugation with the exocyclic π system.
        if in_ring and ring_sizes and min(ring_sizes) <= 3:
            # Check for exocyclic double-bond character
            min_heavy = self._min_heavy_bond_len()
            if min_heavy < 1.38:
                # Exocyclic conjugation (amidine, amide, imine) → sp2
                geometry = 'trigonal_planar'
                num_h = 0
            else:
                geometry = 'tetrahedral'
                if coord == 1:
                    num_h = 2
            return {'num_h': num_h, 'geometry': geometry, 'bond_length': bond_length}
        
        if coord == 2:
            bond_angle = self.geometry_stats['bond_angle_single']
            # sp: linear geometry (nitrile C≡N, isocyanate N=C=O, carbodiimide)
            # Threshold: bond_angle > 160° OR min_heavy < 1.22 (triple/cumulated bond)
            if bond_angle > 160.0 or min_heavy < 1.22:
                num_h = 0
                geometry = 'linear'
            # sp2: aromatic ring N (pyridine, pyrrole, imidazole, etc.)
            # Guard: min_heavy < 1.42 Å checks the bonds TO THIS NITROGEN specifically.
            # sp2 N bonds (pyridine, pyrrole, amide, aniline): 1.33–1.40 Å — all < 1.42.
            # sp3 N bonds (tertiary amine, cage N): ≥ 1.44 Å — excluded by guard.
            # We deliberately check bonds to N (not max_ring_bond_len) because some
            # non-fully-aromatic rings contain a long C-C bond between two sp2 carbons
            # (e.g. isatin, where C2-C3 ~1.52 Å) yet the N itself IS sp2 with short
            # N-C bonds (~1.37-1.40 Å).  max_ring_bond_len would incorrectly reject
            # such rings, while min_heavy correctly accepts them.
            elif in_ring and is_planar_ring and min_heavy < 1.42:
                if 6 in ring_sizes:  # Pyridine-like: lone pair in plane, no H
                    num_h = 0
                    geometry = 'planar_aromatic'
                else:  # Pyrrole-like (5-membered): lone pair in pi system, 1H
                    num_h = 1
                    geometry = 'planar_bisector'
            # sp2: imine/amide N with short bond (C=N ~1.28, amide N-C ~1.34)
            elif self._is_secondary_amide_like():
                num_h = 1
                geometry = 'trigonal_planar'
            elif min_heavy < 1.38:
                num_h = 0
                geometry = 'trigonal_planar'
            else:
                # sp3: secondary amine (N-C ~1.47, N-N ~1.45)
                num_h = 1
                geometry = 'tetrahedral'
                
        elif coord == 1:
            # Terminal N: distinguish by bond length
            # sp:  C≡N nitrile (~1.16), N≡N (~1.10)
            # sp2: C=N imine (~1.28), amide N-C(=O) (~1.34)
            # sp3: C-N amine (~1.47)
            if min_heavy < 1.22:
                num_h = 0
                geometry = 'linear'
            elif min_heavy < 1.38:
                # sp2: amide or imine terminus
                num_h = 1
                geometry = 'trigonal_planar'
            else:
                # sp3: primary amine -NH2
                num_h = 2
                geometry = 'tetrahedral'
        
        elif coord == 3:
            # Tertiary N: sp3 amine vs sp2 (aniline, amide, enamine)
            # Key: sp2 N has at least one short bond due to resonance/conjugation
            # sp2 N-C(aromatic/carbonyl): min_heavy ~1.34-1.40
            # sp3 N-C(alkyl):             min_heavy ~1.46-1.47
            # sp3 N-N(hydrazine):         min_heavy ~1.45
            # Threshold 1.42 Å: covers aniline (1.40), amide (1.34), enamine (1.37)
            # while excluding sp3 amine (1.46+) and hydrazine N-N (1.45)
            # Same min_heavy guard as coord==2 for the same reason: the N-atom's own
            # bond lengths reliably reflect its hybridization even when the ring
            # contains long C-C bonds between sp2 carbons (as in isatin or maleimide).
            if in_ring and is_planar_ring and min_heavy < 1.42:
                # Aromatic ring N (e.g. N-substituted pyrrole, indole)
                num_h = 0
                geometry = 'trigonal_planar'
            elif min_heavy < 1.42:
                # sp2: aniline, amide, enamine — shortest bond shows conjugation
                num_h = 0
                geometry = 'trigonal_planar'
            elif self._is_protonated_tertiary_amine_like():
                num_h = 1
                geometry = 'tetrahedral'
            else:
                # sp3: tertiary amine, hydrazine N
                num_h = 0
                geometry = 'tetrahedral'
        
        return {
            'num_h': num_h,
            'geometry': geometry,
            'bond_length': bond_length
        }


class GenericSite(HybridizedSite):
    """
    Generic hybridized site implementation for elements other than C and N.
    """
    
    def get_hydrogen_completion_strategy(self) -> Dict:
        """
        Determine hydrogen_completion strategy for generic elements based on their environment.

        For oxygen specifically, aromatic-ring membership (furan-like O) is detected
        via the geometric pre-pass and short-circuits the heuristic to avoid adding
        a spurious H to a furan-type O.

        Isolated oxygen (coord=0) uses caller-supplied ion probes to distinguish
        water-like, hydroxide-like, and oxonium-like H counts. Terminal O atoms on
        hypercoordinate oxo centers such as perchlorate/nitrate are treated as 0H.

        Returns
        -------
        dict
            Contains 'num_h', 'geometry', and 'bond_length' keys
        """
        import numpy as np
        from ..constants.config import BOND_LENGTHS

        coord = self.geometry_stats['coordination_number']
        avg_len = self.geometry_stats['average_bond_length']

        # Defaults
        num_h = 0
        geometry = 'tetrahedral'
        bond_length = BOND_LENGTHS.get(f"{self.element}-H", 1.0)

        atom_symbol = self.element

        # Aromatic short-circuit for oxygen (furan-like: lone pair in π system, 0H)
        if atom_symbol == 'O' and self.env.atom_aromatic_ring_sizes(self.atom_index):
            return {'num_h': 0, 'geometry': 'trigonal_planar', 'bond_length': bond_length}

        # Shortest heavy-atom bond length: primary hybridization indicator
        # (avoids distortion from short X-H bonds, e.g. O-H ~0.97 Å)
        graph = self.env.graph
        positions = self.env.positions
        center = positions[self.atom_index]
        heavy_neighbors = self.env._heavy_neighbors(self.atom_index)
        heavy_dists = [
            np.linalg.norm(positions[nb] - center)
            for nb in heavy_neighbors
        ]
        min_heavy = min(heavy_dists) if heavy_dists else avg_len
        
        in_ring = self.ring_info['in_ring']
        is_planar_ring = self.ring_info['is_ring_planar']
        ring_sizes = self.ring_info['ring_sizes']
        
        # Oxygen rules
        # Reference bond lengths (Å):
        #   C=O carbonyl:    ~1.23   sp2
        #   C-O ester/enol:  ~1.34   sp2 (partial double bond)
        #   C-O aromatic:    ~1.37   sp2 (furan)
        #   C-O ether/alc:   ~1.43   sp3
        #   3-membered ring: strained → sp3 regardless of length
        if atom_symbol == 'O':
            if coord == 0:
                if (
                    self.env.nearest_anion_distance(self.atom_index) < 3.20
                    and self.env.nearest_cation_distance(self.atom_index) >= 2.60
                ):
                    num_h = 3
                    geometry = 'trigonal_planar'  # oxonium-like
                elif self.env.nearest_cation_distance(self.atom_index) < 2.60:
                    num_h = 1
                    geometry = 'bent'  # hydroxide-like
                else:
                    num_h = 2
                    geometry = 'bent'  # neutral water
            elif coord == 1:
                # Terminal O is ambiguous by length alone in noisy CIFs.  Prefer
                # the neighbour's local environment over a single C/S-O cutoff.
                neighbor_idx = heavy_neighbors[0] if heavy_neighbors else None
                neighbor_symbol = (
                    graph.nodes[neighbor_idx].get('symbol', '')
                    if neighbor_idx is not None else ''
                )

                if neighbor_idx is not None and (
                    self.env._is_hypercoordinate_oxo_center(neighbor_idx)
                    or
                    (neighbor_symbol == 'S' and self.env._is_sulfonate_like_S(neighbor_idx))
                    or (neighbor_symbol == 'P' and self.env._is_phosphonate_like_P(neighbor_idx))
                ):
                    num_h = 0
                    geometry = 'trigonal_planar'  # sulfonate/phosphonate O
                elif neighbor_idx is not None and neighbor_symbol == 'C':
                    if self.env._is_carboxylate_like_C(neighbor_idx):
                        num_h = 0
                        geometry = 'trigonal_planar'  # carboxylate O
                    elif min_heavy < 1.30:
                        num_h = 0
                        geometry = 'trigonal_planar'  # clear carbonyl O
                    else:
                        num_h = 1
                        geometry = 'bent'  # alcohol/enol/carboxylic-acid O
                elif min_heavy < 1.30:
                    num_h = 0
                    geometry = 'trigonal_planar'  # clear terminal double-bond O
                else:
                    num_h = 1
                    geometry = 'bent'  # terminal hydroxyl-like O
            elif coord == 2:
                if in_ring and ring_sizes and min(ring_sizes) <= 3:
                    # Oxirane: highly strained 3-membered ring → always sp3
                    num_h = 0
                    geometry = 'bent'
                elif in_ring and ring_sizes and min(ring_sizes) == 4:
                    # Oxetane: 4-membered ring.
                    # Usually sp3 (C-O-C ~1.44-1.46), but if one bond shows
                    # genuine double-bond character (min_heavy < 1.37, e.g.
                    # iminolactone O-C=N ~1.34, beta-lactone O-C=O ~1.35)
                    # the O is sp2 despite being in a small ring.
                    if min_heavy < 1.37:
                        num_h = 0
                        geometry = 'trigonal_planar'  # sp2: iminolactone / beta-lactone
                    else:
                        num_h = 0
                        geometry = 'bent'  # sp3 oxetane ether
                elif in_ring and is_planar_ring and ring_sizes and min(ring_sizes) >= 5:
                    # Fallback for O in a planar 5/6/7-membered ring that was NOT
                    # caught by the aromatic pre-pass short-circuit above.
                    # The pre-pass uses bond-length window [1.20, 1.45] Å, covering
                    # standard furan-like O AND pseudo-aromatic rings with N=N.
                    # This branch fires only for rare edge cases (e.g. one ring bond
                    # marginally > 1.45 Å due to coordinate noise in experimental data).
                    #
                    # In this residual population we use O's own bond length (min_heavy)
                    # as the discriminant.  In real crystal structures:
                    #   Aromatic ring O (furan, benzofuran, chromene, …):  C–O ~1.36 Å
                    #   sp3 ether O (THF, THP, dioxane, cage compounds):   C–O ~1.43 Å
                    # The ~0.07 Å gap gives robust separation for the experimental data
                    # that MolCrysKit is designed for (CSD / CIF files).
                    # Threshold 1.40 Å places the boundary in the middle of this gap.
                    if min_heavy < 1.40:
                        num_h = 0
                        geometry = 'trigonal_planar'  # furan-like sp2 (missed by pre-pass)
                    else:
                        num_h = 0
                        geometry = 'bent'  # sp3 ring ether
                elif min_heavy < 1.38:
                    # sp2 O with genuine conjugation (not in a small ring):
                    #   vinyl ether O-C(sp2): ~1.36-1.37
                    #   ester bridging O-C=O: ~1.34-1.37
                    num_h = 0
                    geometry = 'trigonal_planar'
                else:
                    # sp3: aliphatic ether (~1.43), alcohol O (~1.43)
                    num_h = 0
                    geometry = 'bent'
                
        elif atom_symbol == 'S':
            if coord == 1:
                num_h = 1
                geometry = 'bent'
            elif coord == 2:
                in_ring = self.ring_info['in_ring']
                is_planar_ring = self.ring_info['is_ring_planar']
                if in_ring and is_planar_ring:
                    # Thiophene-like aromatic S (sp2)
                    num_h = 0
                    geometry = 'trigonal_planar'
                else:
                    num_h = 0
                    geometry = 'bent'
        
        return {
            'num_h': num_h,
            'geometry': geometry,
            'bond_length': bond_length
        }
