"""Structure sanity check module for MolCrysKit.

Provides atom-level and molecule-level checks for validating the physical
reasonableness of molecular crystal structures.  Each check is an independent
function returning a :class:`CheckResult`; :func:`sanity_check` aggregates
multiple checks into a :class:`SanityReport`.

Example usage::

    from molcrys_kit.analysis.sanity_check import sanity_check

    report = sanity_check(crystal, checks=["hard_clash", "isolated_atoms"])
    if not report.passed:
        for r in report.failed():
            print(r.name, r.message)

Individual checks can also be called directly::

    from molcrys_kit.analysis.sanity_check import check_hard_clash

    result = check_hard_clash(crystal, scale=0.5)
    result.details["pairs"]  # [(i, j, dist), ...]
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from functools import reduce
from math import gcd, isfinite
from typing import Any, Collection, Sequence

import numpy as np
from ase.neighborlist import neighbor_list

from ..constants import ATOMIC_RADII, VDW_RADII, is_metal_element
from ..constants.config import BONDING_CONFIG, ELECTRONEGATIVE_ELEMENTS, SANITY_CHECK_CONFIG
from ..geometry.neighbors import iter_neighbor_images
from ..periodic._connectivity import cycle_translations, spanning_potentials
from ..periodic._lattice import add, sub
from ..periodic._translation import integer_translation_basis
from ..structures._supercell_periodic import periodic_contacts
from ..structures.connectivity import classify_bond_role
from ..structures.records import BOND_ROLE_COVALENT
from .interactions.bonding import get_bonding_threshold


__all__ = [
    "CheckResult",
    "SanityReport",
    "CovalentDegreePolicy",
    "DEFAULT_COVALENT_DEGREE_POLICY",
    "check_hard_clash",
    "check_intermolecular_clash",
    "check_nonbonded_contacts",
    "check_isolated_atoms",
    "check_hydrogen_presence",
    "check_topology_preservation",
    "check_formula_consistency",
    "check_bond_distances",
    "check_intramolecular_overlap",
    "check_covalent_degree",
    "expected_covalent_degree_bounds",
    "sanity_check",
]

# Registry of checks that can be run on a single crystal.
# topology_preservation requires two crystals, so is excluded from default set.
_SINGLE_CRYSTAL_CHECKS = (
    "hard_clash",
    "intermolecular_clash",
    "nonbonded_contacts",
    "isolated_atoms",
    "hydrogen_presence",
    "formula_consistency",
    "bond_distances",
    "intramolecular_overlap",
    "covalent_degree",
)

# Profiles describe which checks are meaningful for the declared scope of an
# input structure.  A fragment deliberately omits heuristics that assume a
# complete experimental crystal (for example, hydrogen presence and formula
# completeness), while retaining all geometry checks.
_PROFILE_CHECKS = {
    "complete-crystal": _SINGLE_CRYSTAL_CHECKS,
    "fragment": (
        "hard_clash",
        "intermolecular_clash",
        "nonbonded_contacts",
        "isolated_atoms",
        "bond_distances",
        "intramolecular_overlap",
        "covalent_degree",
    ),
}
_FRAGMENT_SCOPES = frozenset({"fragment", "partial", "subset", "atom_group", "group"})
_HYDROGEN_SYMBOLS = frozenset({"H", "D", "T"})
_HBOND_ELEMENTS = frozenset(ELECTRONEGATIVE_ELEMENTS)


# ─── Data Classes ─────────────────────────────────────────────────────────────


@dataclass
class CheckResult:
    """Result of a single sanity check.

    Parameters
    ----------
    name : str
        Machine-readable check identifier (e.g. ``"hard_clash"``).
    passed : bool
        Whether the check passed.
    message : str
        Human-readable summary of the result.
    details : dict
        Structured data for programmatic consumption.  Contents vary by check.
    """

    name: str
    passed: bool
    message: str
    details: dict = field(default_factory=dict)
    status: str | None = None

    def __post_init__(self) -> None:
        """Normalise the machine-readable outcome without breaking callers.

        ``passed`` remains a backwards-compatible boolean.  New callers can
        distinguish a deliberate omission from a successful check through
        ``status == \"skipped\"``; skipped checks count as non-failing in an
        aggregate report.
        """
        if self.status is None:
            self.status = "passed" if self.passed else "failed"
        if self.status not in {"passed", "failed", "skipped"}:
            raise ValueError("status must be 'passed', 'failed', or 'skipped'")
        if self.status == "passed" and not self.passed:
            raise ValueError("status='passed' conflicts with passed=False")
        if self.status == "failed" and self.passed:
            raise ValueError("status='failed' conflicts with passed=True")
        if self.status == "skipped":
            self.passed = True
        elif self.status == "failed":
            self.passed = False

    def __repr__(self) -> str:
        status = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}[self.status]
        return f"CheckResult({self.name!r}, {status}, {self.message!r})"


@dataclass
class SanityReport:
    """Aggregated report from running multiple sanity checks.

    Parameters
    ----------
    results : list[CheckResult]
        Individual check outcomes, in execution order.
    """

    results: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True if all checks passed."""
        return all(r.status != "failed" for r in self.results)

    def failed(self) -> list[CheckResult]:
        """Return only the checks that did not pass."""
        return [r for r in self.results if r.status == "failed"]

    def skipped(self) -> list[CheckResult]:
        """Return checks intentionally omitted by a profile or skip list."""
        return [r for r in self.results if r.status == "skipped"]

    def summary(self) -> str:
        """Return a human-readable multi-line summary."""
        lines: list[str] = []
        for r in self.results:
            icon = {"passed": "✓", "failed": "✗", "skipped": "–"}[r.status]
            lines.append(f"  {icon} {r.name}: {r.message}")
        total = len(self.results)
        n_fail = len(self.failed())
        n_skipped = len(self.skipped())
        n_checked = total - n_skipped
        header = f"Sanity check: {n_checked - n_fail}/{n_checked} passed"
        if n_skipped:
            header += f", {n_skipped} skipped"
        return "\n".join([header] + lines)

    def to_dict(self) -> dict:
        """Serialize to a JSON-friendly dict."""
        return {
            "passed": self.passed,
            "results": [
                {
                    "name": r.name,
                    "passed": r.passed,
                    "status": r.status,
                    "message": r.message,
                    "details": r.details,
                }
                for r in self.results
            ],
        }

    def __iter__(self):
        return iter(self.results)

    def __getitem__(self, key):
        if isinstance(key, str):
            for r in self.results:
                if r.name == key:
                    return r
            raise KeyError(key)
        return self.results[key]

    def __len__(self):
        return len(self.results)


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _get_config(key: str, override: Any) -> Any:
    """Return override if not None, else SANITY_CHECK_CONFIG default."""
    if override is not None:
        return override
    return SANITY_CHECK_CONFIG[key]


def _ensure_molecular_crystal(crystal):
    """Convert ASE Atoms to MolecularCrystal if needed."""
    from ..structures.crystal import MolecularCrystal

    if isinstance(crystal, MolecularCrystal):
        return crystal
    # ASE Atoms or similar — attempt conversion
    if hasattr(crystal, "get_positions"):
        return MolecularCrystal.from_ase_atoms(crystal)
    raise TypeError(
        f"Expected MolecularCrystal or ASE Atoms, got {type(crystal).__name__}"
    )


def _atom_radii(atoms) -> np.ndarray:
    """Build per-atom covalent radii array from ASE Atoms.

    Uses MolCrysKit ``ATOMIC_RADII`` as the primary source (consistent with
    bond detection in ``check_bond_distances`` and the rest of the library).
    Falls back to 0.7 Å for unknown elements.
    """
    symbols = atoms.get_chemical_symbols()
    n = len(atoms)
    radii = np.empty(n)
    for i, s in enumerate(symbols):
        radii[i] = ATOMIC_RADII.get(s, 0.7)
    return radii


def _deduplicate_pairs(
    i_arr: np.ndarray, j_arr: np.ndarray, d_arr: np.ndarray
) -> list[tuple[int, int, float]]:
    """De-duplicate symmetric (i,j)/(j,i) pairs from neighbor_list output."""
    pairs: list[tuple[int, int, float]] = []
    seen: set[tuple[int, int]] = set()
    for ii, jj, dd in zip(i_arr, j_arr, d_arr):
        pair_key = (min(int(ii), int(jj)), max(int(ii), int(jj)))
        if pair_key not in seen:
            seen.add(pair_key)
            pairs.append((pair_key[0], pair_key[1], float(dd)))
    return pairs


# ─── Atom-Level Checks ────────────────────────────────────────────────────────


def check_hard_clash(
    crystal,
    *,
    scale: float | None = None,
    tolerance: float | None = None,
) -> CheckResult:
    """Check for any atom pair closer than *scale* × (r_i + r_j) - *tolerance*.

    This is a global check covering all atom pairs (intra- and inter-molecular)
    using PBC via ASE ``neighbor_list``.  Correctly handles triclinic cells.

    Parameters
    ----------
    crystal : MolecularCrystal or ASE Atoms
        Structure to validate.
    scale : float, optional
        Ratio applied to sum of covalent radii.  Default from config (0.6).
    tolerance : float, optional
        Absolute distance subtracted from threshold.  Default from config (0.0).

    Returns
    -------
    CheckResult
        ``details`` contains: ``clash_count``, ``pairs`` (list of (i, j, dist)
        tuples for clashing atom pairs), ``scale_used``, ``tolerance_used``.
    """
    scale = _get_config("hard_clash_scale", scale)
    tolerance = _get_config("hard_clash_tolerance", tolerance)

    mc = _ensure_molecular_crystal(crystal)
    atoms = mc.to_ase()
    n = len(atoms)

    if n < 2:
        return CheckResult(
            name="hard_clash",
            passed=True,
            message="Fewer than 2 atoms; no clash possible.",
            details={"clash_count": 0, "pairs": [], "scale_used": scale, "tolerance_used": tolerance},
        )

    radii = _atom_radii(atoms)
    max_cutoff = scale * 2 * radii.max() + abs(tolerance)
    i_idx, j_idx, dists = neighbor_list("ijd", atoms, cutoff=max_cutoff)

    if len(i_idx) == 0:
        return CheckResult(
            name="hard_clash",
            passed=True,
            message="No clashes found.",
            details={"clash_count": 0, "pairs": [], "scale_used": scale, "tolerance_used": tolerance},
        )

    cutoffs = np.maximum(0.0, scale * (radii[i_idx] + radii[j_idx]) - tolerance)
    clashing_mask = dists < cutoffs

    pairs = _deduplicate_pairs(i_idx[clashing_mask], j_idx[clashing_mask], dists[clashing_mask])
    clash_count = len(pairs)
    passed = clash_count == 0
    message = "No clashes found." if passed else f"{clash_count} hard clash(es) detected."

    return CheckResult(
        name="hard_clash",
        passed=passed,
        message=message,
        details={"clash_count": clash_count, "pairs": pairs, "scale_used": scale, "tolerance_used": tolerance},
    )


def check_intermolecular_clash(
    crystal,
    *,
    scale: float | None = None,
    tolerance: float | None = None,
    ignore_hh: bool | None = None,
    max_clashes: int | None = None,
) -> CheckResult:
    """Check for clashes between atoms of different molecules (PBC-aware).

    Also catches same-molecule cross-image clashes (atom overlapping its own
    periodic image in a neighbouring cell).

    Parameters
    ----------
    crystal : MolecularCrystal or ASE Atoms
        Structure to validate.  Must have ``molecule_index`` in arrays.
    scale : float, optional
        Ratio applied to sum of covalent radii.  Default from config (0.8).
    tolerance : float, optional
        Absolute tolerance.  Default from config (0.0).
    ignore_hh : bool, optional
        Whether to ignore H-H pairs.  Default from config (False).
    max_clashes : int, optional
        Maximum allowed clashes before failure.  Default from config (0).

    Returns
    -------
    CheckResult
        ``details`` contains: ``clash_count``, ``max_clashes``, ``pairs``,
        ``scale_used``, ``ignore_hh_used``.
    """
    scale = _get_config("intermolecular_clash_scale", scale)
    tolerance = _get_config("intermolecular_clash_tolerance", tolerance)
    ignore_hh = _get_config("ignore_hh_clashes", ignore_hh)
    max_clashes = _get_config("max_clashes", max_clashes)

    mc = _ensure_molecular_crystal(crystal)
    atoms = mc.to_ase()
    mol_idx = atoms.arrays.get("molecule_index")

    if mol_idx is None:
        return CheckResult(
            name="intermolecular_clash",
            passed=True,
            message="No molecule_index array; skipped.",
            details={"clash_count": 0, "pairs": [], "scale_used": scale, "ignore_hh_used": ignore_hh},
        )

    n = len(atoms)
    if n < 2:
        return CheckResult(
            name="intermolecular_clash",
            passed=True,
            message="Fewer than 2 atoms.",
            details={"clash_count": 0, "pairs": [], "scale_used": scale, "ignore_hh_used": ignore_hh},
        )

    symbols = atoms.get_chemical_symbols()
    radii = _atom_radii(atoms)
    max_cutoff = scale * 2 * radii.max() + abs(tolerance)

    # 'ijdS' — shift vector S != [0,0,0] means atoms are in different images
    i_idx, j_idx, dists, shifts = neighbor_list("ijdS", atoms, cutoff=max_cutoff)
    if len(i_idx) == 0:
        return CheckResult(
            name="intermolecular_clash",
            passed=True,
            message="No intermolecular clashes.",
            details={"clash_count": 0, "pairs": [], "scale_used": scale, "ignore_hh_used": ignore_hh},
        )

    cutoffs = np.maximum(0.0, scale * (radii[i_idx] + radii[j_idx]) - tolerance)
    clashing = dists < cutoffs

    if not np.any(clashing):
        return CheckResult(
            name="intermolecular_clash",
            passed=True,
            message="No intermolecular clashes.",
            details={"clash_count": 0, "pairs": [], "scale_used": scale, "ignore_hh_used": ignore_hh},
        )

    ci, cj, cd, cs = (
        i_idx[clashing],
        j_idx[clashing],
        dists[clashing],
        shifts[clashing],
    )

    # Filter H-H if requested
    if ignore_hh:
        sym_arr = np.array(symbols)
        both_h = (sym_arr[ci] == "H") & (sym_arr[cj] == "H")
        mask = ~both_h
        ci, cj, cd, cs = ci[mask], cj[mask], cd[mask], cs[mask]

    # Keep only intermolecular or same-mol cross-image
    different_mol = mol_idx[ci] != mol_idx[cj]
    cross_image = np.any(cs != 0, axis=1)
    valid = different_mol | cross_image

    ci, cj, cd = ci[valid], cj[valid], cd[valid]

    pairs = _deduplicate_pairs(ci, cj, cd)
    clash_count = len(pairs)
    passed = clash_count <= max_clashes
    message = (
        f"No intermolecular clashes."
        if clash_count == 0
        else f"{clash_count} intermolecular clash(es) (max allowed: {max_clashes})."
    )

    return CheckResult(
        name="intermolecular_clash",
        passed=passed,
        message=message,
        details={
            "clash_count": clash_count,
            "max_clashes": max_clashes,
            "pairs": pairs,
            "scale_used": scale,
            "ignore_hh_used": ignore_hh,
        },
    )


def _is_hydrogen(symbol: str) -> bool:
    return symbol in _HYDROGEN_SYMBOLS


def _vdw_radius(symbol: str) -> float:
    """Van der Waals radius, with D and T using the hydrogen value."""
    if symbol in {"D", "T"}:
        symbol = "H"
    return float(VDW_RADII.get(symbol, 0.0))


def _finite_override(name: str, value: float, low: float, high: float) -> float:
    """Reject NaN, infinities, and values outside the documented interval."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"{name} must be a finite number from {low} to {high}")
    number = float(value)
    if not isfinite(number) or number < low or number > high:
        raise ValueError(f"{name} must be a finite number from {low} to {high}")
    return number


def _declared_explicit_bonds(molecule) -> bool:
    """True only when the caller set ``_molcrys_geometry_inferred`` to False.

    Building a crystal stores bond records and removes that flag, including
    when the records were perceived from distances. A missing flag therefore
    still uses the perceived-contact rules. An explicit False keeps every
    covalent record as a path.
    """
    graph = getattr(molecule, "graph", None)
    if graph is None:
        return False
    return graph.graph.get("_molcrys_geometry_inferred") is False


def _within_trusted_bond(record, symbols, trusted_factor: float) -> bool:
    left = symbols[int(record.left_global_index)]
    right = symbols[int(record.right_global_index)]
    if left not in ATOMIC_RADII or right not in ATOMIC_RADII:
        return True
    limit = trusted_factor * (ATOMIC_RADII[left] + ATOMIC_RADII[right])
    return float(record.distance_A) <= limit


def _recovered_bond_contacts(crystal):
    """Bond contacts with the stored-frame image shift from ``periodic_contacts``.

    That helper inverts the lattice once and rejects a record whose vector is
    not an integer image of the stored atoms. A molecule it cannot recover is
    listed in the second return value and contributes no edges.
    """
    from ..structures._supercell_periodic import periodic_contacts

    recovered = periodic_contacts(crystal, include_direct=True)
    unresolved = [
        index for index in range(len(crystal.molecules)) if index not in recovered
    ]
    rows = []
    for index, contacts in recovered.items():
        perceived = not _declared_explicit_bonds(crystal.molecules[index])
        for _local_left, _local_right, offset, record in contacts:
            rows.append((record, tuple(int(value) for value in offset), perceived))
    return rows, unresolved


def _centred_hydrogen_edges(
    rows, symbols, trusted_factor: float, min_angle: float, min_donor_acceptor_A: float
) -> set[int]:
    """Rows of the two half bonds of a centred hydrogen bond.

    A hydrogen midway between donor and acceptor (H5O2+, FHF-) has no covalent
    edge inside the trusted length, so the hydrogen-bond floors never see it.
    It qualifies when all its covalent contacts are perceived and too long, there
    are exactly two, both reach a hydrogen-bond element, the angle at hydrogen is
    at least ``min_angle`` and the two heavy atoms are no closer than the
    donor–acceptor floor.
    """
    contacts: dict[int, list] = {}
    for index, (record, _shift, perceived) in enumerate(rows):
        if record.role != "covalent":
            continue
        ends = (int(record.left_global_index), int(record.right_global_index))
        if max(ends) >= len(symbols):
            continue
        vector = np.asarray(record.vector_A, dtype=float)
        long_edge = perceived and not _within_trusted_bond(record, symbols, trusted_factor)
        for atom, other, outward in ((*ends, vector), (*ends[::-1], -vector)):
            if _is_hydrogen(symbols[atom]):
                contacts.setdefault(atom, []).append((index, other, outward, long_edge))

    centred: set[int] = set()
    for pair in contacts.values():
        if len(pair) != 2 or not all(long_edge for *_, long_edge in pair):
            continue
        if any(symbols[other] not in _HBOND_ELEMENTS for _, other, _, _ in pair):
            continue
        first, second = pair[0][2], pair[1][2]
        if (
            _angle_deg(first, second) >= min_angle
            and np.linalg.norm(second - first) >= min_donor_acceptor_A
        ):
            centred.update((pair[0][0], pair[1][0]))
    return centred


class _ComponentMembership:
    """Tell whether a contact stays inside one connected component.

    Equal component ids are not enough. A finite molecule and its own
    periodic image share an id and are different molecules, and so are two
    parallel chains of one polymer. All recovered bond contacts count as
    connections, coordination included, as in
    :meth:`MolecularCrystal.get_connectivity_report`.
    """

    def __init__(self, rows, components):
        self._components = components
        self._edges: dict[int, list] = {}
        for record, shift, _perceived in rows:
            left = int(record.left_global_index)
            right = int(record.right_global_index)
            self._edges.setdefault(components[left], []).append((left, right, shift))
        self._covers: dict[int, tuple] = {}

    def _cover(self, component: int):
        """Node images and translation lattice of one component."""
        if component not in self._covers:
            edges = self._edges.get(component, [])
            nodes = sorted({node for left, right, _ in edges for node in (left, right)})
            images, _ = spanning_potentials(nodes, edges)
            basis = integer_translation_basis(
                shift for _, shift in cycle_translations(nodes, edges)
            )
            self._covers[component] = images, basis
        return self._covers[component]

    def periodic(self, component: int) -> bool:
        """Whether the component repeats without end along some direction."""
        return bool(self._cover(component)[1])

    def same(self, first: int, second: int, shift) -> bool:
        """Whether ``second`` at ``shift`` belongs to the component of ``first``."""
        component = self._components[first]
        if component != self._components[second]:
            return False
        images, basis = self._cover(component)
        origin = (0, 0, 0)  # a lone atom has no bond contact
        closing = sub(
            add(images.get(first, origin), shift), images.get(second, origin)
        )
        # The Hermite basis is unique, so a translation already in the lattice
        # leaves it unchanged.
        return integer_translation_basis((*basis, closing)) == basis


def _path_edges(
    rows,
    symbols,
    trusted_factor: float,
    terminal: frozenset[str],
    min_angle: float,
    min_donor_acceptor_A: float,
):
    """Covalent and coordination edges that exempt bond and angle pairs.

    Explicit covalent records and every coordination record stay. A
    geometry-inferred covalent edge is omitted when it is longer than
    ``trusted_factor`` times the covalent-radius sum, and when it joins two
    terminal atoms without being their isolated diatomic contact. Real H2, a
    bridging hydride's bonds to its heavy neighbours and the two halves of a
    centred hydrogen bond (:func:`_centred_hydrogen_edges`) stay.
    """
    centred = _centred_hydrogen_edges(
        rows, symbols, trusted_factor, min_angle, min_donor_acceptor_A
    )
    neighbors: list[set] = [set() for _ in symbols]
    for record, shift, perceived in rows:
        if record.role != "covalent":
            continue
        left = int(record.left_global_index)
        right = int(record.right_global_index)
        if left >= len(symbols) or right >= len(symbols):
            continue
        if perceived and not _within_trusted_bond(record, symbols, trusted_factor):
            continue
        neighbors[left].add((right, shift))
        neighbors[right].add((left, _negated(shift)))

    edges: list[list[tuple[int, tuple[int, int, int]]]] = [[] for _ in symbols]
    for index, (record, shift, perceived) in enumerate(rows):
        left = int(record.left_global_index)
        right = int(record.right_global_index)
        if left >= len(symbols) or right >= len(symbols):
            continue
        if record.role == "covalent" and perceived and index not in centred:
            if not _within_trusted_bond(record, symbols, trusted_factor):
                continue
            if symbols[left] in terminal and symbols[right] in terminal:
                if not _is_isolated_terminal_contact(
                    left, right, shift, neighbors, symbols, terminal
                ):
                    continue
        edges[left].append((right, shift))
        edges[right].append((left, _negated(shift)))
    return edges


def _reachable_within(
    edges, start: int, depth: int = 2
) -> set[tuple[int, tuple[int, int, int]]]:
    """Atoms and image shifts joined to ``start`` by a path of length 1..depth."""
    found: set[tuple[int, tuple[int, int, int]]] = set()
    seen = {(start, (0, 0, 0))}
    queue: deque[tuple[int, tuple[int, int, int], int]] = deque([(start, (0, 0, 0), 0)])
    while queue:
        atom, shift, distance = queue.popleft()
        if distance:
            found.add((atom, shift))
        if distance == depth:
            continue
        for other, edge in edges[atom]:
            nxt = tuple(shift[axis] + edge[axis] for axis in range(3))
            key = (other, nxt)
            if key in seen:
                continue
            seen.add(key)
            queue.append((other, nxt, distance + 1))
    return found


def _contact_vector(positions, lattice, first: int, second: int, shift) -> np.ndarray:
    return (
        positions[second] - positions[first] + np.asarray(shift, dtype=float) @ lattice
    )


def _angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    norms = float(np.linalg.norm(first)), float(np.linalg.norm(second))
    if norms[0] == 0.0 or norms[1] == 0.0:
        return 0.0
    cosine = float(np.dot(first, second) / (norms[0] * norms[1]))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _donor_hydrogen_acceptor(
    symbols, positions, lattice, edges, first, second, shift, min_angle: float
):
    """Classify a pair that belongs to a donor–hydrogen–acceptor triple.

    Returns ``"h_acceptor"`` or ``"donor_acceptor"`` when the angle at
    hydrogen is at least ``min_angle`` and the heavy atoms are donor and
    acceptor elements. Returns ``None`` otherwise.
    """
    vector = _contact_vector(positions, lattice, first, second, shift)

    def bond_vectors(atom: int):
        for other, edge in edges[atom]:
            yield other, _contact_vector(positions, lattice, atom, other, edge)

    def hydrogen_to_acceptor(
        hydrogen: int, acceptor: int, hydrogen_to_acceptor_vec: np.ndarray
    ) -> bool:
        if symbols[acceptor] not in _HBOND_ELEMENTS:
            return False
        for donor, hydrogen_to_donor in bond_vectors(hydrogen):
            if symbols[donor] not in _HBOND_ELEMENTS or _is_hydrogen(symbols[donor]):
                continue
            if _angle_deg(hydrogen_to_donor, hydrogen_to_acceptor_vec) >= min_angle:
                return True
        return False

    if _is_hydrogen(symbols[first]) and hydrogen_to_acceptor(first, second, vector):
        return "h_acceptor"
    if _is_hydrogen(symbols[second]) and hydrogen_to_acceptor(second, first, -vector):
        return "h_acceptor"

    def donor_to_acceptor(
        donor: int, acceptor: int, donor_to_acceptor_vec: np.ndarray
    ) -> bool:
        if (
            symbols[donor] not in _HBOND_ELEMENTS
            or symbols[acceptor] not in _HBOND_ELEMENTS
        ):
            return False
        for hydrogen, donor_to_hydrogen in bond_vectors(donor):
            if not _is_hydrogen(symbols[hydrogen]):
                continue
            hydrogen_to_acceptor_vec = donor_to_acceptor_vec - donor_to_hydrogen
            hydrogen_to_donor = -donor_to_hydrogen
            if _angle_deg(hydrogen_to_donor, hydrogen_to_acceptor_vec) >= min_angle:
                return True
        return False

    if donor_to_acceptor(first, second, vector) or donor_to_acceptor(
        second, first, -vector
    ):
        return "donor_acceptor"
    return None


def check_nonbonded_contacts(
    crystal,
    *,
    heavy_vdw_scale: float | None = None,
    light_vdw_scale: float | None = None,
    trusted_bond_factor: float | None = None,
    hbond_min_h_acceptor_A: float | None = None,
    hbond_min_donor_acceptor_A: float | None = None,
) -> CheckResult:
    """Flag atom pairs closer than an element-pair floor, in any molecule.

    The screen does not use the molecule partition. It enumerates periodic
    images, including a single site and its own image, with the geometry
    neighbor search. A pair is skipped only when a covalent or coordination
    path of length 1 or 2 joins that image. An empty structure or one
    nonperiodic site has nothing to compare.

    The 0.50 and 0.70 van der Waals scales are a heuristic calibrated on the
    ordered examples that already pass ``sanity_check``. They are not a claim
    that every shorter contact is chemically impossible. Pass another scale,
    or omit the check with ``skip_checks=["nonbonded_contacts"]``.

    A perceived covalent edge longer than ``trusted_bond_factor`` times the
    covalent-radius sum is not a path. A perceived edge between two terminal
    atoms (H, D, T, F) is a path only when those two atoms form one finite
    diatomic, so a perceived H–H link between two waters is still screened.
    A contact from an atom to its own periodic image is not that diatomic.
    Coordination records stay paths. A bridging hydride's bonds to its heavy
    neighbours stay paths, and so do the two halves of a centred hydrogen bond:
    a hydrogen with no covalent contact inside the trusted length, perceived
    between exactly two of N, O and F at the hydrogen-bond angle minimum, with
    those two at least the donor–acceptor floor apart. Setting ``_molcrys_geometry_inferred`` to False on
    a molecule graph is an opt-in that keeps that molecule's covalent records
    as paths; ordinary construction removes the flag, and this check does not
    recover explicit-bond provenance from a CIF or an ASE round trip.

    Hydrogen-containing pairs, and any pair with a metal, use the light van
    der Waals scale. Other pairs use the heavy scale. A donor–hydrogen–acceptor
    triple can use a lower H···A or donor–acceptor floor so a short hydrogen
    bond is not reported as a clash. Scales must be finite and lie from 0 to
    2. The trusted factor must lie from 0 to 3, and the hydrogen-bond floors
    from 0 to 5 Å. Missing van der Waals radii are reported as skipped rather
    than as a pass.

    Parameters
    ----------
    crystal : MolecularCrystal or ASE Atoms
        Structure to validate.
    heavy_vdw_scale, light_vdw_scale : float, optional
        Multipliers for the sum of van der Waals radii. Defaults are the
        configured heavy scale and the intramolecular overlap scale.
    trusted_bond_factor : float, optional
        Longest covalent edge, in units of the covalent-radius sum, that
        still counts as a path.
    hbond_min_h_acceptor_A, hbond_min_donor_acceptor_A : float, optional
        Relaxed floors for a hydrogen-bond triple, in angstroms.

    Returns
    -------
    CheckResult
        ``details["contacts"]`` lists each violation with element symbols,
        labels, image shift, component ids, distance, floor, and the rule
        that set the floor. ``same_component`` is True when bond contacts join
        the two atoms at that image; a finite molecule and its own periodic
        image share a component id but are not the same component.
        ``component_periodic`` says for each atom whether its component repeats
        without end (chain, layer, framework), where "intramolecular" has no
        useful meaning. Both describe the perceived connectivity, so a short
        contact that was itself perceived as a bond joins its two molecules.
    """
    heavy_vdw_scale = _finite_override(
        "heavy_vdw_scale",
        _get_config("nonbonded_heavy_vdw_scale", heavy_vdw_scale),
        0.0,
        2.0,
    )
    light_vdw_scale = _finite_override(
        "light_vdw_scale",
        _get_config("intramolecular_nonbonded_vdw_scale", light_vdw_scale),
        0.0,
        2.0,
    )
    trusted_bond_factor = _finite_override(
        "trusted_bond_factor",
        _get_config("nonbonded_trusted_bond_factor", trusted_bond_factor),
        0.0,
        3.0,
    )
    if trusted_bond_factor <= 0.0:
        raise ValueError("trusted_bond_factor must be a finite number from 0 to 3, excluding 0")
    hbond_min_h_acceptor_A = _finite_override(
        "hbond_min_h_acceptor_A",
        _get_config("nonbonded_hbond_min_h_acceptor_A", hbond_min_h_acceptor_A),
        0.0,
        5.0,
    )
    hbond_min_donor_acceptor_A = _finite_override(
        "hbond_min_donor_acceptor_A",
        _get_config("nonbonded_hbond_min_donor_acceptor_A", hbond_min_donor_acceptor_A),
        0.0,
        5.0,
    )
    terminal = frozenset(SANITY_CHECK_CONFIG["nonbonded_terminal_elements"])
    min_angle = float(BONDING_CONFIG["MIN_HYDROGEN_BOND_ANGLE"])

    mc = _ensure_molecular_crystal(crystal)
    atoms = mc.to_ase()
    symbols = atoms.get_chemical_symbols()
    n = len(symbols)
    details = {
        "contact_count": 0,
        "contacts": [],
        "heavy_vdw_scale": heavy_vdw_scale,
        "light_vdw_scale": light_vdw_scale,
        "trusted_bond_factor": trusted_bond_factor,
        "hbond_min_h_acceptor_A": hbond_min_h_acceptor_A,
        "hbond_min_donor_acceptor_A": hbond_min_donor_acceptor_A,
    }
    positions = np.asarray(atoms.get_positions(), dtype=float)
    lattice = np.asarray(atoms.cell.array, dtype=float)
    periodic_flags = np.asarray(atoms.get_pbc(), dtype=bool)
    if n == 0 or (n == 1 and not bool(periodic_flags.any())):
        return CheckResult(
            name="nonbonded_contacts",
            passed=True,
            message="Fewer than 2 atoms.",
            details=details,
        )

    vdw = np.array([_vdw_radius(symbol) for symbol in symbols])
    missing_vdw_symbols = sorted({symbol for symbol, radius in zip(symbols, vdw) if not radius})
    details["missing_vdw_symbols"] = missing_vdw_symbols
    if not bool(np.any(vdw > 0.0)):
        return CheckResult(
            name="nonbonded_contacts",
            passed=True,
            status="skipped",
            message="No van der Waals radii available; skipped.",
            details={**details, "reason": "no_vdw_radii"},
        )

    rows, unresolved = _recovered_bond_contacts(mc)
    if unresolved:
        return CheckResult(
            name="nonbonded_contacts",
            passed=True,
            status="skipped",
            message="Bond images could not be recovered; skipped.",
            details={
                **details,
                "reason": "bond_images_unresolved",
                "unresolved_molecules": unresolved,
            },
        )
    edges = _path_edges(
        rows,
        symbols,
        trusted_bond_factor,
        terminal,
        min_angle,
        hbond_min_donor_acceptor_A,
    )
    reachable = [_reachable_within(edges, index) for index in range(n)]
    labels = [f"{symbol}{index}" for index, symbol in enumerate(symbols)]
    components = [0] * n
    for site in mc.get_site_records():
        if 0 <= site.global_index < n:
            labels[site.global_index] = site.label or labels[site.global_index]
            components[site.global_index] = int(site.molecule_index)
    membership = _ComponentMembership(rows, components)

    cutoff = float(max(heavy_vdw_scale, light_vdw_scale) * 2.0 * np.max(vdw))
    contacts = []
    unscored_symbols: set[str] = set()
    for image in iter_neighbor_images(positions, lattice, periodic_flags, cutoff):
        first, second, shift, distance = (
            image.first,
            image.second,
            image.shift,
            image.distance,
        )
        if not vdw[first] or not vdw[second]:
            if not vdw[first]:
                unscored_symbols.add(symbols[first])
            if not vdw[second]:
                unscored_symbols.add(symbols[second])
            continue
        opposite = tuple(-component for component in shift)
        if (second, shift) in reachable[first] or (first, opposite) in reachable[
            second
        ]:
            continue
        if (
            _is_hydrogen(symbols[first])
            or _is_hydrogen(symbols[second])
            or is_metal_element(symbols[first])
            or is_metal_element(symbols[second])
        ):
            floor = float(light_vdw_scale * (vdw[first] + vdw[second]))
            rule = "light_vdw"
        else:
            floor = float(heavy_vdw_scale * (vdw[first] + vdw[second]))
            rule = "heavy_vdw"
        kind = _donor_hydrogen_acceptor(
            symbols, positions, lattice, edges, first, second, shift, min_angle
        )
        if kind == "h_acceptor" and hbond_min_h_acceptor_A < floor:
            floor = float(hbond_min_h_acceptor_A)
            rule = "hydrogen_bond_h_acceptor"
        elif kind == "donor_acceptor" and hbond_min_donor_acceptor_A < floor:
            floor = float(hbond_min_donor_acceptor_A)
            rule = "hydrogen_bond_donor_acceptor"
        if distance >= floor:
            continue
        contacts.append(
            {
                "pair": [first, second],
                "symbols": [symbols[first], symbols[second]],
                "labels": [labels[first], labels[second]],
                "image_shift": [int(component) for component in shift],
                "component_ids": [components[first], components[second]],
                "same_component": membership.same(first, second, shift),
                "component_periodic": [
                    membership.periodic(components[first]),
                    membership.periodic(components[second]),
                ],
                "distance_A": float(distance),
                "floor_A": floor,
                "floor_rule": rule,
            }
        )

    contacts.sort(
        key=lambda item: (item["distance_A"], item["pair"], item["image_shift"])
    )
    count = len(contacts)
    details["contact_count"] = count
    details["contacts"] = contacts
    details["missing_vdw_symbols"] = missing_vdw_symbols
    if count:
        return CheckResult(
            name="nonbonded_contacts",
            passed=False,
            message=f"{count} nonbonded contact(s) below the element-pair floor.",
            details=details,
        )
    if unscored_symbols:
        return CheckResult(
            name="nonbonded_contacts",
            passed=True,
            status="skipped",
            message=(
                "Contacts involving "
                + ", ".join(sorted(unscored_symbols))
                + " have no van der Waals radius; skipped."
            ),
            details={**details, "reason": "missing_vdw_radius"},
        )
    return CheckResult(
        name="nonbonded_contacts",
        passed=True,
        message="No nonbonded contacts below the element-pair floor.",
        details=details,
    )


def check_isolated_atoms(
    crystal,
    *,
    elements: set[str] | None = None,
) -> CheckResult:
    """Detect single-atom molecules of suspect elements.

    These typically indicate unresolved solvent (water without H) or
    coordination debris.  Only flags single-atom molecules whose element is in
    the suspect set.

    Parameters
    ----------
    crystal : MolecularCrystal or ASE Atoms
        Structure to validate.
    elements : set[str], optional
        Elements to flag as suspicious when found as isolated atoms.
        Default from config: {O, N, S, P, Se, Te, B, Si}.

    Returns
    -------
    CheckResult
        ``details`` contains: ``isolated_indices``, ``isolated_elements``.
    """
    elements = _get_config("isolated_atom_elements", elements)

    mc = _ensure_molecular_crystal(crystal)

    isolated_indices: list[int] = []
    isolated_elements: list[str] = []
    atom_offset = 0

    try:
        for mol in mc.molecules:
            syms = mol.get_chemical_symbols()
            if len(syms) == 1 and syms[0] in elements:
                isolated_indices.append(atom_offset)
                isolated_elements.append(syms[0])
            atom_offset += len(syms)
    except (AttributeError, TypeError, IndexError):
        # Fallback: no molecule information available
        pass

    passed = len(isolated_indices) == 0
    message = (
        "No isolated suspect atoms."
        if passed
        else f"{len(isolated_indices)} isolated atom(s): {', '.join(isolated_elements)}."
    )

    return CheckResult(
        name="isolated_atoms",
        passed=passed,
        message=message,
        details={"isolated_indices": isolated_indices, "isolated_elements": isolated_elements},
    )


def check_hydrogen_presence(crystal) -> CheckResult:
    """Check that the crystal contains at least one hydrogen atom.

    Molecular crystals almost universally contain H; its absence usually
    indicates incomplete structure determination.

    Parameters
    ----------
    crystal : MolecularCrystal or ASE Atoms
        Structure to validate.

    Returns
    -------
    CheckResult
        ``details`` contains: ``has_hydrogen``.
    """
    mc = _ensure_molecular_crystal(crystal)

    has_h = False
    try:
        for mol in mc.molecules:
            if "H" in mol.get_chemical_symbols():
                has_h = True
                break
    except (AttributeError, TypeError):
        atoms = mc.to_ase()
        has_h = "H" in atoms.get_chemical_symbols()

    passed = has_h
    message = "Hydrogen atoms present." if passed else "No hydrogen atoms found."

    return CheckResult(
        name="hydrogen_presence",
        passed=passed,
        message=message,
        details={"has_hydrogen": has_h},
    )


# ─── Molecule-Level Checks ────────────────────────────────────────────────────


def check_topology_preservation(
    crystal_before,
    crystal_after,
) -> CheckResult:
    """Verify that molecular connectivity is preserved between two structures.

    Compares sorted graph invariants of all molecules before and after a
    transformation (rotation, interpolation, perturbation, etc.).

    Parameters
    ----------
    crystal_before : MolecularCrystal or ASE Atoms
        Reference structure (before transformation).
    crystal_after : MolecularCrystal or ASE Atoms
        Modified structure (after transformation).

    Returns
    -------
    CheckResult
        ``details`` contains: ``n_molecules_before``, ``n_molecules_after``,
        ``mismatched_invariants``.
    """
    from ..structures.crystal import MolecularCrystal
    from ..utils.graph import graph_invariant

    try:
        mc_before = _ensure_molecular_crystal(crystal_before)
        mc_after = _ensure_molecular_crystal(crystal_after)
    except Exception as exc:
        return CheckResult(
            name="topology_preservation",
            passed=False,
            message=f"Failed to parse structures: {exc}",
            details={"error": str(exc)},
        )

    n_before = len(mc_before.molecules)
    n_after = len(mc_after.molecules)

    if n_before != n_after:
        return CheckResult(
            name="topology_preservation",
            passed=False,
            message=f"Molecule count changed: {n_before} → {n_after}.",
            details={
                "n_molecules_before": n_before,
                "n_molecules_after": n_after,
                "mismatched_invariants": [],
            },
        )

    inv_before = sorted(graph_invariant(mol.graph) for mol in mc_before.molecules)
    inv_after = sorted(graph_invariant(mol.graph) for mol in mc_after.molecules)

    mismatched = [
        (i, str(ib), str(ia))
        for i, (ib, ia) in enumerate(zip(inv_before, inv_after))
        if ib != ia
    ]

    passed = len(mismatched) == 0
    message = (
        "Topology preserved."
        if passed
        else f"{len(mismatched)} molecule(s) have changed topology."
    )

    return CheckResult(
        name="topology_preservation",
        passed=passed,
        message=message,
        details={
            "n_molecules_before": n_before,
            "n_molecules_after": n_after,
            "mismatched_invariants": mismatched,
        },
    )


def check_formula_consistency(
    crystal,
    *,
    reference_formula: str | None = None,
) -> CheckResult:
    """Verify per-molecule formula decomposition against a reference.

    Decomposes the crystal into per-molecule empirical formulas, reduces
    multiplicities to simplest ratio, and compares with either a user-supplied
    reference or the ``formula`` metadata field.

    Parameters
    ----------
    crystal : MolecularCrystal or ASE Atoms
        Structure to validate.
    reference_formula : str, optional
        Expected formula.  If None, uses crystal metadata ``"formula"`` field.

    Returns
    -------
    CheckResult
        ``details`` contains: ``actual_multiset``, ``reference_formula``,
        ``mismatch_reason``.
    """
    mc = _ensure_molecular_crystal(crystal)

    # Build actual multiset from crystal molecules
    actual_multiset: Counter = Counter()
    try:
        for mol in mc.molecules:
            mol_counts = Counter(mol.get_chemical_symbols())
            actual_multiset[_empirical_formula(mol_counts)] += 1
    except (AttributeError, TypeError, IndexError):
        atoms = mc.to_ase()
        mol_counts = Counter(atoms.get_chemical_symbols())
        actual_multiset[_empirical_formula(mol_counts)] += 1

    if not actual_multiset:
        return CheckResult(
            name="formula_consistency",
            passed=True,
            status="skipped",
            message="No molecules to check; skipped.",
            details={"actual_multiset": {}, "reference_formula": reference_formula, "mismatch_reason": "no_molecules"},
        )

    # Get reference formula
    ref = reference_formula
    if ref is None:
        metadata = getattr(mc, "metadata", {}) or {}
        # Also check info dict on underlying ASE atoms
        if not metadata:
            try:
                atoms = mc.to_ase()
                metadata = atoms.info or {}
            except Exception:
                metadata = {}
        ref = str(metadata.get("formula", "") or "").strip()

    if not ref:
        return CheckResult(
            name="formula_consistency",
            passed=True,
            status="skipped",
            message="No reference formula available; skipped.",
            details={
                "actual_multiset": dict(actual_multiset),
                "reference_formula": None,
                "mismatch_reason": "no_reference",
            },
        )

    # Reduce actual multiplicities to simplest ratio
    actual_g = reduce(gcd, actual_multiset.values())
    actual_reduced = Counter({f: c // actual_g for f, c in actual_multiset.items()})

    # Compare element composition
    # Parse both reference formula and actual total composition
    try:
        from ..analysis.formula_moiety import parse_moiety_string
    except ImportError:
        parse_moiety_string = None

    actual_total: Counter = Counter()
    for mol in mc.molecules:
        actual_total.update(Counter(mol.get_chemical_symbols()))

    ref_counts = _parse_formula(ref)
    if not ref_counts:
        return CheckResult(
            name="formula_consistency",
            passed=True,
            status="skipped",
            message="Could not parse reference formula; skipped.",
            details={
                "actual_multiset": dict(actual_multiset),
                "reference_formula": ref,
                "mismatch_reason": "parse_error",
            },
        )

    # Compare element sets (the minimum consistency check)
    actual_elements = set(actual_total.keys())
    ref_elements = set(ref_counts.keys())

    if actual_elements != ref_elements:
        missing = ref_elements - actual_elements
        extra = actual_elements - ref_elements
        mismatch_parts = []
        if missing:
            mismatch_parts.append(f"missing {missing}")
        if extra:
            mismatch_parts.append(f"extra {extra}")
        mismatch_reason = "; ".join(mismatch_parts)

        return CheckResult(
            name="formula_consistency",
            passed=False,
            message=f"Element mismatch: {mismatch_reason}.",
            details={
                "actual_multiset": dict(actual_multiset),
                "reference_formula": ref,
                "mismatch_reason": mismatch_reason,
                "actual_elements": sorted(actual_elements),
                "reference_elements": sorted(ref_elements),
            },
        )

    return CheckResult(
        name="formula_consistency",
        passed=True,
        message="Formula consistent.",
        details={
            "actual_multiset": dict(actual_multiset),
            "reference_formula": ref,
            "mismatch_reason": "",
        },
    )


# ─── Covalent-degree policy ───────────────────────────────────────────────────


@dataclass(frozen=True)
class CovalentDegreePolicy:
    """Chemically defensible covalent-degree policy for molecular crystals.

    Hydrogen isotopes in multi-atom molecules must have covalent degree exactly
    one. Isolated diatomic pairs of terminal elements (both atoms neighbour only
    each other) are exempt from that exact-degree rule and from the bonded-pair
    overlap exception, so an isolated H2 (or F2) passes.

    Other main-group elements are flagged only when covalent degree exceeds a
    generous upper bound that still admits common protonated and hypervalent
    species: oxonium, ammonium, SF6, hexafluoride pnictogen anions, halogen
    oxoanions and fluorides (perchlorate, periodate, IF7), one bridging
    fluorine (Sb2F11-) and closo-borate boron. Bridging hydrogen, as in
    diborane, is still reported. Under-coordination is
    not flagged here: it is often an incomplete model or a deliberate fragment
    and is left to other checks or human review.

    Metals are skipped. The ranges do not claim completeness for exotic
    oxidation states; callers that need those cases should pass an explicit
    override policy later.
    """

    exact_degree: dict[str, int]
    max_degree: dict[str, int]
    terminal_elements: frozenset[str]


# Exact degree for hydrogen isotopes (bridging / multiply bonded H is diagnostic).
# Upper bounds elsewhere are deliberately generous; see CovalentDegreePolicy.
DEFAULT_COVALENT_DEGREE_POLICY = CovalentDegreePolicy(
    exact_degree={"H": 1, "D": 1, "T": 1},
    max_degree={
        "F": 2,
        "Cl": 5,
        "Br": 6,
        "I": 7,
        "O": 4,
        "S": 6,
        "Se": 6,
        "Te": 6,
        "N": 4,
        "P": 6,
        "As": 6,
        "Sb": 6,
        "C": 4,
        "Si": 6,
        "B": 6,
    },
    terminal_elements=frozenset({"H", "D", "T", "F"}),
)


def expected_covalent_degree_bounds(
    symbol: str,
    *,
    policy: CovalentDegreePolicy | None = None,
) -> tuple[str, int | None, int | None]:
    """Return ``(mode, minimum, maximum)`` for one element under *policy*.

    Modes
    -----
    ``exact``
        Degree must equal ``minimum`` (``maximum`` is the same value).
    ``max``
        Degree may be any non-negative integer up to ``maximum``.
    ``skip``
        Element is not checked (metals and unlisted species).
    """
    policy = policy or DEFAULT_COVALENT_DEGREE_POLICY
    sym = str(symbol)
    if is_metal_element(sym):
        return ("skip", None, None)
    if sym in policy.exact_degree:
        value = int(policy.exact_degree[sym])
        return ("exact", value, value)
    if sym in policy.max_degree:
        return ("max", None, int(policy.max_degree[sym]))
    return ("skip", None, None)


# A contact is one bond between two atoms at a definite lattice offset:
# ``(i, j, offset)`` joins atom ``i`` to the image of atom ``j`` that lies
# ``offset`` cells from its stored position. The atom pair alone is not enough.
# Two atoms can touch through several images, and an atom can touch its own
# image.
Offset = tuple[int, int, int]
Contact = tuple[int, int, Offset]


def _negated(offset: Offset) -> Offset:
    return (-offset[0], -offset[1], -offset[2])


def _contact_key(i, j, offset) -> Contact:
    """Canonical identity of a contact, whichever end it was listed from.

    The lower atom comes first and the offset flips with the order. A contact
    from an atom to its own image is one contact; it takes the larger of
    ``offset`` and ``-offset``.
    """
    i, j = int(i), int(j)
    forward = (int(offset[0]), int(offset[1]), int(offset[2]))
    backward = _negated(forward)
    if i > j or (i == j and backward > forward):
        return (j, i, backward)
    return (i, j, forward)


def _contact_ends(key: Contact):
    """Both incidences of a contact: ``(atom, (neighbour, offset from atom))``.

    A contact between an atom and its own image touches that atom twice, once
    toward each image.
    """
    i, j, offset = key
    yield i, (j, offset)
    yield j, (i, _negated(offset))


def _recorded_contacts(crystal) -> dict[Contact, str]:
    """Contacts stored as bond records, mapped to their role.

    The offset is the one that agrees with the stored coordinates, the frame in
    which ``to_ase`` and the neighbour list work. It comes from the same
    reading of the records as the supercell, slab and symmetry-path code.
    Molecules whose records do not match their coordinates contribute none,
    and warn.
    """
    contacts: dict[Contact, str] = {}
    for rows in periodic_contacts(crystal, include_direct=True).values():
        for _, _, offset, record in rows:
            key = _contact_key(
                record.left_global_index, record.right_global_index, offset
            )
            if contacts.get(key) != BOND_ROLE_COVALENT:
                contacts[key] = record.role
    return contacts


def _covalent_neighborhood(crystal, atoms, i_idx, j_idx, distances, shifts):
    """Contacts of one crystal and the covalent incidences of each atom.

    Returns ``(contacts, neighbors)``. ``contacts`` maps every recorded contact,
    of any role, to its role; the overlap check exempts those. ``neighbors[i]``
    is the set of ``(atom, offset)`` incidences of the covalent contacts of atom
    ``i``, so ``len(neighbors[i])`` is its covalent degree. Parallel contacts to
    one atom count separately, and a contact to the atom's own image counts
    once toward each image.

    Recovers covalent contacts across periodic boundaries when the molecule
    graph was inferred from unwrapped Cartesian positions and the records do not
    hold them.
    """
    contacts = _recorded_contacts(crystal)

    symbols = atoms.get_chemical_symbols()
    molecules = atoms.arrays["molecule_index"]
    for i, j, distance, shift in zip(i_idx, j_idx, distances, shifts):
        if not np.any(shift) or molecules[i] != molecules[j]:
            continue
        key = _contact_key(i, j, shift)
        if key in contacts:
            continue
        if not crystal.molecules[molecules[i]].graph.graph.get("_molcrys_geometry_inferred"):
            continue
        si, sj = symbols[i], symbols[j]
        if si not in ATOMIC_RADII or sj not in ATOMIC_RADII:
            continue
        threshold = get_bonding_threshold(
            ATOMIC_RADII[si],
            ATOMIC_RADII[sj],
            is_metal_element(si),
            is_metal_element(sj),
        )
        if distance < threshold and classify_bond_role(si, sj, distance) == BOND_ROLE_COVALENT:
            contacts[key] = BOND_ROLE_COVALENT

    neighbors: list[set[tuple[int, Offset]]] = [set() for _ in range(len(atoms))]
    for key, role in contacts.items():
        if role != BOND_ROLE_COVALENT:
            continue
        for atom, incidence in _contact_ends(key):
            neighbors[atom].add(incidence)
    return contacts, neighbors


def _is_isolated_terminal_contact(
    left: int,
    right: int,
    offset: Offset,
    neighbors: Sequence[set],
    symbols: Sequence[str],
    terminal_elements: Collection[str],
) -> bool:
    """True when two distinct terminals are each other's only covalent neighbour.

    ``neighbors[atom]`` holds ``(neighbour, offset from atom)`` for each covalent
    contact. A contact of an atom with its own image is not this diatomic.
    The nonbonded-contact check uses the same test, with its own terminal set.
    """
    if left == right:
        return False
    if symbols[left] not in terminal_elements or symbols[right] not in terminal_elements:
        return False
    return (
        neighbors[left] == {(right, offset)}
        and neighbors[right] == {(left, _negated(offset))}
    )


def _is_isolated_diatomic_contact(
    key: Contact,
    neighbors: Sequence[set],
    symbols: Sequence[str],
    policy: CovalentDegreePolicy,
) -> bool:
    """True when the contact is a lone terminal–terminal diatomic (e.g. isolated H2)."""
    left, right, offset = key
    return _is_isolated_terminal_contact(
        left, right, offset, neighbors, symbols, policy.terminal_elements
    )


def _nonnegative_vdw_scale(value) -> float:
    """Finite overlap scale of at least zero.

    Zero is accepted and turns the floor off: no distance is strictly below
    zero. NaN, infinities, booleans, and negative scales raise ``ValueError``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError("vdw_scale must be a finite number >= 0")
    number = float(value)
    if not isfinite(number) or number < 0.0:
        raise ValueError("vdw_scale must be a finite number >= 0")
    return number


def _intramolecular_overlap_records(
    crystal,
    atoms,
    i_idx,
    j_idx,
    distances,
    shifts,
    *,
    vdw_scale: float,
    policy: CovalentDegreePolicy,
) -> list[dict]:
    """Severe intramolecular nonbonded overlaps under periodic boundaries.

    A recorded contact is exempt as one contact: another image of the same
    atom pair, or of an atom and itself, is judged on its own. A recorded
    contact between two terminal elements remains an overlap candidate when it
    is not an isolated diatomic (at least one partner has another covalent
    neighbour). That generalises the crowded H–H / shared-contact case from the
    original bond-distance side effect.

    One entry is kept per atom pair, the closest contact that is not exempt.
    """
    contacts, neighbors = _covalent_neighborhood(
        crystal, atoms, i_idx, j_idx, distances, shifts
    )
    symbols = atoms.get_chemical_symbols()
    molecules = atoms.arrays["molecule_index"]
    vdw = np.array([VDW_RADII.get(s, 0.0) for s in symbols])
    closest: dict[tuple[int, int], dict] = {}
    for i, j, distance, shift in zip(i_idx, j_idx, distances, shifts):
        if molecules[i] != molecules[j]:
            continue
        key = _contact_key(i, j, shift)
        if key != (int(i), int(j), tuple(int(v) for v in shift)):
            continue  # the neighbour list gives every contact from both ends
        if key in contacts:
            if _is_isolated_diatomic_contact(key, neighbors, symbols, policy):
                continue
            # Shared contact of terminal elements (e.g. C–H···H–O perceived as H–H).
            if (
                symbols[i] not in policy.terminal_elements
                or symbols[j] not in policy.terminal_elements
            ):
                continue
        if not vdw[i] or not vdw[j]:
            continue
        limit = float(vdw_scale * (vdw[i] + vdw[j]))
        pair = (key[0], key[1])
        if distance < limit and (pair not in closest or distance < closest[pair]["distance_A"]):
            closest[pair] = {
                "pair": pair,
                "distance_A": float(distance),
                "cutoff_A": limit,
                "symbols": (symbols[i], symbols[j]),
                "image_shift": key[2],
            }
    return list(closest.values())


def _covalent_degree_violations(
    crystal,
    atoms,
    i_idx,
    j_idx,
    distances,
    shifts,
    *,
    policy: CovalentDegreePolicy,
) -> list[dict]:
    """List atoms whose covalent degree violates *policy*."""
    _, neighbors = _covalent_neighborhood(
        crystal, atoms, i_idx, j_idx, distances, shifts
    )
    symbols = atoms.get_chemical_symbols()
    molecules = atoms.arrays["molecule_index"]
    molecule_sizes = Counter(molecules)
    violations: list[dict] = []
    for index, symbol in enumerate(symbols):
        degree = len(neighbors[index])
        # An isolated atom has no partner in the cell. The exact-degree rule
        # applies inside a multi-atom molecule, and to a one-atom repeat only
        # when a periodic image gives that atom a nonzero degree.
        if molecule_sizes[molecules[index]] <= 1 and degree == 0:
            continue
        # Isolated diatomic terminals satisfy the exact-degree spirit (degree 1).
        mode, minimum, maximum = expected_covalent_degree_bounds(symbol, policy=policy)
        if mode == "skip":
            continue
        incidences = sorted(neighbors[index])
        if mode == "exact":
            # Isolated H2 already has degree 1 and therefore satisfies exact=1.
            if degree == minimum:
                continue
            violations.append(
                {
                    "atom": index,
                    "symbol": symbol,
                    "degree": degree,
                    "expected": {"mode": "exact", "value": minimum},
                    "neighbors": [atom for atom, _ in incidences],
                    "contacts": incidences,
                }
            )
            continue
        if mode == "max" and maximum is not None and degree > maximum:
            violations.append(
                {
                    "atom": index,
                    "symbol": symbol,
                    "degree": degree,
                    "expected": {"mode": "max", "value": maximum},
                    "neighbors": [atom for atom, _ in incidences],
                    "contacts": incidences,
                }
            )
    return violations


def _neighbor_list_for_sanity(atoms, *, vdw_scale: float | None = None):
    """ASE neighbour list covering covalent and intramolecular-overlap cutoffs.

    The overlap term uses ``vdw_scale`` when the caller passed one. A scale
    above the config default has to widen this search, or pairs inside the
    requested window never reach the check.
    """
    scale = _nonnegative_vdw_scale(
        _get_config("intramolecular_nonbonded_vdw_scale", vdw_scale)
    )
    symbols = atoms.get_chemical_symbols()
    radii = np.array([ATOMIC_RADII.get(sym, 0.7) for sym in symbols], dtype=float)
    bond_scale = BONDING_CONFIG["NON_METAL_THRESHOLD_FACTOR"]
    vdw_max = max((VDW_RADII.get(s, 0.0) for s in symbols), default=0.0)
    bond_cutoff = 2 * float(radii.max()) * bond_scale + 0.1 if radii.size else 0.0
    max_cutoff = max(bond_cutoff, 2 * vdw_max * scale)
    return neighbor_list("ijdS", atoms, cutoff=max_cutoff)


def check_intramolecular_overlap(
    crystal,
    *,
    vdw_scale: float | None = None,
    policy: CovalentDegreePolicy | None = None,
) -> CheckResult:
    """Flag severe intramolecular nonbonded overlaps (element-general).

    A pair in the same molecule fails when the closest periodic image is closer
    than ``vdw_scale`` times the sum of van der Waals radii. The neighbour
    search uses that same scale. Ordinary covalent bonds are exempt. A
    perceived bond between two terminal elements remains an overlap when it is
    not an isolated diatomic (shared-contact exception). A one-atom repeat is
    checked against its own periodic image. A scale of zero turns the floor
    off. A scale that is not a finite number of at least zero raises
    ``ValueError``.

    Parameters
    ----------
    crystal : MolecularCrystal or ASE Atoms
        Structure to validate.
    vdw_scale : float, optional
        Scale applied to the sum of van der Waals radii. Default from config
        (0.5). Must be finite and at least zero. Zero disables the floor.
    policy : CovalentDegreePolicy, optional
        Supplies the terminal-element set used for the shared-contact exception.

    Returns
    -------
    CheckResult
        ``details`` contains ``contacts``, ``vdw_scale_used``.
    """
    policy = policy or DEFAULT_COVALENT_DEGREE_POLICY
    vdw_scale = _nonnegative_vdw_scale(
        _get_config("intramolecular_nonbonded_vdw_scale", vdw_scale)
    )
    mc = _ensure_molecular_crystal(crystal)
    atoms = mc.to_ase()
    if "molecule_index" not in atoms.arrays or len(atoms) == 0:
        return CheckResult(
            name="intramolecular_overlap",
            passed=True,
            message="No atoms or no molecule index; nothing to check.",
            details={"contacts": [], "vdw_scale_used": vdw_scale},
        )
    i_idx, j_idx, dists, shifts = _neighbor_list_for_sanity(
        atoms, vdw_scale=float(vdw_scale)
    )
    contacts = _intramolecular_overlap_records(
        mc,
        atoms,
        i_idx,
        j_idx,
        dists,
        shifts,
        vdw_scale=float(vdw_scale),
        policy=policy,
    )
    passed = not contacts
    message = (
        "No intramolecular nonbonded overlaps."
        if passed
        else f"{len(contacts)} intramolecular nonbonded overlap(s)."
    )
    return CheckResult(
        name="intramolecular_overlap",
        passed=passed,
        message=message,
        details={"contacts": contacts, "vdw_scale_used": float(vdw_scale)},
    )


def check_covalent_degree(
    crystal,
    *,
    policy: CovalentDegreePolicy | None = None,
) -> CheckResult:
    """Flag atoms whose covalent degree violates the element policy.

    See :class:`CovalentDegreePolicy` for the chemically defensible defaults:
    hydrogen isotopes in a multi-atom molecule must have degree one (isolated
    H2 exempt); other main-group elements fail only above a generous maximum;
    metals are skipped. A one-atom periodic repeat is checked when an image of
    that atom is a covalent neighbour. An isolated atom of degree zero is not
    an exact-degree failure.

    Parameters
    ----------
    crystal : MolecularCrystal or ASE Atoms
        Structure to validate.
    policy : CovalentDegreePolicy, optional
        Override for the default expected-degree policy.

    Returns
    -------
    CheckResult
        ``details`` contains ``violations`` and a serialisable ``policy`` summary.
    """
    policy = policy or DEFAULT_COVALENT_DEGREE_POLICY
    mc = _ensure_molecular_crystal(crystal)
    atoms = mc.to_ase()
    if "molecule_index" not in atoms.arrays or len(atoms) == 0:
        return CheckResult(
            name="covalent_degree",
            passed=True,
            message="No atoms or no molecule index; nothing to check.",
            details={
                "violations": [],
                "policy": {
                    "exact_degree": dict(policy.exact_degree),
                    "max_degree": dict(policy.max_degree),
                    "terminal_elements": sorted(policy.terminal_elements),
                },
            },
        )
    i_idx, j_idx, dists, shifts = _neighbor_list_for_sanity(atoms)
    violations = _covalent_degree_violations(
        mc,
        atoms,
        i_idx,
        j_idx,
        dists,
        shifts,
        policy=policy,
    )
    passed = not violations
    message = (
        "Covalent degrees within policy."
        if passed
        else f"{len(violations)} covalent-degree violation(s)."
    )
    return CheckResult(
        name="covalent_degree",
        passed=passed,
        message=message,
        details={
            "violations": violations,
            "policy": {
                "exact_degree": dict(policy.exact_degree),
                "max_degree": dict(policy.max_degree),
                "terminal_elements": sorted(policy.terminal_elements),
            },
        },
    )


def check_bond_distances(
    crystal,
    *,
    min_factor: float | None = None,
    max_factor: float | None = None,
) -> CheckResult:
    """Check that bonded atom pairs have physically reasonable distances.

    Uses MolCrysKit-compatible covalent radii thresholds to identify bonds,
    then verifies each bond distance falls within
    ``[min_factor × expected, max_factor × expected]``.

    Intramolecular nonbonded overlaps and covalent-degree violations are
    first-class checks: :func:`check_intramolecular_overlap` and
    :func:`check_covalent_degree`. They are no longer side effects of this
    routine.

    Parameters
    ----------
    crystal : MolecularCrystal or ASE Atoms
        Structure to validate.
    min_factor : float, optional
        Lower bound factor.  Default from config (0.5).
    max_factor : float, optional
        Upper bound factor.  Default from config (1.5).

    Returns
    -------
    CheckResult
        ``details`` contains: ``n_bonds_checked``, ``out_of_range`` (list of
        dicts with ``pair``, ``distance``, ``expected``, ``factor``),
        ``min_factor_used``, ``max_factor_used``.
    """
    min_factor = _get_config("bond_distance_min_factor", min_factor)
    max_factor = _get_config("bond_distance_max_factor", max_factor)

    mc = _ensure_molecular_crystal(crystal)
    atoms = mc.to_ase()

    bond_scale = BONDING_CONFIG["NON_METAL_THRESHOLD_FACTOR"]
    min_dist = BONDING_CONFIG["MIN_COVALENT_DISTANCE"]

    symbols = atoms.get_chemical_symbols()
    n = len(atoms)
    radii = np.zeros(n)
    for i, sym in enumerate(symbols):
        radii[i] = ATOMIC_RADII.get(sym, 0.7)

    max_cutoff = 2 * radii.max() * bond_scale + 0.1
    i_idx, j_idx, dists = neighbor_list("ijd", atoms, cutoff=max_cutoff)

    out_of_range: list[dict] = []
    seen: set[tuple[int, int]] = set()
    n_bonds = 0

    for ii, jj, dd in zip(i_idx, j_idx, dists):
        pair_key = (min(int(ii), int(jj)), max(int(ii), int(jj)))
        if pair_key in seen:
            continue

        expected_max = (radii[ii] + radii[jj]) * bond_scale
        if dd > expected_max:
            continue
        if dd < min_dist:
            continue

        seen.add(pair_key)
        n_bonds += 1

        expected = radii[ii] + radii[jj]
        factor = float(dd) / expected if expected > 0 else float("inf")

        if factor < min_factor or factor > max_factor:
            out_of_range.append({
                "pair": pair_key,
                "distance": float(dd),
                "expected": float(expected),
                "factor": round(factor, 4),
            })

    n_bad = len(out_of_range)
    passed = n_bad == 0
    message = (
        f"All {n_bonds} bonds within range."
        if passed
        else f"{n_bad}/{n_bonds} bond(s) outside [{min_factor:.2f}, {max_factor:.2f}] × expected."
    )

    return CheckResult(
        name="bond_distances",
        passed=passed,
        message=message,
        details={
            "n_bonds_checked": n_bonds,
            "out_of_range": out_of_range,
            "min_factor_used": min_factor,
            "max_factor_used": max_factor,
        },
    )


# ─── Helpers (formula parsing) ────────────────────────────────────────────────


def _empirical_formula(counts: dict[str, int] | Counter) -> str:
    """Reduce element counts to empirical (simplest ratio) formula string."""
    if not counts:
        return ""
    int_counts = {el: int(round(v)) for el, v in counts.items() if int(round(v)) > 0}
    if not int_counts:
        return ""
    g = reduce(gcd, int_counts.values())
    reduced = {el: c // g for el, c in int_counts.items()}
    elems = sorted(reduced.keys(), key=lambda e: (e != "C", e != "H", e))
    return "".join(f"{el}{reduced[el]}" if reduced[el] > 1 else el for el in elems)


def _parse_formula(formula: str) -> dict[str, int]:
    """Parse a chemical formula string into element counts."""
    import re

    counts: dict[str, int] = {}
    for match in re.finditer(r"([A-Z][a-z]?)(\d*)", formula):
        el, n = match.group(1), match.group(2)
        if el:
            counts[el] = counts.get(el, 0) + (int(n) if n else 1)
    return counts


def _structure_scope(crystal) -> str | None:
    """Read an optional ``structure_scope`` declaration from a crystal."""
    metadata = getattr(crystal, "metadata", None)
    if isinstance(metadata, dict):
        value = metadata.get("structure_scope")
        if value is not None:
            return str(value).strip().lower()
    info = getattr(crystal, "info", None)
    if isinstance(info, dict):
        value = info.get("structure_scope")
        if value is not None:
            return str(value).strip().lower()
    try:
        atoms = crystal.to_ase()
        value = atoms.info.get("structure_scope")
    except Exception:
        value = None
    return str(value).strip().lower() if value is not None else None


def _skipped_result(name: str, reason: str) -> CheckResult:
    """Build a machine-readable result for a check outside the profile."""
    return CheckResult(
        name=name,
        passed=True,
        status="skipped",
        message=f"Skipped: {reason}.",
        details={"reason": reason},
    )


# ─── Aggregated Entry Point ───────────────────────────────────────────────────


def sanity_check(
    crystal,
    *,
    checks: Sequence[str] | None = None,
    hard_clash_scale: float | None = None,
    hard_clash_tolerance: float | None = None,
    intermolecular_clash_scale: float | None = None,
    intermolecular_clash_tolerance: float | None = None,
    ignore_hh: bool | None = None,
    max_clashes: int | None = None,
    bond_distance_min_factor: float | None = None,
    bond_distance_max_factor: float | None = None,
    nonbonded_heavy_vdw_scale: float | None = None,
    nonbonded_light_vdw_scale: float | None = None,
    nonbonded_trusted_bond_factor: float | None = None,
    isolated_elements: set[str] | None = None,
    reference_formula: str | None = None,
    profile: str | None = None,
    skip_checks: Sequence[str] | None = None,
) -> SanityReport:
    """Run multiple sanity checks on a crystal structure.

    Parameters
    ----------
    crystal : MolecularCrystal or ASE Atoms
        Structure to validate.
    checks : sequence of str, optional
        Which checks to run. Default: all checks in the selected profile;
        profile-excluded checks are returned as skipped.
        Valid names: ``"hard_clash"``, ``"intermolecular_clash"``,
        ``"nonbonded_contacts"``, ``"isolated_atoms"``,
        ``"hydrogen_presence"``, ``"formula_consistency"``,
        ``"bond_distances"``, ``"intramolecular_overlap"``,
        ``"covalent_degree"``.
    hard_clash_scale : float, optional
        Override for hard clash scale factor.
    hard_clash_tolerance : float, optional
        Override for hard clash tolerance.
    intermolecular_clash_scale : float, optional
        Override for intermolecular clash scale factor.
    intermolecular_clash_tolerance : float, optional
        Override for intermolecular clash tolerance.
    ignore_hh : bool, optional
        Override for ignoring H-H intermolecular clashes.
    max_clashes : int, optional
        Override for maximum allowed intermolecular clashes.
    bond_distance_min_factor : float, optional
        Override for bond distance lower bound factor.
    bond_distance_max_factor : float, optional
        Override for bond distance upper bound factor.
    nonbonded_heavy_vdw_scale, nonbonded_light_vdw_scale : float, optional
        Overrides for the nonbonded-contact floors. The defaults are a
        heuristic, not a universal chemical limit. ``skip_checks`` can omit
        the check.
    nonbonded_trusted_bond_factor : float, optional
        Longest geometry-inferred covalent edge, in covalent-radius sums,
        that still counts as a path.
    isolated_elements : set[str], optional
        Override for suspect isolated-atom element set.
    reference_formula : str, optional
        Override for formula consistency reference.
    profile : {``"complete-crystal"``, ``"fragment"``}, optional
        Check profile.  When omitted, ``structure_scope=fragment`` metadata
        selects the fragment profile; otherwise the complete-crystal profile
        is used.
    skip_checks : sequence of str, optional
        Checks to omit from the selected profile.  Omitted checks are returned
        as ``status="skipped"`` results so JSON consumers can distinguish them
        from checks that were not requested.

    Returns
    -------
    SanityReport
        Aggregated report with all check results.
    """
    if profile is None:
        profile = "fragment" if _structure_scope(crystal) in _FRAGMENT_SCOPES else "complete-crystal"
    if profile not in _PROFILE_CHECKS:
        raise ValueError(
            f"Unknown sanity-check profile {profile!r}; "
            f"choose from {', '.join(_PROFILE_CHECKS)}"
        )

    if checks is None:
        check_list = list(_PROFILE_CHECKS[profile])
        # Keep omitted default checks visible in the report.  This makes a
        # profile decision auditable instead of making the checks disappear.
        skipped_names = [name for name in _SINGLE_CRYSTAL_CHECKS if name not in check_list]
    else:
        check_list = list(checks)
        skipped_names = []
    skip_set = set(skip_checks or ())
    unknown = skip_set - set(_SINGLE_CRYSTAL_CHECKS)
    if unknown:
        raise ValueError(f"Unknown skip_checks: {sorted(unknown)}")
    skipped_names = [(name, "excluded by profile options") for name in skipped_names]
    skipped_names.extend((name, "explicitly skipped") for name in check_list if name in skip_set)
    check_list = [name for name in check_list if name not in skip_set]

    report = SanityReport()

    for check_name, reason in skipped_names:
        report.results.append(_skipped_result(check_name, reason))

    for check_name in check_list:
        if check_name == "hard_clash":
            result = check_hard_clash(
                crystal, scale=hard_clash_scale, tolerance=hard_clash_tolerance
            )
        elif check_name == "intermolecular_clash":
            result = check_intermolecular_clash(
                crystal,
                scale=intermolecular_clash_scale,
                tolerance=intermolecular_clash_tolerance,
                ignore_hh=ignore_hh,
                max_clashes=max_clashes,
            )
        elif check_name == "nonbonded_contacts":
            result = check_nonbonded_contacts(
                crystal,
                heavy_vdw_scale=nonbonded_heavy_vdw_scale,
                light_vdw_scale=nonbonded_light_vdw_scale,
                trusted_bond_factor=nonbonded_trusted_bond_factor,
            )
        elif check_name == "isolated_atoms":
            result = check_isolated_atoms(crystal, elements=isolated_elements)
        elif check_name == "hydrogen_presence":
            result = check_hydrogen_presence(crystal)
        elif check_name == "formula_consistency":
            result = check_formula_consistency(crystal, reference_formula=reference_formula)
        elif check_name == "bond_distances":
            result = check_bond_distances(
                crystal,
                min_factor=bond_distance_min_factor,
                max_factor=bond_distance_max_factor,
            )
        elif check_name == "intramolecular_overlap":
            result = check_intramolecular_overlap(crystal)
        elif check_name == "covalent_degree":
            result = check_covalent_degree(crystal)
        else:
            result = CheckResult(
                name=check_name,
                passed=False,
                message=f"Unknown check: {check_name!r}.",
                details={"error": "unknown_check"},
            )
        report.results.append(result)

    return report
