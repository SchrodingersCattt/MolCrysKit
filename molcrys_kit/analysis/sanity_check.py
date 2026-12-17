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
from typing import Any, Sequence

import numpy as np
from ase.neighborlist import neighbor_list

from ..constants import ATOMIC_RADII, VDW_RADII, is_metal_element
from ..constants.config import BONDING_CONFIG, ELECTRONEGATIVE_ELEMENTS, SANITY_CHECK_CONFIG
from ..geometry.neighbors import iter_neighbor_images
from ..structures.connectivity import classify_bond_role
from .interactions.bonding import get_bonding_threshold


__all__ = [
    "CheckResult",
    "SanityReport",
    "check_hard_clash",
    "check_intermolecular_clash",
    "check_nonbonded_contacts",
    "check_isolated_atoms",
    "check_hydrogen_presence",
    "check_topology_preservation",
    "check_formula_consistency",
    "check_bond_distances",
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


def _negated_shift(shift: tuple[int, int, int]) -> tuple[int, int, int]:
    return (-shift[0], -shift[1], -shift[2])


def _within_trusted_bond(record, symbols, trusted_factor: float) -> bool:
    left = symbols[int(record.left_global_index)]
    right = symbols[int(record.right_global_index)]
    if left not in ATOMIC_RADII or right not in ATOMIC_RADII:
        return True
    limit = trusted_factor * (ATOMIC_RADII[left] + ATOMIC_RADII[right])
    return float(record.distance_A) <= limit


def _is_isolated_terminal_contact(
    left: int,
    right: int,
    shift: tuple[int, int, int],
    neighbors: list[set],
    symbols: list[str],
    terminal: frozenset[str],
) -> bool:
    """True when this image is the only covalent contact of two distinct terminals.

    This is the finite isolated-diatomic rule from #289: each atom's only
    covalent neighbour is the other end of this one contact. A bond from an
    atom to its own image is two periodic neighbours, not that diatomic, so
    a one-site hydrogen repeat is not exempt. An extra neighbour, such as
    the oxygen of a water molecule, also leaves the edge off the path.
    """
    if left == right:
        return False
    if symbols[left] not in terminal or symbols[right] not in terminal:
        return False
    backward = _negated_shift(shift)
    return neighbors[left] == {(right, shift)} and neighbors[right] == {(left, backward)}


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


def _path_edges(
    crystal,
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
    rows, unresolved = _recovered_bond_contacts(crystal)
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
        neighbors[right].add((left, _negated_shift(shift)))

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
        edges[right].append((left, _negated_shift(shift)))
    return edges, unresolved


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
        that set the floor.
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

    edges, unresolved = _path_edges(
        mc,
        symbols,
        trusted_bond_factor,
        terminal,
        min_angle,
        hbond_min_donor_acceptor_A,
    )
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
    reachable = [_reachable_within(edges, index) for index in range(n)]
    labels = [f"{symbol}{index}" for index, symbol in enumerate(symbols)]
    components = [0] * n
    for site in mc.get_site_records():
        if 0 <= site.global_index < n:
            labels[site.global_index] = site.label or labels[site.global_index]
            components[site.global_index] = int(site.molecule_index)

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


def _intramolecular_contacts(crystal, atoms, i_idx, j_idx, distances, shifts):
    """Screen the closest periodic image, retaining suspect H-H graph edges."""
    bonded = set()
    neighbors = [set() for _ in atoms]
    for edge in crystal.get_bond_records():
        i, j = edge.left_global_index, edge.right_global_index
        bonded.add((min(i, j), max(i, j)))
        if edge.role == "covalent":
            neighbors[i].add(j)
            neighbors[j].add(i)
    numbers = atoms.numbers
    symbols = atoms.get_chemical_symbols()
    molecules = atoms.arrays["molecule_index"]
    # An inferred CrystalMolecule graph uses unwrapped Cartesian positions.
    # Recover covalent H neighbors across a boundary in atom-wrapped inputs.
    for i, j, distance, shift in zip(i_idx, j_idx, distances, shifts):
        if i >= j or molecules[i] != molecules[j] or not np.any(shift):
            continue
        if (i, j) in bonded or (numbers[i] != 1 and numbers[j] != 1):
            continue
        if not crystal.molecules[molecules[i]].graph.graph.get("_molcrys_geometry_inferred"):
            continue
        si, sj = symbols[i], symbols[j]
        if si not in ATOMIC_RADII or sj not in ATOMIC_RADII:
            continue
        threshold = get_bonding_threshold(ATOMIC_RADII[si], ATOMIC_RADII[sj],
                                          is_metal_element(si), is_metal_element(sj))
        if distance < threshold and classify_bond_role(si, sj, distance) == "covalent":
            bonded.add((i, j))
            neighbors[i].add(j)
            neighbors[j].add(i)
    molecule_sizes = Counter(molecules)
    bad_h = [
        {"atom": i, "degree": len(neighbors[i]), "neighbors": sorted(neighbors[i])}
        for i in range(len(atoms)) if numbers[i] == 1 and molecule_sizes[molecules[i]] > 1
        and len(neighbors[i]) != 1
    ]
    vdw = np.array([VDW_RADII.get(s, 0.0) for s in symbols])
    scale = SANITY_CHECK_CONFIG["intramolecular_nonbonded_vdw_scale"]
    closest = {}
    for i, j, distance in zip(i_idx, j_idx, distances):
        if i >= j or molecules[i] != molecules[j]:
            continue
        pair = int(i), int(j)
        if pair in bonded:
            # A C-H...H-O overlap can itself create a geometric H-H edge.
            # Only two singly bonded hydrogens can form an isolated H2 bond.
            if numbers[i] != 1 or numbers[j] != 1 or (neighbors[i] == {j} and neighbors[j] == {i}):
                continue
        if not vdw[i] or not vdw[j]:
            continue
        limit = float(scale * (vdw[i] + vdw[j]))
        if distance < limit and (pair not in closest or distance < closest[pair]["distance_A"]):
            closest[pair] = {"pair": pair, "distance_A": float(distance), "cutoff_A": limit}
    return list(closest.values()), bad_h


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
    Also checks intramolecular nonbonded distances under periodic boundaries
    and the covalent degree of hydrogen in multiatom molecules.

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

    # Build bond pairs using MCK-compatible thresholds
    bond_scale = BONDING_CONFIG["NON_METAL_THRESHOLD_FACTOR"]
    min_dist = BONDING_CONFIG["MIN_COVALENT_DISTANCE"]

    symbols = atoms.get_chemical_symbols()
    n = len(atoms)
    radii = np.zeros(n)
    for i, sym in enumerate(symbols):
        radii[i] = ATOMIC_RADII.get(sym, 0.7)

    max_cutoff = max(
        2 * radii.max() * bond_scale + 0.1,
        2 * max(VDW_RADII.get(s, 0.0) for s in symbols)
        * SANITY_CHECK_CONFIG["intramolecular_nonbonded_vdw_scale"],
    )
    i_idx, j_idx, dists, shifts = neighbor_list("ijdS", atoms, cutoff=max_cutoff)

    # Identify bonds and check their distances
    out_of_range: list[dict] = []
    seen: set[tuple[int, int]] = set()
    n_bonds = 0

    for ii, jj, dd in zip(i_idx, j_idx, dists):
        pair_key = (min(int(ii), int(jj)), max(int(ii), int(jj)))
        if pair_key in seen:
            continue

        expected_max = (radii[ii] + radii[jj]) * bond_scale
        if dd > expected_max:
            continue  # Not a bond
        if dd < min_dist:
            continue  # Below minimum covalent distance (handled by hard_clash)

        seen.add(pair_key)
        n_bonds += 1

        # Expected bond length is approximately (r_i + r_j)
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
    overlaps, bad_h = _intramolecular_contacts(mc, atoms, i_idx, j_idx, dists, shifts)
    passed = n_bad == 0 and not overlaps and not bad_h
    findings = []
    if n_bad:
        findings.append(f"{n_bad}/{n_bonds} bond(s) outside [{min_factor:.2f}, {max_factor:.2f}] × expected.")
    if overlaps:
        findings.append(f"{len(overlaps)} intramolecular nonbonded overlap(s).")
    if bad_h:
        findings.append(f"{len(bad_h)} hydrogen(s) with covalent degree other than one.")
    message = " ".join(findings) or f"All {n_bonds} bonds within range."

    return CheckResult(
        name="bond_distances",
        passed=passed,
        message=message,
        details={
            "n_bonds_checked": n_bonds,
            "out_of_range": out_of_range,
            "intramolecular_nonbonded_contacts": overlaps,
            "intramolecular_nonbonded_vdw_scale": SANITY_CHECK_CONFIG["intramolecular_nonbonded_vdw_scale"],
            "hydrogen_degree_violations": bad_h,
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
        ``"bond_distances"``.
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
        else:
            result = CheckResult(
                name=check_name,
                passed=False,
                message=f"Unknown check: {check_name!r}.",
                details={"error": "unknown_check"},
            )
        report.results.append(result)

    return report
