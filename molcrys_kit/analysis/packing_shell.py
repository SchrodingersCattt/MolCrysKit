"""
Packing-shell geometry analysis.

The routines here infer and score local shells from distance-ranked points and
convex-hull geometry. This is distinct from bond-graph chemical environment
analysis, which lives in :mod:`molcrys_kit.analysis.chemical_env`.

Molecule-level shells default to the ``major`` disorder policy: alternative
orientations of one site are mutually exclusive, and the highest-occupancy
component is the centre that is matched and drawn. See
:mod:`molcrys_kit.analysis.disorder.policy`.

A molecule-level centre is the centroid, centre of mass, or heavy-atom
centroid of one unwrapped image. Atoms stored on opposite sides of a cell
face are joined along bonds before that average. An already contiguous
image is left as stored.
"""

from __future__ import annotations

import itertools
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..structures.polyhedra import list_polyhedra
from .disorder.policy import DEFAULT_DISORDER_POLICY, collapse_disorder_warnings
from .formula_moiety import (
    Fragment,
    heavy_signature,
    parse_moiety_string,
)

try:
    from scipy.spatial import ConvexHull
except Exception:  # pragma: no cover - optional dependency
    ConvexHull = None


DEFAULT_CENTROID_OFFSET_FRAC = 0.15


def _array(points: Iterable[Iterable[float]]) -> np.ndarray:
    arr = np.array(list(points), dtype=float)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr


def hull_encloses_center(
    coords: np.ndarray,
    center: np.ndarray,
    *,
    centroid_offset_frac: float = DEFAULT_CENTROID_OFFSET_FRAC,
    face_tol: float = 1e-3,
) -> bool:
    """Return true when ``center`` is centred inside the hull of ``coords``.

    A packing-shell polyhedron is meaningful only when the central point sits
    roughly at the middle of the neighbour cage. The convex hull checks
    topological enclosure; the centroid-offset check rejects partial shells
    where the center is pressed against one side of the cage.
    """
    coords = np.asarray(coords, dtype=float)
    center = np.asarray(center, dtype=float)
    if len(coords) < 4 or ConvexHull is None:
        return False
    try:
        hull = ConvexHull(coords)
    except Exception:
        return False
    plane_vals = hull.equations[:, :3] @ center + hull.equations[:, 3]
    if np.any(plane_vals > face_tol):
        return False
    centroid = coords.mean(axis=0)
    radii = np.linalg.norm(coords - centroid, axis=1)
    mean_radius = float(np.mean(radii)) if len(radii) else 0.0
    if mean_radius < 1e-6:
        return True
    offset = float(np.linalg.norm(center - centroid))
    return offset <= centroid_offset_frac * mean_radius


def detect_coordination_number(
    distances: Sequence[float],
    fallback_max: int = None,
    *,
    coords: Sequence[Sequence[float]] = None,
    center: Sequence[float] = None,
    enforce_enclosure: bool = True,
    centroid_offset_frac: float = DEFAULT_CENTROID_OFFSET_FRAC,
    cutoff: Optional[float] = None,
) -> Dict[str, Any]:
    """Choose a shell coordination number from ordered neighbour distances.

    Three modes are supported and selected by the parameters:

    * ``mode="cutoff"`` — when ``cutoff`` is given, the shell is exactly the
      neighbours whose distance is ``<= cutoff``. The largest-gap heuristic is
      bypassed entirely. ``enforce_enclosure`` is treated as a *diagnostic*
      only here (the returned ``enclosed`` flag still reports whether the
      cutoff shell wraps the center), because the user-supplied ``cutoff``
      acts as a hard upper bound on CN. ``cutoff`` therefore overrides any
      gap-based selection — useful when you want a clean A--B coordination
      count and do not want the algorithm to silently expand the shell.

    * ``mode="gap+enclosure"`` (default when ``cutoff`` is None) — pick the
      largest gap in the sorted distances as the primary CN; if ``coords``
      and ``center`` are provided and ``enforce_enclosure`` is true, expand
      the shell monotonically until its convex hull wraps the center. This
      is the historical behaviour and is preserved for backward
      compatibility.

    * ``mode="gap"`` — pick the largest gap and stop. Use this by passing
      ``enforce_enclosure=False``: the returned CN reflects only the
      A--B distance distribution and is **not** padded out to make the hull
      enclose the central atom. Set this when you want to study an honest
      A--B shell without the hull post-correction (e.g. square-planar or
      open one-sided coordination cages).

    Parameters
    ----------
    distances
        Distances from the central atom to candidate neighbours. Will be
        sorted internally; ``coords`` (if supplied) must already be in the
        same ascending-distance order.
    fallback_max
        Optional upper bound applied to the final CN.
    coords, center
        Cartesian coordinates of the candidate neighbours and the center,
        used for hull-based diagnostics.
    enforce_enclosure
        When ``cutoff`` is None: expand the gap shell until the hull wraps
        the center. When ``cutoff`` is given: only used as a diagnostic flag
        (no expansion past the cutoff).
    centroid_offset_frac
        Allowed centroid-to-center offset for :func:`hull_encloses_center`.
    cutoff
        Hard radial cutoff in the same units as ``distances``. When set,
        forces ``mode="cutoff"`` and overrides the gap heuristic.

    Returns
    -------
    dict
        Always contains ``coordination_number``, ``mode``, ``primary_gap_cn``,
        ``sorted_distances``, ``gaps``, ``enclosed``, ``enclosure_expanded``,
        ``cutoff``, ``gap_index`` and ``gap_value``. Only ``coordination_number``
        and ``mode`` are guaranteed-meaningful in cutoff mode; the gap-related
        fields remain populated for diagnostics so callers can compare the
        chosen cutoff CN against the gap-derived one.
    """
    sorted_distances = np.sort(np.array(distances, dtype=float))
    n = len(sorted_distances)
    coords_arr = np.asarray(coords, dtype=float) if coords is not None else None
    center_arr = np.asarray(center, dtype=float) if center is not None else None

    def _empty_gap_payload() -> Dict[str, Any]:
        return {"primary_gap_cn": 0, "gap_index": None, "gap_value": None, "gaps": []}

    if n == 0:
        payload = {
            "coordination_number": 0,
            "mode": "cutoff" if cutoff is not None else "gap+enclosure",
            "enclosed": False,
            "enclosure_expanded": False,
            "sorted_distances": [],
            "cutoff": float(cutoff) if cutoff is not None else None,
            "rejection_reason": "no_neighbours_within_cutoff",
        }
        payload.update(_empty_gap_payload())
        return payload

    gaps = np.diff(sorted_distances) if n > 1 else np.array([], dtype=float)
    primary_cn = int(np.argmax(gaps) + 1) if gaps.size else n

    # --- Cutoff mode: hard radial cutoff overrides gap selection ---
    if cutoff is not None:
        cutoff_val = float(cutoff)
        raw_cn = int(np.sum(sorted_distances <= cutoff_val))
        cn = raw_cn
        fallback_limited = False
        if fallback_max is not None:
            capped_cn = min(cn, int(fallback_max))
            fallback_limited = capped_cn < cn
            cn = capped_cn
        cn = max(0, cn)

        enclosed = False
        if (
            cn >= 4
            and coords_arr is not None
            and center_arr is not None
            and len(coords_arr) >= cn
        ):
            enclosed = hull_encloses_center(
                coords_arr[:cn],
                center_arr,
                centroid_offset_frac=centroid_offset_frac,
            )

        gap_index = (cn - 1) if (cn >= 1 and gaps.size) else None
        if gap_index is not None:
            gap_index = min(gap_index, len(gaps) - 1)
        gap_value = float(gaps[gap_index]) if gap_index is not None else None
        rejection_reason = None
        if cn == 0:
            rejection_reason = "no_neighbours_within_cutoff"
        elif fallback_limited:
            rejection_reason = "max_cn_reached"
        elif enforce_enclosure and cn < 4:
            rejection_reason = "insufficient_for_hull"
        elif enforce_enclosure and cn >= 4 and not enclosed:
            rejection_reason = "centre_not_enclosed"
        return {
            "coordination_number": cn,
            "mode": "cutoff",
            "primary_gap_cn": primary_cn,
            "gap_index": gap_index,
            "gap_value": gap_value,
            "sorted_distances": sorted_distances.tolist(),
            "gaps": gaps.tolist(),
            "enclosed": enclosed,
            "enclosure_expanded": False,
            "cutoff": cutoff_val,
            "rejection_reason": rejection_reason,
        }

    # --- Gap (+ optional enclosure expansion) mode ---
    if n == 1:
        return {
            "coordination_number": 1,
            "mode": "gap",
            "gap_index": 0,
            "gap_value": 0.0,
            "enclosed": False,
            "enclosure_expanded": False,
            "primary_gap_cn": 1,
            "sorted_distances": sorted_distances.tolist(),
            "gaps": [],
            "cutoff": None,
            "rejection_reason": "insufficient_for_hull" if enforce_enclosure else None,
        }

    cn = primary_cn
    enclosed = False
    expanded = False

    if (
        enforce_enclosure
        and coords_arr is not None
        and center_arr is not None
        and len(coords_arr) >= 4
    ):
        if hull_encloses_center(
            coords_arr[:primary_cn],
            center_arr,
            centroid_offset_frac=centroid_offset_frac,
        ):
            enclosed = True
        else:
            for candidate_cn in range(primary_cn + 1, len(coords_arr) + 1):
                if candidate_cn < 4:
                    continue
                if hull_encloses_center(
                    coords_arr[:candidate_cn],
                    center_arr,
                    centroid_offset_frac=centroid_offset_frac,
                ):
                    cn = candidate_cn
                    enclosed = True
                    expanded = True
                    break

    fallback_limited = False
    if fallback_max is not None:
        capped_cn = min(cn, int(fallback_max))
        fallback_limited = capped_cn < cn
        cn = capped_cn
    cn = max(1, cn)
    gap_index = min(cn - 1, len(gaps) - 1) if len(gaps) > 0 else None
    gap_value = float(gaps[gap_index]) if gap_index is not None else None
    rejection_reason = None
    if fallback_limited:
        rejection_reason = "max_cn_reached"
    elif enforce_enclosure and (
        coords_arr is None or center_arr is None or len(coords_arr) < 4
    ):
        rejection_reason = "insufficient_for_hull"
    elif enforce_enclosure and not enclosed:
        rejection_reason = "centre_not_enclosed"
    return {
        "coordination_number": cn,
        "mode": "gap+enclosure" if enforce_enclosure else "gap",
        "gap_index": gap_index,
        "gap_value": gap_value,
        "sorted_distances": sorted_distances.tolist(),
        "gaps": gaps.tolist(),
        "primary_gap_cn": primary_cn,
        "enclosed": enclosed,
        "enclosure_expanded": expanded,
        "cutoff": None,
        "rejection_reason": rejection_reason,
    }


def compute_angular_signature(
    shell_coords: Iterable[Iterable[float]],
    center: Iterable[float] = None,
) -> Dict[str, Any]:
    coords = _array(shell_coords)
    if len(coords) == 0:
        return {"angles": [], "sorted_angles": [], "count": 0}
    center_vec = (
        np.zeros(3, dtype=float) if center is None else np.array(center, dtype=float)
    )
    vectors = coords - center_vec
    norms = np.linalg.norm(vectors, axis=1)
    angles = []
    for i, j in itertools.combinations(range(len(vectors)), 2):
        if norms[i] < 1e-8 or norms[j] < 1e-8:
            continue
        cosang = np.clip(
            np.dot(vectors[i], vectors[j]) / (norms[i] * norms[j]), -1.0, 1.0
        )
        angles.append(float(np.degrees(np.arccos(cosang))))
    angles.sort()
    return {"angles": angles, "sorted_angles": angles, "count": len(angles)}


def angular_rmsd_vs_ideals(
    shell_coords: Iterable[Iterable[float]],
    center: Iterable[float] = None,
) -> Dict[str, Any]:
    """Score a shell by legacy sorted-angle RMSD.

    Deprecated for naming; use :func:`molcrys_kit.analysis.shape.classify_shell`
    instead. This function is retained as a low-level diagnostic.
    """
    coords = _array(shell_coords)
    cn = int(len(coords))
    signature = compute_angular_signature(coords, center=center)
    actual = np.array(signature["sorted_angles"], dtype=float)
    results = []
    for poly in list_polyhedra():
        if poly.cn != cn or not poly.applies_to(coords):
            continue
        ideal_signature = np.array(
            compute_angular_signature(poly.vertices)["sorted_angles"], dtype=float
        )
        size = min(len(actual), len(ideal_signature))
        if size == 0:
            rmsd = float("inf")
        else:
            diff = actual[:size] - ideal_signature[:size]
            rmsd = float(np.sqrt(np.mean(diff * diff)))
        results.append({"name": poly.name, "angular_rmsd": rmsd})
    results.sort(key=lambda item: item["angular_rmsd"])
    return {
        "coordination_number": cn,
        "results": results,
        "best_match": results[0] if results else None,
    }


def planarity_analysis(
    shell_coords: Iterable[Iterable[float]],
    group_size: int = 5,
) -> Dict[str, Any]:
    coords = _array(shell_coords)
    if len(coords) < group_size:
        return {"best_rms": None, "best_indices": [], "group_size": group_size}
    best_rms = float("inf")
    best_indices = None
    combo_iter = itertools.combinations(range(len(coords)), group_size)
    batch_size = 4096
    while True:
        batch = list(itertools.islice(combo_iter, batch_size))
        if not batch:
            break
        idx = np.array(batch, dtype=int)
        subsets = coords[idx]
        centered = subsets - subsets.mean(axis=1, keepdims=True)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        normals = vh[:, -1, :]
        distances = np.einsum("bgi,bi->bg", centered, normals)
        rms_values = np.sqrt(np.mean(distances * distances, axis=1))
        batch_pos = int(np.argmin(rms_values))
        rms = float(rms_values[batch_pos])
        if rms < best_rms:
            best_rms = rms
            best_indices = tuple(int(x) for x in idx[batch_pos])
    return {
        "best_rms": best_rms if best_indices is not None else None,
        "best_indices": list(best_indices or []),
        "group_size": group_size,
    }


def detect_prism_vs_antiprism(
    shell_coords: Iterable[Iterable[float]],
) -> Dict[str, Any]:
    coords = _array(shell_coords)
    if len(coords) < 10:
        return {"classification": None, "twist_deg": None}
    z_sorted = np.argsort(coords[:, 2])
    bottom = coords[z_sorted[:5]]
    top = coords[z_sorted[-5:]]
    top_angles = np.sort(np.degrees(np.arctan2(top[:, 1], top[:, 0])) % 360.0)
    bottom_angles = np.sort(np.degrees(np.arctan2(bottom[:, 1], bottom[:, 0])) % 360.0)
    shifts = []
    for angle_top, angle_bottom in zip(top_angles, bottom_angles):
        delta = (angle_top - angle_bottom + 180.0) % 360.0 - 180.0
        shifts.append(abs(delta))
    twist = float(np.mean(shifts))
    classification = "antiprism" if twist > 18.0 else "prism"
    return {"classification": classification, "twist_deg": twist}


# Default neighbour search radius for find_polyhedra(level="atom") when neither
# ``cutoff`` nor ``search_cutoff`` is supplied.  6.0 Å covers typical CN<=12
# metal-ligand shells (M-X up to ~3.2 Å plus a margin) without explosive
# neighbour pair counts.  Override via the ``search_cutoff`` argument when
# needed.
DEFAULT_POLYHEDRON_SEARCH_CUTOFF = 6.0

# Default neighbour search radius for find_polyhedra(level="molecule").  At the
# centroid--centroid scale, A and B molecules typically sit 6--10 Å apart in
# ABX3 / ABX4 / A2BX5 hybrid perovskites, so 12 Å comfortably captures CN<=12
# first shells without inflating the candidate count by replicating distant
# cells unnecessarily.  Override via the ``search_cutoff`` argument when
# needed.
DEFAULT_MOLECULAR_SEARCH_CUTOFF = 12.0

# Centre choice for level="molecule".  ``centroid`` is the unweighted mean of
# all atom positions (matches MolCrysKit's ``CrystalMolecule.get_centroid``),
# ``com`` is the mass-weighted centre of mass, and ``heavy_centroid`` is the
# unweighted mean over non-hydrogen atoms (matches publications that draw
# packing shells from heavy-atom skeletons of organic cations).
_MOLECULE_CENTRE_KINDS = ("centroid", "com", "heavy_centroid")


def _structure_to_atoms(structure):
    """Coerce ``MolecularCrystal``-like inputs to an ASE ``Atoms`` object."""
    if hasattr(structure, "to_ase") and callable(structure.to_ase):
        return structure.to_ase()
    return structure


def _parse_moiety_signature(text: str) -> Tuple[Tuple[str, int], ...]:
    """Parse a single moiety string (e.g. ``"N H4"``, ``"Cl O4"``, ``"I"``).

    The returned heavy-atom signature is what
    :func:`molcrys_kit.analysis.formula_moiety.heavy_signature` returns for
    the parsed composition, so a molecule and a moiety string match iff the
    molecule's non-H elements are the same multiset.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError(
            f"level='molecule' requires a non-empty moiety string, got {text!r}."
        )
    fragments = parse_moiety_string(text)
    if not fragments:
        raise ValueError(
            f"Could not parse moiety string {text!r}. Expected e.g. "
            "'N H4', 'Cl O4', 'C2 H10 N2 2+', or a single element symbol."
        )
    if len(fragments) > 1:
        raise ValueError(
            f"Moiety string {text!r} contains {len(fragments)} fragments; "
            "find_polyhedra(level='molecule') takes exactly one fragment per "
            "central/ligand argument."
        )
    return heavy_signature(fragments[0].composition)


def _format_molecule_formula(symbols: Sequence[str]) -> str:
    """Render a Hill-ish (C, H, then alphabetical) formula label."""
    counts = Counter(symbols)
    if not counts:
        return ""
    ordered: List[str] = []
    if "C" in counts:
        ordered.append("C")
    if "H" in counts:
        ordered.append("H")
    ordered.extend(sorted(e for e in counts if e not in {"C", "H"}))
    parts: List[str] = []
    for element in ordered:
        count = counts[element]
        parts.append(element if count == 1 else f"{element}{count}")
    return "".join(parts)


def _active_disorder_mask(molecule) -> np.ndarray:
    """Return atoms kept by the default ``major`` disorder policy.

    Counting every alternative position makes a split anion look like a
    heavier formula than the physical moiety and breaks molecule-level
    matching. The mask keeps ordered atoms and, inside each exclusive
    family, the highest-occupancy component.
    """
    from .disorder.policy import disorder_realizations

    symbols = list(molecule.get_chemical_symbols())
    if not symbols:
        return np.ones(0, dtype=bool)
    realization = disorder_realizations(molecule, "major")[0]
    mask = np.asarray(realization.mask, dtype=bool)
    if mask.shape[0] != len(symbols):
        return np.ones(len(symbols), dtype=bool)
    return mask


def _molecule_formula_symbols(molecule, mask: np.ndarray = None) -> List[str]:
    """Chemical symbols after applying ``mask`` or the major disorder policy."""
    symbols = list(molecule.get_chemical_symbols())
    if not symbols:
        return []
    if mask is None:
        mask = _active_disorder_mask(molecule)
    if mask.shape[0] != len(symbols):
        return symbols
    return [sym for sym, keep in zip(symbols, mask) if bool(keep)]


def _molecule_heavy_signature(molecule) -> Tuple[Tuple[str, int], ...]:
    """Heavy-atom signature after collapsing disorder alternatives."""
    symbols = _molecule_formula_symbols(molecule)
    return heavy_signature(dict(Counter(s for s in symbols if s != "H")))


def _centre_periodicity(molecule):
    """Lattice and PBC used to unwrap one molecule before averaging.

    The parent crystal cell is authoritative because image shifts are
    integers on that cell. A bare atoms object falls back to its own cell.
    """
    from ..constants.config import MIN_PERIODIC_CELL_VOLUME_A3

    crystal = getattr(molecule, "crystal", None)
    lattice = getattr(crystal, "lattice", None) if crystal is not None else None
    pbc = getattr(crystal, "pbc", None) if crystal is not None else None
    if lattice is None:
        get_cell = getattr(molecule, "get_cell", None)
        if get_cell is not None:
            lattice = np.asarray(get_cell(), dtype=float)
        get_pbc = getattr(molecule, "get_pbc", None)
        if get_pbc is not None and pbc is None:
            pbc = tuple(bool(flag) for flag in get_pbc())
    if lattice is None:
        return None, (False, False, False)
    lattice = np.asarray(lattice, dtype=float)
    if lattice.shape != (3, 3) or not np.all(np.isfinite(lattice)):
        return None, (False, False, False)
    if abs(float(np.linalg.det(lattice))) <= MIN_PERIODIC_CELL_VOLUME_A3:
        return None, (False, False, False)
    if pbc is None:
        pbc = (True, True, True)
    else:
        try:
            pbc = tuple(bool(flag) for flag in pbc)
        except TypeError:
            return None, (False, False, False)
        if len(pbc) != 3:
            return None, (False, False, False)
    return lattice, pbc


def _stored_image_matches_minimum_image(positions, lattice, pbc) -> bool:
    """True when no atom is stored a lattice vector away from its nearest image.

    This accepts a contiguous molecule that already fits inside one minimum
    image of its first atom. A molecule that crosses a cell face does not.
    """
    from ..constants.config import SHELL_TIER_DISTANCE_TOLERANCE_A

    positions = np.asarray(positions, dtype=float)
    if len(positions) <= 1:
        return True
    from ..utils.lattice_mic import fractional_minimum_image

    fractional = positions @ np.linalg.inv(lattice)
    delta = fractional - fractional[:1]
    periodic = np.asarray(pbc, dtype=bool)
    stored = delta @ lattice
    nearest = fractional_minimum_image(delta, lattice, periodic) @ lattice
    # Any tied minimum image is acceptable; do not lock one lattice shift.
    excess = np.linalg.norm(stored, axis=1) - np.linalg.norm(nearest, axis=1)
    return bool(np.max(excess) <= SHELL_TIER_DISTANCE_TOLERANCE_A)


def _unwrap_molecule_positions(molecule, positions, symbols) -> np.ndarray:
    """Return one contiguous Cartesian image of ``positions``.

    The walk follows the same bond vectors as
    :meth:`MolecularCrystal.get_unwrapped_molecules` and keeps the first
    atom fixed. When that walk cannot reach every atom, stored coordinates
    are kept only if they are already one minimum image. Otherwise the
    centre would average atoms on opposite sides of a cell face.
    """
    positions = np.asarray(positions, dtype=float)
    if len(positions) <= 1:
        return positions
    lattice, pbc = _centre_periodicity(molecule)
    if lattice is None or not any(pbc):
        return positions

    import networkx as nx
    from ase import Atoms
    from ase.neighborlist import neighbor_list

    from ..analysis.interactions import get_bonding_threshold
    from ..constants import (
        DEFAULT_NEIGHBOR_CUTOFF,
        get_atomic_radius,
        has_atomic_radius,
        is_metal_element,
    )
    from ..utils.geometry import unwrap_positions_along_bonds

    bare = Atoms(
        symbols=list(symbols),
        positions=positions,
        cell=lattice,
        pbc=pbc,
    )
    i_list, j_list, d_list, d_vectors = neighbor_list(
        "ijdD", bare, cutoff=DEFAULT_NEIGHBOR_CUTOFF
    )
    graph = nx.Graph()
    graph.add_nodes_from(range(len(bare)))
    for left, right, distance, vector in zip(i_list, j_list, d_list, d_vectors):
        if left >= right:
            continue
        radius_left = (
            get_atomic_radius(symbols[left])
            if has_atomic_radius(symbols[left])
            else 0.5
        )
        radius_right = (
            get_atomic_radius(symbols[right])
            if has_atomic_radius(symbols[right])
            else 0.5
        )
        threshold = get_bonding_threshold(
            radius_left,
            radius_right,
            is_metal_element(symbols[left]),
            is_metal_element(symbols[right]),
        )
        if distance < threshold:
            graph.add_edge(
                int(left), int(right), vector=np.asarray(vector, dtype=float)
            )

    unwrapped, completed = unwrap_positions_along_bonds(
        graph,
        range(len(positions)),
        positions,
    )
    if completed:
        return unwrapped
    if _stored_image_matches_minimum_image(positions, lattice, pbc):
        return positions
    raise ValueError(
        "Cannot average a molecule centre from coordinates that cross a "
        "periodic cell face. Unwrap the molecule along its bonds, or store "
        "one contiguous image, before averaging."
    )


def _molecule_centre(molecule, kind: str, mask: np.ndarray = None) -> np.ndarray:
    """Return the Cartesian centre of one unwrapped image of ``molecule``.

    ``centroid`` is the unweighted mean, ``com`` the mass-weighted mean, and
    ``heavy_centroid`` the unweighted mean of the non-hydrogen atoms. All
    three are evaluated after atoms stored across a cell face have been
    joined along bonds. The first active atom stays fixed, so an already
    contiguous molecule matches the mean of its stored coordinates.
    """
    positions = np.asarray(molecule.get_positions(), dtype=float)
    if positions.size == 0:
        raise ValueError("Cannot compute molecule centre: empty molecule.")
    symbols = list(molecule.get_chemical_symbols())
    if mask is None:
        active_mask = _active_disorder_mask(molecule)
    else:
        active_mask = np.asarray(mask, dtype=bool)
    use_active_mask = active_mask.shape[0] == len(symbols) and active_mask.any()
    if use_active_mask:
        positions = positions[active_mask]
        symbols = [sym for sym, keep in zip(symbols, active_mask) if bool(keep)]
    positions = _unwrap_molecule_positions(molecule, positions, symbols)
    if kind == "centroid":
        return positions.mean(axis=0)
    if kind == "com":
        masses = np.asarray(molecule.get_masses(), dtype=float)
        if use_active_mask:
            masses = masses[active_mask]
        total = float(masses.sum())
        if total <= 0:
            return positions.mean(axis=0)
        return np.average(positions, axis=0, weights=masses)
    if kind == "heavy_centroid":
        heavy = np.array([symbol != "H" for symbol in symbols], dtype=bool)
        if not heavy.any():
            return positions.mean(axis=0)
        return positions[heavy].mean(axis=0)
    raise ValueError(
        f"center_kind must be one of {_MOLECULE_CENTRE_KINDS!r}, got {kind!r}."
    )


def _lattice_translations(
    lattice: np.ndarray, search_radius: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Enumerate every lattice translation whose Cartesian length is
    ``<= search_radius``.

    Uses each axis's family-of-planes perpendicular spacing
    (``V / |b × c|`` and cyclic permutations) as the per-axis enumeration
    bound. That is the strictest envelope that still captures every
    in-radius translation for an arbitrary triclinic lattice, including
    elongated and oblique cells where ``max(|a|, |b|, |c|)`` would
    silently miss diagonal images (``|t| = sqrt(2)·a`` for a cubic cell,
    etc.).

    Returns
    -------
    translations, image_shifts
        Cartesian Å vectors of shape ``(T, 3)`` and the integer
        ``(na, nb, nc)`` shifts of shape ``(T, 3)`` that produced them.
        The shifts are kept here so callers do not have to invert
        ``shell_offsets`` on an oblique cell.
    """
    lattice = np.asarray(lattice, dtype=float)
    if lattice.shape != (3, 3):
        raise ValueError(f"lattice must be a 3x3 matrix, got shape {lattice.shape}.")
    a, b, c = lattice[0], lattice[1], lattice[2]
    volume = abs(float(np.dot(a, np.cross(b, c))))
    if volume <= 0:
        raise ValueError("lattice vectors must be linearly independent.")
    d_a = volume / float(np.linalg.norm(np.cross(b, c)))
    d_b = volume / float(np.linalg.norm(np.cross(c, a)))
    d_c = volume / float(np.linalg.norm(np.cross(a, b)))
    n_a = int(np.ceil(search_radius / d_a))
    n_b = int(np.ceil(search_radius / d_b))
    n_c = int(np.ceil(search_radius / d_c))
    translations: List[np.ndarray] = []
    image_shifts: List[Tuple[int, int, int]] = []
    for ia in range(-n_a, n_a + 1):
        for ib in range(-n_b, n_b + 1):
            for ic in range(-n_c, n_c + 1):
                t = ia * a + ib * b + ic * c
                if np.linalg.norm(t) <= search_radius:
                    translations.append(t)
                    image_shifts.append((int(ia), int(ib), int(ic)))
    if not translations:
        return (
            np.zeros((0, 3), dtype=float),
            np.zeros((0, 3), dtype=int),
        )
    return (
        np.asarray(translations, dtype=float),
        np.asarray(image_shifts, dtype=int),
    )


def _atom_disorder_mask(atoms, disorder_policy: str) -> np.ndarray:
    """Major-component mask for a flat atom list.

    Unlabelled alternatives are collapsed only when they approach each other,
    so a minor ligand next to its major image is not a second shell vertex.
    Distant sites that reuse a PART label stay independent.
    """
    from .disorder.policy import disorder_realizations, normalize_disorder_policy

    if normalize_disorder_policy(disorder_policy) != "major":
        return np.ones(len(atoms), dtype=bool)
    realization = disorder_realizations(
        atoms,
        "major",
        spatial_alternatives=True,
        minimum_image=True,
    )[0]
    mask = np.asarray(realization.mask, dtype=bool)
    if mask.shape[0] != len(atoms):
        return np.ones(len(atoms), dtype=bool)
    return mask


def _molecule_views(
    molecules, center_kind: str, disorder_policy: str
) -> List[Dict[str, Any]]:
    """One centre/formula view per disorder realization."""
    from .disorder.policy import disorder_realizations, normalize_disorder_policy

    policy = normalize_disorder_policy(disorder_policy)
    views: List[Dict[str, Any]] = []
    for parent_index, molecule in enumerate(molecules):
        for realization in disorder_realizations(molecule, policy):
            symbols = _molecule_formula_symbols(molecule, realization.mask)
            if not symbols:
                continue
            views.append(
                {
                    "parent_index": int(parent_index),
                    "component_ids": tuple(realization.component_ids),
                    "centre": _molecule_centre(molecule, center_kind, realization.mask),
                    "signature": heavy_signature(
                        dict(Counter(symbol for symbol in symbols if symbol != "H"))
                    ),
                    "formula": _format_molecule_formula(symbols),
                    "occupancy_sum": float(realization.occupancy_sum),
                    "competes": bool(realization.competes_for_site),
                    "policy": policy,
                }
            )
    if policy == "major":
        views = _collapse_competing_sites(views)
    return views


def _collapse_competing_sites(views: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep the highest-occupancy disordered view at each overlapping site.

    Ordered views are never dropped. Distinct molecules of the same moiety
    remain when their centres are farther apart than the disorder clash
    threshold used for competing orientations.
    """
    from ..constants.config import DISORDER_CONFIG

    cutoff = float(DISORDER_CONFIG["DISORDER_CLASH_THRESHOLD"])
    grouped: Dict[Tuple[Tuple[str, int], ...], List[int]] = {}
    for index, view in enumerate(views):
        grouped.setdefault(view["signature"], []).append(index)
    drop: set[int] = set()
    for indices in grouped.values():
        competing = [index for index in indices if views[index]["competes"]]
        competing.sort(key=lambda index: (-views[index]["occupancy_sum"], index))
        kept_centres: List[np.ndarray] = []
        for index in competing:
            centre = np.asarray(views[index]["centre"], dtype=float)
            too_close = any(
                float(np.linalg.norm(centre - other)) <= cutoff
                for other in kept_centres
            )
            if too_close:
                drop.add(index)
                continue
            kept_centres.append(centre)
    return [view for index, view in enumerate(views) if index not in drop]


def _find_polyhedra_atom_level(
    structure,
    central: str,
    ligand: str,
    *,
    cutoff: Optional[float],
    search_cutoff: Optional[float],
    enforce_enclosure: bool,
    centroid_offset_frac: float,
    fallback_max: Optional[int],
    score_shape: bool,
    central_indices: Optional[Sequence[int]],
    disorder_policy: str,
    return_diagnostics: bool = False,
) -> List[Dict[str, Any]]:
    try:
        from ase.neighborlist import neighbor_list
    except ImportError as exc:  # pragma: no cover - ase is a hard dep
        raise ImportError(
            "find_polyhedra requires ASE; install with 'pip install ase'."
        ) from exc

    atoms = _structure_to_atoms(structure)

    if cutoff is not None and search_cutoff is None:
        search_cutoff = float(cutoff)
    if search_cutoff is None:
        search_cutoff = float(DEFAULT_POLYHEDRON_SEARCH_CUTOFF)
    if search_cutoff <= 0:
        raise ValueError(f"search_cutoff must be positive, got {search_cutoff!r}.")

    symbols = list(atoms.get_chemical_symbols())
    positions = np.asarray(atoms.get_positions(), dtype=float)
    # Shell vertices are the major ligand component under every policy, so a
    # minor alternative is not drawn as an extra neighbour. The centre follows
    # ``disorder_policy`` (only ``major`` hides a minor central atom).
    from .disorder.policy import normalize_disorder_policy

    ligand_active = _atom_disorder_mask(atoms, "major")
    if normalize_disorder_policy(disorder_policy) == "major":
        center_active = ligand_active
    else:
        center_active = np.ones(len(atoms), dtype=bool)

    central_index_set = (
        {int(i) for i in central_indices} if central_indices is not None else None
    )

    central_atoms = [
        i
        for i, sym in enumerate(symbols)
        if sym == central
        and bool(center_active[i])
        and (central_index_set is None or i in central_index_set)
    ]
    if not central_atoms:
        return ([], []) if return_diagnostics else []

    i_arr, j_arr, d_arr, D_arr = neighbor_list(
        "ijdD", atoms, cutoff=float(search_cutoff)
    )

    shells: Dict[int, list] = {idx: [] for idx in central_atoms}
    candidate_counts: Dict[int, int] = {idx: 0 for idx in central_atoms}
    for src, dst, dist, vec in zip(i_arr, j_arr, d_arr, D_arr):
        src_i = int(src)
        dst_i = int(dst)
        if src_i not in shells:
            continue
        if central == ligand and dst_i == src_i:
            continue
        if not bool(ligand_active[dst_i]):
            continue
        candidate_counts[src_i] += 1
        if symbols[dst_i] != ligand:
            continue
        shells[src_i].append((float(dist), dst_i, np.asarray(vec, dtype=float)))

    results: List[Dict[str, Any]] = []
    diagnostics: List[Dict[str, Any]] = []
    for center_idx in central_atoms:
        entries = shells.get(center_idx, [])
        entries.sort(key=lambda item: item[0])

        center_pos = positions[center_idx]
        if entries:
            distances = [e[0] for e in entries]
            ligand_indices = [e[1] for e in entries]
            shell_vectors = np.array([e[2] for e in entries], dtype=float)
            shell_coords = center_pos[None, :] + shell_vectors
            offsets = []
            for shell_idx, vec in zip(ligand_indices, shell_vectors):
                base_vec = positions[shell_idx] - center_pos
                offsets.append(np.round(vec - base_vec, 6).tolist())
        else:
            distances = []
            ligand_indices = []
            shell_coords = np.empty((0, 3), dtype=float)
            offsets = []

        cn_info = detect_coordination_number(
            distances,
            fallback_max=fallback_max,
            coords=shell_coords if len(shell_coords) else None,
            center=center_pos,
            enforce_enclosure=enforce_enclosure,
            centroid_offset_frac=centroid_offset_frac,
            cutoff=cutoff,
        )

        cn = int(cn_info["coordination_number"])
        kept_distances = distances[:cn]
        kept_indices = ligand_indices[:cn]
        kept_offsets = offsets[:cn]
        kept_coords = shell_coords[:cn].tolist() if len(shell_coords) else []

        record = {
            "level": "atom",
            "center_index": int(center_idx),
            "center_symbol": central,
            "center_position": center_pos.tolist(),
            "shell_indices": kept_indices,
            "shell_offsets": kept_offsets,
            "shell_coords": kept_coords,
            "shell_distances": kept_distances,
            "coordination_number": cn,
            "mode": cn_info["mode"],
            "primary_gap_cn": cn_info["primary_gap_cn"],
            "gap_index": cn_info["gap_index"],
            "gap_value": cn_info["gap_value"],
            "enclosed": cn_info["enclosed"],
            "enclosure_expanded": cn_info["enclosure_expanded"],
            "cutoff": cn_info["cutoff"],
            "search_cutoff": float(search_cutoff),
            "disorder_policy": disorder_policy,
        }

        if score_shape:
            if cn >= 4 and len(kept_coords) == cn:
                record["best_match"] = angular_rmsd_vs_ideals(
                    kept_coords, center=center_pos
                )["best_match"]
            else:
                record["best_match"] = None

        results.append(record)
        if return_diagnostics:
            candidate_count = int(candidate_counts.get(center_idx, 0))
            diagnostics.append(
                {
                    "centre_index": int(center_idx),
                    "centre_position": center_pos.tolist(),
                    "candidate_count": candidate_count,
                    "ligand_species_filter_drops": max(
                        0, candidate_count - len(entries)
                    ),
                    "cn_info": cn_info,
                    "rejection_reason": cn_info.get("rejection_reason"),
                    "accepted": bool(
                        cn > 0 and (not enforce_enclosure or cn_info.get("enclosed"))
                    ),
                }
            )

    return (results, diagnostics) if return_diagnostics else results


def _find_polyhedra_molecule_level(
    structure,
    central: str,
    ligand: str,
    *,
    center_kind: str,
    cutoff: Optional[float],
    search_cutoff: Optional[float],
    hard_cutoff: Optional[float],
    enforce_enclosure: bool,
    centroid_offset_frac: float,
    fallback_max: Optional[int],
    score_shape: bool,
    central_indices: Optional[Sequence[int]],
    disorder_policy: str,
    return_diagnostics: bool = False,
) -> List[Dict[str, Any]]:
    if center_kind not in _MOLECULE_CENTRE_KINDS:
        raise ValueError(
            f"center_kind must be one of {_MOLECULE_CENTRE_KINDS!r}, "
            f"got {center_kind!r}."
        )
    molecules = getattr(structure, "molecules", None)
    lattice = getattr(structure, "lattice", None)
    if molecules is None or lattice is None:
        raise TypeError(
            "find_polyhedra(level='molecule') requires a MolecularCrystal-like "
            "object with .molecules and .lattice; got "
            f"{type(structure).__name__}. Build one via "
            "molcrys_kit.io.cif.read_mol_crystal()."
        )
    molecules = list(molecules)
    if not molecules:
        return []

    central_sig = _parse_moiety_signature(central)
    ligand_sig = _parse_moiety_signature(ligand)

    # On the molecule level, ``cutoff`` is the candidate **search radius**
    # (the value fed into the lattice-translation enumerator and the
    # ``dists <= radius`` mask). ``search_cutoff`` is a non-deprecated
    # synonym kept for callers who prefer the more self-documenting name;
    # giving both raises immediately to avoid silently picking one. The
    # "fill the ball" historical behaviour is opted into separately via
    # ``hard_cutoff``, which is the value forwarded to
    # :func:`detect_coordination_number` as ``cutoff=``.
    if cutoff is not None and search_cutoff is not None:
        raise ValueError(
            "Pass only one of cutoff= or search_cutoff= on level='molecule'; "
            "they are synonyms (both denote the candidate search radius)."
        )
    radius = cutoff if cutoff is not None else search_cutoff
    if radius is None:
        radius = float(DEFAULT_MOLECULAR_SEARCH_CUTOFF)
    else:
        radius = float(radius)
    if radius <= 0:
        raise ValueError(f"cutoff/search_cutoff must be positive, got {radius!r}.")
    if hard_cutoff is not None:
        hard_cutoff = float(hard_cutoff)
        if hard_cutoff <= 0:
            raise ValueError(
                f"hard_cutoff must be positive when given, got {hard_cutoff!r}."
            )
        if hard_cutoff > radius:
            radius = hard_cutoff

    from .disorder.policy import normalize_disorder_policy

    # Ligand vertices always use the major component, including under
    # ``exclusive`` and ``as_refined``. Otherwise both positions of one
    # disordered ligand enter the shell. The centre still follows the
    # requested policy.
    requested_policy = normalize_disorder_policy(disorder_policy)
    ligand_views = _molecule_views(molecules, center_kind, "major")
    views = (
        ligand_views
        if requested_policy == "major"
        else _molecule_views(molecules, center_kind, requested_policy)
    )
    if not views:
        return ([], []) if return_diagnostics else []
    centres = np.array([view["centre"] for view in views], dtype=float)
    sigs: List[Tuple[Tuple[str, int], ...]] = [view["signature"] for view in views]
    formulas: List[str] = [view["formula"] for view in views]
    ligand_sigs = [view["signature"] for view in ligand_views]
    ligand_formulas = [view["formula"] for view in ligand_views]
    ligand_centres = (
        np.array([view["centre"] for view in ligand_views], dtype=float)
        if ligand_views
        else np.zeros((0, 3), dtype=float)
    )

    central_index_set = (
        {int(i) for i in central_indices} if central_indices is not None else None
    )

    central_mols = [
        i
        for i, sig in enumerate(sigs)
        if sig == central_sig
        and (central_index_set is None or views[i]["parent_index"] in central_index_set)
    ]
    ligand_mols = [i for i, sig in enumerate(ligand_sigs) if sig == ligand_sig]
    if not central_mols:
        return ([], []) if return_diagnostics else []

    # The translation set must cover every t such that
    # |c_ligand + t - c_central| <= radius for any (central, ligand)
    # pair. The triangle inequality bounds |t| <= radius +
    # |c_ligand - c_central|, so we enumerate to the worst-case pair
    # distance (diagonal of the axis-aligned bounding box of all centres).
    # Without this, centroids near opposite cell corners or in
    # unwrapped molecule reconstructions would silently miss
    # diagonal-image neighbours.
    extent_points = [centres]
    if len(ligand_centres):
        extent_points.append(ligand_centres)
    extent = np.vstack(extent_points)
    if len(extent) > 1:
        centroid_extent = float(np.linalg.norm(np.ptp(extent, axis=0)))
    else:
        centroid_extent = 0.0
    translations, image_shifts = _lattice_translations(
        np.asarray(lattice, dtype=float),
        radius + centroid_extent,
    )

    results: List[Dict[str, Any]] = []
    diagnostics: List[Dict[str, Any]] = []
    homo_pair = central_sig == ligand_sig
    for center_mol_idx in central_mols:
        center_pos = centres[center_mol_idx]

        # Count every molecule image within the radius before ligand filtering.
        all_candidate_count = 0
        if len(centres):
            all_pts = centres[:, None, :] + translations[None, :, :]
            all_vecs = all_pts - center_pos
            all_dists = np.linalg.norm(all_vecs, axis=-1)
            all_mask = all_dists <= radius
            same_rows = [
                pos
                for pos, idx in enumerate(range(len(centres)))
                if idx == center_mol_idx
            ]
            if same_rows:
                zero_t = int(np.argmin(np.linalg.norm(translations, axis=1)))
                for pos in same_rows:
                    all_mask[pos, zero_t] = False
            all_mask &= all_dists > 1e-6
            all_candidate_count = int(np.count_nonzero(all_mask))

        # Generate every image of every ligand molecule, vectorised
        if ligand_mols:
            lig_centres = ligand_centres[ligand_mols]  # (L, 3)
            cand_pts = lig_centres[:, None, :] + translations[None, :, :]  # (L, T, 3)
            cand_vecs = cand_pts - center_pos  # (L, T, 3)
            dists = np.linalg.norm(cand_vecs, axis=-1)  # (L, T)
            mask = dists <= radius
            if homo_pair:
                # Exclude the self image (centroid of the same molecule at t=0).
                # Ligand views may be a different list from centre views, so
                # compare parent molecules rather than list positions.
                self_mask = np.zeros_like(mask, dtype=bool)
                center_parent = int(views[center_mol_idx]["parent_index"])
                same = [
                    pos
                    for pos, idx in enumerate(ligand_mols)
                    if int(ligand_views[idx]["parent_index"]) == center_parent
                ]
                if same:
                    zero_t = int(np.argmin(np.linalg.norm(translations, axis=1)))
                    for pos in same:
                        self_mask[pos, zero_t] = True
                mask &= ~self_mask
            # Always drop numerically coincident centres (e.g. PBC duplicates
            # that survived the lattice prune for a centroid sitting on a face)
            mask &= dists > 1e-6
            rows, cols = np.where(mask)
        else:
            rows = cols = np.empty(0, dtype=int)

        if rows.size:
            order = np.argsort(dists[rows, cols])
            sorted_dists = dists[rows, cols][order]
            sorted_pts = cand_pts[rows, cols][order]
            sorted_lig_mols = [int(ligand_mols[r]) for r in rows[order]]
            sorted_offsets = [translations[c].tolist() for c in cols[order]]
            sorted_shifts = [
                [int(component) for component in image_shifts[c]] for c in cols[order]
            ]
        else:
            sorted_dists = np.empty(0, dtype=float)
            sorted_pts = np.empty((0, 3), dtype=float)
            sorted_lig_mols = []
            sorted_offsets = []
            sorted_shifts = []

        cn_info = detect_coordination_number(
            sorted_dists.tolist(),
            fallback_max=fallback_max,
            coords=sorted_pts.tolist() if sorted_pts.size else None,
            center=center_pos.tolist(),
            enforce_enclosure=enforce_enclosure,
            centroid_offset_frac=centroid_offset_frac,
            cutoff=hard_cutoff,
        )

        cn = int(cn_info["coordination_number"])
        kept_dists = sorted_dists[:cn].tolist()
        kept_pts = sorted_pts[:cn].tolist()
        kept_lig_mols = [
            int(ligand_views[sorted_lig_mols[offset]]["parent_index"])
            for offset in range(cn)
        ]
        kept_offsets = sorted_offsets[:cn]
        kept_shifts = sorted_shifts[:cn]
        parent_index = int(views[center_mol_idx]["parent_index"])

        record = {
            "level": "molecule",
            "center_molecule_index": parent_index,
            "center_formula": formulas[center_mol_idx],
            "center_position": center_pos.tolist(),
            "center_kind": center_kind,
            "shell_molecule_indices": kept_lig_mols,
            "disorder_policy": views[center_mol_idx]["policy"],
            "disorder_component_ids": list(views[center_mol_idx]["component_ids"]),
            "shell_formula": ligand_formulas[ligand_mols[0]] if ligand_mols else "",
            "shell_offsets": kept_offsets,
            "shell_image_shifts": kept_shifts,
            "shell_coords": kept_pts,
            "shell_distances": kept_dists,
            "coordination_number": cn,
            "mode": cn_info["mode"],
            "primary_gap_cn": cn_info["primary_gap_cn"],
            "gap_index": cn_info["gap_index"],
            "gap_value": cn_info["gap_value"],
            "enclosed": cn_info["enclosed"],
            "enclosure_expanded": cn_info["enclosure_expanded"],
            # ``record["cutoff"]`` echoes what detect_coordination_number
            # received, kept for BC.  Downstream code that wants to
            # inspect "was a hard cap applied?" should read the
            # explicit ``record["hard_cutoff"]`` field below.
            "cutoff": cn_info["cutoff"],
            "search_cutoff": radius,
            "hard_cutoff": hard_cutoff,
        }

        if score_shape:
            if cn >= 4 and len(kept_pts) == cn:
                record["best_match"] = angular_rmsd_vs_ideals(
                    kept_pts, center=center_pos
                )["best_match"]
            else:
                record["best_match"] = None

        results.append(record)
        if return_diagnostics:
            diagnostics.append(
                {
                    "centre_index": parent_index,
                    "centre_position": center_pos.tolist(),
                    "candidate_count": all_candidate_count,
                    "ligand_species_filter_drops": max(
                        0, all_candidate_count - len(sorted_dists)
                    ),
                    "cn_info": cn_info,
                    "rejection_reason": cn_info.get("rejection_reason"),
                    "accepted": bool(
                        cn > 0 and (not enforce_enclosure or cn_info.get("enclosed"))
                    ),
                }
            )

    return (results, diagnostics) if return_diagnostics else results


@collapse_disorder_warnings
def find_polyhedra(
    structure,
    central: str,
    ligand: str,
    *,
    level: str = "atom",
    center_kind: str = "centroid",
    cutoff: Optional[float] = None,
    search_cutoff: Optional[float] = None,
    hard_cutoff: Optional[float] = None,
    enforce_enclosure: bool = True,
    centroid_offset_frac: float = DEFAULT_CENTROID_OFFSET_FRAC,
    fallback_max: Optional[int] = None,
    score_shape: bool = False,
    central_indices: Optional[Sequence[int]] = None,
    disorder_policy: str = DEFAULT_DISORDER_POLICY,
    return_diagnostics: bool = False,
) -> List[Dict[str, Any]]:
    """Enumerate A--B coordination polyhedra in a periodic structure.

    Two levels of A/B identity are supported via the ``level`` argument:

    * ``level="atom"`` (default, fully backward compatible) — for every
      atom whose chemical symbol equals ``central``, find the surrounding
      atoms whose symbol equals ``ligand`` (PBC-aware via ASE), then run
      :func:`detect_coordination_number` on that ordered shell. The function
      strictly considers **only** A--B distances: atoms of any other element
      (including other A atoms that happen to fall inside the candidate
      hull) are never added to the shell. This is the explicit bypass for
      the gap+enclosure expansion described in the docstring of
      :func:`detect_coordination_number`.

    * ``level="molecule"`` — for every CrystalMolecule whose heavy-atom
      composition matches the ``central`` moiety string, find the
      surrounding CrystalMolecules whose heavy composition matches the
      ``ligand`` moiety string, using molecule centroids (or centres of
      mass, or heavy-atom centroids) of one unwrapped image under periodic
      boundary conditions. Atoms stored across a cell face are joined
      along bonds before that average.
      Internally this is the same gap+enclosure algorithm operating on
      centroid--centroid distances instead of atom--atom distances, which
      is the natural picture for hybrid molecular crystals such as the
      ABX3 / ABX4 / A2BX5 hybrid perovskites where ``A`` is an organic
      cation (e.g. ``"C2 H10 N2"``) and ``B`` is a polyatomic anion
      (e.g. ``"Cl O4"``).

    The three radial knobs (``cutoff``, ``search_cutoff``, ``hard_cutoff``)
    carry **different meanings on the two levels** by design; see the
    "Radial knobs" subsection below for the rationale.

    Parameters
    ----------
    structure
        For ``level="atom"``: ``MolecularCrystal``, any object with a
        ``to_ase()`` method, or an ``ase.Atoms`` directly.
        For ``level="molecule"``: must be a ``MolecularCrystal``-like
        object exposing ``.molecules`` and ``.lattice``. Build one via
        :func:`molcrys_kit.io.cif.read_mol_crystal`.
    central, ligand
        For ``level="atom"``: chemical symbols (e.g. ``"N"``, ``"Cl"``).
        For ``level="molecule"``: single-fragment moiety strings as in
        the CIF ``_chemical_formula_moiety`` syntax (e.g. ``"N H4"``,
        ``"Cl O4"``, ``"C2 H10 N2"``). Charge and multiplier tokens are
        accepted but ignored; only the heavy-atom multiset is used for
        matching, so ``"Cl O4"`` and ``"Cl O4 1-"`` are equivalent.
    level
        Either ``"atom"`` (default) or ``"molecule"``.
    center_kind
        How to compute molecule centres for ``level="molecule"``. One of
        ``"centroid"`` (unweighted mean of all atoms), ``"com"``
        (mass-weighted), or ``"heavy_centroid"`` (unweighted mean of non-H
        atoms). The average is taken after unwrapping atoms that cross a
        cell face; the first active atom stays fixed. An already contiguous
        molecule therefore matches ``CrystalMolecule.get_centroid`` for
        ``"centroid"``. ``get_centroid`` itself still averages stored
        Cartesian positions and does not unwrap. Ignored when
        ``level="atom"``. A wrapped molecule that cannot be unwrapped
        raises ``ValueError``.
    cutoff
        See "Radial knobs" below; meaning depends on ``level``.
    search_cutoff
        See "Radial knobs" below; meaning depends on ``level``.
    hard_cutoff
        See "Radial knobs" below; ``level="molecule"`` only — passing it
        with ``level="atom"`` raises ``ValueError``.
    enforce_enclosure
        Forwarded to :func:`detect_coordination_number`. Set ``False`` to
        get the gap-only CN without expanding to wrap the central atom.
        Has no effect on the chosen CN in cutoff mode.
    centroid_offset_frac, fallback_max
        Forwarded to :func:`detect_coordination_number`.
    score_shape
        When true, also score each shell against the ideal-polyhedra
        catalogue using :func:`angular_rmsd_vs_ideals`. Adds a
        ``best_match`` field per result.
    central_indices
        Optional iterable of indices restricting the search to a subset
        of central atoms (``level="atom"``) or central molecules
        (``level="molecule"``).
    disorder_policy
        How alternative orientations are treated before a shell is built.
        ``"major"`` (default) keeps the highest-occupancy component of each
        mutually exclusive family and, at molecule level, one centre when
        several disordered realizations of the same moiety sit on one site.
        ``"exclusive"`` builds one molecule-level shell per orientation.
        ``"as_refined"`` uses every refined central site, which can fuse two
        orientations into a moiety that matches nothing. Ordered structures
        are unchanged under every policy. Shell vertices use the major
        ligand component under every policy, including an unlabelled minor
        ligand atom next to its major image. Distant unlabelled sites are
        not coupled. Ties keep a whole orientation: the greater component
        label, then the smaller atom index.
    return_diagnostics
        When true, return ``(records, diagnostics)`` where diagnostics has
        one entry per attempted centre with candidate counts and rejection
        reasons. The default preserves the historical ``records`` return.

    Radial knobs
    ------------
    The three radius arguments split responsibility cleanly between
    "where do we look for candidates?" and "which neighbours count as
    the shell?". They are wired differently across the two levels so
    that the most natural reading of ``cutoff=`` matches the level's
    most common use-case:

    * ``level="atom"``: ``cutoff`` is the **historical hard radial
      cutoff** (passed straight to :func:`detect_coordination_number` as
      ``cutoff=``); ``search_cutoff`` is the candidate radius for the
      ASE neighbour list. Atom-level callers writing
      ``find_polyhedra(atoms, "Pb", "I", cutoff=3)`` expect "octahedral
      Pb--I within 3 Å", which is the hard-cap semantics, so this stays
      unchanged for full backward compatibility. Passing ``hard_cutoff``
      on atom level raises ``ValueError`` because it would duplicate
      ``cutoff`` and dilute the asymmetry between the two levels.

    * ``level="molecule"``: ``cutoff`` is the **candidate search
      radius**; the CN is then chosen by the gap+enclosure heuristic in
      :func:`detect_coordination_number`. ``search_cutoff`` is a
      non-deprecated synonym of ``cutoff`` for callers who prefer the
      more self-documenting name (passing both raises ``ValueError``).
      Use ``hard_cutoff`` to opt back into the historical "fill the
      ball" behaviour (forwarded to :func:`detect_coordination_number`
      as ``cutoff=``). If ``hard_cutoff`` is larger than the current
      search radius, the search radius is automatically bumped to
      ``hard_cutoff`` so the requested hard sphere is not silently
      truncated by candidate collection. The molecule-level default
      (:data:`DEFAULT_MOLECULAR_SEARCH_CUTOFF`) is set generously so the
      first packing-shell is captured without forcing callers to pick a
      radius.

      Worked example on a DAP-4 Pa-3 perovskite cell:

      >>> find_polyhedra(crys, "N H4", "Cl O4", level="molecule",
      ...                cutoff=8.0)              # gap+enclosure
      # -> CN=6 octahedron (the NaCl-like first shell stops here)
      >>> find_polyhedra(crys, "N H4", "Cl O4", level="molecule",
      ...                hard_cutoff=8.0)         # historical fill mode
      # -> CN=12 cuboctahedron (the full perovskite A--X12 cage)

    Returns
    -------
    list of dict
        One entry per A atom (or A molecule). Always contains the
        :func:`detect_coordination_number` outputs
        (``coordination_number``, ``mode``, ``primary_gap_cn``,
        ``enclosed``, ``enclosure_expanded``, ``cutoff``, ``gap_index``,
        ``gap_value``) plus ``search_cutoff`` and ``level``.

        Atom level (``level="atom"``) additionally exposes:

        * ``center_index``: index in the source ``Atoms`` object
        * ``center_symbol``: ``central``
        * ``center_position``: Cartesian position (length-3 list)
        * ``shell_indices``: ligand atom indices, ordered by distance
        * ``shell_offsets``: PBC image offsets for each shell atom
        * ``shell_coords``: Cartesian positions with PBC offset applied
        * ``shell_distances``: A--B distances, ascending
        * ``best_match`` (only when ``score_shape=True``)

        Molecule level (``level="molecule"``) additionally exposes:

        * ``center_molecule_index``: index into ``structure.molecules``
        * ``center_formula``: Hill-ish formula of the central molecule
        * ``center_kind``: the ``center_kind`` actually used
        * ``shell_molecule_indices``: indices into ``structure.molecules``
        * ``shell_formula``: Hill-ish formula of the ligand species
        * ``shell_offsets``: lattice translation vectors in Å, one per
          shell entry. These stay Cartesian translations.
        * ``shell_image_shifts``: integer ``(na, nb, nc)`` images, one per
          shell entry and in the same order as ``shell_molecule_indices``.
          The integers are the ones enumerated for ``shell_offsets``; they
          are not recovered by inverting those Cartesian vectors. The key
          is present on every molecule-level record, including the records
          returned alongside diagnostics. Atom-level records do not carry it.
        * ``shell_coords``: translated Cartesian centroids
        * ``shell_distances``: A--B centroid distances, ascending
        * ``hard_cutoff``: ``None`` in gap+enclosure mode, or the float
          value passed when the historical hard-cap mode was opted into.
          Downstream code should prefer this field over ``cutoff`` to
          inspect "was a hard cap applied?", since the molecule-level
          ``record["cutoff"]`` echoes what
          :func:`detect_coordination_number` received (i.e. the value of
          ``hard_cutoff``), which is the opposite of the kwarg
          ``cutoff=`` semantics on this level.
        * ``disorder_policy`` and ``disorder_component_ids``: the policy
          that was applied and the exclusive components kept for that
          centre. ``disorder_component_ids`` is empty when no alternative
          had to be rejected.
        * ``best_match`` (only when ``score_shape=True``)
    """
    if level == "atom":
        if hard_cutoff is not None:
            raise ValueError(
                "hard_cutoff is only meaningful when level='molecule', where "
                "cutoff= now means the search radius. On level='atom', "
                "cutoff= already is the hard radial cap; pass cutoff= "
                "instead of hard_cutoff."
            )
        return _find_polyhedra_atom_level(
            structure,
            central,
            ligand,
            cutoff=cutoff,
            search_cutoff=search_cutoff,
            enforce_enclosure=enforce_enclosure,
            centroid_offset_frac=centroid_offset_frac,
            fallback_max=fallback_max,
            score_shape=score_shape,
            central_indices=central_indices,
            disorder_policy=disorder_policy,
            return_diagnostics=return_diagnostics,
        )
    if level == "molecule":
        return _find_polyhedra_molecule_level(
            structure,
            central,
            ligand,
            center_kind=center_kind,
            cutoff=cutoff,
            search_cutoff=search_cutoff,
            hard_cutoff=hard_cutoff,
            enforce_enclosure=enforce_enclosure,
            centroid_offset_frac=centroid_offset_frac,
            fallback_max=fallback_max,
            score_shape=score_shape,
            central_indices=central_indices,
            disorder_policy=disorder_policy,
            return_diagnostics=return_diagnostics,
        )
    raise ValueError(f"level must be 'atom' or 'molecule', got {level!r}.")


__all__ = [
    "DEFAULT_CENTROID_OFFSET_FRAC",
    "DEFAULT_MOLECULAR_SEARCH_CUTOFF",
    "DEFAULT_POLYHEDRON_SEARCH_CUTOFF",
    "angular_rmsd_vs_ideals",
    "compute_angular_signature",
    "detect_coordination_number",
    "detect_prism_vs_antiprism",
    "find_polyhedra",
    "hull_encloses_center",
    "planarity_analysis",
]
